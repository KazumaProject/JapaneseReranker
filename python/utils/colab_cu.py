"""Colab GPU SKU-aware CU/hour resolution and process-wide 60s WallClockCUWatchdog."""

from __future__ import annotations

import contextlib
import math
import os
import re
import signal
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from typing import Any

import torch

# Conservative upper-bound Colab CU/h rates by GPU SKU (so we never under-estimate spend).
_GPU_SKU_CU_PER_HOUR: tuple[tuple[str, float], ...] = (
    ("b200", 35.0),
    ("h200", 30.0),
    ("h100", 26.0),
    ("a100-sxm4-80gb", 15.5),
    ("a100 80gb", 15.5),
    ("a100-pcie-80gb", 15.5),
    ("a100", 13.0),  # 40GB fallback (80GB handled above or via VRAM >= 60GB)
    ("l40s", 20.0),
    ("l40", 20.0),
    ("l4", 5.5),
    ("v100", 6.0),
    ("t4", 2.5),
)
_UNKNOWN_CUDA_CU_PER_HOUR = 20.0
_DEFAULT_NON_CUDA_CU_PER_HOUR = 15.0


class CUBudgetAbortSignal(BaseException):
    """Unstoppable main-thread async abort raised via SIGUSR1 when WallClockCUWatchdog trips.

    Inherits from ``BaseException`` (like ``KeyboardInterrupt``) so third-party ``except Exception``
    retry loops (``huggingface_hub``, ``urllib3``, ``transformers``, etc.) cannot swallow it,
    while every ``finally:`` cleanup block (ledger flush, GPU release, ``runtime.unassign()``)
    still runs cleanly. Converted to ``CUBudgetExceededError`` at the ``WallClockCUWatchdog`` exit.
    """


class CUBudgetExceededError(RuntimeError):
    """Hard CU budget ceiling violation raised synchronously or on watchdog exit."""


def detect_gpu_cu_per_hour(device: torch.device) -> tuple[float, str]:
    """Return ``(conservative_cu_per_hour, sku_label)`` for the active accelerator."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return _DEFAULT_NON_CUDA_CU_PER_HOUR, f"{device.type}(non-cuda)"

    idx = device.index if device.index is not None else 0
    props = torch.cuda.get_device_properties(idx)
    name = str(props.name)
    lower = name.lower()
    vram_gb = float(props.total_memory) / (1024.0**3)

    if re.search(r"(?<![a-z0-9])a100(?![a-z0-9])", lower):
        rate = 15.5 if vram_gb >= 60.0 else 13.0
        return rate, f"{name} ({vram_gb:.0f}GB)"

    for needle, rate in _GPU_SKU_CU_PER_HOUR:
        if re.search(rf"(?<![a-z0-9]){re.escape(needle)}(?![a-z0-9])", lower):
            return rate, f"{name} ({vram_gb:.0f}GB)"

    return _UNKNOWN_CUDA_CU_PER_HOUR, f"{name} ({vram_gb:.0f}GB, unknown-sku-conservative)"


def resolve_cu_per_hour(
    device: torch.device,
    explicit_cu_per_hour: float | None = None,
    *,
    allow_lower_override: bool = False,
) -> tuple[float, str]:
    """Resolve effective CU/h, refusing accidental under-billing on faster GPUs (e.g. H100)."""
    detected, sku_label = detect_gpu_cu_per_hour(device)
    if explicit_cu_per_hour is None or not math.isfinite(float(explicit_cu_per_hour)) or float(explicit_cu_per_hour) <= 0.0:
        return detected, sku_label
    exp_val = float(explicit_cu_per_hour)
    if device.type == "cuda" and not allow_lower_override and exp_val < detected:
        return detected, f"{sku_label} [clamped_up_from={exp_val:.1f}]"
    return exp_val, f"{sku_label} [explicit={exp_val:.1f}]"


def compute_shutdown_reserve_cu(interval_sec: float, cu_per_hour: float) -> float:
    """Worst-case CU reserve (2x tick + 30s shutdown) so hard ceiling is never crossed during abort."""
    if interval_sec < 5.0 or cu_per_hour <= 0.0:
        return 0.0
    return min(5.0, ((float(interval_sec) + 30.0) / 3600.0) * float(cu_per_hour) * 2.0)


def _noop_sig_handler(_signum: int, _frame: Any) -> None:
    return


class WallClockCUWatchdog:
    """Process-wide 60-second background wall-clock CU monitor & hard enforcer across ALL phases.

    Owns a single monotonic wall-clock cursor (zero double-counting across phases) and runs a
    daemon thread ticking every ``interval_sec`` throughout model loads, HF dataset/weight
    transfers, memmap/IPC builds, Stage 1.5/2 training, Stage 3 WiSE-FT sweeps, Stage 4
    Holdout/Official/GGUF gates, and child subprocesses (``llama.cpp`` cmake / quantize).
    """

    def __init__(
        self,
        *,
        on_tick: Callable[[str, float], str | None],
        initial_phase: str = "startup",
        interval_sec: float = 60.0,
        enable_signal_interrupt: bool = True,
        resignal_grace_sec: float = 15.0,
    ) -> None:
        if interval_sec <= 0.0 or not math.isfinite(interval_sec):
            raise ValueError(f"interval_sec must be positive finite, got {interval_sec!r}")
        self._on_tick = on_tick
        self._active_phase = str(initial_phase)
        self.interval_sec = float(interval_sec)
        self._enable_signal_interrupt = bool(enable_signal_interrupt)
        self._resignal_grace_sec = max(0.05, float(resignal_grace_sec))

        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._last_tick_ts = time.monotonic()
        self._breach_error: CUBudgetExceededError | None = None
        self._breach_signaled = False
        self._last_signal_ts = 0.0
        self._stopping = False
        self._started = False
        self._subprocesses: set[subprocess.Popen[Any]] = set()
        self._thread: threading.Thread | None = None
        self._prev_sig_handler: Any = None
        self._signal_installed = False

    @property
    def breach_error(self) -> CUBudgetExceededError | None:
        return self._breach_error

    def _sig_handler(self, _signum: int, _frame: Any) -> None:
        err = self._breach_error
        if err is not None and not self._stopping:
            raise CUBudgetAbortSignal(str(err))

    def _tick_locked(self) -> str | None:
        with self._lock:
            now = time.monotonic()
            delta_s = max(0.0, now - self._last_tick_ts)
            self._last_tick_ts = now
            msg = self._on_tick(self._active_phase, delta_s)
            if msg is not None and self._breach_error is None:
                self._breach_error = CUBudgetExceededError(msg)
            return msg

    def _terminate_tracked_subprocesses(self) -> None:
        with self._lock:
            procs = list(self._subprocesses)
        for proc in procs:
            try:
                if proc.poll() is None:
                    killed_pg = False
                    if hasattr(os, "killpg") and hasattr(os, "getpgid"):
                        try:
                            pgid = os.getpgid(proc.pid)
                            if pgid != os.getpgid(os.getpid()):
                                os.killpg(pgid, signal.SIGTERM)
                                killed_pg = True
                        except Exception:
                            killed_pg = False
                    if not killed_pg:
                        proc.terminate()
                    try:
                        proc.wait(timeout=2.0)
                    except subprocess.TimeoutExpired:
                        if killed_pg and hasattr(os, "killpg"):
                            try:
                                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                            except Exception:
                                proc.kill()
                        else:
                            proc.kill()
                        try:
                            proc.wait(timeout=1.0)
                        except Exception:
                            pass
            except Exception:
                pass

    def _enforce_breach(self, breach_msg: str, *, allow_resignal: bool = False) -> None:
        if not allow_resignal:
            print(f"[cu-watchdog] HARD ABORT ({self._active_phase}): {breach_msg}", flush=True)
        # 1. Terminate any active child subprocess (and its entire POSIX process group) immediately
        self._terminate_tracked_subprocesses()

        # 2. Atomically check `_stopping` & `_signal_installed` UNDER `self._lock` right before os.kill
        #    so stop() can NEVER restore SIG_DFL concurrently with SIGUSR1 delivery!
        with self._lock:
            if self._stopping or not self._signal_installed:
                return
            now = time.monotonic()
            if not self._breach_signaled:
                self._breach_signaled = True
                self._last_signal_ts = now
                os.kill(os.getpid(), signal.SIGUSR1)
            elif allow_resignal and (now - self._last_signal_ts) >= self._resignal_grace_sec:
                print(
                    f"[cu-watchdog] Re-signaling stuck main thread after {now - self._last_signal_ts:.1f}s: {breach_msg}",
                    flush=True,
                )
                self._last_signal_ts = now
                os.kill(os.getpid(), signal.SIGUSR1)

    def _loop(self) -> None:
        first_breach_logged = False
        while True:
            wait_sec = min(self.interval_sec, 5.0) if first_breach_logged else self.interval_sec
            if self._stop_event.wait(wait_sec):
                return
            try:
                breach_msg = self._tick_locked()
            except Exception as exc:
                breach_msg = f"Watchdog tick failed (fail-closed): {exc}"
                with self._lock:
                    if self._breach_error is None:
                        self._breach_error = CUBudgetExceededError(breach_msg)
            if breach_msg is not None or self._breach_error is not None:
                msg = breach_msg or str(self._breach_error)
                self._enforce_breach(msg, allow_resignal=first_breach_logged)
                first_breach_logged = True

    def start(self) -> WallClockCUWatchdog:
        with self._lock:
            if self._started:
                return self
            self._started = True
            self._stopping = False
            self._breach_error = None
            self._breach_signaled = False
            self._last_signal_ts = 0.0
            self._stop_event.clear()
            self._last_tick_ts = time.monotonic()
            if (
                self._enable_signal_interrupt
                and hasattr(signal, "SIGUSR1")
                and threading.current_thread() is threading.main_thread()
            ):
                self._prev_sig_handler = signal.getsignal(signal.SIGUSR1)
                signal.signal(signal.SIGUSR1, self._sig_handler)
                self._signal_installed = True
            self._thread = threading.Thread(
                target=self._loop,
                name="nazuna-cu-watchdog",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        with self._lock:
            self._stopping = True
        self._stop_event.set()
        th = self._thread
        if th is not None and th.is_alive() and threading.current_thread() is not th:
            th.join(timeout=5.0)
        try:
            self._tick_locked()
        except Exception:
            pass
        with self._lock:
            if self._signal_installed and threading.current_thread() is threading.main_thread():
                # Never restore SIG_DFL if background thread is still alive and could still signal
                if th is None or not th.is_alive():
                    signal.signal(signal.SIGUSR1, self._prev_sig_handler)
                else:
                    signal.signal(signal.SIGUSR1, _noop_sig_handler)
                self._signal_installed = False
            self._started = False

    def flush(self, *, raise_on_breach: bool = True) -> None:
        """Flush wall-clock delta since last tick immediately (zero double-counting)."""
        self._tick_locked()
        if raise_on_breach:
            self.raise_if_breached()

    def raise_if_breached(self) -> None:
        with self._lock:
            err = self._breach_error
            if err is not None:
                # Suppress redundant delayed SIGUSR1 into main thread's unwinding `finally:` blocks
                self._breach_signaled = True
                self._last_signal_ts = time.monotonic()
        if err is not None:
            raise err

    @contextlib.contextmanager
    def phase(self, name: str) -> Iterator[None]:
        with self._lock:
            prev = self._active_phase
            self._tick_locked()
            err = self._breach_error
            if err is not None:
                self._breach_signaled = True
                self._last_signal_ts = time.monotonic()
            else:
                self._active_phase = str(name)
        if err is not None:
            raise err
        try:
            yield
        finally:
            with self._lock:
                try:
                    self._tick_locked()
                finally:
                    self._active_phase = prev

    @contextlib.contextmanager
    def track_subprocess(self, proc: subprocess.Popen[Any]) -> Iterator[None]:
        with self._lock:
            self._subprocesses.add(proc)
            err = self._breach_error
            if err is not None:
                self._breach_signaled = True
                self._last_signal_ts = time.monotonic()
        if err is not None:
            self._terminate_tracked_subprocesses()
            raise err
        try:
            yield
        finally:
            with self._lock:
                self._subprocesses.discard(proc)

    def __enter__(self) -> WallClockCUWatchdog:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, _exc_tb: Any) -> bool:
        self.stop()
        if exc_type is CUBudgetAbortSignal:
            raise (self._breach_error or CUBudgetExceededError(str(exc_val))) from None
        if exc_type is None and self._breach_error is not None:
            raise self._breach_error
        if (
            exc_type is not None
            and not issubclass(exc_type, (CUBudgetExceededError, KeyboardInterrupt, SystemExit))
            and self._breach_error is not None
        ):
            raise self._breach_error from exc_val
        return False
