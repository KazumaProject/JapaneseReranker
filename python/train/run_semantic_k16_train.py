"""End-to-end Colab training runner for Nazuna Semantic-K16 v4.3 (2,000 CU Production Scale).

Stages (hardened across Rounds #1-#7 adversarial reviews):
  0. Pre-flight Gate: Verify 100% direct-child shard match between ``stage2_k16_raw/`` and
     ``stage2_k16_distill/``, ``DISTILL_MANIFEST.json`` (``complete=true``, ``scorer_version=lcp_v4_3``,
     pinned 40-char HF ``teacher_revisions``), v4.3 1-to-1 bijection columns (``raw_row_idx``,
     ``row_record_fp``, ``exclude_from_train``), per-shard ``raw_shard_sha256`` +
     ``distill_recipe_sha256`` + ``distilled_shard_sha256``, and global cross-phase CU ceiling
     (``distill(<=900) + xsmall(<=380) + small(<=570) <= 1,850 CU`` with 150 CU reserve < 2,000 CU).
  1. Dynamic GPU-SKU CU/h & 60s Heartbeat Budget Guard (``resolve_cu_per_hour`` never under-bills
     H100/A100; ``train_cu_ledger.json`` updated every <=60s & save_every_steps & ``finally:``;
     merges Google Drive distillation backup ledger; enforces actual + projected remaining CU).
  2. Stage 1.5: Pre-tokenized uint16 memmap (0 dup chunks) + 4096-token chunked FP32 Base V6
     Online KD + persistent best-ckpt tracking + **Hard Stage 1.5 Quality Gate** vs Base V6 (K=16 & K=5).
  3. Stage 2: 3.44M unique K=16 rows x 1.0 epoch (fork-safe Arrow IPC mmap skipping ``exclude_from_train``,
     decoupled ``ref_model_path=stage1_5_ckpt`` vs ``eval_baseline_model_path=base_v6``).
  4. Stage 3: Dual-Anchor 2D WiSE-FT GPU sweep (FP32 anchor preserved, leak-free, resumable
     via ``STAGE3_DONE``) at **BOTH K=16 AND K=5** with **Hard Statistical Gate** (ZERO fallback).
  5. Stage 4: Independent Holdout (K=16 & K=5, exact McNemar significance) + Official AJIMEE v1/v2
     & Anthy Bidir/Left (K=16 & K=5, exact McNemar significance + min margin, requiring
     ``reading_to_nbest_k16.jsonl``) + Lazy GGUF export & post-quant GGUF verification gate
     (Q8_0 & Q4_K_M) + Pixel hardware latency/RSS gate.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download, snapshot_download

from python.eval.release_gate import (
    _clear_accelerator_cache,
    _reject_json_constant,
    check_pixel_device_gate,
    compute_checkpoint_fingerprint,
    evaluate_gguf_gate,
    evaluate_holdout_gate,
    evaluate_release_decision,
    evaluate_stage1_5_gate,
    evaluate_wise_ft_candidate_eligibility,
    run_official_benchmark_gate,
    slice_rows_to_k,
    summarize_paired_slices,
    validate_stage1_5_gate_report,
    validate_wise_ft_report,
    verify_checkpoint_fingerprint,
)
from python.eval.validation import Row, load_rows
from python.tokenizer.train_tokenizer import load_tokenizer
from python.train.distill_hf_shards import (
    CU_LEDGER_REL,
    DISTILL_MANIFEST_REL,
    SCORER_VERSION,
    _HEX40_RE,
    _decode_parquet_metadata,
    _is_direct_parquet_child,
    file_sha256,
)
from python.train.modeling import load_or_init_model, save_hf_checkpoint
from python.train.train_stage1_lm import Stage1LMConfig, train_stage1_lm
from python.train.train_stage2 import (
    Stage2Config,
    train_stage2,
    validation_hits_batched,
)
from python.utils.checkpoint_integrity import (
    _HEX64_RE,
    CHECKPOINT_LINEAGE_FILENAME,
    TRAINING_STATE_FILENAME,
    _is_nonbool_finite_float,
    _is_nonbool_int,
    _sha256_file,
    atomic_replace_dir,
    atomic_write_json,
    compute_files_content_fingerprint,
    diff_lineage,
    parse_canonical_checkpoint_step,
    recover_and_cleanup_atomic_temp_dirs,
    verify_checkpoint_lineage,
    write_checkpoint_lineage,
)
from python.utils.colab_cu import (
    CUBudgetExceededError,
    WallClockCUWatchdog,
    compute_shutdown_reserve_cu,
    resolve_cu_per_hour,
)
from python.utils.device import get_default_dtype, select_device

PROJECT_TOTAL_CU_CEILING = 2000.0

TIER_SPECS: dict[str, dict[str, Any]] = {
    "xsmall": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "xsmall",
        "stage2_config": "configs/train_semantic_k16_xsmall.yaml",
        "stage1_5_lr": 8.0e-5,
        "stage1_5_max_steps": 31392,
        "stage1_5_batch_size": 128,
        "stage1_5_grad_accum": 4,
        "stage1_5_embed_lr_scale": 0.20,
        "stage1_5_weight_decay": 0.05,
        "default_cu_budget": 0.0,
        "export_tier": "xsmall",
    },
    "small": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "small",
        "stage2_config": "configs/train_semantic_k16_small.yaml",
        "stage1_5_lr": 5.0e-5,
        "stage1_5_max_steps": 31392,
        "stage1_5_batch_size": 128,
        "stage1_5_grad_accum": 4,
        "stage1_5_embed_lr_scale": 0.15,
        "stage1_5_weight_decay": 0.05,
        "default_cu_budget": 0.0,
        "export_tier": "small",
    },
}


class TrainingCUBudgetTracker:
    """Thread-safe, crash-safe cumulative CU tracker enforcing tier AND global 2,000 CU ceilings."""

    def __init__(
        self,
        ledger_path: Path,
        *,
        budget_cu: float,
        cu_per_hour: float = 15.0,
        external_project_spent_cu: float = 0.0,
        project_total_ceiling_cu: float = PROJECT_TOTAL_CU_CEILING,
    ) -> None:
        self._lock = threading.RLock()
        self.ledger_path = ledger_path
        self.budget_cu = float(budget_cu)
        self.cu_per_hour = float(cu_per_hour)
        self.external_project_spent_cu = float(external_project_spent_cu)
        self.project_total_ceiling_cu = float(project_total_ceiling_cu)
        self.spent_by_stage: dict[str, float] = {}
        if ledger_path.is_file():
            raw = ledger_path.read_text(encoding="utf-8")
            try:
                data = json.loads(raw)
                if not isinstance(data, dict):
                    raise ValueError("Root must be a JSON object.")
                for k, v in (data.get("spent_by_stage") or {}).items():
                    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(float(v)) or float(v) < 0.0:
                        raise ValueError(f"Invalid spent_by_stage[{k!r}]={v!r}")
                    self.spent_by_stage[str(k)] = float(v)
            except Exception as exc:
                raise ValueError(
                    f"Corrupted training CU ledger {ledger_path}; refusing to reset CU to 0: {exc}"
                ) from exc

    def total_spent_cu(self) -> float:
        with self._lock:
            return sum(self.spent_by_stage.values())

    def project_spent_cu(self) -> float:
        with self._lock:
            return self.external_project_spent_cu + sum(self.spent_by_stage.values())

    def charge_wall_clock(
        self,
        stage_name: str,
        elapsed_sec: float,
        *,
        shutdown_reserve_cu: float = 0.0,
    ) -> str | None:
        """Called every <=60s by WallClockCUWatchdog across ALL phases (incl. downloads, Stage 3/4, GGUF).

        Atomically persists the ledger and returns a breach message if HARD actual ceilings are crossed.
        """
        with self._lock:
            delta_cu = (max(elapsed_sec, 0.0) / 3600.0) * self.cu_per_hour
            if delta_cu > 0.0 or stage_name not in self.spent_by_stage:
                self.spent_by_stage[stage_name] = self.spent_by_stage.get(stage_name, 0.0) + delta_cu
            self._save()
            spent = sum(self.spent_by_stage.values())
            proj_global = self.external_project_spent_cu + spent
            reserve = max(0.0, float(shutdown_reserve_cu))
            if self.budget_cu > 0.0:
                eff_tier = max(0.0, self.budget_cu - reserve)
                if spent > eff_tier:
                    return (
                        f"Training CU watchdog tripped in {stage_name}: actual spent {spent:.2f} CU > "
                        f"effective tier limit {eff_tier:.2f} CU (budget={self.budget_cu:.1f}, reserve={reserve:.2f})."
                    )
            if self.project_total_ceiling_cu > 0.0:
                eff_proj = max(0.0, self.project_total_ceiling_cu - reserve)
                if proj_global > eff_proj:
                    return (
                        f"GLOBAL 2,000 CU watchdog ceiling tripped in {stage_name}: "
                        f"external({self.external_project_spent_cu:.2f}) + tier({spent:.2f}) = {proj_global:.2f} CU > "
                        f"effective ceiling {eff_proj:.2f} CU (limit={self.project_total_ceiling_cu:.1f}, reserve={reserve:.2f})."
                    )
            return None

    def add_elapsed(
        self,
        stage_name: str,
        elapsed_sec: float,
        *,
        projected_remaining_sec: float = 0.0,
        record_only: bool = False,
    ) -> float:
        with self._lock:
            delta_cu = (max(elapsed_sec, 0.0) / 3600.0) * self.cu_per_hour
            self.spent_by_stage[stage_name] = self.spent_by_stage.get(stage_name, 0.0) + delta_cu
            self._save()
            spent = sum(self.spent_by_stage.values())
        if not record_only:
            proj_cu = (max(projected_remaining_sec, 0.0) / 3600.0) * self.cu_per_hour
            self.check(context=stage_name, projected_remaining_cu=proj_cu)
        return spent

    def make_step_cb(
        self,
        stage_name: str,
        *,
        start_step: int = 0,
        min_proj_steps: int = 50,
        watchdog: WallClockCUWatchdog | None = None,
    ) -> Any:
        """Return a callback invoked on <=60s heartbeats, overhead setup, save_every_steps, and finally.

        When ``watchdog`` is attached, wall-clock CU is flushed solely via ``watchdog`` (zero double-counting).
        Startup/loader/first-step overhead (``is_overhead=True``) is ALWAYS billed to actual spent CU
        and checked against the hard ceiling, but excluded from steady-state per-step rate projection.
        """
        state = {"steady_elapsed_s": 0.0, "steady_steps": 0, "prev_step": int(start_step)}

        def _cb(
            step: int,
            total_steps: int,
            delta_sec: float,
            *,
            record_only: bool = False,
            is_overhead: bool = False,
        ) -> None:
            step_delta = max(int(step) - state["prev_step"], 0)
            state["prev_step"] = max(state["prev_step"], int(step))
            if not record_only and not is_overhead and step_delta > 0:
                state["steady_elapsed_s"] += max(delta_sec, 0.0)
                state["steady_steps"] += step_delta

            eff_min_proj = min(int(min_proj_steps), max(1, int(total_steps) // 10))
            rem_steps = max(int(total_steps) - int(step), 0)
            proj_rem_s = 0.0
            if not record_only and not is_overhead and state["steady_steps"] >= eff_min_proj and rem_steps > 0:
                proj_rem_s = (state["steady_elapsed_s"] / state["steady_steps"]) * rem_steps

            if watchdog is not None:
                watchdog.flush(raise_on_breach=not record_only)
                if not record_only:
                    proj_cu = (max(proj_rem_s, 0.0) / 3600.0) * self.cu_per_hour
                    self.check(context=stage_name, projected_remaining_cu=proj_cu)
            else:
                self.add_elapsed(
                    stage_name,
                    delta_sec,
                    projected_remaining_sec=proj_rem_s,
                    record_only=record_only,
                )

        return _cb

    def check(self, *, context: str = "", projected_remaining_cu: float = 0.0) -> None:
        """Enforce hard ACTUAL-SPENT CU ceilings only; log projected remaining CU as informational telemetry."""
        with self._lock:
            spent = sum(self.spent_by_stage.values())
            actual_global = self.external_project_spent_cu + spent
            proj_rem = max(projected_remaining_cu, 0.0)
            proj_tier = spent + proj_rem
            proj_global = actual_global + proj_rem
        tier_lim_str = f"{self.budget_cu:.1f} CU" if self.budget_cu > 0.0 else "disabled"
        print(
            f"[train-cu-budget] ({context}) tier_spent={spent:.2f} CU (tier_limit={tier_lim_str}) | "
            f"global_actual={actual_global:.2f}/{self.project_total_ceiling_cu:.1f} CU | "
            f"est_rem={proj_rem:.2f} CU (est_global={proj_global:.2f} CU)",
            flush=True,
        )
        if self.budget_cu > 0.0 and spent > self.budget_cu:
            raise CUBudgetExceededError(
                f"Training CU budget exceeded at {context}: actual spent {spent:.2f} CU > tier limit {self.budget_cu:.1f} CU."
            )
        if self.project_total_ceiling_cu > 0.0 and actual_global > self.project_total_ceiling_cu:
            raise CUBudgetExceededError(
                f"GLOBAL 2,000 CU project ceiling exceeded at {context}: "
                f"external({self.external_project_spent_cu:.2f}) + tier({spent:.2f}) = "
                f"{actual_global:.2f} CU > {self.project_total_ceiling_cu:.1f} CU."
            )
        if proj_rem > 0.0 and self.project_total_ceiling_cu > 0.0 and proj_global > self.project_total_ceiling_cu:
            print(
                f"[train-cu-budget] NOTE (info only): estimated total {proj_global:.1f} CU > "
                f"project ceiling {self.project_total_ceiling_cu:.1f} CU (hard stop triggers only on actual spent CU).",
                flush=True,
            )

    def _save(self) -> None:
        with self._lock:
            self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
            total_cu = sum(self.spent_by_stage.values())
            payload = {
                "budget_cu": self.budget_cu,
                "cu_per_hour": self.cu_per_hour,
                "external_project_spent_cu": round(self.external_project_spent_cu, 4),
                "total_spent_cu": round(total_cu, 4),
                "project_spent_cu": round(self.external_project_spent_cu + total_cu, 4),
                "spent_by_stage": {k: round(v, 4) for k, v in sorted(self.spent_by_stage.items())},
            }
            tmp = self.ledger_path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            tmp.replace(self.ledger_path)


def _validate_nonneg_cu(val: Any, label: str) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
        raise ValueError(f"Corrupted external CU value for {label}: {val!r}")
    return float(val)


def _read_external_project_cu(
    *,
    tier: str,
    output_dir: Path,
    hf_dataset_repo: str | None,
    local_dataset_dir: Path | None,
    work_dir: Path,
    distill_cu_ledger_backup: Path | None = None,
) -> float:
    """Sum distillation CU (max of HF/local + Drive 60s backup) + sibling tier CU for global 2,000 CU enforcement."""
    ext_cu = 0.0
    other_tier = "small" if tier == "xsmall" else "xsmall"
    sibling_ledger = output_dir / f"semantic_k16_{other_tier}" / "train_cu_ledger.json"
    if sibling_ledger.is_file():
        try:
            data = json.loads(sibling_ledger.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupted sibling tier CU ledger {sibling_ledger}: {exc}") from exc
        if not isinstance(data, dict):
            raise ValueError(f"Corrupted sibling tier CU ledger {sibling_ledger}: root must be object.")
        ext_cu += _validate_nonneg_cu(data.get("total_spent_cu", 0.0), str(sibling_ledger))

    distill_cu_candidates: list[float] = []
    if local_dataset_dir is not None and (local_dataset_dir / CU_LEDGER_REL).is_file():
        local_cu_fp = local_dataset_dir / CU_LEDGER_REL
        try:
            d_data = json.loads(local_cu_fp.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupted local distillation CU ledger {local_cu_fp}: {exc}") from exc
        if not isinstance(d_data, dict):
            raise ValueError(f"Corrupted local distillation CU ledger {local_cu_fp}: root must be object.")
        distill_cu_candidates.append(_validate_nonneg_cu(d_data.get("spent_cu_total", 0.0), str(local_cu_fp)))
    elif hf_dataset_repo:
        api = HfApi()
        repo_files = set(api.list_repo_files(repo_id=hf_dataset_repo, repo_type="dataset"))
        if CU_LEDGER_REL in repo_files:
            dl = Path(
                hf_hub_download(
                    repo_id=hf_dataset_repo,
                    filename=CU_LEDGER_REL,
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_cache"),
                )
            )
            try:
                d_data = json.loads(dl.read_text(encoding="utf-8"))
            except Exception as exc:
                raise ValueError(f"Corrupted HF distillation CU ledger {CU_LEDGER_REL}: {exc}") from exc
            if not isinstance(d_data, dict):
                raise ValueError(f"Corrupted HF distillation CU ledger {CU_LEDGER_REL}: root must be object.")
            distill_cu_candidates.append(
                _validate_nonneg_cu(d_data.get("spent_cu_total", 0.0), f"{hf_dataset_repo}/{CU_LEDGER_REL}")
            )

    if distill_cu_ledger_backup is not None and distill_cu_ledger_backup.is_file():
        try:
            b_data = json.loads(distill_cu_ledger_backup.read_text(encoding="utf-8"))
        except Exception as exc:
            raise ValueError(f"Corrupted Drive backup distillation CU ledger {distill_cu_ledger_backup}: {exc}") from exc
        if not isinstance(b_data, dict):
            raise ValueError(f"Corrupted Drive backup distillation CU ledger {distill_cu_ledger_backup}: root must be object.")
        distill_cu_candidates.append(
            _validate_nonneg_cu(b_data.get("spent_cu_total", 0.0), str(distill_cu_ledger_backup))
        )

    if distill_cu_candidates:
        ext_cu += max(distill_cu_candidates)
    return ext_cu


def _compute_stage1_5_dataset_fingerprint(s15_dir: Path) -> str:
    """Cryptographic SHA-256 fingerprint over actual byte contents of ALL Stage 1.5 dataset files."""
    if s15_dir.is_file():
        files = [s15_dir]
    elif s15_dir.is_dir():
        files = sorted(
            p for p in s15_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".parquet", ".jsonl", ".txt")
        )
        if not files:
            raise FileNotFoundError(f"No .parquet/.jsonl/.txt Stage 1.5 files found in: {s15_dir}")
    else:
        raise FileNotFoundError(f"Stage 1.5 dataset path does not exist: {s15_dir}")
    return compute_files_content_fingerprint(files)


def _compute_val_dataset_fingerprint(val_files: Sequence[Path]) -> str:
    """Cryptographic SHA-256 fingerprint over actual byte contents & slice order of ALL Dev Val files."""
    return compute_files_content_fingerprint(val_files, preserve_order=True)


def _compute_stage2_dataset_fingerprint(s2_dir: Path) -> str:
    """Cryptographic SHA-256 fingerprint over actual on-disk byte contents of ALL Stage 2 dataset files.

    When ``DISTILL_MANIFEST.json`` is present:
      - Rejects any stray non-parquet files (e.g., ``.jsonl``) mixed into the manifested parquet directory.
      - Computes each shard's content SHA-256 in a SINGLE pass (zero double Drive FUSE I/O) and verifies
        exact parity with ``DISTILL_MANIFEST.json["shards"][name]["distilled_shard_sha256"]``.
    """
    if s2_dir.is_file():
        files = [s2_dir]
    elif s2_dir.is_dir():
        files = sorted(
            p for p in s2_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".parquet", ".jsonl")
        )
        if not files:
            raise FileNotFoundError(f"No .parquet/.jsonl Stage 2 files found in: {s2_dir}")
    else:
        raise FileNotFoundError(f"Stage 2 dataset path does not exist: {s2_dir}")

    manifest_path = s2_dir / "DISTILL_MANIFEST.json" if s2_dir.is_dir() else None
    if manifest_path is not None and manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(manifest, Mapping):
            raise RuntimeError(f"Corrupted {manifest_path}: root must be a JSON object.")
        shards = manifest.get("shards")
        if not isinstance(shards, Mapping) or not shards:
            raise RuntimeError(f"Corrupted {manifest_path}: missing non-empty shards map.")
        pq_files = {p.name: p for p in files if p.suffix.lower() == ".parquet"}
        if len(pq_files) != len(files):
            stray = sorted(p.name for p in files if p.suffix.lower() != ".parquet")
            raise RuntimeError(
                f"Stray non-parquet Stage 2 files found alongside {manifest_path}: {stray}"
            )
        expected_names = set(shards.keys())
        if set(pq_files.keys()) != expected_names:
            raise RuntimeError(
                f"Stage 2 dataset shards on disk ({len(pq_files)}) do not match {manifest_path} ({len(expected_names)})."
            )
        file_entries: list[list[Any]] = []
        shard_meta: list[list[str]] = []
        for sname in sorted(expected_names):
            entry = shards[sname]
            if not isinstance(entry, Mapping):
                raise RuntimeError(f"Invalid manifest entry for {sname} in {manifest_path}.")
            pf = pq_files[sname]
            actual_sha = _sha256_file(pf)
            exp_sha = str(entry.get("distilled_shard_sha256", ""))
            if not _HEX64_RE.match(exp_sha) or actual_sha != exp_sha:
                raise RuntimeError(
                    f"Stage 2 shard {sname} on-disk SHA-256 ({actual_sha[:12]}) does not match "
                    f"DISTILL_MANIFEST.json distilled_shard_sha256 ({exp_sha[:12]})."
                )
            file_entries.append([sname, int(pf.stat().st_size), actual_sha])
            shard_meta.append([sname, actual_sha, str(entry.get("raw_shard_sha256", ""))])
        payload = {
            "files": file_entries,
            "extra": {
                "scorer_version": manifest.get("scorer_version"),
                "distill_recipe_sha256": manifest.get("distill_recipe_sha256"),
                "manifest_shards": shard_meta,
            },
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
    return compute_files_content_fingerprint(files)


def build_stage1_5_lineage(
    *,
    tier: str,
    base_model_dir: Path,
    s15_dir: Path,
    seq_len: int,
    batch_size: int,
    grad_accum: int,
    max_lr: float,
    kd_alpha: float,
    embed_lr_scale: float,
    seed: int,
    val_files: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Build cryptographic lineage metadata binding Stage 1.5 checkpoints to Base V6 + content-hashed corpus + recipe."""
    return {
        "schema_version": "v4_7",
        "stage": "stage1_5",
        "tier": str(tier),
        "base_model_sha256": compute_checkpoint_fingerprint(base_model_dir)["checkpoint_sha256"],
        "dataset_fingerprint": _compute_stage1_5_dataset_fingerprint(s15_dir),
        "val_dataset_fingerprint": _compute_val_dataset_fingerprint(val_files) if val_files is not None else None,
        "seq_len": int(seq_len),
        "effective_batch_size": int(batch_size) * int(grad_accum),
        "max_lr": float(max_lr),
        "kd_alpha": float(kd_alpha),
        "embed_lr_scale": float(embed_lr_scale),
        "seed": int(seed),
    }


def build_stage2_lineage(
    *,
    tier: str,
    stage2_init: Path,
    base_model_dir: Path,
    stage1_5_gate_path: Path | None,
    s2_dir: Path,
    mode: str,
    seq_len: int,
    max_candidates: int,
    batch_size: int,
    grad_accum: int,
    max_lr: float,
    teacher_kd_lambda: float,
    ref_kl_lambda: float,
    seed: int,
    val_files: Sequence[Path] | None = None,
) -> dict[str, Any]:
    """Build cryptographic lineage metadata binding Stage 2 checkpoints to exact Stage 1.5 init + Base V6 + content-hashed data."""
    gate_sha = (
        file_sha256(stage1_5_gate_path)
        if (stage1_5_gate_path is not None and stage1_5_gate_path.is_file())
        else None
    )
    return {
        "schema_version": "v4_7",
        "stage": "stage2",
        "tier": str(tier),
        "init_model_sha256": compute_checkpoint_fingerprint(stage2_init)["checkpoint_sha256"],
        "base_model_sha256": compute_checkpoint_fingerprint(base_model_dir)["checkpoint_sha256"],
        "stage1_5_gate_sha256": gate_sha,
        "dataset_fingerprint": _compute_stage2_dataset_fingerprint(s2_dir),
        "val_dataset_fingerprint": _compute_val_dataset_fingerprint(val_files) if val_files is not None else None,
        "mode": str(mode),
        "seq_len": int(seq_len),
        "max_candidates": int(max_candidates),
        "effective_batch_size": int(batch_size) * int(grad_accum),
        "max_lr": float(max_lr),
        "teacher_kd_lambda": float(teacher_kd_lambda),
        "ref_kl_lambda": float(ref_kl_lambda),
        "seed": int(seed),
    }


def _invalidate_stage_output_dir(stage_dir: Path, *, reason: str) -> None:
    """Completely purge a stale downstream stage directory (all checkpoint-*, best/, weights, markers)."""
    if stage_dir.is_symlink() or stage_dir.is_file():
        print(f"[pipeline] Removing stale downstream path {stage_dir} ({reason})", flush=True)
        stage_dir.unlink()
    elif stage_dir.is_dir():
        print(f"[pipeline] Purging stale downstream directory {stage_dir} ({reason})", flush=True)
        shutil.rmtree(stage_dir)


def _cleanup_stray_atomic_temp_dirs(stage_dir: Path) -> None:
    recover_and_cleanup_atomic_temp_dirs(stage_dir)


def verify_and_resolve_stage_resume(
    stage_dir: Path,
    *,
    stage: str,
    expected_lineage: Mapping[str, Any],
    total_steps: int | None = None,
) -> Path | None:
    """Strictly separate NEW runs from verified RESUME runs (blocks stale/mock/mismatched checkpoints).

    - If ``stage_dir`` has no existing run artifacts: records ``{stage}_lineage.json`` and returns ``None``.
    - If ``stage_dir`` contains ANY pre-existing lineage file, ``checkpoint-*``, ``best/``, or model files:
      refuses fail-closed (``RuntimeError``) unless EVERY artifact matches ``expected_lineage``,
      the latest ``checkpoint-*`` passes cryptographic SHA-256 + ``training_state.pt`` lineage verification,
      and its ``global_step <= total_steps``.
    """
    _cleanup_stray_atomic_temp_dirs(stage_dir)
    lineage_file = stage_dir / f"{stage}_lineage.json"
    ckpt_dirs: list[Path] = []
    best_dir = stage_dir / "best"
    has_root_artifact = False
    if stage_dir.is_dir():
        for p in stage_dir.iterdir():
            if p.is_dir() and p.name.startswith("checkpoint-"):
                ckpt_dirs.append(p)
            elif p.is_file() and (
                p.name in ("config.json", TRAINING_STATE_FILENAME, CHECKPOINT_LINEAGE_FILENAME)
                or p.name.endswith(".safetensors")
                or (p.name.endswith(".bin") and p.name not in ("training_args.bin", "optimizer.bin", "scheduler.bin"))
            ):
                has_root_artifact = True

    if not lineage_file.is_file() and not ckpt_dirs and not best_dir.exists() and not has_root_artifact:
        stage_dir.mkdir(parents=True, exist_ok=True)
        atomic_write_json(lineage_file, expected_lineage)
        return None

    # Existing state detected: MUST have a valid matching {stage}_lineage.json!
    if not lineage_file.is_file():
        raise RuntimeError(
            f"Refusing to resume {stage} in {stage_dir}: pre-existing checkpoint/model artifacts found "
            f"WITHOUT {lineage_file.name}. Remove stale {stage_dir} to start a clean run."
        )
    try:
        saved_run_lineage = json.loads(
            lineage_file.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to resume {stage} in {stage_dir}: corrupted {lineage_file}: {exc}"
        ) from exc
    run_diffs = diff_lineage(saved_run_lineage, expected_lineage)
    if run_diffs:
        raise RuntimeError(
            f"Refusing to resume {stage} in {stage_dir}: {lineage_file.name} does not match current "
            f"training source ({'; '.join(run_diffs)}). Purge stale {stage_dir} to start fresh."
        )

    # Verify best/ subdirectory if present (blocks stale or weight-swapped best/)
    if best_dir.exists():
        if not best_dir.is_dir():
            raise RuntimeError(f"Refusing to resume {stage}: {best_dir} is not a directory.")
        verify_checkpoint_lineage(
            best_dir,
            expected_lineage=expected_lineage,
            require_training_state=False,
            verify_disk_sha=True,
        )
        bm_path = best_dir / "best_metric.json"
        if bm_path.is_file():
            try:
                bm = json.loads(bm_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            except Exception as exc:
                raise RuntimeError(f"Refusing to resume {stage}: corrupted {bm_path}: {exc}") from exc
            if not isinstance(bm, Mapping):
                raise RuntimeError(f"Refusing to resume {stage}: invalid {bm_path} root.")
            bm_diffs = diff_lineage(bm.get("lineage"), expected_lineage)
            if bm_diffs:
                raise RuntimeError(
                    f"Refusing to resume {stage}: {bm_path} lineage mismatch ({'; '.join(bm_diffs)})."
                )
            bm_step = bm.get("step")
            if not _is_nonbool_int(bm_step) or int(bm_step) < 1:
                raise RuntimeError(f"Refusing to resume {stage}: invalid {bm_path} step={bm_step!r}.")
            if stage == "stage1_5":
                for mk in ("fused_top1", "pure_top1"):
                    mv = bm.get(mk)
                    if not _is_nonbool_finite_float(mv) or not (0.0 <= float(mv) <= 1.0):
                        raise RuntimeError(f"Refusing to resume {stage}: invalid {bm_path} {mk}={mv!r}.")
            elif stage == "stage2":
                mv = bm.get("val_fused_top1")
                if not _is_nonbool_finite_float(mv) or not (0.0 <= float(mv) <= 1.0):
                    raise RuntimeError(f"Refusing to resume {stage}: invalid {bm_path} val_fused_top1={mv!r}.")

    # Verify root checkpoint files if present
    if has_root_artifact:
        verify_checkpoint_lineage(
            stage_dir,
            expected_lineage=expected_lineage,
            require_training_state=False,
            verify_disk_sha=True,
        )

    if not ckpt_dirs:
        return None

    parsed_ckpts: list[tuple[int, Path]] = []
    for p in ckpt_dirs:
        step = parse_canonical_checkpoint_step(p.name)
        if step is None:
            raise RuntimeError(
                f"Refusing to resume {stage} in {stage_dir}: non-canonical checkpoint directory name {p.name!r} "
                f"(expected canonical ASCII checkpoint-<positive-int> without leading zeros)."
            )
        parsed_ckpts.append((step, p))
    parsed_ckpts.sort(key=lambda item: item[0])

    # Every checkpoint-* in the directory must belong to expected_lineage; latest must ALSO pass full disk SHA + training_state check!
    for idx, (step, p) in enumerate(parsed_ckpts):
        is_latest = idx == len(parsed_ckpts) - 1
        verify_checkpoint_lineage(
            p,
            expected_lineage=expected_lineage,
            expected_step=step,
            max_allowed_step=total_steps,
            require_training_state=is_latest,
            verify_disk_sha=is_latest,
        )

    return parsed_ckpts[-1][1]


def verify_stage2_done_gate(
    s2_out: Path,
    *,
    expected_lineage: Mapping[str, Any],
) -> Path:
    """Fail-closed verification when ``STAGE2_DONE`` exists (blocks stale Stage 2 reuse after Stage 1.5 change)."""
    manifest_path = s2_out / "stage2_done_manifest.json"
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Refusing to reuse Stage 2: {s2_out / 'STAGE2_DONE'} exists but {manifest_path} is MISSING. "
            f"Purge stale {s2_out} and re-run Stage 2."
        )
    lineage_path = s2_out / "stage2_lineage.json"
    if not lineage_path.is_file():
        raise RuntimeError(
            f"Refusing to reuse Stage 2: {s2_out / 'STAGE2_DONE'} exists but {lineage_path} is MISSING."
        )
    try:
        saved_run_lineage = json.loads(
            lineage_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
        manifest = json.loads(
            manifest_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except Exception as exc:
        raise RuntimeError(f"Refusing to reuse Stage 2: corrupted Stage 2 manifest/lineage in {s2_out}: {exc}") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError(f"Refusing to reuse Stage 2: {manifest_path} root must be a JSON object.")

    run_diffs = diff_lineage(saved_run_lineage, expected_lineage)
    if run_diffs:
        raise RuntimeError(
            f"Refusing to reuse Stage 2: stage2_lineage.json does not match current Stage 1.5/Base source "
            f"({'; '.join(run_diffs)})."
        )
    man_diffs = diff_lineage(manifest.get("lineage"), expected_lineage)
    if man_diffs:
        raise RuntimeError(
            f"Refusing to reuse Stage 2: stage2_done_manifest.json lineage mismatch "
            f"({'; '.join(man_diffs)})."
        )

    step = manifest.get("global_step")
    if not _is_nonbool_int(step) or int(step) < 1:
        raise RuntimeError(f"Refusing to reuse Stage 2: invalid manifest global_step={step!r}.")

    best_ckpt_raw = manifest.get("best_checkpoint")
    if not isinstance(best_ckpt_raw, str) or not best_ckpt_raw.strip():
        raise RuntimeError(f"Refusing to reuse Stage 2: {manifest_path} missing best_checkpoint.")
    best_ckpt = Path(best_ckpt_raw.strip())
    if not best_ckpt.is_dir():
        raise RuntimeError(f"Refusing to reuse Stage 2: best_checkpoint directory does not exist: {best_ckpt}")
    best_res = best_ckpt.resolve()
    allowed_best = {s2_out.resolve(), (s2_out / "best").resolve()}
    if best_res not in allowed_best:
        raise RuntimeError(
            f"Refusing to reuse Stage 2: best_checkpoint ({best_ckpt}) points outside {s2_out}."
        )
    if best_res == s2_out.resolve() and (s2_out / "best" / "config.json").is_file():
        raise RuntimeError(
            f"Refusing to reuse Stage 2: unexpected best/ directory present when manifest selected {s2_out}."
        )

    ok_best, err_best = verify_checkpoint_fingerprint(
        best_ckpt,
        expected_sha256=manifest.get("best_checkpoint_sha256"),
        expected_files=manifest.get("best_checkpoint_files"),
    )
    if not ok_best:
        raise RuntimeError(
            f"Refusing to reuse Stage 2: best checkpoint {best_ckpt} failed SHA-256 verification: {err_best}"
        )
    ok_final, err_final = verify_checkpoint_fingerprint(
        s2_out,
        expected_sha256=manifest.get("final_checkpoint_sha256"),
        expected_files=manifest.get("final_checkpoint_files"),
    )
    if not ok_final:
        raise RuntimeError(
            f"Refusing to reuse Stage 2: final checkpoint {s2_out} failed SHA-256 verification: {err_final}"
        )
    return best_ckpt


def _find_latest_checkpoint(
    parent: Path,
    *,
    expected_lineage: Mapping[str, Any] | None = None,
    stage: str | None = None,
    total_steps: int | None = None,
) -> Path | None:
    """Return latest verified ``checkpoint-*`` under ``parent`` (enforces lineage & SHA-256 integrity)."""
    if expected_lineage is not None:
        resolved_stage = stage or str(expected_lineage.get("stage", "stage2"))
        return verify_and_resolve_stage_resume(
            parent,
            stage=resolved_stage,
            expected_lineage=expected_lineage,
            total_steps=total_steps,
        )
    if not parent.is_dir():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in parent.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            step = parse_canonical_checkpoint_step(p.name)
            if step is None:
                continue
            lineage_p = p / CHECKPOINT_LINEAGE_FILENAME
            ts_p = p / TRAINING_STATE_FILENAME
            if not (lineage_p.is_file() and ts_p.is_file() and (p / "config.json").is_file()):
                continue
            try:
                ldata = json.loads(lineage_p.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
                if not isinstance(ldata, Mapping) or not isinstance(ldata.get("lineage"), Mapping):
                    continue
                verify_checkpoint_lineage(
                    p,
                    expected_lineage=ldata["lineage"],
                    expected_step=step,
                    max_allowed_step=total_steps,
                    require_training_state=True,
                    verify_disk_sha=True,
                )
            except Exception:
                continue
            ckpts.append((step, p))
    if not ckpts:
        return None
    ckpts.sort(key=lambda item: item[0])
    return ckpts[-1][1]


def _ensure_base_model(tier: str, base_model_dir: Path | None, work_dir: Path) -> Path:
    if base_model_dir is not None and base_model_dir.is_dir():
        return base_model_dir
    spec = TIER_SPECS[tier]
    local_root = work_dir / "base_hf"
    snapshot_download(
        repo_id=spec["base_hf_repo"],
        repo_type="model",
        allow_patterns=[f"{spec['base_hf_subdir']}/*"],
        local_dir=str(local_root),
    )
    resolved = local_root / spec["base_hf_subdir"]
    if not (resolved / "config.json").is_file():
        raise FileNotFoundError(f"Base model config.json not found at {resolved}")
    return resolved


def verify_distilled_dataset_completeness(
    *,
    s2_distill_dir: Path,
    expected_raw_shard_names: set[str],
    expected_raw_shas: dict[str, str],
) -> dict[str, Any]:
    """Enforce 100% shard completeness, DISTILL_MANIFEST, scorer_version, recipe_sha, raw_sha & distilled_sha."""
    if not expected_raw_shard_names:
        raise ValueError("expected_raw_shard_names must be non-empty.")
    if set(expected_raw_shas.keys()) != expected_raw_shard_names:
        missing_shas = sorted(expected_raw_shard_names - set(expected_raw_shas.keys()))
        raise RuntimeError(
            f"Cannot verify distilled dataset without raw SHA-256 for EVERY raw shard "
            f"(missing {len(missing_shas)} SHAs, first 5: {missing_shas[:5]})."
        )
    if not s2_distill_dir.is_dir():
        raise FileNotFoundError(f"Missing stage2_k16_distill directory: {s2_distill_dir}")

    distill_files = sorted(s2_distill_dir.glob("*.parquet"))
    distill_names = {p.name for p in distill_files}
    missing = sorted(expected_raw_shard_names - distill_names)
    extra = sorted(distill_names - expected_raw_shard_names)
    if missing or extra:
        raise RuntimeError(
            f"Incomplete or mismatched stage2_k16_distill shards: "
            f"expected={len(expected_raw_shard_names)}, found={len(distill_names)}, "
            f"missing={len(missing)} (first 5: {missing[:5]}), extra={len(extra)} (first 5: {extra[:5]})."
        )

    manifest_path = s2_distill_dir / "DISTILL_MANIFEST.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}. Distillation must complete 100% of shards and emit DISTILL_MANIFEST.json."
        )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("scorer_version") != SCORER_VERSION:
        raise RuntimeError(
            f"DISTILL_MANIFEST.json scorer_version={manifest.get('scorer_version')!r} != expected {SCORER_VERSION!r}."
        )
    if not manifest.get("complete", False):
        raise RuntimeError(
            f"DISTILL_MANIFEST.json reports complete=False "
            f"({manifest.get('verified_distilled_shards')}/{manifest.get('total_raw_shards')} shards)."
        )
    if int(manifest.get("total_raw_shards", -1)) != len(expected_raw_shard_names):
        raise RuntimeError(
            f"DISTILL_MANIFEST.json total_raw_shards={manifest.get('total_raw_shards')} "
            f"!= actual raw shards={len(expected_raw_shard_names)}."
        )
    expected_recipe_sha = str(manifest.get("distill_recipe_sha256", ""))
    if not expected_recipe_sha:
        raise RuntimeError("DISTILL_MANIFEST.json missing distill_recipe_sha256.")

    # Verify pinned teacher revisions in DISTILL_MANIFEST.json
    t1_revs = manifest.get("teacher_revisions")
    if not isinstance(t1_revs, dict) or not t1_revs:
        raise RuntimeError("DISTILL_MANIFEST.json missing pinned teacher_revisions map.")
    for rev_map_name in ("teacher_revisions", "tier2_teacher_revisions"):
        rev_map = manifest.get(rev_map_name)
        if rev_map is None:
            continue
        if not isinstance(rev_map, dict):
            raise RuntimeError(f"DISTILL_MANIFEST.json {rev_map_name} must be a dict.")
        for m_name, rev in rev_map.items():
            rs = str(rev or "")
            if rs != "local" and not _HEX40_RE.match(rs):
                raise RuntimeError(
                    f"DISTILL_MANIFEST.json has unpinned {rev_map_name}[{m_name!r}]={rs!r}; expected 40-char hex SHA."
                )

    manifest_shards: dict[str, dict[str, Any]] = manifest.get("shards") or {}
    if set(manifest_shards.keys()) != expected_raw_shard_names:
        raise RuntimeError("DISTILL_MANIFEST.json shard key set does not match stage2_k16_raw/ shard names.")

    required_v43_cols = {
        "raw_row_idx",
        "row_fp",
        "row_record_fp",
        "exclude_from_train",
        "teacher_scores",
        "teacher_scores_per_model",
    }

    # Verify EVERY distilled shard's v4.3 schema, bijection counts, metadata SHAs, AND full file SHA-256!
    for fp in distill_files:
        pf = pq.ParquetFile(fp)
        col_names = set(pf.schema_arrow.names)
        missing_cols = sorted(required_v43_cols - col_names)
        if missing_cols:
            raise RuntimeError(f"Distilled shard {fp.name} missing v4.3 bijection columns: {missing_cols}.")
        meta = _decode_parquet_metadata(pf.schema_arrow.metadata)
        shard_raw_sha = meta.get("raw_shard_sha256", "")
        shard_recipe_sha = meta.get("distill_recipe_sha256", "")
        shard_scorer_ver = meta.get("scorer_version", "")
        man_entry = manifest_shards[fp.name]
        man_raw_sha = str(man_entry.get("raw_shard_sha256", ""))
        man_dist_sha = str(man_entry.get("distilled_shard_sha256", ""))

        if shard_scorer_ver != SCORER_VERSION:
            raise RuntimeError(f"Distilled shard {fp.name} scorer_version={shard_scorer_ver!r} != {SCORER_VERSION!r}.")
        if shard_recipe_sha != expected_recipe_sha:
            raise RuntimeError(
                f"Distilled shard {fp.name} recipe SHA ({shard_recipe_sha[:12]}) != manifest ({expected_recipe_sha[:12]})."
            )
        if not shard_raw_sha or shard_raw_sha != man_raw_sha:
            raise RuntimeError(
                f"Distilled shard {fp.name} metadata raw_shard_sha256 ({shard_raw_sha[:12]}) "
                f"!= DISTILL_MANIFEST.json ({man_raw_sha[:12]})."
            )
        if shard_raw_sha != expected_raw_shas[fp.name]:
            raise RuntimeError(
                f"Distilled shard {fp.name} was distilled from stale raw data "
                f"(distilled_from={shard_raw_sha[:12]} vs current_raw={expected_raw_shas[fp.name][:12]})."
            )
        actual_rows = int(pf.metadata.num_rows)
        exp_raw_rows = int(meta.get("expected_raw_rows", "-1"))
        kept_rows = int(meta.get("kept_rows", "-1"))
        excl_rows = int(meta.get("b3_excluded_rows", "-1"))
        if actual_rows != exp_raw_rows or kept_rows < 0 or excl_rows < 0 or (kept_rows + excl_rows) != actual_rows:
            raise RuntimeError(
                f"Distilled shard {fp.name} 1-to-1 bijection metadata mismatch: "
                f"num_rows={actual_rows}, expected_raw_rows={exp_raw_rows}, "
                f"kept_rows={kept_rows}, b3_excluded_rows={excl_rows}."
            )
        if "raw_rows" in man_entry and int(man_entry["raw_rows"]) != actual_rows:
            raise RuntimeError(
                f"Distilled shard {fp.name} row count {actual_rows} != manifest raw_rows={man_entry['raw_rows']}."
            )
        actual_dist_sha = file_sha256(fp)
        if not man_dist_sha or actual_dist_sha != man_dist_sha:
            raise RuntimeError(
                f"Distilled shard {fp.name} file SHA-256 ({actual_dist_sha[:12]}) "
                f"!= DISTILL_MANIFEST.json ({man_dist_sha[:12]}); file may be corrupted."
            )

    print(
        f"[preflight] Verified 100% v4.3 distilled shard integrity: {len(distill_files)}/{len(expected_raw_shard_names)} shards "
        f"match 1:1 bijection schema, pinned teacher revisions, raw_shard_sha256, distill_recipe_sha256, and distilled_shard_sha256.",
        flush=True,
    )
    return manifest


def _ensure_dataset(
    tier: str,
    hf_dataset_repo: str | None,
    local_dataset_dir: Path | None,
    work_dir: Path,
    *,
    use_raw_stage2_if_no_distill: bool = False,
) -> tuple[Path, Path | None, Path, list[Path], list[Path]]:
    """Return (stage1_5_input_dir, stage1_5_text_dir_or_none, stage2_dir, val_files, holdout_files)."""
    pretok_subdir = f"stage1_5_tokens_{tier}"
    expected_raw_names: set[str] = set()
    expected_raw_shas: dict[str, str] = {}

    if local_dataset_dir is not None and local_dataset_dir.is_dir():
        root = local_dataset_dir
        raw_dir_local = root / "stage2_k16_raw"
        if raw_dir_local.is_dir():
            for rp in sorted(raw_dir_local.glob("*.parquet")):
                expected_raw_names.add(rp.name)
                expected_raw_shas[rp.name] = file_sha256(rp)
    elif hf_dataset_repo:
        root = work_dir / "dataset_hf"
        api = HfApi()
        repo_files = set(api.list_repo_files(repo_id=hf_dataset_repo, repo_type="dataset"))
        raw_repo_shards = sorted(f for f in repo_files if _is_direct_parquet_child(f, "stage2_k16_raw"))
        distill_repo_shards = sorted(f for f in repo_files if _is_direct_parquet_child(f, "stage2_k16_distill"))
        expected_raw_names = {Path(f).name for f in raw_repo_shards}

        if not use_raw_stage2_if_no_distill:
            distill_names = {Path(f).name for f in distill_repo_shards}
            if not expected_raw_names or distill_names != expected_raw_names:
                raise RuntimeError(
                    f"HF dataset {hf_dataset_repo} distillation incomplete: "
                    f"raw={len(expected_raw_names)} shards vs distill={len(distill_names)} shards. "
                    f"Complete run_colab_semantic_distill_hf.ipynb first!"
                )
            if DISTILL_MANIFEST_REL not in repo_files:
                raise RuntimeError(
                    f"HF dataset {hf_dataset_repo} is missing {DISTILL_MANIFEST_REL}. "
                    f"Re-run distillation combine/manifest verification first."
                )
            for entry in api.list_repo_tree(
                repo_id=hf_dataset_repo, path_in_repo="stage2_k16_raw", repo_type="dataset", recursive=False
            ):
                p_rel = str(getattr(entry, "path", ""))
                if not _is_direct_parquet_child(p_rel, "stage2_k16_raw"):
                    continue
                p_name = Path(p_rel).name
                lfs = getattr(entry, "lfs", None)
                sha = None
                if lfs is not None:
                    sha = getattr(lfs, "sha256", None) or (lfs.get("sha256") if isinstance(lfs, dict) else None)
                if sha:
                    expected_raw_shas[p_name] = str(sha)

            # Fallback for any non-LFS small parquet file: download & hash directly so SHA check is NEVER bypassed!
            missing_shas = sorted(expected_raw_names - set(expected_raw_shas.keys()))
            for m_name in missing_shas:
                dl_raw = Path(
                    hf_hub_download(
                        repo_id=hf_dataset_repo,
                        filename=f"stage2_k16_raw/{m_name}",
                        repo_type="dataset",
                        local_dir=str(work_dir / "hf_cache"),
                    )
                )
                expected_raw_shas[m_name] = file_sha256(dl_raw)

        has_pretok = any(_is_direct_parquet_child(f, pretok_subdir) for f in repo_files)
        patterns = [
            f"{pretok_subdir}/*.parquet" if has_pretok else "stage1_5_semantic/*.parquet",
            "stage2_k16_distill/*.parquet",
            DISTILL_MANIFEST_REL,
            "stage2_k16_val/*.parquet",
            "stage2_k16_holdout/*.parquet",
            "manifest.json",
        ]
        if has_pretok:
            patterns.append("stage1_5_semantic/shard_000.parquet")
            patterns.append("stage1_5_semantic/shard_001.parquet")
        if use_raw_stage2_if_no_distill:
            patterns.append("stage2_k16_raw/*.parquet")
        snapshot_download(
            repo_id=hf_dataset_repo,
            repo_type="dataset",
            allow_patterns=patterns,
            local_dir=str(root),
        )
    else:
        raise ValueError("Either --hf-dataset-repo or --local-dataset-dir must be specified.")

    pretok_dir = root / pretok_subdir
    s15_text_dir = root / "stage1_5_semantic"
    if pretok_dir.is_dir() and any(pretok_dir.glob("*.parquet")):
        s15_input_dir = pretok_dir
    elif s15_text_dir.is_dir() and any(s15_text_dir.glob("*.parquet")):
        s15_input_dir = s15_text_dir
    else:
        raise FileNotFoundError(f"Missing {pretok_subdir}/*.parquet and stage1_5_semantic/*.parquet under {root}")

    s2_distill_dir = root / "stage2_k16_distill"
    s2_raw_dir = root / "stage2_k16_raw"
    val_dir = root / "stage2_k16_val"
    hold_dir = root / "stage2_k16_holdout"

    if s2_distill_dir.is_dir() and any(s2_distill_dir.glob("*.parquet")):
        if not use_raw_stage2_if_no_distill:
            verify_distilled_dataset_completeness(
                s2_distill_dir=s2_distill_dir,
                expected_raw_shard_names=expected_raw_names,
                expected_raw_shas=expected_raw_shas,
            )
        s2_dir = s2_distill_dir
    elif use_raw_stage2_if_no_distill and s2_raw_dir.is_dir() and any(s2_raw_dir.glob("*.parquet")):
        s2_dir = s2_raw_dir
    else:
        raise FileNotFoundError(
            f"Missing stage2_k16_distill/*.parquet under {root}. Run distill_hf_shards.py first."
        )

    val_files = sorted(val_dir.glob("*.parquet")) if val_dir.is_dir() else []
    if not val_files:
        raise FileNotFoundError(f"Missing stage2_k16_val/*.parquet under {root}")

    holdout_files = sorted(hold_dir.glob("*.parquet")) if hold_dir.is_dir() else []
    if not holdout_files:
        raise FileNotFoundError(f"Missing stage2_k16_holdout/*.parquet under {root}")

    text_dir_opt = s15_text_dir if (s15_text_dir.is_dir() and any(s15_text_dir.glob("*.parquet"))) else None
    return s15_input_dir, text_dir_opt, s2_dir, val_files, holdout_files


def _load_sliced_rows(files: Sequence[Path]) -> tuple[list[Row], list[tuple[str, int, int]]]:
    rows: list[Row] = []
    slices: list[tuple[str, int, int]] = []
    for fp in files:
        s0 = len(rows)
        rows.extend(load_rows(fp))
        slices.append((fp.stem, s0, len(rows)))
    return rows, slices


def _evaluate_checkpoint_k16_and_k5(
    ckpt_dir: Path,
    tokenizer_dir: Path,
    rows_k16: Sequence[Row],
    rows_k5: Sequence[Row],
    s2_cfg: Stage2Config,
    device_name: str | None,
    *,
    eval_batch_size: int = 32,
) -> tuple[list[bool], list[bool], list[bool], list[bool]]:
    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(tokenizer_dir)
    model: torch.nn.Module | None = None
    try:
        model = load_or_init_model(ckpt_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
        f16, p16 = validation_hits_batched(
            model, tok, list(rows_k16), s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
        )
        f5, p5 = validation_hits_batched(
            model, tok, list(rows_k5), s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
        )
    finally:
        model = None
        _clear_accelerator_cache(device)
    return f16, p16, f5, p5


def verify_stage1_5_resume_gate(
    s15_out: Path,
    *,
    expected_base_model_dir: Path | None = None,
    expected_s15_data_dir: Path | None = None,
    expected_val_files: Sequence[Path] | None = None,
    allow_gate_bypass_for_smoke: bool = False,
) -> tuple[dict[str, Any], Path]:
    """Fail-closed Stage 1.5 resume verification with strict K16/K5 schema + SHA-256 weight & dataset binding.

    Refuses to proceed into Stage 2 if ``STAGE1_5_DONE`` exists without:
      1. Valid, non-empty K=16 & K=5 paired metrics matching recomputed ``evaluate_stage1_5_gate``.
      2. Exact ``SELECTED_CKPT`` match constrained inside ``s15_out``.
      3. Cryptographic SHA-256 verification of ``config.json``, weight files, and tokenizer files on disk
         (blocks weight replacement even when the directory path is unchanged!).
      4. Matching ``base_model_sha256`` when ``expected_base_model_dir`` is supplied.
      5. Matching content-SHA-256 ``stage1_5_dataset_sha256`` (and ``stage1_5_lineage.json``) when
         ``expected_s15_data_dir`` is supplied, and matching ``val_dataset_sha256`` when ``expected_val_files``
         is supplied (blocks reusing completed Stage 1.5 after Stage 1.5 corpus or Dev Val updates!).
    """
    gate_json_path = s15_out / "stage1_5_gate.json"
    if not gate_json_path.is_file():
        raise RuntimeError(
            f"Refusing to resume into Stage 2: {s15_out / 'STAGE1_5_DONE'} exists but "
            f"{gate_json_path} is MISSING. Delete STAGE1_5_DONE and re-run Stage 1.5 evaluation."
        )
    try:
        s15_gate_report = json.loads(
            gate_json_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except Exception as exc:
        raise RuntimeError(
            f"Refusing to resume into Stage 2: corrupted {gate_json_path}: {exc}"
        ) from exc

    metric_errs = validate_stage1_5_gate_report(
        s15_gate_report, allow_failed_for_smoke=allow_gate_bypass_for_smoke
    )
    if metric_errs:
        raise RuntimeError(
            f"Refusing to resume into Stage 2: invalid or failed Stage 1.5 metrics in {gate_json_path}: "
            f"{'; '.join(metric_errs)}"
        )

    eval_ckpt = s15_gate_report.get("evaluated_checkpoint")
    if not isinstance(eval_ckpt, str) or not eval_ckpt.strip():
        raise RuntimeError(
            f"Refusing to resume into Stage 2: {gate_json_path} is missing non-empty evaluated_checkpoint."
        )

    sel_marker = s15_out / "SELECTED_CKPT"
    if not sel_marker.is_file():
        raise RuntimeError(
            f"Refusing to resume into Stage 2: missing {sel_marker} recording the Stage 1.5 gate-selected checkpoint."
        )
    sel_raw = sel_marker.read_text(encoding="utf-8").strip()
    if not sel_raw:
        raise RuntimeError(f"Refusing to resume into Stage 2: {sel_marker} is empty.")

    cand_init = Path(sel_raw)
    cand_resolved = cand_init.resolve()
    eval_resolved = Path(eval_ckpt.strip()).resolve()
    allowed_dirs = {s15_out.resolve(), (s15_out / "best").resolve()}
    if cand_resolved != eval_resolved:
        raise RuntimeError(
            f"Refusing to resume into Stage 2: SELECTED_CKPT ({cand_init}) != "
            f"stage1_5_gate.json evaluated_checkpoint ({eval_ckpt})."
        )
    if cand_resolved not in allowed_dirs:
        raise RuntimeError(
            f"Refusing to resume into Stage 2: SELECTED_CKPT ({cand_init}) points outside Stage 1.5 dir ({s15_out})."
        )

    # Cryptographic SHA-256 verification of the actual checkpoint weights/config on disk!
    ok_fp, fp_err = verify_checkpoint_fingerprint(
        cand_init,
        expected_sha256=s15_gate_report.get("evaluated_checkpoint_sha256"),
        expected_files=s15_gate_report.get("evaluated_checkpoint_files"),
    )
    if not ok_fp:
        raise RuntimeError(
            f"Refusing to resume into Stage 2: Stage 1.5 checkpoint {cand_init} failed SHA-256 integrity binding "
            f"against {gate_json_path}: {fp_err}"
        )

    if expected_base_model_dir is not None:
        ok_base, base_err = verify_checkpoint_fingerprint(
            expected_base_model_dir, expected_sha256=s15_gate_report.get("base_model_sha256")
        )
        if not ok_base:
            raise RuntimeError(
                f"Refusing to resume into Stage 2: Base V6 checkpoint {expected_base_model_dir} no longer matches "
                f"stage1_5_gate.json base_model_sha256: {base_err}"
            )

    if expected_s15_data_dir is not None:
        actual_s15_ds_sha = _compute_stage1_5_dataset_fingerprint(expected_s15_data_dir)
        saved_s15_ds_sha = s15_gate_report.get("stage1_5_dataset_sha256")
        if not isinstance(saved_s15_ds_sha, str) or not _HEX64_RE.match(saved_s15_ds_sha):
            raise RuntimeError(
                f"Refusing to resume into Stage 2: {gate_json_path} is missing valid stage1_5_dataset_sha256 "
                f"(got {saved_s15_ds_sha!r}); cannot verify Stage 1.5 matches current training data {expected_s15_data_dir}."
            )
        if saved_s15_ds_sha != actual_s15_ds_sha:
            raise RuntimeError(
                f"Refusing to resume into Stage 2: current Stage 1.5 dataset ({expected_s15_data_dir}) "
                f"content SHA-256 ({actual_s15_ds_sha[:12]}) does not match stage1_5_gate.json "
                f"stage1_5_dataset_sha256 ({saved_s15_ds_sha[:12]}). Purge stale {s15_out} and re-run Stage 1.5."
            )
        s15_lin_path = s15_out / "stage1_5_lineage.json"
        if s15_lin_path.is_file():
            try:
                saved_s15_lin = json.loads(
                    s15_lin_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Refusing to resume into Stage 2: corrupted {s15_lin_path}: {exc}"
                ) from exc
            if not isinstance(saved_s15_lin, Mapping) or saved_s15_lin.get("dataset_fingerprint") != actual_s15_ds_sha:
                raise RuntimeError(
                    f"Refusing to resume into Stage 2: {s15_lin_path} dataset_fingerprint mismatch vs current "
                    f"Stage 1.5 dataset ({actual_s15_ds_sha[:12]})."
                )
            if expected_base_model_dir is not None:
                actual_base_sha = compute_checkpoint_fingerprint(expected_base_model_dir)["checkpoint_sha256"]
                if saved_s15_lin.get("base_model_sha256") != actual_base_sha:
                    raise RuntimeError(
                        f"Refusing to resume into Stage 2: {s15_lin_path} base_model_sha256 mismatch."
                    )

    if expected_val_files is not None:
        actual_val_sha = _compute_val_dataset_fingerprint(expected_val_files)
        saved_val_sha = s15_gate_report.get("val_dataset_sha256")
        if not isinstance(saved_val_sha, str) or not _HEX64_RE.match(saved_val_sha):
            raise RuntimeError(
                f"Refusing to resume into Stage 2: {gate_json_path} is missing valid val_dataset_sha256 "
                f"(got {saved_val_sha!r})."
            )
        if saved_val_sha != actual_val_sha:
            raise RuntimeError(
                f"Refusing to resume into Stage 2: current Dev Val dataset content SHA-256 "
                f"({actual_val_sha[:12]}) does not match stage1_5_gate.json val_dataset_sha256 ({saved_val_sha[:12]})."
            )
        s15_lin_path = s15_out / "stage1_5_lineage.json"
        if s15_lin_path.is_file():
            try:
                saved_s15_lin = json.loads(
                    s15_lin_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
                )
            except Exception as exc:
                raise RuntimeError(
                    f"Refusing to resume into Stage 2: corrupted {s15_lin_path}: {exc}"
                ) from exc
            saved_lin_val = saved_s15_lin.get("val_dataset_fingerprint") if isinstance(saved_s15_lin, Mapping) else None
            is_v47_lin = isinstance(saved_s15_lin, Mapping) and saved_s15_lin.get("schema_version") == "v4_7"
            if (is_v47_lin or saved_lin_val is not None) and saved_lin_val != actual_val_sha:
                raise RuntimeError(
                    f"Refusing to resume into Stage 2: {s15_lin_path} val_dataset_fingerprint mismatch "
                    f"(saved={saved_lin_val!r} vs expected={actual_val_sha[:12]})."
                )

    return s15_gate_report, cand_init


def verify_stage3_resume_gate(
    merged_dir: Path,
    *,
    expected_ft_model_dir: Path | None = None,
    expected_base_model_dir: Path | None = None,
    expected_stage1_5_model_dir: Path | None = None,
    expected_val_files: Sequence[Path] | None = None,
    allow_gate_bypass_for_smoke: bool = False,
) -> tuple[dict[str, Any], bool]:
    """Fail-closed Stage 3 WiSE-FT resume verification with metric recomputation + SHA-256 weight binding."""
    report_path = merged_dir / "wise_ft_sweep_report.json"
    if not report_path.is_file():
        raise RuntimeError(
            f"Refusing to resume Stage 3: {merged_dir / 'STAGE3_DONE'} exists but {report_path} is MISSING."
        )
    try:
        wise_report = json.loads(
            report_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant
        )
    except Exception as exc:
        raise RuntimeError(f"Refusing to resume Stage 3: corrupted {report_path}: {exc}") from exc

    if not isinstance(wise_report, dict):
        raise RuntimeError(f"Refusing to resume Stage 3: {report_path} root must be a JSON object.")

    # Cryptographically verify merged checkpoint weights/config/tokenizer on disk!
    ok_merged, merged_err = verify_checkpoint_fingerprint(
        merged_dir,
        expected_sha256=wise_report.get("merged_checkpoint_sha256"),
        expected_files=wise_report.get("merged_checkpoint_files"),
    )
    if not ok_merged:
        raise RuntimeError(
            f"Refusing to resume Stage 3: merged checkpoint {merged_dir} failed SHA-256 integrity binding "
            f"against {report_path}: {merged_err}"
        )

    if expected_ft_model_dir is not None:
        ok_ft, ft_err = verify_checkpoint_fingerprint(
            expected_ft_model_dir, expected_sha256=wise_report.get("ft_source_checkpoint_sha256")
        )
        if not ok_ft:
            raise RuntimeError(
                f"Refusing to resume Stage 3: Stage 2 source checkpoint {expected_ft_model_dir} no longer matches "
                f"wise_ft_sweep_report.json ft_source_checkpoint_sha256: {ft_err}"
            )

    if expected_base_model_dir is not None:
        ok_base, base_err = verify_checkpoint_fingerprint(
            expected_base_model_dir, expected_sha256=wise_report.get("base_model_sha256")
        )
        if not ok_base:
            raise RuntimeError(
                f"Refusing to resume Stage 3: Base V6 checkpoint {expected_base_model_dir} no longer matches "
                f"wise_ft_sweep_report.json base_model_sha256: {base_err}"
            )

    if expected_stage1_5_model_dir is not None:
        ok_s15, s15_err = verify_checkpoint_fingerprint(
            expected_stage1_5_model_dir, expected_sha256=wise_report.get("stage1_5_anchor_sha256")
        )
        if not ok_s15:
            raise RuntimeError(
                f"Refusing to resume Stage 3: Stage 1.5 anchor {expected_stage1_5_model_dir} no longer matches "
                f"wise_ft_sweep_report.json stage1_5_anchor_sha256: {s15_err}"
            )

    if expected_val_files is not None:
        actual_val_sha = _compute_val_dataset_fingerprint(expected_val_files)
        saved_val_sha = wise_report.get("val_dataset_sha256")
        if not isinstance(saved_val_sha, str) or not _HEX64_RE.match(saved_val_sha):
            raise RuntimeError(
                f"Refusing to resume Stage 3: {report_path} missing valid val_dataset_sha256 (got {saved_val_sha!r})."
            )
        if saved_val_sha != actual_val_sha:
            raise RuntimeError(
                f"Refusing to resume Stage 3: current Dev Val dataset SHA-256 ({actual_val_sha[:12]}) "
                f"does not match wise_ft_sweep_report.json val_dataset_sha256 ({saved_val_sha[:12]})."
            )

    strict_errs = validate_wise_ft_report(wise_report, allow_failed_for_smoke=False)
    strict_ok = len(strict_errs) == 0
    if not strict_ok:
        if not allow_gate_bypass_for_smoke:
            raise RuntimeError(
                f"Refusing to resume Stage 3: {report_path} failed strict metric/eligibility recomputation: "
                f"{'; '.join(strict_errs)}"
            )
        smoke_errs = validate_wise_ft_report(wise_report, allow_failed_for_smoke=True)
        if smoke_errs:
            raise RuntimeError(
                f"Refusing to resume Stage 3 (smoke): {report_path} has malformed metrics: {'; '.join(smoke_errs)}"
            )
    return wise_report, strict_ok


def _run_wise_ft_gpu_sweep(
    *,
    base_model_dir: Path,
    stage1_5_model_dir: Path | None,
    ft_model_dir: Path,
    val_files: Sequence[Path],
    s2_cfg: Stage2Config,
    alphas: Sequence[float],
    embed_alphas: Sequence[float],
    out_dir: Path,
    device_name: str | None,
    eval_batch_size: int = 32,
    allow_gate_bypass_for_smoke: bool = False,
    watchdog: WallClockCUWatchdog | None = None,
) -> tuple[Path, dict[str, Any]]:
    """Dual-Anchor 2D WiSE-FT GPU sweep at K=16 & K=5 (FP32 anchors preserved, leak-free, ZERO fallback)."""
    from python.export.merge_wise_ft import interpolate, load_checkpoint, tokenizer_files

    files = tokenizer_files(base_model_dir)
    if files != tokenizer_files(ft_model_dir):
        raise ValueError("Tokenizer files differ between Base V6 and FT checkpoint.")

    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(base_model_dir)

    val_rows_k16, val_slices = _load_sliced_rows(val_files)
    val_rows_k5 = slice_rows_to_k(val_rows_k16, 5)

    base_cpu = load_checkpoint(base_model_dir)
    ft_cpu = load_checkpoint(ft_model_dir)

    # Deepcopy before moving to device/dtype so base_cpu stays pristine FP32!
    base_gpu: Any = None
    try:
        base_gpu = copy.deepcopy(base_cpu).to(device=device, dtype=dtype).eval()
        base_f16, base_p16 = validation_hits_batched(
            base_gpu, tok, val_rows_k16, s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
        )
        base_f5, base_p5 = validation_hits_batched(
            base_gpu, tok, val_rows_k5, s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
        )
    finally:
        base_gpu = None
        _clear_accelerator_cache(device)

    anchors: list[tuple[str, Any]] = [("base_v6", base_cpu)]
    if (
        stage1_5_model_dir is not None
        and (stage1_5_model_dir / "config.json").is_file()
        and stage1_5_model_dir != base_model_dir
    ):
        anchors.insert(0, ("stage1_5", load_checkpoint(stage1_5_model_dir)))

    sweep_records: list[dict[str, Any]] = []
    evaluated_pure_ft = False
    for anchor_name, anchor_cpu in anchors:
        for e_alpha in embed_alphas:
            for alpha in alphas:
                if watchdog is not None:
                    watchdog.raise_if_breached()
                if abs(float(alpha) - 1.0) < 1e-6 and abs(float(e_alpha) - 1.0) < 1e-6:
                    if evaluated_pure_ft:
                        continue
                    evaluated_pure_ft = True
                merged_gpu: Any = None
                try:
                    merged_cpu = interpolate(anchor_cpu, ft_cpu, float(alpha), float(e_alpha))
                    merged_gpu = merged_cpu.to(device=device, dtype=dtype).eval()
                    del merged_cpu  # Drop CPU alias so GPU tensors are freed cleanly after eval!
                    f16, p16 = validation_hits_batched(
                        merged_gpu, tok, val_rows_k16, s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
                    )
                    f5, p5 = validation_hits_batched(
                        merged_gpu, tok, val_rows_k5, s2_cfg, None, device, dtype, eval_batch_size=eval_batch_size
                    )
                finally:
                    merged_gpu = None
                    _clear_accelerator_cache(device)

                m16 = summarize_paired_slices(val_rows_k16, val_slices, f16, p16, base_f16, base_p16)
                m5 = summarize_paired_slices(val_rows_k5, val_slices, f5, p5, base_f5, base_p5)
                eligible_ok, fail_reasons = evaluate_wise_ft_candidate_eligibility(
                    k16_metrics=m16,
                    k5_metrics=m5,
                    require_strict_improvement=True,
                )

                rec = {
                    "anchor": anchor_name,
                    "alpha": float(alpha),
                    "embed_alpha": float(e_alpha),
                    "eligible": eligible_ok,
                    "fail_reasons": fail_reasons,
                    "fused_top1": m16["fused_top1"],
                    "pure_top1": m16["pure_top1"],
                    "fused_net": m16["fused_net"],
                    "fused_harm": m16["fused_harm"],
                    "pure_net": m16["pure_net"],
                    "pure_harm": m16["pure_harm"],
                    "all_slices_w_ge_l": m16["all_slices_w_ge_l"],
                    "k5_all_slices_w_ge_l": m5["all_slices_w_ge_l"],
                    "k5_fused_top1": m5["fused_top1"],
                    "k5_pure_top1": m5["pure_top1"],
                    "k5_fused_net": m5["fused_net"],
                    "k5_pure_net": m5["pure_net"],
                    "slices": m16["slices"],
                    "k16": m16,
                    "k5": m5,
                }
                sweep_records.append(rec)
                print(
                    f"[wise-ft] anchor={anchor_name} a={alpha:.2f} emb={e_alpha:.2f} | eligible={eligible_ok} | "
                    f"K16 fused={rec['fused_top1']*100:.2f}% (net={rec['fused_net']:+d}) pure={rec['pure_top1']*100:.2f}% (net={rec['pure_net']:+d}) | "
                    f"K5 fused_net={rec['k5_fused_net']:+d} pure_net={rec['k5_pure_net']:+d}",
                    flush=True,
                )

    eligible = [r for r in sweep_records if r["eligible"]]
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "gate_passed": len(eligible) > 0,
        "eligible_count": len(eligible),
        "total_candidates": len(sweep_records),
        "base_fused_top1": round(sum(base_f16) / max(1, len(val_rows_k16)), 5),
        "base_pure_top1": round(sum(base_p16) / max(1, len(val_rows_k16)), 5),
        "base_k5_fused_top1": round(sum(base_f5) / max(1, len(val_rows_k5)), 5),
        "base_k5_pure_top1": round(sum(base_p5) / max(1, len(val_rows_k5)), 5),
        "all_candidates": sweep_records,
    }

    if not eligible:
        if not allow_gate_bypass_for_smoke:
            (out_dir / "wise_ft_sweep_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            del anchors, base_cpu, ft_cpu
            _clear_accelerator_cache(device)
            raise RuntimeError(
                f"Stage 3 WiSE-FT Quality Gate FAILED: 0/{len(sweep_records)} candidates passed all K=16, K=5, "
                f"and per-slice non-regression criteria vs Base V6. Report saved to {out_dir / 'wise_ft_sweep_report.json'}."
            )
        print("[wise-ft] WARNING: --allow-gate-bypass-for-smoke active; selecting best diagnostic candidate.", flush=True)
        eligible = sweep_records

    best = max(eligible, key=lambda r: (r["pure_top1"], r["fused_top1"], r["k5_fused_net"], -r["fused_harm"]))
    best_anchor = str(best["anchor"])
    best_alpha = float(best["alpha"])
    best_emb_alpha = float(best["embed_alpha"])

    anchor_lookup = dict(anchors)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    winner = interpolate(anchor_lookup[best_anchor], ft_cpu, best_alpha, best_emb_alpha)
    winner.save_pretrained(str(out_dir))
    for name, data in files.items():
        (out_dir / name).write_bytes(data)

    del winner, anchor_lookup, anchors, base_cpu, ft_cpu
    _clear_accelerator_cache(device)

    merged_fp = compute_checkpoint_fingerprint(out_dir)
    ft_fp = compute_checkpoint_fingerprint(ft_model_dir)
    base_fp = compute_checkpoint_fingerprint(base_model_dir)
    s15_anchor_sha = (
        compute_checkpoint_fingerprint(stage1_5_model_dir)["checkpoint_sha256"]
        if (stage1_5_model_dir is not None and (stage1_5_model_dir / "config.json").is_file() and stage1_5_model_dir != base_model_dir)
        else None
    )
    report.update(
        {
            "selected_anchor": best_anchor,
            "selected_alpha": best_alpha,
            "selected_embed_alpha": best_emb_alpha,
            "selected": best,
            "merged_checkpoint_sha256": merged_fp["checkpoint_sha256"],
            "merged_checkpoint_files": merged_fp["files"],
            "ft_source_checkpoint_sha256": ft_fp["checkpoint_sha256"],
            "base_model_sha256": base_fp["checkpoint_sha256"],
            "stage1_5_anchor_sha256": s15_anchor_sha,
            "val_dataset_sha256": _compute_val_dataset_fingerprint(val_files),
        }
    )
    (out_dir / "wise_ft_sweep_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[wise-ft] Gate PASSED ({len(eligible)} eligible). Selected anchor={best_anchor} "
        f"alpha={best_alpha:.2f} emb={best_emb_alpha:.2f} -> {out_dir}",
        flush=True,
    )
    return out_dir, report


def _run_stream_cmd(
    cmd: Sequence[str],
    *,
    cwd: Path | None = None,
    env: dict[str, str] | None = None,
    watchdog: WallClockCUWatchdog | None = None,
) -> None:
    if watchdog is not None:
        watchdog.raise_if_breached()
    proc = subprocess.Popen(
        list(cmd),
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        start_new_session=(os.name == "posix"),
    )
    assert proc.stdout is not None
    if watchdog is not None:
        with watchdog.track_subprocess(proc):
            for line in proc.stdout:
                print(line, end="", flush=True)
                watchdog.raise_if_breached()
            rc = proc.wait()
        watchdog.raise_if_breached()
    else:
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command failed with exit code {rc}: {' '.join(cmd)}")


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    tier = args.tier
    spec = TIER_SPECS[tier]
    repo_root = Path(__file__).resolve().parents[2]
    work_dir = args.work_dir
    output_root = args.output_dir / f"semantic_k16_{tier}"
    output_root.mkdir(parents=True, exist_ok=True)

    device = select_device(args.device)
    effective_cu_per_hour, sku_label = resolve_cu_per_hour(device, args.cu_per_hour)
    print(f"[train-cu-rate] GPU={sku_label} -> billing rate={effective_cu_per_hour:.1f} CU/h", flush=True)

    ext_cu = _read_external_project_cu(
        tier=tier,
        output_dir=args.output_dir,
        hf_dataset_repo=args.hf_dataset_repo,
        local_dataset_dir=args.local_dataset_dir,
        work_dir=work_dir,
        distill_cu_ledger_backup=args.distill_cu_ledger_backup,
    )
    cu_limit = spec["default_cu_budget"] if args.cu_budget_guard is None else float(args.cu_budget_guard)
    cu_tracker = TrainingCUBudgetTracker(
        output_root / "train_cu_ledger.json",
        budget_cu=cu_limit,
        cu_per_hour=effective_cu_per_hour,
        external_project_spent_cu=ext_cu,
        project_total_ceiling_cu=args.project_cu_ceiling,
    )
    cu_tracker.check(context="preflight")

    watchdog_interval = float(getattr(args, "cu_watchdog_interval_sec", 60.0))
    shutdown_reserve = compute_shutdown_reserve_cu(watchdog_interval, effective_cu_per_hour)
    watchdog = WallClockCUWatchdog(
        on_tick=lambda ph, dt: cu_tracker.charge_wall_clock(ph, dt, shutdown_reserve_cu=shutdown_reserve),
        initial_phase="setup_preflight",
        interval_sec=watchdog_interval,
    )

    with watchdog:
        return _run_pipeline_monitored(
            args=args,
            t0=t0,
            tier=tier,
            spec=spec,
            repo_root=repo_root,
            work_dir=work_dir,
            output_root=output_root,
            device=device,
            cu_tracker=cu_tracker,
            watchdog=watchdog,
        )


def _run_pipeline_monitored(
    *,
    args: argparse.Namespace,
    t0: float,
    tier: str,
    spec: Mapping[str, Any],
    repo_root: Path,
    work_dir: Path,
    output_root: Path,
    device: torch.device,
    cu_tracker: TrainingCUBudgetTracker,
    watchdog: WallClockCUWatchdog,
) -> dict[str, Any]:
    with watchdog.phase("setup_preflight"):
        base_model_dir = _ensure_base_model(tier, args.base_model_dir, work_dir)
        s15_dir, s15_text_dir, s2_dir, val_files, holdout_files = _ensure_dataset(
            tier,
            args.hf_dataset_repo,
            args.local_dataset_dir,
            work_dir,
            use_raw_stage2_if_no_distill=args.allow_raw_stage2,
        )
    cu_tracker.check(context="setup_preflight")

    cfg_path = repo_root / spec["stage2_config"]
    s2_eval_cfg = Stage2Config.from_yaml(
        cfg_path,
        input_paths=(s2_dir,),
        tokenizer_dir=base_model_dir,
        output_dir=output_root / "stage2_ckpt",
        model_path_or_config=base_model_dir,
    )

    low_vram_cuda = False
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        low_vram_cuda = vram_gb < 32.0
    eval_bs = 8 if low_vram_cuda else 32

    # ------------------------------------------------------------------
    # Stage 1.5: Semantic CPT + Chunked Base V6 Online KD + Hard Dev Gate
    # ------------------------------------------------------------------
    s15_out = output_root / "stage1_5_ckpt"
    s15_best_dir = s15_out / "best"
    s15_best_metric_file = s15_best_dir / "best_metric.json"
    s15_done_marker = s15_out / "STAGE1_5_DONE"
    s15_gate_report: dict[str, Any] | None = None
    if not args.skip_stage1_5 and not s15_done_marker.is_file():
        max_steps_15 = args.stage1_5_max_steps or spec["stage1_5_max_steps"]
        s15_bs = args.stage1_5_batch_size or (spec["stage1_5_batch_size"] // 2 if low_vram_cuda else spec["stage1_5_batch_size"])
        s15_ga = args.stage1_5_grad_accum or (spec["stage1_5_grad_accum"] * 2 if low_vram_cuda else spec["stage1_5_grad_accum"])
        s15_lr = args.stage1_5_lr or spec["stage1_5_lr"]
        s15_lineage = build_stage1_5_lineage(
            tier=tier,
            base_model_dir=base_model_dir,
            s15_dir=s15_dir,
            seq_len=args.stage1_5_seq_len,
            batch_size=s15_bs,
            grad_accum=s15_ga,
            max_lr=s15_lr,
            kd_alpha=args.stage1_5_kd_alpha,
            embed_lr_scale=spec["stage1_5_embed_lr_scale"],
            seed=args.seed,
            val_files=val_files,
        )
        resume_s15 = verify_and_resolve_stage_resume(
            s15_out,
            stage="stage1_5",
            expected_lineage=s15_lineage,
            total_steps=max_steps_15,
        )
        resume_s15_step = parse_canonical_checkpoint_step(resume_s15.name) if resume_s15 is not None else 0
        assert resume_s15_step is not None
        # Remove any stale Stage 1.5 gate/selection files and purge stale downstream Stage 2 / Stage 3 outputs
        # BEFORE Stage 1.5 runs so old Stage 2 checkpoints/best/markers can NEVER survive a Stage 1.5 re-run!
        (s15_out / "stage1_5_gate.json").unlink(missing_ok=True)
        (s15_out / "SELECTED_CKPT").unlink(missing_ok=True)
        _invalidate_stage_output_dir(output_root / "stage2_ckpt", reason="Stage 1.5 training/re-training")
        _invalidate_stage_output_dir(output_root / "wise_ft_merged", reason="Stage 1.5 training/re-training")

        val_tok = load_tokenizer(base_model_dir)
        val_dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
        val_rows_k16, val_slices = _load_sliced_rows(val_files)
        val_rows_k5 = slice_rows_to_k(val_rows_k16, 5)

        best_s15_score = [-1.0, -1.0]
        if s15_best_metric_file.is_file():
            prev_bm = json.loads(s15_best_metric_file.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
            best_s15_score[0] = float(prev_bm.get("fused_top1", -1.0))
            best_s15_score[1] = float(prev_bm.get("pure_top1", -1.0))

        def _s15_eval_cb(live_model: torch.nn.Module, step: int) -> None:
            f_h, p_h = validation_hits_batched(
                live_model, val_tok, val_rows_k16, s2_eval_cfg, None, device, val_dtype, eval_batch_size=eval_bs
            )
            f_acc = sum(f_h) / max(1, len(val_rows_k16))
            p_acc = sum(p_h) / max(1, len(val_rows_k16))
            print(
                f"[stage1_5-val] step={step:,} | fused={f_acc*100:.2f}% | pure={p_acc*100:.2f}%",
                flush=True,
            )
            if (f_acc, p_acc) > (best_s15_score[0], best_s15_score[1]):
                best_s15_score[0], best_s15_score[1] = f_acc, p_acc
                s15_best_tmp = s15_out / ".best.tmp"
                shutil.rmtree(s15_best_tmp, ignore_errors=True)
                save_hf_checkpoint(live_model, val_tok, s15_best_tmp, source_tokenizer_dir=base_model_dir)
                write_checkpoint_lineage(
                    s15_best_tmp,
                    lineage=s15_lineage,
                    global_step=step,
                    checkpoint_kind="best",
                )
                atomic_write_json(
                    s15_best_tmp / "best_metric.json",
                    {"step": step, "fused_top1": f_acc, "pure_top1": p_acc, "lineage": s15_lineage},
                )
                atomic_replace_dir(s15_best_tmp, s15_best_dir)
            _clear_accelerator_cache(device)

        s15_cfg = Stage1LMConfig(
            input_paths=(s15_dir,),
            tokenizer_dir=base_model_dir,
            output_dir=s15_out,
            model_config_path=base_model_dir,
            seq_len=args.stage1_5_seq_len,
            batch_size=s15_bs,
            gradient_accumulation_steps=s15_ga,
            max_lr=s15_lr,
            min_lr_ratio=0.1,
            weight_decay=spec["stage1_5_weight_decay"],
            warmup_steps=min(1000, max(1, max_steps_15 // 10)),
            max_steps=max_steps_15,
            epochs=1,
            max_grad_norm=1.0,
            save_every_steps=args.stage1_5_save_every,
            eval_every_steps=args.stage1_5_eval_every,
            eval_fn=_s15_eval_cb if args.stage1_5_eval_every > 0 else None,
            step_budget_cb=cu_tracker.make_step_cb("stage1_5", start_step=resume_s15_step, watchdog=watchdog),
            memmap_cache_dir=work_dir / f"s15_memmap_{tier}",
            resume_from_checkpoint=resume_s15,
            device=args.device,
            seed=args.seed,
            teacher_model_path=base_model_dir,
            kd_alpha=args.stage1_5_kd_alpha,
            kd_temp=1.5,
            kd_chunk_tokens=4096,
            embed_lr_scale=spec["stage1_5_embed_lr_scale"],
            single_doc_mode=True,
            lineage_metadata=s15_lineage,
        )
        print(
            f"[pipeline] === Stage 1.5 v4.3 ({tier}, bs={s15_bs}x{s15_ga}, kd_alpha={args.stage1_5_kd_alpha}, "
            f"input={s15_dir.name}) === -> {s15_out}",
            flush=True,
        )
        with watchdog.phase("stage1_5"):
            train_stage1_lm(s15_cfg)

        with watchdog.phase("stage1_5_gate"):
            print("[pipeline] === Stage 1.5 Hard Quality Gate vs Base V6 (K=16 & K=5) ===", flush=True)
            base_fp_s15 = compute_checkpoint_fingerprint(base_model_dir)
            bf16, bp16, bf5, bp5 = _evaluate_checkpoint_k16_and_k5(
                base_model_dir, base_model_dir, val_rows_k16, val_rows_k5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
            )
            candidate_dirs = [s15_out]
            if (s15_best_dir / "config.json").is_file():
                candidate_dirs.append(s15_best_dir)

            best_gate_choice: tuple[Path, dict[str, Any]] | None = None
            for cand_d in candidate_dirs:
                watchdog.raise_if_breached()
                sf16, sp16, sf5, sp5 = _evaluate_checkpoint_k16_and_k5(
                    cand_d, base_model_dir, val_rows_k16, val_rows_k5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
                )
                m16 = summarize_paired_slices(val_rows_k16, val_slices, sf16, sp16, bf16, bp16)
                m5 = summarize_paired_slices(val_rows_k5, val_slices, sf5, sp5, bf5, bp5)
                g_rep = evaluate_stage1_5_gate(
                    k16_metrics=m16,
                    k5_metrics=m5,
                    min_fused_delta=args.stage1_5_min_fused_delta,
                    min_pure_delta=args.stage1_5_min_pure_delta,
                )
                cand_fp = compute_checkpoint_fingerprint(cand_d)
                g_rep["evaluated_checkpoint"] = str(cand_d)
                g_rep["evaluated_checkpoint_sha256"] = cand_fp["checkpoint_sha256"]
                g_rep["evaluated_checkpoint_files"] = cand_fp["files"]
                g_rep["base_model_sha256"] = base_fp_s15["checkpoint_sha256"]
                g_rep["stage1_5_dataset_sha256"] = s15_lineage["dataset_fingerprint"]
                g_rep["val_dataset_sha256"] = s15_lineage["val_dataset_fingerprint"]
                if best_gate_choice is None:
                    best_gate_choice = (cand_d, g_rep)
                else:
                    prev_g = best_gate_choice[1]
                    cur_key = (int(g_rep["passed"]), g_rep["k16"]["fused_top1"], g_rep["k16"]["pure_top1"])
                    prev_key = (int(prev_g["passed"]), prev_g["k16"]["fused_top1"], prev_g["k16"]["pure_top1"])
                    if cur_key > prev_key:
                        best_gate_choice = (cand_d, g_rep)

            assert best_gate_choice is not None
            chosen_s15_dir, s15_gate_report = best_gate_choice
            (s15_out / "stage1_5_gate.json").write_text(
                json.dumps(s15_gate_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        cu_tracker.check(context="stage1_5_gate")
        print(
            f"[pipeline] Stage 1.5 Gate: passed={s15_gate_report['passed']} | ckpt={chosen_s15_dir.name} | "
            f"K16 fused={s15_gate_report['k16']['fused_top1']*100:.2f}% (delta={s15_gate_report['k16']['fused_delta']*100:+.2f}pt) | "
            f"pure={s15_gate_report['k16']['pure_top1']*100:.2f}% (delta={s15_gate_report['k16']['pure_delta']*100:+.2f}pt)",
            flush=True,
        )

        if not s15_gate_report["passed"]:
            if not args.allow_gate_bypass_for_smoke:
                raise RuntimeError(
                    f"Stage 1.5 Quality Gate FAILED (halting BEFORE Stage 2 to save CU): "
                    f"{'; '.join(s15_gate_report['failures'])}"
                )
            print("[pipeline] WARNING: --allow-gate-bypass-for-smoke bypassed Stage 1.5 gate.", flush=True)

        (s15_out / "SELECTED_CKPT").write_text(str(chosen_s15_dir) + "\n", encoding="utf-8")
        s15_done_marker.write_text("ok\n", encoding="utf-8")
        # Completely purge stale downstream Stage 2 / Stage 3 directories (including old checkpoint-* / best/)
        # since Stage 1.5 produced fresh weights!
        _invalidate_stage_output_dir(output_root / "stage2_ckpt", reason="fresh Stage 1.5 weights completed")
        _invalidate_stage_output_dir(output_root / "wise_ft_merged", reason="fresh Stage 1.5 weights completed")
        stage2_init = chosen_s15_dir
    elif not args.skip_stage1_5:
        print(f"[pipeline] Stage 1.5 already marked done; verifying saved Stage 1.5 gate report, checkpoint SHA-256 & dataset SHA-256: {s15_out}", flush=True)
        s15_gate_report, stage2_init = verify_stage1_5_resume_gate(
            s15_out,
            expected_base_model_dir=base_model_dir,
            expected_s15_data_dir=s15_dir,
            expected_val_files=val_files,
            allow_gate_bypass_for_smoke=args.allow_gate_bypass_for_smoke,
        )
    else:
        print("[pipeline] Stage 1.5 explicitly skipped (--skip-stage1-5); release gate will block production upload.", flush=True)
        stage2_init = base_model_dir

    # ------------------------------------------------------------------
    # Stage 2: 3.44M Unique K=16 Listwise + Arrow IPC mmap + Lineage-Bound Resume + In-Stage CU Guard
    # ------------------------------------------------------------------
    s2_out = output_root / "stage2_ckpt"
    s2_done_marker = s2_out / "STAGE2_DONE"
    base_s2 = Stage2Config.from_yaml(
        cfg_path,
        input_paths=(s2_dir,),
        tokenizer_dir=base_model_dir,
        output_dir=s2_out,
        model_path_or_config=stage2_init,
    )
    eff_s2_bs = args.stage2_batch_size if args.stage2_batch_size is not None else (
        base_s2.batch_size // 2 if (low_vram_cuda and args.stage2_grad_accum is None and base_s2.batch_size >= 2) else base_s2.batch_size
    )
    eff_s2_ga = args.stage2_grad_accum if args.stage2_grad_accum is not None else (
        base_s2.gradient_accumulation_steps * 2 if (low_vram_cuda and args.stage2_batch_size is None and base_s2.batch_size >= 2) else base_s2.gradient_accumulation_steps
    )
    planned_s2_max_steps = args.stage2_max_steps if args.stage2_max_steps is not None else base_s2.max_steps
    s2_lineage = build_stage2_lineage(
        tier=tier,
        stage2_init=stage2_init,
        base_model_dir=base_model_dir,
        stage1_5_gate_path=(s15_out / "stage1_5_gate.json") if not args.skip_stage1_5 else None,
        s2_dir=s2_dir,
        mode=base_s2.mode,
        seq_len=base_s2.seq_len,
        max_candidates=base_s2.max_candidates,
        batch_size=eff_s2_bs,
        grad_accum=eff_s2_ga,
        max_lr=base_s2.max_lr,
        teacher_kd_lambda=base_s2.teacher_kd_lambda,
        ref_kl_lambda=base_s2.ref_kl_lambda,
        seed=base_s2.seed,
        val_files=val_files,
    )

    if not s2_done_marker.is_file():
        resume_s2 = verify_and_resolve_stage_resume(
            s2_out,
            stage="stage2",
            expected_lineage=s2_lineage,
            total_steps=planned_s2_max_steps,
        )
        resume_s2_step = parse_canonical_checkpoint_step(resume_s2.name) if resume_s2 is not None else 0
        assert resume_s2_step is not None
        # Remove any stale Stage 2 done manifest & purge stale downstream Stage 3 whenever Stage 2 runs/resumes
        (s2_out / "stage2_done_manifest.json").unlink(missing_ok=True)
        _invalidate_stage_output_dir(output_root / "wise_ft_merged", reason="Stage 2 training/resuming")
        s2_kwargs: dict[str, Any] = {
            "val_input_paths": tuple(val_files),
            "resume_from_checkpoint": resume_s2,
            "ref_model_path": stage2_init,
            "eval_baseline_model_path": base_model_dir,
            "arrow_ipc_cache_dir": work_dir / f"s2_arrow_ipc_{tier}",
            "step_budget_cb": cu_tracker.make_step_cb("stage2", start_step=resume_s2_step, watchdog=watchdog),
            "device": args.device,
            "batch_size": eff_s2_bs,
            "gradient_accumulation_steps": eff_s2_ga,
            "lineage_metadata": s2_lineage,
        }
        if args.stage2_max_steps is not None:
            s2_kwargs["max_steps"] = args.stage2_max_steps
        if args.stage2_eval_every is not None:
            s2_kwargs["eval_every_steps"] = args.stage2_eval_every
        if args.stage2_save_every is not None:
            s2_kwargs["save_every_steps"] = args.stage2_save_every

        s2_cfg: Stage2Config = replace(base_s2, **s2_kwargs)
        print(
            f"[pipeline] === Stage 2 v4.6 ({tier}, K=16, mode={'RESUME' if resume_s2 else 'NEW'}, "
            f"Ref-KL={stage2_init.name}, Eval-Base=Base V6) === -> {s2_out}",
            flush=True,
        )
        with watchdog.phase("stage2"):
            s2_result = train_stage2(s2_cfg)
        if s2_result.global_step < 1:
            raise RuntimeError(
                f"Stage 2 completed with global_step={s2_result.global_step} (< 1); refusing to mark STAGE2_DONE."
            )
        best_s2 = s2_out / "best" if (s2_out / "best" / "config.json").is_file() else s2_out
        best_s2_fp = compute_checkpoint_fingerprint(best_s2)
        final_s2_fp = compute_checkpoint_fingerprint(s2_out)
        atomic_write_json(
            s2_out / "stage2_done_manifest.json",
            {
                "schema_version": "v4_6",
                "lineage": s2_lineage,
                "global_step": int(s2_result.global_step),
                "best_checkpoint": str(best_s2),
                "best_checkpoint_sha256": best_s2_fp["checkpoint_sha256"],
                "best_checkpoint_files": best_s2_fp["files"],
                "final_checkpoint_sha256": final_s2_fp["checkpoint_sha256"],
                "final_checkpoint_files": final_s2_fp["files"],
            },
        )
        s2_done_marker.write_text("ok\n", encoding="utf-8")
        # Completely purge stale Stage 3 directory since Stage 2 produced fresh weights
        _invalidate_stage_output_dir(output_root / "wise_ft_merged", reason="fresh Stage 2 weights completed")
    else:
        print(f"[pipeline] Stage 2 already marked done; verifying lineage & SHA-256: {s2_out}", flush=True)
        best_s2 = verify_stage2_done_gate(s2_out, expected_lineage=s2_lineage)

    # ------------------------------------------------------------------
    # Stage 3: Dual-Anchor 2D WiSE-FT GPU Sweep (Resumable via STAGE3_DONE, ZERO Fallback)
    # ------------------------------------------------------------------
    merged_dir = output_root / "wise_ft_merged"
    s3_done_marker = merged_dir / "STAGE3_DONE"
    wise_report: dict[str, Any] | None = None
    wise_gate_passed = False

    if not args.skip_wise_ft:
        if s3_done_marker.is_file():
            wise_report, wise_gate_passed = verify_stage3_resume_gate(
                merged_dir,
                expected_ft_model_dir=best_s2,
                expected_base_model_dir=base_model_dir,
                expected_stage1_5_model_dir=stage2_init if stage2_init != base_model_dir else None,
                expected_val_files=val_files,
                allow_gate_bypass_for_smoke=args.allow_gate_bypass_for_smoke,
            )
            final_hf_dir = merged_dir
            print(f"[pipeline] Stage 3 WiSE-FT already done & SHA-256 verified: {merged_dir}", flush=True)
        else:
            alphas = [float(x) for x in args.wise_alphas.split(",") if x.strip()]
            embed_alphas = [float(x) for x in args.wise_embed_alphas.split(",") if x.strip()]
            print(
                f"[pipeline] === Stage 3 Dual-Anchor WiSE-FT 2D Sweep ({tier}): alphas={alphas}, embed_alphas={embed_alphas} ===",
                flush=True,
            )
            with watchdog.phase("stage3_wise_ft"):
                final_hf_dir, wise_report = _run_wise_ft_gpu_sweep(
                    base_model_dir=base_model_dir,
                    stage1_5_model_dir=stage2_init if stage2_init != base_model_dir else None,
                    ft_model_dir=best_s2,
                    val_files=val_files,
                    s2_cfg=s2_eval_cfg,
                    alphas=alphas,
                    embed_alphas=embed_alphas,
                    out_dir=merged_dir,
                    device_name=args.device,
                    eval_batch_size=eval_bs,
                    allow_gate_bypass_for_smoke=args.allow_gate_bypass_for_smoke,
                    watchdog=watchdog,
                )
            cu_tracker.check(context="stage3_wise_ft")
            wise_gate_passed = wise_report.get("gate_passed") is True
            s3_done_marker.write_text("ok\n", encoding="utf-8")
    else:
        # Even when --skip-wise-ft is used, explicitly verify best_s2 against the Dev Val gate!
        final_hf_dir = best_s2
        with watchdog.phase("stage3_wise_ft"):
            v_rows_16, v_slices = _load_sliced_rows(val_files)
            v_rows_5 = slice_rows_to_k(v_rows_16, 5)
            v_bf16, v_bp16, v_bf5, v_bp5 = _evaluate_checkpoint_k16_and_k5(
                base_model_dir, base_model_dir, v_rows_16, v_rows_5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
            )
            v_cf16, v_cp16, v_cf5, v_cp5 = _evaluate_checkpoint_k16_and_k5(
                final_hf_dir, base_model_dir, v_rows_16, v_rows_5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
            )
            wise_gate_passed, skip_reasons = evaluate_wise_ft_candidate_eligibility(
                k16_metrics=summarize_paired_slices(v_rows_16, v_slices, v_cf16, v_cp16, v_bf16, v_bp16),
                k5_metrics=summarize_paired_slices(v_rows_5, v_slices, v_cf5, v_cp5, v_bf5, v_bp5),
                require_strict_improvement=True,
            )
        cu_tracker.check(context="stage3_wise_ft")
        if not wise_gate_passed and not args.allow_gate_bypass_for_smoke:
            raise RuntimeError(f"Stage 3 (--skip-wise-ft) Dev Val Gate FAILED on best_s2: {skip_reasons}")

    # ------------------------------------------------------------------
    # Stage 4: Holdout + Official AJIMEE/Anthy + Lazy GGUF Export/Verify + Pixel Gate
    # Every sub-phase runs under the continuous 60s WallClockCUWatchdog!
    # ------------------------------------------------------------------
    gguf_out_dir = output_root / "gguf"
    with watchdog.phase("stage4_holdout"):
        print("[pipeline] === Stage 4a Independent Holdout Gate (K=16 & K=5 vs Base V6) ===", flush=True)
        hold_rows_k16, hold_slices = _load_sliced_rows(holdout_files)
        hold_rows_k5 = slice_rows_to_k(hold_rows_k16, 5)
        h_bf16, h_bp16, h_bf5, h_bp5 = _evaluate_checkpoint_k16_and_k5(
            base_model_dir, base_model_dir, hold_rows_k16, hold_rows_k5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
        )
        h_cf16, h_cp16, h_cf5, h_cp5 = _evaluate_checkpoint_k16_and_k5(
            final_hf_dir, base_model_dir, hold_rows_k16, hold_rows_k5, s2_eval_cfg, args.device, eval_batch_size=eval_bs
        )
        holdout_gate = evaluate_holdout_gate(
            k16_metrics=summarize_paired_slices(hold_rows_k16, hold_slices, h_cf16, h_cp16, h_bf16, h_bp16),
            k5_metrics=summarize_paired_slices(hold_rows_k5, hold_slices, h_cf5, h_cp5, h_bf5, h_bp5),
            require_strict_improvement=True,
        )
        print(
            f"[pipeline] Holdout Gate: passed={holdout_gate['passed']} | "
            f"K16 fused={holdout_gate['k16']['fused_top1']*100:.2f}% (net={holdout_gate['k16']['fused_net']:+d}) | "
            f"K5 fused={holdout_gate['k5']['fused_top1']*100:.2f}% (net={holdout_gate['k5']['fused_net']:+d})",
            flush=True,
        )
    cu_tracker.check(context="stage4_holdout")

    with watchdog.phase("stage4_official"):
        print("[pipeline] === Stage 4b Official Benchmark Gate (AJIMEE / Anthy K=16 & K=5) ===", flush=True)
        official_gate = run_official_benchmark_gate(
            official_bench_dir=args.official_bench_dir,
            base_model_dir=base_model_dir,
            cand_model_dir=final_hf_dir,
            s2_cfg=s2_eval_cfg,
            device_name=args.device,
            verify_exact_counts=not args.allow_gate_bypass_for_smoke,
            require_strict_improvement=True,
            require_k16_cache=not args.allow_gate_bypass_for_smoke,
        )
        print(
            f"[pipeline] Official Benchmark Gate: status={official_gate['status']} | passed={official_gate['passed']}",
            flush=True,
        )
    cu_tracker.check(context="stage4_official")

    if not args.skip_gguf and ((holdout_gate["passed"] and official_gate["passed"]) or args.allow_gate_bypass_for_smoke):
        with watchdog.phase("stage4_gguf_export"):
            from python.export.verify_gguf import find_llama_cpp_paths

            llama_paths = find_llama_cpp_paths()
            if not llama_paths.is_ready:
                setup_script = repo_root / "python/export/setup_llama_cpp.sh"
                print("[pipeline] === Lazy llama.cpp setup (only after Holdout+Official PASS) ===", flush=True)
                _run_stream_cmd(["bash", str(setup_script)], cwd=repo_root, env=os.environ.copy(), watchdog=watchdog)

            export_script = repo_root / "python/export/export_nazuna.sh"
            imatrix_corpus = output_root / "imatrix_calib.txt"
            if not imatrix_corpus.is_file():
                calib_lines: list[str] = []
                if s15_text_dir is not None:
                    for pf in sorted(s15_text_dir.glob("*.parquet")):
                        for t in pq.read_table(pf, columns=["text"]).column("text").to_pylist():
                            if isinstance(t, str) and len(t) >= 16:
                                calib_lines.append(t)
                            if len(calib_lines) >= 16000:
                                break
                        if len(calib_lines) >= 16000:
                            break
                if len(calib_lines) < 64:
                    for vf in val_files:
                        for row in load_rows(vf):
                            if row.gold:
                                st_pref = f"{row.style} " if row.style else ""
                                calib_lines.append(f"{st_pref}{row.left}{row.gold}{row.right}".strip())
                            if len(calib_lines) >= 256:
                                break
                imatrix_corpus.write_text("\n".join(calib_lines) + "\n", encoding="utf-8")

            env = dict(
                os.environ,
                IMATRIX_CORPUS=str(imatrix_corpus),
                IMATRIX_CHUNKS="512",
                PYTHON_BIN=sys.executable,
            )
            cmd = ["bash", str(export_script), str(final_hf_dir), str(gguf_out_dir), spec["export_tier"]]
            print(f"[pipeline] === GGUF export ({tier}, IMATRIX_CHUNKS=512) ===: {' '.join(cmd)}", flush=True)
            _run_stream_cmd(cmd, env=env, watchdog=watchdog)
        cu_tracker.check(context="stage4_gguf_export")

    with watchdog.phase("stage4_gguf_gate"):
        gguf_gate = evaluate_gguf_gate(
            gguf_dir=gguf_out_dir if (not args.skip_gguf and gguf_out_dir.is_dir()) else None,
            tier=spec["export_tier"],
            hf_model_dir=final_hf_dir,
            holdout_rows=hold_rows_k16,
            hf_holdout_pure_hits=h_cp16,
            cpp_cli_path=args.cpp_cli,
        )
        print(
            f"[pipeline] GGUF Verification Gate: status={gguf_gate['status']} | passed={gguf_gate['passed']}",
            flush=True,
        )

        target_gguf_path = gguf_out_dir / f"nazuna-{spec['export_tier']}-{args.pixel_target_quant}.gguf"
        pixel_gate = check_pixel_device_gate(
            args.pixel_bench_report,
            tier=tier,
            expected_gguf_path=target_gguf_path if target_gguf_path.is_file() else None,
        )
        decision = evaluate_release_decision(
            stage1_5_gate=s15_gate_report,
            wise_ft_gate_passed=wise_gate_passed,
            holdout_gate=holdout_gate,
            official_gate=official_gate,
            gguf_gate=gguf_gate,
            pixel_gate=pixel_gate,
        )
    cu_tracker.check(context="stage4_release_gate")

    release_report = {
        "tier": tier,
        "decision": decision,
        "stage1_5_gate": s15_gate_report,
        "wise_ft_gate_passed": wise_gate_passed,
        "holdout_gate": holdout_gate,
        "official_benchmark_gate": official_gate,
        "gguf_gate": gguf_gate,
        "pixel_device_gate": pixel_gate,
        "total_spent_cu": round(cu_tracker.total_spent_cu(), 3),
        "project_spent_cu": round(cu_tracker.project_spent_cu(), 3),
    }
    release_report_path = output_root / "release_gate_report.json"
    release_report_path.write_text(
        json.dumps(release_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pipeline] Release Gate Decision: {json.dumps(decision, ensure_ascii=False)}", flush=True)

    hf_push_status = "SKIPPED_NO_REPO"
    if args.push_model_repo:
        with watchdog.phase("stage4_hf_upload"):
            if decision["production_release_allowed"]:
                api = HfApi()
                api.create_repo(repo_id=args.push_model_repo, repo_type="model", private=True, exist_ok=True)
                api.upload_folder(
                    folder_path=str(final_hf_dir),
                    path_in_repo=f"{tier}/hf",
                    repo_id=args.push_model_repo,
                    repo_type="model",
                    commit_message=f"Release semantic-k16 v4.3 {tier} HF (ALL 6 gates + McNemar + Pixel verified)",
                )
                if gguf_out_dir.is_dir():
                    api.upload_folder(
                        folder_path=str(gguf_out_dir),
                        path_in_repo=f"{tier}/gguf",
                        repo_id=args.push_model_repo,
                        repo_type="model",
                        commit_message=f"Release semantic-k16 v4.3 {tier} GGUF (ALL 6 gates + McNemar + Pixel verified)",
                    )
                api.upload_file(
                    path_or_fileobj=str(release_report_path),
                    path_in_repo=f"{tier}/release_gate_report.json",
                    repo_id=args.push_model_repo,
                    repo_type="model",
                    commit_message=f"Attach verified release_gate_report.json for {tier}",
                )
                hf_push_status = "PUSHED_PRODUCTION"
            elif args.allow_staging_push and decision["staging_upload_allowed"]:
                run_tag = output_root.parent.name or "run"
                api = HfApi()
                api.create_repo(repo_id=args.push_model_repo, repo_type="model", private=True, exist_ok=True)
                api.upload_folder(
                    folder_path=str(final_hf_dir),
                    path_in_repo=f"staging/{run_tag}/{tier}/hf",
                    repo_id=args.push_model_repo,
                    repo_type="model",
                    commit_message=f"Staging semantic-k16 v4.3 {tier} HF (Holdout+AJIMEE+Anthy McNemar+GGUF-meta PASSED; PENDING CLI/Pixel)",
                )
                if gguf_out_dir.is_dir():
                    api.upload_folder(
                        folder_path=str(gguf_out_dir),
                        path_in_repo=f"staging/{run_tag}/{tier}/gguf",
                        repo_id=args.push_model_repo,
                        repo_type="model",
                        commit_message=f"Staging semantic-k16 v4.3 {tier} GGUF (Holdout+AJIMEE+Anthy McNemar+GGUF-meta PASSED; PENDING CLI/Pixel)",
                    )
                api.upload_file(
                    path_or_fileobj=str(release_report_path),
                    path_in_repo=f"staging/{run_tag}/{tier}/release_gate_report.json",
                    repo_id=args.push_model_repo,
                    repo_type="model",
                    commit_message=f"Attach staging release_gate_report.json for {tier}",
                )
                hf_push_status = "PUSHED_STAGING_PENDING_PIXEL"
            else:
                hf_push_status = f"BLOCKED:{','.join(decision['production_blockers'])}"
                print(f"[pipeline] HF PUSH BLOCKED: {hf_push_status}", flush=True)

    summary = {
        "tier": tier,
        "base_model_dir": str(base_model_dir),
        "final_hf_dir": str(final_hf_dir),
        "wise_selected_anchor": wise_report.get("selected_anchor") if wise_report else None,
        "wise_selected_alpha": wise_report.get("selected_alpha") if wise_report else None,
        "wise_selected_embed_alpha": wise_report.get("selected_embed_alpha") if wise_report else None,
        "gguf_dir": str(gguf_out_dir) if (not args.skip_gguf and gguf_out_dir.is_dir()) else None,
        "hf_push_status": hf_push_status,
        "decision": decision,
        "total_spent_cu": round(cu_tracker.total_spent_cu(), 3),
        "project_spent_cu": round(cu_tracker.project_spent_cu(), 3),
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (output_root / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pipeline] SUMMARY: {json.dumps(summary, ensure_ascii=False)}", flush=True)

    if not args.allow_gate_bypass_for_smoke:
        if not holdout_gate["passed"]:
            raise RuntimeError(f"Stage 4a Holdout Gate FAILED: {'; '.join(holdout_gate['failures'])}")
        if not official_gate["passed"]:
            raise RuntimeError(
                f"Stage 4b Official Benchmark Gate FAILED ({official_gate['status']}): "
                f"{'; '.join(official_gate['failures'])}"
            )
        if not decision["staging_upload_allowed"]:
            raise RuntimeError(
                f"Stage 4c Staging Gate FAILED: {'; '.join(decision['staging_blockers'])}"
            )
        if not decision["production_release_allowed"] and not args.allow_staging_push:
            raise RuntimeError(
                f"Stage 4d Production Release Gate FAILED: {'; '.join(decision['production_blockers'])}"
            )

    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nazuna Semantic-K16 v4.3 full training pipeline (2,000 CU scale).")
    ap.add_argument("--tier", choices=("xsmall", "small"), required=True)
    ap.add_argument("--hf-dataset-repo", type=str, default=None)
    ap.add_argument("--local-dataset-dir", type=Path, default=None)
    ap.add_argument("--base-model-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/nazuna_train_work"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--push-model-repo", type=str, default=None)
    ap.add_argument("--allow-staging-push", action="store_true", help="Allow staging/ HF upload when Holdout+Official+GGUF-meta pass and only CLI/Pixel remain.")
    ap.add_argument("--official-bench-dir", type=Path, default=None, help="Directory with ajimee_v2.jsonl, anthy.jsonl, legacy_v1.json, dev.json, test.json, reading_to_nbest_k16.jsonl.")
    ap.add_argument("--cpp-cli", type=Path, default=None, help="Path to ime_reranker_cli for post-quantization GGUF accuracy check.")
    ap.add_argument("--pixel-bench-report", type=Path, default=None, help="Verified Pixel hardware K=5/K=16 latency & RSS JSON report.")
    ap.add_argument("--pixel-target-quant", choices=("q4_k_m", "q8_0"), default="q4_k_m")
    ap.add_argument("--cu-budget-guard", type=float, default=None, help="Optional per-tier actual-spent CU cap (default: 0.0 = governed directly by --project-cu-ceiling 2000.0).")
    ap.add_argument("--project-cu-ceiling", type=float, default=PROJECT_TOTAL_CU_CEILING)
    ap.add_argument("--cu-per-hour", type=float, default=None, help="Optional explicit CU/h (default auto-detects conservative GPU SKU rate; never under-bills faster GPUs).")
    ap.add_argument("--distill-cu-ledger-backup", type=Path, default=None, help="Optional Google Drive backup path for distillation 60s heartbeat CU ledger.")
    ap.add_argument("--cu-watchdog-interval-sec", type=float, default=60.0, help="Background wall-clock CU watchdog tick interval in seconds (default 60s).")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--allow-raw-stage2", action="store_true")
    ap.add_argument("--allow-gate-bypass-for-smoke", action="store_true", help="Smoke/unit tests ONLY: do not halt on tiny 2-step quality gate failures.")
    ap.add_argument("--skip-stage1-5", action="store_true")
    ap.add_argument("--stage1-5-seq-len", type=int, default=192)
    ap.add_argument("--stage1-5-lr", type=float, default=None)
    ap.add_argument("--stage1-5-max-steps", type=int, default=None)
    ap.add_argument("--stage1-5-batch-size", type=int, default=None)
    ap.add_argument("--stage1-5-grad-accum", type=int, default=None)
    ap.add_argument("--stage1-5-save-every", type=int, default=5000)
    ap.add_argument("--stage1-5-eval-every", type=int, default=10000)
    ap.add_argument("--stage1-5-kd-alpha", type=float, default=0.25)
    ap.add_argument("--stage1-5-min-fused-delta", type=float, default=0.0)
    ap.add_argument("--stage1-5-min-pure-delta", type=float, default=0.0)
    ap.add_argument("--stage2-max-steps", type=int, default=None)
    ap.add_argument("--stage2-eval-every", type=int, default=None)
    ap.add_argument("--stage2-save-every", type=int, default=None)
    ap.add_argument("--stage2-batch-size", type=int, default=None)
    ap.add_argument("--stage2-grad-accum", type=int, default=None)
    ap.add_argument("--skip-wise-ft", action="store_true")
    ap.add_argument("--wise-alphas", type=str, default="0.40,0.50,0.60,0.70,0.80,0.90,1.00")
    ap.add_argument("--wise-embed-alphas", type=str, default="0.30,0.50")
    ap.add_argument("--skip-gguf", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    run_pipeline(parse_args(argv))


if __name__ == "__main__":
    main()
