"""Cryptographic SHA-256 checkpoint fingerprinting, atomic commits, and run lineage verification (v4.6).

Zero-cycle utility module (imports ONLY stdlib + torch) shared across:
  - ``python.train.train_stage1_lm``
  - ``python.train.train_stage2``
  - ``python.train.run_semantic_k16_train``
  - ``python.eval.release_gate``
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

CHECKPOINT_LINEAGE_FILENAME = "checkpoint_lineage.json"
TRAINING_STATE_FILENAME = "training_state.pt"

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_CANONICAL_CKPT_STEP_RE = re.compile(r"^checkpoint-([1-9][0-9]*)$", re.ASCII)


def parse_canonical_checkpoint_step(dirname: str) -> int | None:
    """Parse strictly canonical ASCII ``checkpoint-<positive-int>`` (rejects leading zeros & non-ASCII digits)."""
    m = _CANONICAL_CKPT_STEP_RE.fullmatch(dirname)
    if not m:
        return None
    return int(m.group(1))

_CHECKPOINT_EXACT_FILES: frozenset[str] = frozenset(
    {
        "config.json",
        "generation_config.json",
        "adapter_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "spiece.model",
        "added_tokens.json",
        "merges.txt",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)
_EXCLUDED_NON_MODEL_BIN_NAMES: frozenset[str] = frozenset(
    {
        "training_args.bin",
        "optimizer.bin",
        "scheduler.bin",
    }
)


def _is_nonbool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_nonbool_finite_float(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant: {token}")


def _sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        if hasattr(hashlib, "file_digest"):
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha256()
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
        return h.hexdigest()


def compute_files_content_fingerprint(
    files: Sequence[Path],
    *,
    extra_meta: Mapping[str, Any] | None = None,
    preserve_order: bool = False,
) -> str:
    """Compute a cryptographic SHA-256 digest over actual byte contents, sizes, and names of all ``files``.

    Unlike name+size hashing, replacing any byte inside a same-size file ALWAYS changes the digest.
    Set ``preserve_order=True`` for sequence-ordered caches (memmap, Arrow IPC, Dev Val slices) so
    reordering input files also changes the digest.
    """
    resolved = [Path(p) for p in files]
    if not resolved:
        raise ValueError("Cannot compute dataset content fingerprint from an empty file list.")
    entries: list[list[Any]] = []
    for p in resolved:
        if not p.is_file():
            raise FileNotFoundError(f"Dataset file does not exist or is not a regular file: {p}")
        entries.append([p.name, int(p.stat().st_size), _sha256_file(p)])
    if not preserve_order:
        entries.sort(key=lambda item: (item[0], item[1], item[2]))
    payload: dict[str, Any] = {"files": entries}
    if extra_meta is not None:
        payload["extra"] = dict(extra_meta)
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def _is_checkpoint_weight_file(name: str) -> bool:
    if name.endswith(".safetensors"):
        return True
    if name.endswith(".bin") and name not in _EXCLUDED_NON_MODEL_BIN_NAMES:
        return True
    return False


def _is_checkpoint_tracked_aux_file(name: str) -> bool:
    if name in _CHECKPOINT_EXACT_FILES:
        return True
    if name.endswith(".index.json") or name.endswith(".py"):
        return True
    if name.startswith("tokenizer.") or name.startswith("vocab."):
        return True
    if name.startswith("sentencepiece") and name.endswith(".model"):
        return True
    if name.startswith("chat_template") and name.endswith(".jinja"):
        return True
    return False


def _validate_files_manifest_digest(files_manifest: Any, expected_sha256: Any) -> tuple[bool, str | None]:
    """Verify files_manifest schema (size>=0, 64-hex sha256) and canonical digest parity with expected_sha256."""
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        return False, f"invalid_or_missing_checkpoint_sha256:{expected_sha256!r}"
    if not isinstance(files_manifest, Mapping) or not files_manifest:
        return False, "invalid_or_empty_checkpoint_files_manifest"
    normalized: dict[str, dict[str, Any]] = {}
    has_cfg = False
    has_weight = False
    for fname, entry in files_manifest.items():
        if not isinstance(fname, str) or not fname or "/" in fname or "\\" in fname:
            return False, f"invalid_manifest_filename:{fname!r}"
        if not isinstance(entry, Mapping):
            return False, f"invalid_manifest_entry:{fname}"
        sz = entry.get("size")
        fsha = entry.get("sha256")
        if not _is_nonbool_int(sz) or int(sz) < 0:
            return False, f"invalid_manifest_size:{fname}={sz!r}"
        if not isinstance(fsha, str) or not _HEX64_RE.match(fsha):
            return False, f"invalid_manifest_sha256:{fname}={fsha!r}"
        if fname == "config.json" and int(sz) > 0:
            has_cfg = True
        if _is_checkpoint_weight_file(fname) and int(sz) > 0:
            has_weight = True
        normalized[fname] = {"size": int(sz), "sha256": fsha}
    if not has_cfg or not has_weight:
        return False, "manifest_missing_config_or_weights"
    digest = hashlib.sha256(
        json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if digest != expected_sha256:
        return False, f"manifest_digest_mismatch(computed={digest[:12]} vs expected={expected_sha256[:12]})"
    return True, None


def compute_checkpoint_fingerprint(ckpt_dir: Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest over ALL config, weight, adapter, code, and tokenizer files."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint missing non-empty config.json: {ckpt_dir}")

    weight_files = sorted(
        p for p in ckpt_dir.iterdir() if p.is_file() and _is_checkpoint_weight_file(p.name)
    )
    if not weight_files:
        raise FileNotFoundError(f"Checkpoint missing model weight files (*.safetensors / *.bin): {ckpt_dir}")

    selected_paths: dict[str, Path] = {p.name: p for p in weight_files}
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and _is_checkpoint_tracked_aux_file(p.name):
            selected_paths[p.name] = p

    files_manifest: dict[str, dict[str, Any]] = {}
    for fname in sorted(selected_paths.keys()):
        fp = selected_paths[fname]
        files_manifest[fname] = {
            "size": int(fp.stat().st_size),
            "sha256": _sha256_file(fp),
        }

    digest = hashlib.sha256(
        json.dumps(files_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "checkpoint_sha256": digest,
        "files": files_manifest,
    }


def verify_checkpoint_fingerprint(
    ckpt_dir: Path,
    *,
    expected_sha256: Any,
    expected_files: Any = None,
) -> tuple[bool, str | None]:
    """Verify that ``ckpt_dir`` on disk cryptographically matches its evaluated SHA-256 fingerprint."""
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        return False, f"invalid_or_missing_checkpoint_sha256:{expected_sha256!r}"
    if expected_files is not None:
        ok_m, err_m = _validate_files_manifest_digest(expected_files, expected_sha256)
        if not ok_m:
            return False, err_m
    try:
        actual = compute_checkpoint_fingerprint(ckpt_dir)
    except Exception as exc:
        return False, f"checkpoint_fingerprint_compute_failed:{exc}"

    if actual["checkpoint_sha256"] != expected_sha256:
        return (
            False,
            f"checkpoint_sha256_mismatch(actual={actual['checkpoint_sha256'][:12]} vs expected={expected_sha256[:12]})",
        )
    if expected_files is not None and actual["files"] != dict(expected_files):
        return False, "checkpoint_files_manifest_mismatch"
    return True, None


def atomic_write_text(path: Path, text: str) -> None:
    """Write UTF-8 text atomically via same-directory temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    """Write JSON atomically via same-directory temp file + ``os.replace``."""
    text = json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    atomic_write_text(path, text)


def _remove_path_safely(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink(missing_ok=True)
    elif path.is_dir():
        shutil.rmtree(path)


def atomic_replace_dir(tmp_dir: Path, target_dir: Path) -> None:
    """Atomically publish ``tmp_dir`` as ``target_dir``, handling broken symlinks and safe rollback."""
    if not tmp_dir.is_dir() or tmp_dir.is_symlink():
        raise FileNotFoundError(f"Temporary checkpoint directory does not exist: {tmp_dir}")
    if target_dir.is_symlink() or target_dir.is_file():
        target_dir.unlink()
    if not os.path.lexists(target_dir):
        os.replace(tmp_dir, target_dir)
        return
    backup = target_dir.with_name(f".{target_dir.name}.old")
    if os.path.lexists(backup):
        _remove_path_safely(backup)
    target_dir.rename(backup)
    try:
        tmp_dir.rename(target_dir)
    except BaseException:
        if not os.path.lexists(target_dir) and os.path.lexists(backup):
            backup.rename(target_dir)
        raise
    _remove_path_safely(backup)


def atomic_publish_final_files(tmp_dir: Path, target_dir: Path) -> None:
    """Publish staged final checkpoint files from ``tmp_dir`` into ``target_dir`` via ``os.replace``.

    Eliminates multi-second partial-write windows on Google Drive FUSE when saving final weights:
    non-lineage files are replaced first, ``checkpoint_lineage.json`` is published LAST, and
    ``tmp_dir`` is removed once complete.
    """
    if not tmp_dir.is_dir() or tmp_dir.is_symlink():
        raise FileNotFoundError(f"Staged final checkpoint directory does not exist: {tmp_dir}")
    target_dir.mkdir(parents=True, exist_ok=True)
    staged_files = [p for p in sorted(tmp_dir.iterdir()) if p.is_file() and not p.is_symlink()]
    lineage_file: Path | None = None
    for src in staged_files:
        if src.name == CHECKPOINT_LINEAGE_FILENAME:
            lineage_file = src
            continue
        dst = target_dir / src.name
        if dst.is_symlink():
            dst.unlink()
        os.replace(src, dst)
    if lineage_file is not None:
        dst_lin = target_dir / CHECKPOINT_LINEAGE_FILENAME
        if dst_lin.is_symlink():
            dst_lin.unlink()
        os.replace(lineage_file, dst_lin)
    _remove_path_safely(tmp_dir)


def recover_and_cleanup_atomic_temp_dirs(stage_dir: Path) -> None:
    """Recover from any mid-swap crash (`.name.old` when `name` is missing) before cleaning `.tmp`/`.old`."""
    if not stage_dir.is_dir():
        return
    # Pass 1: Roll back interrupted swaps where target was moved to .<name>.old before .<name>.tmp replaced it
    for p in sorted(stage_dir.iterdir()):
        if p.name.startswith(".") and p.name.endswith(".old") and len(p.name) > 5 and p.is_dir() and not p.is_symlink():
            orig_name = p.name[1:-4]
            if orig_name and "/" not in orig_name and "\\" not in orig_name and not orig_name.startswith("."):
                target = stage_dir / orig_name
                if not os.path.lexists(target):
                    p.rename(target)
    # Pass 2: Safely remove any remaining stray .*.tmp / .*.old dirs or files
    for p in list(stage_dir.iterdir()):
        if p.name.startswith(".") and (p.name.endswith(".tmp") or p.name.endswith(".old")):
            _remove_path_safely(p)


def _lineage_values_equal(a: Any, b: Any) -> bool:
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        af, bf = float(a), float(b)
        if not (math.isfinite(af) and math.isfinite(bf)):
            return False
        return abs(af - bf) <= 1e-12 * max(1.0, abs(af), abs(bf))
    if isinstance(a, Mapping) and isinstance(b, Mapping):
        return set(a.keys()) == set(b.keys()) and all(_lineage_values_equal(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_lineage_values_equal(x, y) for x, y in zip(a, b, strict=True))
    return type(a) is type(b) and a == b


def diff_lineage(saved: Any, expected: Mapping[str, Any]) -> list[str]:
    """Return human-readable list of mismatched lineage fields (empty list means exact match)."""
    if not isinstance(saved, Mapping) or not saved:
        return ["lineage must be a non-empty JSON object"]
    diffs: list[str] = []
    all_keys = sorted(set(saved.keys()) | set(expected.keys()))
    for k in all_keys:
        if k not in saved:
            diffs.append(f"{k}: missing (expected={expected[k]!r})")
        elif k not in expected:
            diffs.append(f"{k}: unexpected key (saved={saved[k]!r})")
        elif not _lineage_values_equal(saved[k], expected[k]):
            diffs.append(f"{k}: saved={saved[k]!r} != expected={expected[k]!r}")
    return diffs


def write_checkpoint_lineage(
    ckpt_dir: Path,
    *,
    lineage: Mapping[str, Any],
    global_step: int | None = None,
    checkpoint_kind: str = "checkpoint",
) -> dict[str, Any]:
    """Cryptographically bind ``ckpt_dir`` weights/config/tokenizer to ``lineage`` & ``global_step``."""
    fp = compute_checkpoint_fingerprint(ckpt_dir)
    payload: dict[str, Any] = {
        "schema_version": "v4_6",
        "checkpoint_kind": str(checkpoint_kind),
        "global_step": int(global_step) if global_step is not None else None,
        "lineage": dict(lineage),
        "checkpoint_sha256": fp["checkpoint_sha256"],
        "checkpoint_files": fp["files"],
    }
    atomic_write_json(ckpt_dir / CHECKPOINT_LINEAGE_FILENAME, payload)
    return payload


def _read_training_state_step_and_lineage(ts_path: Path) -> tuple[Any, Any]:
    """Read ONLY lightweight scalar ``global_step`` & ``extra_state.lineage`` and drop optimizer tensors immediately."""
    state: Any = None
    try:
        state = torch.load(ts_path, map_location="cpu", weights_only=False)
        if not isinstance(state, Mapping):
            raise TypeError("training_state root must be a dict")
        ts_step = state.get("global_step")
        extra = state.get("extra_state")
        raw_lineage = extra.get("lineage") if isinstance(extra, Mapping) else None
        # Deep-copy only plain JSON-like lineage metadata so no tensor references can leak into caller frames
        ts_lineage = copy.deepcopy(raw_lineage)
        return ts_step, ts_lineage
    finally:
        state = None


def verify_checkpoint_lineage(
    ckpt_dir: Path,
    *,
    expected_lineage: Mapping[str, Any],
    expected_step: int | None = None,
    max_allowed_step: int | None = None,
    require_training_state: bool = True,
    verify_disk_sha: bool = True,
) -> tuple[dict[str, Any], int | None]:
    """Fail-closed verification that ``ckpt_dir`` belongs to ``expected_lineage`` and is untampered."""
    if not ckpt_dir.is_dir():
        raise RuntimeError(f"Checkpoint directory does not exist: {ckpt_dir}")

    lineage_path = ckpt_dir / CHECKPOINT_LINEAGE_FILENAME
    if not lineage_path.is_file():
        raise RuntimeError(
            f"Refusing to reuse/resume {ckpt_dir}: missing {CHECKPOINT_LINEAGE_FILENAME} "
            f"(stale, legacy, or unverified checkpoint cannot be matched to current training source)."
        )
    try:
        data = json.loads(lineage_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except Exception as exc:
        raise RuntimeError(f"Refusing to reuse/resume {ckpt_dir}: corrupted {lineage_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"Refusing to reuse/resume {ckpt_dir}: {lineage_path} root must be a JSON object.")

    diffs = diff_lineage(data.get("lineage"), expected_lineage)
    if diffs:
        raise RuntimeError(
            f"Refusing to reuse/resume {ckpt_dir}: checkpoint lineage mismatch with current training source "
            f"({'; '.join(diffs)})."
        )

    ok_man, err_man = _validate_files_manifest_digest(
        data.get("checkpoint_files"), data.get("checkpoint_sha256")
    )
    if not ok_man:
        raise RuntimeError(
            f"Refusing to reuse/resume {ckpt_dir}: invalid checkpoint_lineage manifest ({err_man})."
        )

    if verify_disk_sha:
        ok_fp, err_fp = verify_checkpoint_fingerprint(
            ckpt_dir,
            expected_sha256=data.get("checkpoint_sha256"),
            expected_files=data.get("checkpoint_files"),
        )
        if not ok_fp:
            raise RuntimeError(
                f"Refusing to reuse/resume {ckpt_dir}: on-disk checkpoint failed SHA-256 verification ({err_fp})."
            )

    saved_step = data.get("global_step")
    if saved_step is not None and (not _is_nonbool_int(saved_step) or int(saved_step) < 1):
        raise RuntimeError(f"Refusing to reuse/resume {ckpt_dir}: invalid global_step={saved_step!r}.")
    if expected_step is not None:
        if saved_step is None or int(saved_step) != int(expected_step):
            raise RuntimeError(
                f"Refusing to reuse/resume {ckpt_dir}: checkpoint_lineage global_step={saved_step!r} "
                f"!= directory step {expected_step}."
            )

    if require_training_state:
        ts_path = ckpt_dir / TRAINING_STATE_FILENAME
        if not ts_path.is_file():
            raise RuntimeError(
                f"Refusing to resume {ckpt_dir}: missing {TRAINING_STATE_FILENAME} "
                f"(incomplete or mock checkpoint)."
            )
        try:
            ts_step, ts_lineage = _read_training_state_step_and_lineage(ts_path)
        except Exception as exc:
            raise RuntimeError(f"Refusing to resume {ckpt_dir}: corrupted {ts_path}: {exc}") from exc
        if not _is_nonbool_int(ts_step) or int(ts_step) < 1:
            raise RuntimeError(f"Refusing to resume {ckpt_dir}: invalid training_state global_step={ts_step!r}.")
        if saved_step is None or int(ts_step) != int(saved_step):
            raise RuntimeError(
                f"Refusing to resume {ckpt_dir}: training_state global_step={ts_step} "
                f"!= checkpoint_lineage global_step={saved_step}."
            )
        if expected_step is not None and int(ts_step) != int(expected_step):
            raise RuntimeError(
                f"Refusing to resume {ckpt_dir}: training_state global_step={ts_step} != expected {expected_step}."
            )
        ts_diffs = diff_lineage(ts_lineage, expected_lineage)
        if ts_diffs:
            raise RuntimeError(
                f"Refusing to resume {ckpt_dir}: training_state.pt extra_state.lineage mismatch "
                f"({'; '.join(ts_diffs)})."
            )

    if max_allowed_step is not None and saved_step is not None and int(saved_step) > int(max_allowed_step):
        raise RuntimeError(
            f"Refusing to resume {ckpt_dir}: checkpoint global_step={saved_step} exceeds "
            f"planned total_steps={max_allowed_step}."
        )

    return data, (int(saved_step) if saved_step is not None else None)
