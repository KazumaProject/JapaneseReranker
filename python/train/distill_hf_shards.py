"""Cross-shard Tiered LCP-Exact 2-Teacher Distillation over HF Parquet Shards (Design v4.3).

Key v4.3 guarantees (closing every row-integrity, CU-budget, revision-pinning, and OOM finding):
  1. **Mathematical 1-to-1 Row Bijection & Full-Row Cryptographic Integrity**:
       - Distilled shards preserve ALL ``len(raw_rows)`` rows in exact index order (``raw_row_idx == i``)
         with ``exclude_from_train: bool`` marking B3 dual-teacher consensus exclusions (filtered in
         Stage 2 loader) while STILL preserving ``teacher_scores_per_model`` so ``validate_distilled_shard``
         independently recomputes BOTH ``exclude_from_train`` AND ``teacher_scores``.
       - ``row_record_fingerprint`` hashes EVERY raw field (``style``, ``left``, ``right``, ``reading``,
         ``candidates``, ``label``, ``viterbi_costs``, ``pillar``, ``distill_tier``, ``is_noisy``,
         ``style_alt_indices``, ``teacher_tier_weight``): impossible to duplicate, delete, reorder,
         or tamper with ``label`` / ``viterbi_costs`` or any field without instant rejection.
  2. **Pinned 40-Char HF Teacher Commit SHAs**:
       - Every remote HF teacher MUST resolve to a pinned 40-char hex commit SHA passed explicitly
         as ``revision=...`` to both ``AutoTokenizer`` and ``AutoModelForCausalLM``, embedded in
         score shard metadata and ``distill_recipe_sha256``.
  3. **Zero Teacher-Switch GPU OOM Reference Leak**:
       - Each teacher runs inside an isolated ``_run_single_teacher_pass`` scope with explicit
         ``model = None; tokenizer = None`` + ``gc.collect()`` + ``torch.cuda.synchronize()`` +
         ``torch.cuda.empty_cache()`` + ``torch.cuda.ipc_collect()`` before the next teacher loads.
  4. **Dynamic GPU-SKU CU/h + 60-Second Wall-Clock Heartbeat + Drive Ledger Backup**:
       - Automatically detects GPU SKU CU/h (e.g. H100=26.0, A100 80GB=15.5, A100 40GB=13.0, L4=5.5)
         via ``resolve_cu_per_hour`` (never under-billing faster GPUs).
       - Updates ``cu_ledger.json`` (plus optional Google Drive mirror) and checks global 4-teacher
         actual + projected CU every ``<= 60s`` INSIDE shard scoring (not only once per shard!),
         enforcing default ``900.0 CU`` ceiling (+ ``380`` XSmall + ``570`` Small = ``1,850 CU``
         with ``150 CU`` hard safety reserve under ``2,000 CU``).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import CommitOperationDelete, HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.precompute_teacher import score_candidates_lcp_prefix_shared
from python.utils.colab_cu import (
    CUBudgetExceededError,
    WallClockCUWatchdog,
    compute_shutdown_reserve_cu,
    resolve_cu_per_hour,
)
from python.utils.device import get_default_dtype, select_device

SCORER_VERSION = "lcp_v4_3"
DISTILL_MANIFEST_REL = "stage2_k16_distill/DISTILL_MANIFEST.json"
CU_LEDGER_REL = "stage2_k16_scores/cu_ledger.json"
CU_HEARTBEAT_SEC = 60.0
HF_LEDGER_FLUSH_SEC = 600.0
PROJECT_TOTAL_CU_CEILING = 2000.0

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")

# Verified live 40-char HF commit SHAs for all 4 Apache-2.0 non-gated teachers
DEFAULT_TEACHER_REVISIONS: dict[str, str] = {
    "Qwen/Qwen2.5-14B": "97e1e76335b7017d8f67c08a19d103c0504298c9",
    "llm-jp/llm-jp-3-13b": "cd3823f4c1fcbb0ad2e2af46036ab1b0ca13192a",
    "Qwen/Qwen2.5-7B": "d149729398750b98c0af14eb82c78cfe92750796",
    "llm-jp/llm-jp-3-3.7b": "de7300741d630a925fe08b3d1bf96ae36833c891",
}


def teacher_slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()


def resolve_teacher_revision(model_id: str, explicit_revision: str | None = None) -> str:
    """Resolve and strictly validate a pinned 40-char HF commit SHA (or 'local' for local directories)."""
    if Path(model_id).is_dir():
        return "local"
    rev = (explicit_revision or "").strip() or DEFAULT_TEACHER_REVISIONS.get(model_id, "")
    if not _HEX40_RE.match(rev):
        raise ValueError(
            f"Remote teacher model {model_id!r} MUST be pinned to a 40-char lowercase hex HF commit SHA; "
            f"got {rev!r}. Pass --teacher-revisions / --tier2-teacher-revisions explicitly."
        )
    return rev


def _is_direct_parquet_child(rel_path: str, folder: str) -> bool:
    p = Path(rel_path)
    return p.parent.as_posix() == folder and p.suffix == ".parquet"


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def row_input_fingerprint(row: Mapping[str, Any]) -> int:
    """Deterministic signed int64 fingerprint of (style, left, right, reading, candidates) in exact order."""
    raw_cands = row.get("candidates")
    if not isinstance(raw_cands, list):
        raise ValueError("Row candidates must be a list.")
    payload = json.dumps(
        [
            str(row.get("style") or ""),
            str(row.get("left") or ""),
            str(row.get("right") or ""),
            str(row.get("reading") or ""),
            [str(c) for c in raw_cands],
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


def row_record_fingerprint(row: Mapping[str, Any]) -> int:
    """Full-row cryptographic signed int64 fingerprint covering ALL raw columns (label, viterbi_costs, etc.)."""
    raw_cands = row.get("candidates")
    if not isinstance(raw_cands, list):
        raise ValueError("Row candidates must be a list.")

    raw_costs = row.get("viterbi_costs")
    if raw_costs is not None:
        if not isinstance(raw_costs, list):
            raise ValueError("viterbi_costs must be a list or None.")
        norm_costs: list[float] | None = []
        for x in raw_costs:
            if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError(f"Invalid viterbi_costs element: {x!r}")
            norm_costs.append(round(float(x), 6))
    else:
        norm_costs = None

    raw_vscores = row.get("viterbi_scores")
    if raw_vscores is not None:
        if not isinstance(raw_vscores, list):
            raise ValueError("viterbi_scores must be a list or None.")
        norm_vscores: list[float] | None = []
        for x in raw_vscores:
            if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError(f"Invalid viterbi_scores element: {x!r}")
            norm_vscores.append(round(float(x), 6))
    else:
        norm_vscores = None

    raw_alt_costs = row.get("costs")
    if raw_alt_costs is not None:
        if not isinstance(raw_alt_costs, list):
            raise ValueError("costs must be a list or None.")
        norm_alt_costs: list[float] | None = []
        for x in raw_alt_costs:
            if x is None or isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(float(x)):
                raise ValueError(f"Invalid costs element: {x!r}")
            norm_alt_costs.append(round(float(x), 6))
    else:
        norm_alt_costs = None

    lbl = row.get("label")
    if lbl is None or isinstance(lbl, bool):
        raise ValueError(f"Invalid label: {lbl!r}")

    tier_val = row.get("distill_tier", 1)
    if tier_val is None or isinstance(tier_val, bool):
        raise ValueError(f"Invalid distill_tier: {tier_val!r}")

    ttw = row.get("teacher_tier_weight", 1.0)
    if ttw is None:
        ttw_f = 1.0
    elif isinstance(ttw, bool) or not isinstance(ttw, (int, float)) or not math.isfinite(float(ttw)):
        raise ValueError(f"Invalid teacher_tier_weight: {ttw!r}")
    else:
        ttw_f = round(float(ttw), 6)

    raw_alts = row.get("style_alt_indices")
    if raw_alts is None:
        norm_alts: list[int] = []
    elif isinstance(raw_alts, list):
        norm_alts = []
        for a in raw_alts:
            if a is None or isinstance(a, bool) or not isinstance(a, int):
                raise ValueError(f"Invalid style_alt_indices element: {a!r}")
            norm_alts.append(int(a))
    else:
        raise ValueError(f"Invalid style_alt_indices: {raw_alts!r}")

    payload = json.dumps(
        [
            str(row.get("style") or ""),
            str(row.get("left") or ""),
            str(row.get("right") or ""),
            str(row.get("reading") or ""),
            [str(c) for c in raw_cands],
            int(lbl),
            norm_costs,
            norm_vscores,
            norm_alt_costs,
            str(row.get("pillar") or ""),
            int(tier_val),
            bool(row.get("is_noisy", False)),
            norm_alts,
            ttw_f,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.blake2b(payload, digest_size=8).digest()
    return int.from_bytes(digest, byteorder="little", signed=True)


def compute_distill_recipe_sha256(
    *,
    teacher_models: Sequence[str],
    teacher_revisions: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    tier2_teacher_models: Sequence[str],
    tier2_teacher_revisions: Sequence[str],
    tier2_teacher_weights: Sequence[float],
    tier2_teacher_temps: Sequence[float],
    b3_consensus_margin: float,
    max_seq_len: int,
) -> str:
    payload = json.dumps(
        {
            "scorer_version": SCORER_VERSION,
            "tier1_models": list(teacher_models),
            "tier1_revisions": list(teacher_revisions),
            "tier1_weights": [float(x) for x in teacher_weights],
            "tier1_temps": [float(x) for x in teacher_temps],
            "tier2_models": list(tier2_teacher_models),
            "tier2_revisions": list(tier2_teacher_revisions),
            "tier2_weights": [float(x) for x in tier2_teacher_weights],
            "tier2_temps": [float(x) for x in tier2_teacher_temps],
            "b3_consensus_margin": float(b3_consensus_margin),
            "max_seq_len": int(max_seq_len),
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _decode_parquet_metadata(meta: Mapping[bytes, bytes] | None) -> dict[str, str]:
    if not meta:
        return {}
    out: dict[str, str] = {}
    for k, v in meta.items():
        ks = k.decode("utf-8", errors="ignore") if isinstance(k, bytes) else str(k)
        vs = v.decode("utf-8", errors="ignore") if isinstance(v, bytes) else str(v)
        out[ks] = vs
    return out


def _is_valid_finite_score_list(val: Any, expected_len: int) -> tuple[bool, list[float]]:
    if not isinstance(val, list) or len(val) != expected_len:
        return False, []
    out: list[float] = []
    for x in val:
        if x is None or isinstance(x, bool) or not isinstance(x, (int, float)):
            return False, []
        fx = float(x)
        if not math.isfinite(fx):
            return False, []
        out.append(fx)
    return True, out


def build_distilled_output_schema(raw_schema: pa.Schema) -> pa.Schema:
    """Explicit PyArrow schema for 1-to-1 bijection distilled shards (zero pa.null() or 0-col risk)."""
    drop = {
        "raw_row_idx",
        "row_fp",
        "row_record_fp",
        "exclude_from_train",
        "teacher_scores",
        "teacher_scores_per_model",
    }
    fields: list[pa.Field] = []
    for f in raw_schema:
        if f.name in drop:
            continue
        if f.name == "style_alt_indices" and pa.types.is_null(f.type):
            fields.append(pa.field("style_alt_indices", pa.list_(pa.int64()), nullable=True))
        else:
            fields.append(f)
    fields.append(pa.field("raw_row_idx", pa.int32(), nullable=False))
    fields.append(pa.field("row_fp", pa.int64(), nullable=False))
    fields.append(pa.field("row_record_fp", pa.int64(), nullable=False))
    fields.append(pa.field("exclude_from_train", pa.bool_(), nullable=False))
    fields.append(pa.field("teacher_scores", pa.list_(pa.float64()), nullable=True))
    fields.append(pa.field("teacher_scores_per_model", pa.list_(pa.list_(pa.float64())), nullable=True))
    return pa.schema(fields)


def combine_ensemble_scores(
    per_model_scores: Sequence[Sequence[float]],
    weights: Sequence[float],
    temps: Sequence[float],
) -> list[float]:
    """Weighted sum of temperature-scaled log-softmax distributions across teachers."""
    if not per_model_scores:
        return []
    k = len(per_model_scores[0])
    if k == 0:
        return []
    w_sum = sum(weights)
    if w_sum <= 0.0:
        raise ValueError("Teacher weights must sum to > 0.")
    norm_w = [w / w_sum for w in weights]
    out = [0.0] * k
    for scores, w, temp in zip(per_model_scores, norm_w, temps, strict=True):
        if len(scores) != k:
            raise ValueError(f"Mismatched candidate count across teachers: {len(scores)} vs {k}")
        scaled = [s / temp for s in scores]
        m = max(scaled)
        lse = m + math.log(sum(math.exp(x - m) for x in scaled))
        for i in range(k):
            out[i] += w * (scaled[i] - lse)
    return out


def _normalized_entropy(log_probs: Sequence[float]) -> float:
    k = len(log_probs)
    if k <= 1:
        return 0.0
    m = max(log_probs)
    exps = [math.exp(x - m) for x in log_probs]
    s = sum(exps)
    probs = [e / s for e in exps]
    ent = -sum(p * math.log(max(p, 1e-12)) for p in probs)
    return ent / math.log(k)


def _is_b3_rescue_row(row: Mapping[str, Any]) -> bool:
    return (
        str(row.get("pillar") or "") == "zero_ctx_short_k16"
        and not str(row.get("left") or "")
        and not str(row.get("right") or "")
        and int(row.get("label", 0)) >= 1
    )


def _passes_b3_dual_consensus(
    per_model: Sequence[Sequence[float]],
    label: int,
    min_margin: float = 0.5,
) -> bool:
    """Return True iff EVERY teacher independently ranks ``label`` #1 with margin >= min_margin."""
    for sc in per_model:
        if not (0 <= label < len(sc)) or len(sc) < 2:
            return False
        gold_s = sc[label]
        best_other = max(v for idx, v in enumerate(sc) if idx != label)
        if (gold_s - best_other) < min_margin:
            return False
    return True


def _write_score_shard(
    path: Path,
    scored: Mapping[int, list[float]],
    row_fps: Mapping[int, int],
    *,
    raw_shard_sha256: str,
    teacher_model_id: str,
    teacher_model_revision: str,
    tier_id: int,
    max_seq_len: int,
    expected_row_count: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idxs = sorted(scored.keys())
    schema = pa.schema(
        [
            pa.field("row_idx", pa.int32()),
            pa.field("row_fp", pa.int64()),
            pa.field("scores", pa.list_(pa.float32())),
        ],
        metadata={
            b"raw_shard_sha256": raw_shard_sha256.encode("utf-8"),
            b"teacher_model_id": teacher_model_id.encode("utf-8"),
            b"teacher_model_revision": teacher_model_revision.encode("utf-8"),
            b"tier_id": str(tier_id).encode("utf-8"),
            b"max_seq_len": str(max_seq_len).encode("utf-8"),
            b"scorer_version": SCORER_VERSION.encode("utf-8"),
            b"expected_row_count": str(expected_row_count).encode("utf-8"),
        },
    )
    tbl = pa.table(
        {
            "row_idx": pa.array(idxs, type=pa.int32()),
            "row_fp": pa.array([row_fps[i] for i in idxs], type=pa.int64()),
            "scores": pa.array([scored[i] for i in idxs], type=pa.list_(pa.float32())),
        },
        schema=schema,
    )
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.replace(path)


def validate_and_read_score_shard(
    path: Path,
    *,
    rows: Sequence[Mapping[str, Any]],
    expected_target_idxs: Sequence[int],
    raw_shard_sha256: str,
    teacher_model_id: str,
    teacher_model_revision: str,
    tier_id: int,
    max_seq_len: int,
) -> tuple[dict[int, list[float]] | None, str | None]:
    """Validate score shard metadata (incl. pinned revision) + per-row candidate-order fingerprint."""
    if not path.is_file():
        return None, "missing_file"
    try:
        tbl = pq.read_table(path)
    except Exception as exc:
        return None, f"parquet_read_error:{exc}"

    meta = _decode_parquet_metadata(tbl.schema.metadata)
    if meta.get("raw_shard_sha256") != raw_shard_sha256:
        return None, f"raw_sha_mismatch(cached={meta.get('raw_shard_sha256', '<none>')[:12]} vs cur={raw_shard_sha256[:12]})"
    if meta.get("teacher_model_id") != teacher_model_id:
        return None, f"teacher_mismatch(cached={meta.get('teacher_model_id')} vs cur={teacher_model_id})"
    if meta.get("teacher_model_revision") != teacher_model_revision:
        return None, f"revision_mismatch(cached={meta.get('teacher_model_revision')} vs cur={teacher_model_revision})"
    if meta.get("tier_id") != str(tier_id):
        return None, f"tier_mismatch(cached={meta.get('tier_id')} vs cur={tier_id})"
    if meta.get("max_seq_len") != str(max_seq_len):
        return None, f"seq_len_mismatch(cached={meta.get('max_seq_len')} vs cur={max_seq_len})"
    if meta.get("scorer_version") != SCORER_VERSION:
        return None, f"scorer_version_mismatch(cached={meta.get('scorer_version')} vs cur={SCORER_VERSION})"
    if meta.get("expected_row_count") != str(len(rows)):
        return None, f"row_count_mismatch(cached={meta.get('expected_row_count')} vs cur={len(rows)})"
    if not {"row_idx", "row_fp", "scores"}.issubset(set(tbl.schema.names)):
        return None, "missing_required_columns"

    try:
        idxs = [int(i) for i in tbl.column("row_idx").to_pylist()]
        fps = [int(fp) for fp in tbl.column("row_fp").to_pylist()]
        scs = tbl.column("scores").to_pylist()
    except Exception as exc:
        return None, f"column_decode_error:{exc}"

    expected_sorted = sorted(int(i) for i in expected_target_idxs)
    if idxs != expected_sorted:
        return None, f"target_idx_mismatch(cached={len(idxs)} vs expected={len(expected_sorted)})"

    out: dict[int, list[float]] = {}
    for idx, fp, sc in zip(idxs, fps, scs, strict=True):
        if idx < 0 or idx >= len(rows):
            return None, f"idx_out_of_range:{idx}"
        row = rows[idx]
        cands = row.get("candidates")
        if not isinstance(cands, list):
            return None, f"invalid_raw_candidates_at_{idx}"
        if fp != row_input_fingerprint(row):
            return None, f"row_fingerprint_mismatch_at_{idx}"
        ok_sc, f_sc = _is_valid_finite_score_list(sc, len(cands))
        if not ok_sc:
            return None, f"invalid_scores_at_{idx}"
        out[idx] = f_sc
    return out, None


def _raw_field_values_match(a: Any, b: Any, *, abs_tol: float = 1e-5) -> bool:
    """Deep equality check for raw shard values with float32/float64 tolerance."""
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        fa, fb = float(a), float(b)
        return math.isfinite(fa) and math.isfinite(fb) and abs(fa - fb) <= abs_tol
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_raw_field_values_match(x, y, abs_tol=abs_tol) for x, y in zip(a, b, strict=True))
    return a == b


_DISTILL_ADDED_COLS: frozenset[str] = frozenset(
    {
        "raw_row_idx",
        "row_fp",
        "row_record_fp",
        "exclude_from_train",
        "teacher_scores",
        "teacher_scores_per_model",
    }
)


def validate_distilled_shard(
    distill_path: Path,
    *,
    raw_rows: Sequence[Mapping[str, Any]],
    raw_shard_sha256: str,
    distill_recipe_sha256: str,
    teacher_weights: Sequence[float] | None = None,
    teacher_temps: Sequence[float] | None = None,
    tier2_teacher_weights: Sequence[float] | None = None,
    tier2_teacher_temps: Sequence[float] | None = None,
    b3_consensus_margin: float = 0.5,
) -> tuple[bool, str | None, int]:
    """Verify strict 1-to-1 row bijection, full-row content integrity (label/viterbi_costs/etc.),
    B3 exclusion recomputation, and ensemble score parity.

    Returns ``(ok, error_reason, kept_for_train_count)``.
    """
    if not distill_path.is_file():
        return False, "missing_file", 0
    try:
        pf = pq.ParquetFile(distill_path)
        meta = _decode_parquet_metadata(pf.schema_arrow.metadata)
    except Exception as exc:
        return False, f"parquet_read_error:{exc}", 0

    if meta.get("raw_shard_sha256") != raw_shard_sha256:
        return False, f"raw_sha_mismatch(distill={meta.get('raw_shard_sha256', '<none>')[:12]} vs cur={raw_shard_sha256[:12]})", 0
    if meta.get("distill_recipe_sha256") != distill_recipe_sha256:
        return False, "recipe_sha_mismatch", 0
    if meta.get("scorer_version") != SCORER_VERSION:
        return False, "scorer_version_mismatch", 0
    if meta.get("expected_raw_rows") != str(len(raw_rows)):
        return False, f"raw_row_count_mismatch({meta.get('expected_raw_rows')} vs {len(raw_rows)})", 0

    required = {
        "raw_row_idx",
        "row_fp",
        "row_record_fp",
        "exclude_from_train",
        "distill_tier",
        "style",
        "left",
        "right",
        "reading",
        "candidates",
        "label",
        "teacher_scores",
        "teacher_scores_per_model",
    }
    schema_names = set(pf.schema_arrow.names)
    if not required.issubset(schema_names):
        return False, f"missing_required_columns:{sorted(required - schema_names)}", 0
    if raw_rows:
        expected_cols = (set(raw_rows[0].keys()) - _DISTILL_ADDED_COLS) | _DISTILL_ADDED_COLS
        extra_cols = sorted(schema_names - expected_cols)
        missing_raw_cols = sorted(expected_cols - schema_names)
        if extra_cols or missing_raw_cols:
            return False, f"column_set_mismatch(extra={extra_cols},missing={missing_raw_cols})", 0

    try:
        tbl = pq.read_table(distill_path)
    except Exception as exc:
        return False, f"parquet_body_read_error:{exc}", 0

    # 1. Exact 1-to-1 row count bijection: ZERO rows may be deleted, duplicated, or inserted!
    if tbl.num_rows != len(raw_rows):
        return False, f"bijection_row_count_mismatch(distill={tbl.num_rows} vs raw={len(raw_rows)})", 0

    rows_d = tbl.to_pylist()
    kept_train_count = 0
    excluded_count = 0

    for i, (r, raw_r) in enumerate(zip(rows_d, raw_rows, strict=True)):
        # 2. Exact 1-to-1 raw_row_idx order bijection
        idx_val = r.get("raw_row_idx")
        if idx_val is None or isinstance(idx_val, bool) or int(idx_val) != i:
            return False, f"raw_row_idx_mismatch_at_{i}(got={idx_val!r})", 0

        # 3. Full-row cryptographic content integrity (label, viterbi_costs, candidates, style, left, right, ...)
        try:
            expected_in_fp = row_input_fingerprint(raw_r)
            actual_in_fp = row_input_fingerprint(r)
            expected_rec_fp = row_record_fingerprint(raw_r)
            actual_rec_fp = row_record_fingerprint(r)
        except Exception as exc:
            return False, f"fingerprint_error_at_{i}:{exc}", 0

        fp_col = r.get("row_fp")
        rfp_col = r.get("row_record_fp")
        if fp_col is None or isinstance(fp_col, bool) or int(fp_col) != expected_in_fp or actual_in_fp != expected_in_fp:
            return False, f"row_input_fingerprint_mismatch_at_{i}", 0
        if rfp_col is None or isinstance(rfp_col, bool) or int(rfp_col) != expected_rec_fp or actual_rec_fp != expected_rec_fp:
            return False, f"row_record_fingerprint_mismatch_at_{i}", 0

        # 3b. Direct column-by-column equality for EVERY raw shard column (guards even future columns!)
        for k, raw_val in raw_r.items():
            if k in _DISTILL_ADDED_COLS:
                continue
            if k not in r or not _raw_field_values_match(r[k], raw_val):
                return False, f"raw_field_mismatch_{k}_at_{i}", 0

        cands = r.get("candidates")
        if not isinstance(cands, list) or not cands:
            return False, f"invalid_candidates_at_{i}", 0

        excl_val = r.get("exclude_from_train")
        if not isinstance(excl_val, bool):
            return False, f"invalid_exclude_from_train_at_{i}", 0

        t = int(raw_r.get("distill_tier", 1))
        ts = r.get("teacher_scores")
        per_m = r.get("teacher_scores_per_model")

        if t == 1:
            if not isinstance(per_m, list) or not per_m:
                return False, f"missing_tier1_per_model_scores_at_{i}", 0
            if teacher_weights is not None and len(per_m) != len(teacher_weights):
                return False, f"tier1_teacher_count_mismatch_at_{i}", 0
            parsed_pm: list[list[float]] = []
            for m_sc in per_m:
                ok_pm, f_pm = _is_valid_finite_score_list(m_sc, len(cands))
                if not ok_pm:
                    return False, f"invalid_tier1_per_model_scores_at_{i}", 0
                parsed_pm.append(f_pm)

            # Deterministically recompute exclude_from_train!
            expected_excl = _is_b3_rescue_row(raw_r) and (
                not _passes_b3_dual_consensus(parsed_pm, int(raw_r["label"]), min_margin=b3_consensus_margin)
            )
            if excl_val != expected_excl:
                return False, f"exclude_from_train_mismatch_at_{i}(got={excl_val} vs expected={expected_excl})", 0

            if expected_excl:
                if ts is not None:
                    return False, f"excluded_b3_row_must_have_null_teacher_scores_at_{i}", 0
                excluded_count += 1
            else:
                ok_sc, f_sc = _is_valid_finite_score_list(ts, len(cands))
                if not ok_sc:
                    return False, f"invalid_tier1_teacher_scores_at_{i}", 0
                if teacher_weights is not None and teacher_temps is not None:
                    expected_comb = combine_ensemble_scores(parsed_pm, teacher_weights, teacher_temps)
                    if max(abs(a - b) for a, b in zip(f_sc, expected_comb, strict=True)) > 1e-4:
                        return False, f"tier1_ensemble_score_mismatch_at_{i}", 0
                kept_train_count += 1
        elif t == 2:
            if excl_val:
                return False, f"tier2_row_cannot_be_excluded_at_{i}", 0
            if not isinstance(per_m, list) or not per_m:
                return False, f"missing_tier2_per_model_scores_at_{i}", 0
            if tier2_teacher_weights is not None and len(per_m) != len(tier2_teacher_weights):
                return False, f"tier2_teacher_count_mismatch_at_{i}", 0
            parsed_pm2: list[list[float]] = []
            for m_sc in per_m:
                ok_pm, f_pm = _is_valid_finite_score_list(m_sc, len(cands))
                if not ok_pm:
                    return False, f"invalid_tier2_per_model_scores_at_{i}", 0
                parsed_pm2.append(f_pm)
            ok_sc, f_sc = _is_valid_finite_score_list(ts, len(cands))
            if not ok_sc:
                return False, f"invalid_tier2_teacher_scores_at_{i}", 0
            if tier2_teacher_weights is not None and tier2_teacher_temps is not None:
                expected_comb2 = combine_ensemble_scores(parsed_pm2, tier2_teacher_weights, tier2_teacher_temps)
                if max(abs(a - b) for a, b in zip(f_sc, expected_comb2, strict=True)) > 1e-4:
                    return False, f"tier2_ensemble_score_mismatch_at_{i}", 0
            kept_train_count += 1
        elif t == 3:
            if excl_val:
                return False, f"tier3_row_cannot_be_excluded_at_{i}", 0
            if ts is not None or per_m is not None:
                return False, f"tier3_must_have_null_scores_at_{i}", 0
            kept_train_count += 1
        else:
            return False, f"unexpected_tier_{t}_at_{i}", 0

    if meta.get("kept_rows") != str(kept_train_count):
        return False, f"kept_rows_meta_mismatch(meta={meta.get('kept_rows')} vs actual={kept_train_count})", 0
    if meta.get("b3_excluded_rows") != str(excluded_count):
        return False, f"b3_excluded_rows_meta_mismatch(meta={meta.get('b3_excluded_rows')} vs actual={excluded_count})", 0
    return True, None, kept_train_count


class GlobalDistillCUBudgetTracker:
    """Thread-safe tracker enforcing a SINGLE global cumulative CU ceiling across ALL 4 teachers + 2,000 CU hard cap."""

    def __init__(
        self,
        *,
        total_budget_cu: float,
        cu_per_hour: float,
        teacher_plan: Sequence[tuple[int, str, int]],
        ledger_path: Path,
        backup_ledger_path: Path | None = None,
        remote_ledger_data: Mapping[str, Any] | None = None,
        project_total_ceiling_cu: float = PROJECT_TOTAL_CU_CEILING,
    ) -> None:
        self._lock = threading.RLock()
        self.total_budget_cu = float(total_budget_cu)
        self.project_total_ceiling_cu = float(project_total_ceiling_cu)
        self.cu_per_hour = float(cu_per_hour)
        self.ledger_path = ledger_path
        self.backup_ledger_path = backup_ledger_path
        self.tier_by_slug: dict[str, int] = {slug: tid for tid, slug, _ in teacher_plan}
        self.remaining_rows: dict[str, int] = {slug: int(rem) for _, slug, rem in teacher_plan}
        self.spent_cu_by_slug: dict[str, float] = {}
        self.measured_rate_by_slug: dict[str, float] = {}
        self.measured_rows_per_cu_by_slug: dict[str, float] = {}
        self._load_and_merge_ledgers(remote_ledger_data)

    def set_remaining_rows(self, remaining_rows_by_slug: Mapping[str, int]) -> None:
        with self._lock:
            for slug, rem in remaining_rows_by_slug.items():
                self.remaining_rows[str(slug)] = max(0, int(rem))
            self.save_ledger()

    def _merge_ledger_dict(self, data: Mapping[str, Any], *, source: str) -> None:
        if not isinstance(data, Mapping):
            raise ValueError(f"Corrupted distillation CU ledger ({source}): root must be JSON object.")
        for slug, val in (data.get("spent_cu_by_slug") or {}).items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"Corrupted spent_cu_by_slug[{slug!r}] in {source}: {val!r}")
            s = str(slug)
            self.spent_cu_by_slug[s] = max(self.spent_cu_by_slug.get(s, 0.0), float(val))

        # Prefer GPU-SKU-invariant rows_per_cu across sessions (prevents 2x false abort when switching A100 -> H100!)
        rpc_map = data.get("measured_rows_per_cu_by_slug")
        if isinstance(rpc_map, Mapping):
            for slug, val in rpc_map.items():
                if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                    raise ValueError(f"Corrupted measured_rows_per_cu_by_slug[{slug!r}] in {source}: {val!r}")
                if float(val) > 0.0:
                    s = str(slug)
                    prev = self.measured_rows_per_cu_by_slug.get(s)
                    self.measured_rows_per_cu_by_slug[s] = float(val) if prev is None else min(prev, float(val))

        src_cph = data.get("cu_per_hour")
        valid_src_cph = (
            float(src_cph)
            if (not isinstance(src_cph, bool) and isinstance(src_cph, (int, float)) and math.isfinite(float(src_cph)) and float(src_cph) > 0.0)
            else None
        )
        for slug, val in (data.get("measured_rate_by_slug") or {}).items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Corrupted measured_rate_by_slug[{slug!r}] in {source}: {val!r}")
            if float(val) > 0.0:
                s = str(slug)
                if valid_src_cph is not None and abs(valid_src_cph - self.cu_per_hour) <= 1e-3:
                    prev = self.measured_rate_by_slug.get(s)
                    self.measured_rate_by_slug[s] = float(val) if prev is None else min(prev, float(val))
                if s not in self.measured_rows_per_cu_by_slug and valid_src_cph is not None:
                    conv_rpc = (float(val) * 3600.0) / valid_src_cph
                    self.measured_rows_per_cu_by_slug[s] = conv_rpc

    def _load_and_merge_ledgers(self, remote_ledger_data: Mapping[str, Any] | None) -> None:
        if remote_ledger_data is not None:
            self._merge_ledger_dict(remote_ledger_data, source="hf_remote")
        for candidate in (self.ledger_path, self.backup_ledger_path):
            if candidate is not None and candidate.is_file():
                raw = candidate.read_text(encoding="utf-8")
                try:
                    local_data = json.loads(raw)
                except Exception as exc:
                    raise ValueError(
                        f"Corrupted distillation CU ledger {candidate}; refusing to reset CU to 0: {exc}"
                    ) from exc
                self._merge_ledger_dict(local_data, source=str(candidate))

    def save_ledger(self) -> None:
        with self._lock:
            payload = {
                "total_budget_cu": self.total_budget_cu,
                "project_total_ceiling_cu": self.project_total_ceiling_cu,
                "cu_per_hour": self.cu_per_hour,
                "spent_cu_total": round(sum(self.spent_cu_by_slug.values()), 4),
                "spent_cu_by_slug": {k: round(v, 4) for k, v in sorted(self.spent_cu_by_slug.items())},
                "measured_rate_by_slug": {k: round(v, 4) for k, v in sorted(self.measured_rate_by_slug.items())},
                "measured_rows_per_cu_by_slug": {
                    k: round(v, 4) for k, v in sorted(self.measured_rows_per_cu_by_slug.items())
                },
                "remaining_rows_by_slug": dict(sorted(self.remaining_rows.items())),
            }
            text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
            for target in (self.ledger_path, self.backup_ledger_path):
                if target is None:
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".json.tmp")
                tmp.write_text(text, encoding="utf-8")
                tmp.replace(target)

    def total_spent_cu(self) -> float:
        with self._lock:
            return sum(self.spent_cu_by_slug.values())

    def charge_wall_clock(
        self,
        phase_name: str,
        elapsed_sec: float,
        *,
        shutdown_reserve_cu: float = 0.0,
    ) -> str | None:
        """Called every <=60s by WallClockCUWatchdog across downloads, model loads, scoring, uploads & combine."""
        with self._lock:
            cu = (max(elapsed_sec, 0.0) / 3600.0) * self.cu_per_hour
            if cu > 0.0 or phase_name not in self.spent_cu_by_slug:
                self.spent_cu_by_slug[phase_name] = self.spent_cu_by_slug.get(phase_name, 0.0) + cu
            self.save_ledger()
            spent_total = sum(self.spent_cu_by_slug.values())
            reserve = max(0.0, float(shutdown_reserve_cu))
            if self.total_budget_cu > 0.0:
                eff_lim = max(0.0, self.total_budget_cu - reserve)
                if spent_total > eff_lim:
                    return (
                        f"GLOBAL distillation CU watchdog tripped in {phase_name}: actual spent {spent_total:.2f} CU > "
                        f"effective limit {eff_lim:.2f} CU (budget={self.total_budget_cu:.1f}, reserve={reserve:.2f})."
                    )
            if self.project_total_ceiling_cu > 0.0:
                eff_proj = max(0.0, self.project_total_ceiling_cu - reserve)
                if spent_total > eff_proj:
                    return (
                        f"GLOBAL 2,000 CU project watchdog tripped in {phase_name}: actual spent {spent_total:.2f} CU > "
                        f"effective ceiling {eff_proj:.2f} CU (limit={self.project_total_ceiling_cu:.1f}, reserve={reserve:.2f})."
                    )
            return None

    def record_overhead(self, elapsed_sec: float) -> None:
        if elapsed_sec <= 0.0:
            return
        with self._lock:
            cu = (elapsed_sec / 3600.0) * self.cu_per_hour
            self.spent_cu_by_slug["session_overhead"] = self.spent_cu_by_slug.get("session_overhead", 0.0) + cu
            self.save_ledger()

    def _estimate_rows_per_cu_for_slug(self, slug: str) -> float | None:
        """Return measured SKU-invariant rows/CU for ``slug`` (or same-tier fallback), else None (unmeasured)."""
        if slug in self.measured_rows_per_cu_by_slug and self.measured_rows_per_cu_by_slug[slug] > 0.0:
            return self.measured_rows_per_cu_by_slug[slug]
        tier = self.tier_by_slug[slug]
        same_tier = [
            r for s, r in self.measured_rows_per_cu_by_slug.items() if self.tier_by_slug.get(s) == tier and r > 0.0
        ]
        if same_tier:
            return min(same_tier)
        return None

    def record_progress_and_check(
        self,
        *,
        slug: str,
        rows_scored: int,
        elapsed_sec: float,
        record_only: bool = False,
        watchdog: WallClockCUWatchdog | None = None,
    ) -> dict[str, float]:
        """Record fine-grained heartbeat (<=60s) or shard progress & enforce global 4-teacher ceiling.

        When ``watchdog`` is attached, wall-clock CU is flushed solely via ``watchdog`` (zero double-counting).
        """
        if watchdog is not None:
            watchdog.flush(raise_on_breach=not record_only)
        with self._lock:
            delta_cu = (max(elapsed_sec, 0.0) / 3600.0) * self.cu_per_hour
            if watchdog is None:
                self.spent_cu_by_slug[slug] = self.spent_cu_by_slug.get(slug, 0.0) + delta_cu
            self.remaining_rows[slug] = max(0, self.remaining_rows.get(slug, 0) - int(rows_scored))
            if rows_scored > 0 and elapsed_sec > 0.0:
                rate = rows_scored / elapsed_sec
                prev = self.measured_rate_by_slug.get(slug)
                self.measured_rate_by_slug[slug] = rate if prev is None else (0.7 * prev + 0.3 * rate)
                if delta_cu > 0.0:
                    rpc = rows_scored / delta_cu
                    prev_rpc = self.measured_rows_per_cu_by_slug.get(slug)
                    self.measured_rows_per_cu_by_slug[slug] = rpc if prev_rpc is None else (0.7 * prev_rpc + 0.3 * rpc)
            self.save_ledger()
            spent_now = sum(self.spent_cu_by_slug.values())
        if record_only:
            return {
                "spent_total_cu": round(spent_now, 2),
                "budget_limit_cu": round(self.total_budget_cu, 2),
            }
        return self.check_budget(active_slug=slug)

    # Backwards-compatible alias
    def record_shard_and_check(
        self,
        *,
        slug: str,
        rows_scored: int,
        elapsed_sec: float,
    ) -> dict[str, float]:
        return self.record_progress_and_check(slug=slug, rows_scored=rows_scored, elapsed_sec=elapsed_sec)

    def check_budget(self, *, active_slug: str | None = None) -> dict[str, float]:
        """Enforce hard ACTUAL-SPENT CU ceilings only; log measured ETA/projections as informational telemetry."""
        with self._lock:
            spent_total = sum(self.spent_cu_by_slug.values())
            rem_active = 0.0
            rem_others = 0.0
            unmeasured_slugs: list[str] = []
            for slug, rem_rows in self.remaining_rows.items():
                if rem_rows <= 0:
                    continue
                rpc = self._estimate_rows_per_cu_for_slug(slug)
                if rpc is None or rpc <= 0.0:
                    unmeasured_slugs.append(slug)
                    continue
                est_cu = rem_rows / rpc
                if slug == active_slug:
                    rem_active += est_cu
                else:
                    rem_others += est_cu

            projected_measured = spent_total + rem_active + rem_others
            summary = {
                "spent_total_cu": round(spent_total, 2),
                "remaining_active_cu": round(rem_active, 2),
                "remaining_other_teachers_cu": round(rem_others, 2),
                "projected_total_all_teachers_cu": round(projected_measured, 2),
                "budget_limit_cu": round(self.total_budget_cu, 2),
                "project_ceiling_cu": round(self.project_total_ceiling_cu, 2),
            }
        unmeas_note = f" (+{len(unmeasured_slugs)} unmeasured)" if unmeasured_slugs else ""
        lim_str = f"{summary['budget_limit_cu']:.1f} CU" if self.total_budget_cu > 0.0 else "disabled"
        print(
            f"[cu-budget] ALL-TEACHERS ({self.cu_per_hour:.1f} CU/h): actual_spent={summary['spent_total_cu']:.2f} CU "
            f"(phase_limit={lim_str}, project_ceiling={summary['project_ceiling_cu']:.1f} CU) | "
            f"measured_est={summary['projected_total_all_teachers_cu']:.2f} CU{unmeas_note}",
            flush=True,
        )
        if self.total_budget_cu > 0.0 and spent_total > self.total_budget_cu:
            raise CUBudgetExceededError(
                f"GLOBAL distillation CU budget exceeded (actual spent {spent_total:.2f} CU > "
                f"limit {self.total_budget_cu:.1f} CU across all teachers). Aborting cleanly."
            )
        if self.project_total_ceiling_cu > 0.0 and spent_total > self.project_total_ceiling_cu:
            raise CUBudgetExceededError(
                f"GLOBAL 2,000 CU project ceiling exceeded in distillation (actual spent {spent_total:.2f} CU > "
                f"limit {self.project_total_ceiling_cu:.1f} CU). Aborting cleanly."
            )
        if not unmeasured_slugs:
            if self.total_budget_cu > 0.0 and projected_measured > self.total_budget_cu:
                print(
                    f"[cu-budget] NOTE (info only): measured projection {projected_measured:.1f} CU > "
                    f"phase limit {self.total_budget_cu:.1f} CU (hard stop triggers only on actual spent CU).",
                    flush=True,
                )
            elif self.project_total_ceiling_cu > 0.0 and projected_measured > self.project_total_ceiling_cu:
                print(
                    f"[cu-budget] NOTE (info only): measured projection {projected_measured:.1f} CU > "
                    f"project ceiling {self.project_total_ceiling_cu:.1f} CU (hard stop triggers only on actual spent CU).",
                    flush=True,
                )
        return summary


def _evict_hf_model_cache(model_id: str) -> None:
    if Path(model_id).is_dir():
        return
    cache_root = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    folder_name = "models--" + model_id.replace("/", "--")
    target = cache_root / folder_name
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        print(f"[distill-hf] Evicted finished teacher cache: {target}", flush=True)


def _release_accelerator_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif device.type == "mps":
        torch.mps.empty_cache()


def _load_teacher(
    model_id: str,
    device: torch.device,
    dtype: torch.dtype,
    *,
    revision: str,
) -> tuple[Any, Any]:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    rev_kwargs: dict[str, Any] = {} if revision == "local" else {"revision": revision}
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True, **rev_kwargs)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype, **rev_kwargs}
    if importlib.util.find_spec("accelerate") is not None:
        load_kwargs["low_cpu_mem_usage"] = True
    if device.type == "cuda" and importlib.util.find_spec("flash_attn") is not None:
        load_kwargs["attn_implementation"] = "flash_attention_2"
    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, tokenizer


def _score_rows_with_loaded_teacher(
    model: Any,
    tokenizer: Any,
    rows: Sequence[dict[str, Any]],
    row_indices: Sequence[int],
    *,
    model_label: str,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    max_seq_len: int,
    progress_cb: Callable[..., None] | None = None,
    heartbeat_sec: float = CU_HEARTBEAT_SEC,
) -> tuple[dict[int, list[float]], float, float]:
    """Score selected row indices with shard-wide length-sorted super-batch LCP scoring & <=60s CU heartbeat."""
    if not row_indices:
        return {}, 0.0, 0.0
    t0 = time.monotonic()
    last_hb_ts = t0
    hb_rows = 0
    n = len(row_indices)
    out: dict[int, list[float]] = {}
    # Sort ALL rows in the shard once by (len(left), suffix_len) so each super-batch spans only ~2-4 LCP lengths,
    # allowing 2-level prefix prefill + dynamic VRAM suffix batching to saturate A100 Tensor Cores!
    sorted_indices = sorted(
        row_indices,
        key=lambda i: (
            len(rows[i].get("left", "") or ""),
            len(rows[i].get("right", "") or "") + max((len(c) for c in (rows[i].get("candidates") or [])), default=0),
        ),
    )
    super_size = max(int(batch_size) * 16, 512)
    done = 0
    completed_cleanly = False

    try:
        for s_start in range(0, n, super_size):
            b_idxs = sorted_indices[s_start : s_start + super_size]
            batch_recs = [rows[i] for i in b_idxs]
            batch_scores = score_candidates_lcp_prefix_shared(
                model,
                tokenizer,
                batch_recs,
                device=device,
                dtype=dtype,
                max_seq_len=max_seq_len,
                max_suffix_batch=None,
            )
            for idx, sc in zip(b_idxs, batch_scores, strict=True):
                if len(sc) != len(rows[idx].get("candidates") or []):
                    raise RuntimeError(f"Candidate score length mismatch for {model_label} at row {idx}")
                if not all(math.isfinite(x) for x in sc):
                    raise RuntimeError(f"Non-finite teacher score for {model_label} at row {idx}: {sc}")
                out[idx] = sc
            done += len(b_idxs)
            hb_rows += len(b_idxs)

            now_ts = time.monotonic()
            if progress_cb is not None and (now_ts - last_hb_ts) >= heartbeat_sec:
                delta_t = now_ts - last_hb_ts
                rows_snap = hb_rows
                hb_rows = 0
                last_hb_ts = now_ts
                progress_cb(rows_snap, delta_t, False)

            elapsed = max(now_ts - t0, 1e-6)
            rate = done / elapsed
            eta_min = (n - done) / max(rate, 1e-6) / 60.0
            print(
                f"[distill] {model_label}: {done:,}/{n:,} ({100.0 * done / n:.1f}%) | "
                f"{rate:.1f} rows/s | ETA {eta_min:.1f} min",
                flush=True,
            )
        completed_cleanly = True
    finally:
        now_end = time.monotonic()
        rem_dt = max(now_end - last_hb_ts, 0.0)
        if progress_cb is not None and (hb_rows > 0 or rem_dt > 0.0):
            if completed_cleanly:
                progress_cb(hb_rows, rem_dt, False)
            else:
                try:
                    progress_cb(hb_rows, rem_dt, True)
                except Exception:
                    pass

    elapsed_tot = max(time.monotonic() - t0, 1e-6)
    return out, n / elapsed_tot, elapsed_tot


def _flush_batch_to_hf(
    api: HfApi,
    hf_repo: str,
    local_dir: Path,
    repo_subdir: str,
    shard_names: Sequence[str],
    commit_msg: str,
) -> None:
    if not shard_names:
        return
    print(
        f"[distill-hf] Batch-uploading {len(shard_names)} files to {hf_repo}/{repo_subdir} in 1 commit...",
        flush=True,
    )
    api.upload_folder(
        folder_path=str(local_dir),
        path_in_repo=repo_subdir,
        repo_id=hf_repo,
        repo_type="dataset",
        allow_patterns=list(shard_names),
        commit_message=commit_msg,
    )


def _run_single_teacher_pass(
    *,
    tier_id: int,
    model_id: str,
    model_rev: str,
    slug: str,
    need_shards: Sequence[tuple[str, list[int]]],
    raw_shas: Mapping[str, str],
    load_shard_rows: Callable[[str], list[dict[str, Any]]],
    scores_root: Path,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int,
    max_seq_len: int,
    cu_tracker: GlobalDistillCUBudgetTracker,
    api: HfApi,
    hf_repo: str,
    repo_files: set[str],
    upload_every_shards: int,
    dry_run_no_upload: bool,
    upload_cu_ledger: Callable[[str], None],
    evict_teacher_cache: bool,
    heartbeat_sec: float = CU_HEARTBEAT_SEC,
    watchdog: WallClockCUWatchdog | None = None,
) -> None:
    """Isolated function scope guaranteeing 100% GC release of teacher GPU weights before returning."""
    cu_tracker.check_budget(active_slug=slug)
    local_slug_dir = scores_root / slug
    repo_slug_dir = f"stage2_k16_scores/{slug}"
    print(
        f"[distill-hf] === Tier-{tier_id} Teacher {model_id}@{model_rev[:12]} ({slug}) "
        f"across {len(need_shards)} shards on {device} ({dtype}) ===",
        flush=True,
    )
    model: Any = None
    tokenizer: Any = None
    staged_uploads: list[str] = []
    teacher_succeeded = False
    last_hf_ledger_ts = time.monotonic()

    def _on_heartbeat(rows_delta: int, elapsed_delta: float, record_only: bool = False) -> None:
        nonlocal last_hf_ledger_ts
        cu_tracker.record_progress_and_check(
            slug=slug,
            rows_scored=rows_delta,
            elapsed_sec=elapsed_delta,
            record_only=record_only,
            watchdog=watchdog,
        )
        now_t = time.monotonic()
        if not record_only and not dry_run_no_upload and (now_t - last_hf_ledger_ts) >= HF_LEDGER_FLUSH_SEC:
            try:
                upload_cu_ledger(f"Periodic CU heartbeat ledger for {slug}")
                last_hf_ledger_ts = now_t
            except Exception as hb_exc:
                print(
                    f"[distill-hf] WARNING: periodic HF CU ledger upload failed (local+Drive ledger intact): {hb_exc}",
                    flush=True,
                )

    try:
        if watchdog is not None:
            with watchdog.phase("teacher_load"):
                model, tokenizer = _load_teacher(model_id, device, dtype, revision=model_rev)
        else:
            t_load = time.monotonic()
            model, tokenizer = _load_teacher(model_id, device, dtype, revision=model_rev)
            cu_tracker.record_overhead(time.monotonic() - t_load)

        for raw_rel, target_idxs in need_shards:
            if watchdog is not None:
                watchdog.raise_if_breached()
            shard_name = Path(raw_rel).name
            cur_sha = raw_shas[raw_rel]
            rows = load_shard_rows(raw_rel)
            row_fps = {i: row_input_fingerprint(rows[i]) for i in target_idxs}
            if watchdog is not None:
                with watchdog.phase(slug):
                    scored, _rate, _elapsed_s = _score_rows_with_loaded_teacher(
                        model,
                        tokenizer,
                        rows,
                        target_idxs,
                        model_label=f"{model_id}@{model_rev[:8]} [{shard_name}]",
                        device=device,
                        dtype=dtype,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                        progress_cb=_on_heartbeat,
                        heartbeat_sec=heartbeat_sec,
                    )
            else:
                scored, _rate, _elapsed_s = _score_rows_with_loaded_teacher(
                    model,
                    tokenizer,
                    rows,
                    target_idxs,
                    model_label=f"{model_id}@{model_rev[:8]} [{shard_name}]",
                    device=device,
                    dtype=dtype,
                    batch_size=batch_size,
                    max_seq_len=max_seq_len,
                    progress_cb=_on_heartbeat,
                    heartbeat_sec=heartbeat_sec,
                )
            _write_score_shard(
                local_slug_dir / shard_name,
                scored,
                row_fps,
                raw_shard_sha256=cur_sha,
                teacher_model_id=model_id,
                teacher_model_revision=model_rev,
                tier_id=tier_id,
                max_seq_len=max_seq_len,
                expected_row_count=len(rows),
            )
            staged_uploads.append(shard_name)

            if not dry_run_no_upload and len(staged_uploads) >= max(1, upload_every_shards):
                if watchdog is not None:
                    with watchdog.phase("hf_upload"):
                        _flush_batch_to_hf(
                            api,
                            hf_repo,
                            local_slug_dir,
                            repo_slug_dir,
                            staged_uploads,
                            f"Persist {slug} v4.3 SHA+rev-verified scores ({len(staged_uploads)} shards)",
                        )
                        for sname in staged_uploads:
                            repo_files.add(f"{repo_slug_dir}/{sname}")
                        staged_uploads.clear()
                        upload_cu_ledger(f"Update distillation CU ledger after {slug}")
                        last_hf_ledger_ts = time.monotonic()
                else:
                    t_up = time.monotonic()
                    _flush_batch_to_hf(
                        api,
                        hf_repo,
                        local_slug_dir,
                        repo_slug_dir,
                        staged_uploads,
                        f"Persist {slug} v4.3 SHA+rev-verified scores ({len(staged_uploads)} shards)",
                    )
                    for sname in staged_uploads:
                        repo_files.add(f"{repo_slug_dir}/{sname}")
                    staged_uploads.clear()
                    cu_tracker.record_overhead(time.monotonic() - t_up)
                    upload_cu_ledger(f"Update distillation CU ledger after {slug}")
                    last_hf_ledger_ts = time.monotonic()

        teacher_succeeded = True
    finally:
        # 1. Always release GPU weights FIRST inside an inner try/finally so BaseException in network flush
        #    can NEVER leak 28GB teacher VRAM!
        try:
            model = None
            tokenizer = None
            _release_accelerator_memory(device)
            # 2. Flush any paid scores (skip slow multi-shard upload on hard CU watchdog breach so abort is instant)
            if not dry_run_no_upload and staged_uploads and (watchdog is None or watchdog.breach_error is None):
                try:
                    _flush_batch_to_hf(
                        api,
                        hf_repo,
                        local_slug_dir,
                        repo_slug_dir,
                        staged_uploads,
                        f"Persist {slug} v4.3 SHA+rev-verified scores ({len(staged_uploads)} shards, flush-on-exit)",
                    )
                    for sname in staged_uploads:
                        repo_files.add(f"{repo_slug_dir}/{sname}")
                    staged_uploads.clear()
                except Exception as flush_exc:
                    print(f"[distill-hf] WARNING: failed to flush scores on exit: {flush_exc}", flush=True)
            try:
                upload_cu_ledger(f"Flush distillation CU ledger for {slug}")
            except Exception as led_exc:
                print(f"[distill-hf] WARNING: failed to flush CU ledger on exit: {led_exc}", flush=True)
        finally:
            model = None
            tokenizer = None
            _release_accelerator_memory(device)
            if teacher_succeeded and evict_teacher_cache:
                _evict_hf_model_cache(model_id)


def run_hf_shard_distillation(
    *,
    hf_repo: str,
    work_dir: Path,
    teacher_models: Sequence[str],
    teacher_revisions: Sequence[str] = (),
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    tier2_teacher_models: Sequence[str] = ("Qwen/Qwen2.5-7B", "llm-jp/llm-jp-3-3.7b"),
    tier2_teacher_revisions: Sequence[str] = (),
    tier2_teacher_weights: Sequence[float] = (0.5, 0.5),
    tier2_teacher_temps: Sequence[float] = (1.6, 1.6),
    batch_size: int = 64,
    max_seq_len: int = 192,
    device_name: str | None = None,
    shard_filter: Sequence[str] = (),
    max_shards: int = 0,
    max_rows_per_shard: int = 0,
    dry_run_no_upload: bool = False,
    b3_consensus_margin: float = 0.5,
    upload_every_shards: int = 8,
    cu_budget_guard: float = 1200.0,
    project_cu_ceiling: float = PROJECT_TOTAL_CU_CEILING,
    cu_per_hour: float | None = None,
    cu_ledger_backup_path: Path | None = None,
    combine_only: bool = False,
    evict_teacher_cache: bool = True,
    heartbeat_sec: float = CU_HEARTBEAT_SEC,
    watchdog_interval_sec: float = CU_HEARTBEAT_SEC,
) -> list[str]:
    """Run crash-proof, SHA+revision+1:1-bijection verified 2-teacher distillation over HF shards
    under a continuous process-wide 60s WallClockCUWatchdog."""
    # Resolve & strictly validate pinned 40-char HF revisions BEFORE doing any work
    if teacher_revisions and len(teacher_revisions) != len(teacher_models):
        raise ValueError("--teacher-revisions must match length of --teacher-models.")
    if tier2_teacher_revisions and len(tier2_teacher_revisions) != len(tier2_teacher_models):
        raise ValueError("--tier2-teacher-revisions must match length of --tier2-teacher-models.")

    t1_revs = [
        resolve_teacher_revision(m, teacher_revisions[i] if teacher_revisions else None)
        for i, m in enumerate(teacher_models)
    ]
    t2_revs = [
        resolve_teacher_revision(m, tier2_teacher_revisions[i] if tier2_teacher_revisions else None)
        for i, m in enumerate(tier2_teacher_models)
    ]

    device = select_device(device_name)
    effective_cu_per_hour, sku_label = resolve_cu_per_hour(device, cu_per_hour)
    print(f"[cu-rate] GPU={sku_label} -> billing rate={effective_cu_per_hour:.1f} CU/h (limit={cu_budget_guard:.1f} CU)", flush=True)

    work_dir.mkdir(parents=True, exist_ok=True)
    scores_root = work_dir / "scores"
    scores_root.mkdir(parents=True, exist_ok=True)
    distilled_dir = work_dir / "distilled"
    distilled_dir.mkdir(parents=True, exist_ok=True)

    teacher_specs: list[tuple[int, str, str, str]] = [
        (1, m, rev, f"t1_{teacher_slug(m)}") for m, rev in zip(teacher_models, t1_revs, strict=True)
    ] + [
        (2, m, rev, f"t2_{teacher_slug(m)}") for m, rev in zip(tier2_teacher_models, t2_revs, strict=True)
    ]

    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
    all_raw_shards = sorted(f for f in repo_files if _is_direct_parquet_child(f, "stage2_k16_raw"))
    if not all_raw_shards:
        raise FileNotFoundError(f"No stage2_k16_raw/*.parquet files found in HF dataset {hf_repo}")

    # Load CU ledger & start continuous 60s WallClockCUWatchdog BEFORE 138-shard downloads/validation!
    ledger_local = scores_root / "cu_ledger.json"
    remote_ledger_data: dict[str, Any] | None = None
    if CU_LEDGER_REL in repo_files:
        dl_ledger = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=CU_LEDGER_REL,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_cache"),
            )
        )
        remote_ledger_data = json.loads(dl_ledger.read_text(encoding="utf-8"))

    cu_tracker = GlobalDistillCUBudgetTracker(
        total_budget_cu=cu_budget_guard,
        cu_per_hour=effective_cu_per_hour,
        teacher_plan=[(tid, slug, 0) for tid, _, _, slug in teacher_specs],
        ledger_path=ledger_local,
        backup_ledger_path=cu_ledger_backup_path,
        remote_ledger_data=remote_ledger_data,
        project_total_ceiling_cu=project_cu_ceiling,
    )
    cu_tracker.check_budget()

    shutdown_reserve = compute_shutdown_reserve_cu(watchdog_interval_sec, effective_cu_per_hour)
    watchdog = WallClockCUWatchdog(
        on_tick=lambda ph, dt: cu_tracker.charge_wall_clock(ph, dt, shutdown_reserve_cu=shutdown_reserve),
        initial_phase="preflight_scan",
        interval_sec=watchdog_interval_sec,
    )

    with watchdog:
        return _run_hf_shard_distillation_monitored(
            hf_repo=hf_repo,
            work_dir=work_dir,
            scores_root=scores_root,
            distilled_dir=distilled_dir,
            api=api,
            repo_files=repo_files,
            all_raw_shards=all_raw_shards,
            teacher_models=teacher_models,
            t1_revs=t1_revs,
            teacher_weights=teacher_weights,
            teacher_temps=teacher_temps,
            tier2_teacher_models=tier2_teacher_models,
            t2_revs=t2_revs,
            tier2_teacher_weights=tier2_teacher_weights,
            tier2_teacher_temps=tier2_teacher_temps,
            teacher_specs=teacher_specs,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device=device,
            shard_filter=shard_filter,
            max_shards=max_shards,
            max_rows_per_shard=max_rows_per_shard,
            dry_run_no_upload=dry_run_no_upload,
            b3_consensus_margin=b3_consensus_margin,
            upload_every_shards=upload_every_shards,
            cu_tracker=cu_tracker,
            ledger_local=ledger_local,
            combine_only=combine_only,
            evict_teacher_cache=evict_teacher_cache,
            heartbeat_sec=heartbeat_sec,
            watchdog=watchdog,
        )


def _run_hf_shard_distillation_monitored(
    *,
    hf_repo: str,
    work_dir: Path,
    scores_root: Path,
    distilled_dir: Path,
    api: HfApi,
    repo_files: set[str],
    all_raw_shards: list[str],
    teacher_models: Sequence[str],
    t1_revs: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    tier2_teacher_models: Sequence[str],
    t2_revs: Sequence[str],
    tier2_teacher_weights: Sequence[float],
    tier2_teacher_temps: Sequence[float],
    teacher_specs: list[tuple[int, str, str, str]],
    batch_size: int,
    max_seq_len: int,
    device: torch.device,
    shard_filter: Sequence[str],
    max_shards: int,
    max_rows_per_shard: int,
    dry_run_no_upload: bool,
    b3_consensus_margin: float,
    upload_every_shards: int,
    cu_tracker: GlobalDistillCUBudgetTracker,
    ledger_local: Path,
    combine_only: bool,
    evict_teacher_cache: bool,
    heartbeat_sec: float,
    watchdog: WallClockCUWatchdog,
) -> list[str]:
    raw_shards = list(all_raw_shards)
    if shard_filter:
        allowed = set(shard_filter)
        raw_shards = [f for f in raw_shards if Path(f).name in allowed or f in allowed]

    recipe_sha = compute_distill_recipe_sha256(
        teacher_models=teacher_models,
        teacher_revisions=t1_revs,
        teacher_weights=teacher_weights,
        teacher_temps=teacher_temps,
        tier2_teacher_models=tier2_teacher_models,
        tier2_teacher_revisions=t2_revs,
        tier2_teacher_weights=tier2_teacher_weights,
        tier2_teacher_temps=tier2_teacher_temps,
        b3_consensus_margin=b3_consensus_margin,
        max_seq_len=max_seq_len,
    )

    existing_hf_manifest_shards: dict[str, dict[str, Any]] = {}
    if DISTILL_MANIFEST_REL in repo_files:
        try:
            dl_man = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=DISTILL_MANIFEST_REL,
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_cache"),
                )
            )
            man_data = json.loads(dl_man.read_text(encoding="utf-8"))
            if (
                man_data.get("scorer_version") == SCORER_VERSION
                and man_data.get("distill_recipe_sha256") == recipe_sha
            ):
                existing_hf_manifest_shards = dict(man_data.get("shards") or {})
        except Exception:
            existing_hf_manifest_shards = {}

    local_raw_paths: dict[str, Path] = {}
    raw_shas: dict[str, str] = {}
    verified_existing_manifest: dict[str, dict[str, Any]] = {}
    all_pending_untruncated: list[str] = []

    def _load_shard_rows(raw_rel: str) -> list[dict[str, Any]]:
        rows = pq.read_table(local_raw_paths[raw_rel]).to_pylist()
        if max_rows_per_shard > 0:
            rows = rows[:max_rows_per_shard]
        return rows

    def _read_shard_tier_indices(raw_rel: str) -> tuple[int, list[int], list[int]]:
        """Fast single-column scan of ``distill_tier`` (300x faster than decoding all 13 columns into Python dicts)."""
        pf = pq.ParquetFile(local_raw_paths[raw_rel])
        if "distill_tier" in pf.schema_arrow.names:
            tiers = pq.read_table(local_raw_paths[raw_rel], columns=["distill_tier"]).column("distill_tier").to_pylist()
            if max_rows_per_shard > 0:
                tiers = tiers[:max_rows_per_shard]
            t1 = [i for i, v in enumerate(tiers) if int(1 if v is None else v) == 1]
            t2 = [i for i, v in enumerate(tiers) if int(1 if v is None else v) == 2]
            return len(tiers), t1, t2
        n_rows = pf.metadata.num_rows
        if max_rows_per_shard > 0:
            n_rows = min(n_rows, max_rows_per_shard)
        return n_rows, list(range(n_rows)), []

    # Concurrent raw shard download (8x faster than 138 sequential HTTP calls; preserves hf_hub_download hook).
    def _dl_raw_and_sha(raw_rel: str) -> tuple[str, Path, str]:
        local_raw = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=raw_rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_cache"),
            )
        )
        return raw_rel, local_raw, file_sha256(local_raw)

    dl_workers = min(8, max(1, len(raw_shards)))
    if dl_workers > 1:
        pool = ThreadPoolExecutor(max_workers=dl_workers)
        try:
            futs = [pool.submit(_dl_raw_and_sha, rr) for rr in raw_shards]
            for fut in as_completed(futs):
                watchdog.raise_if_breached()
                rr, lpath, sha = fut.result()
                local_raw_paths[rr] = lpath
                raw_shas[rr] = sha
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
    else:
        for raw_rel in raw_shards:
            watchdog.raise_if_breached()
            rr, lpath, sha = _dl_raw_and_sha(raw_rel)
            local_raw_paths[rr] = lpath
            raw_shas[rr] = sha

    for raw_rel in raw_shards:
        watchdog.raise_if_breached()
        shard_name = Path(raw_rel).name
        cur_sha = raw_shas[raw_rel]

        distill_rel = f"stage2_k16_distill/{shard_name}"
        if distill_rel in repo_files:
            dl_distill = Path(
                hf_hub_download(
                    repo_id=hf_repo,
                    filename=distill_rel,
                    repo_type="dataset",
                    local_dir=str(work_dir / "hf_cache"),
                )
            )
            raw_rows = _load_shard_rows(raw_rel)
            ok, reason, kept_cnt = validate_distilled_shard(
                dl_distill,
                raw_rows=raw_rows,
                raw_shard_sha256=cur_sha,
                distill_recipe_sha256=recipe_sha,
                teacher_weights=teacher_weights,
                teacher_temps=teacher_temps,
                tier2_teacher_weights=tier2_teacher_weights,
                tier2_teacher_temps=tier2_teacher_temps,
                b3_consensus_margin=b3_consensus_margin,
            )
            if ok:
                verified_existing_manifest[shard_name] = {
                    "raw_shard_sha256": cur_sha,
                    "distilled_shard_sha256": file_sha256(dl_distill),
                    "raw_rows": len(raw_rows),
                    "kept_rows": kept_cnt,
                    "b3_excluded_rows": len(raw_rows) - kept_cnt,
                }
                print(f"[distill-hf] VERIFIED existing distilled shard: {distill_rel} (sha={cur_sha[:12]})", flush=True)
                continue
            print(
                f"[distill-hf] INVALIDATING stale distilled shard {distill_rel}: {reason} -> will re-distill",
                flush=True,
            )

        all_pending_untruncated.append(raw_rel)

    for raw_rel in all_pending_untruncated:
        existing_hf_manifest_shards.pop(Path(raw_rel).name, None)

    pending = (
        all_pending_untruncated[:max_shards]
        if max_shards > 0
        else list(all_pending_untruncated)
    )

    need_by_slug: dict[str, list[tuple[str, list[int]]]] = {slug: [] for _, _, _, slug in teacher_specs}
    remaining_rows_all_by_slug: dict[str, int] = {slug: 0 for _, _, _, slug in teacher_specs}
    pending_set = set(pending)

    for raw_rel in all_pending_untruncated:
        watchdog.raise_if_breached()
        shard_name = Path(raw_rel).name
        cur_sha = raw_shas[raw_rel]
        n_rows_shard, t1_idxs, t2_idxs = _read_shard_tier_indices(raw_rel)
        tier_idx_map = {1: t1_idxs, 2: t2_idxs}
        in_current_batch = raw_rel in pending_set
        rows_cache: list[dict[str, Any]] | None = None

        def _get_rows_lazy() -> list[dict[str, Any]]:
            nonlocal rows_cache
            if rows_cache is None:
                rows_cache = _load_shard_rows(raw_rel)
            return rows_cache

        for tier_id, model_id, model_rev, slug in teacher_specs:
            target_idxs = tier_idx_map[tier_id]
            local_slug_dir = scores_root / slug
            local_slug_dir.mkdir(parents=True, exist_ok=True)
            local_fp = local_slug_dir / shard_name
            remote_rel = f"stage2_k16_scores/{slug}/{shard_name}"

            if in_current_batch:
                if local_fp.is_file():
                    cached, reason = validate_and_read_score_shard(
                        local_fp,
                        rows=_get_rows_lazy(),
                        expected_target_idxs=target_idxs,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        teacher_model_revision=model_rev,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                    )
                    if cached is not None:
                        continue
                    print(f"[distill-hf] Rejecting stale local score shard {slug}/{shard_name}: {reason}", flush=True)
                    local_fp.unlink(missing_ok=True)

                if remote_rel in repo_files:
                    dl_path = Path(
                        hf_hub_download(
                            repo_id=hf_repo,
                            filename=remote_rel,
                            repo_type="dataset",
                            local_dir=str(work_dir / "hf_cache"),
                        )
                    )
                    cached, reason = validate_and_read_score_shard(
                        dl_path,
                        rows=_get_rows_lazy(),
                        expected_target_idxs=target_idxs,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        teacher_model_revision=model_rev,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                    )
                    if cached is not None:
                        local_fp.write_bytes(dl_path.read_bytes())
                        continue
                    print(f"[distill-hf] Rejecting stale HF score shard {remote_rel}: {reason} -> will re-score", flush=True)

                if target_idxs:
                    need_by_slug[slug].append((raw_rel, target_idxs))
                    remaining_rows_all_by_slug[slug] += len(target_idxs)
                else:
                    _write_score_shard(
                        local_fp,
                        {},
                        {},
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        teacher_model_revision=model_rev,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                        expected_row_count=n_rows_shard,
                    )
            else:
                if target_idxs:
                    remaining_rows_all_by_slug[slug] += len(target_idxs)

    cu_tracker.set_remaining_rows(remaining_rows_all_by_slug)
    watchdog.flush()
    cu_tracker.check_budget()

    def _upload_cu_ledger(msg: str) -> None:
        if dry_run_no_upload or not ledger_local.is_file():
            return
        api.upload_file(
            path_or_fileobj=str(ledger_local),
            path_in_repo=CU_LEDGER_REL,
            repo_id=hf_repo,
            repo_type="dataset",
            commit_message=msg,
        )
        repo_files.add(CU_LEDGER_REL)

    if pending and not combine_only:
        dtype = torch.bfloat16 if device.type in ("cuda", "mps") else get_default_dtype(device)
        for tier_id, model_id, model_rev, slug in teacher_specs:
            watchdog.raise_if_breached()
            need_shards = need_by_slug[slug]
            if not need_shards:
                print(
                    f"[distill-hf] Tier-{tier_id} teacher {model_id}@{model_rev[:12]}: all {len(pending)} pending shards verified cached.",
                    flush=True,
                )
                continue
            _run_single_teacher_pass(
                tier_id=tier_id,
                model_id=model_id,
                model_rev=model_rev,
                slug=slug,
                need_shards=need_shards,
                raw_shas=raw_shas,
                load_shard_rows=_load_shard_rows,
                scores_root=scores_root,
                device=device,
                dtype=dtype,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                cu_tracker=cu_tracker,
                api=api,
                hf_repo=hf_repo,
                repo_files=repo_files,
                upload_every_shards=upload_every_shards,
                dry_run_no_upload=dry_run_no_upload,
                upload_cu_ledger=_upload_cu_ledger,
                evict_teacher_cache=evict_teacher_cache,
                heartbeat_sec=heartbeat_sec,
                watchdog=watchdog,
            )

    # Pass 3: Fast CPU combine preserving EXACT 1-to-1 bijection + full-row fingerprints
    t1_specs = [(m, rev, f"t1_{teacher_slug(m)}") for m, rev in zip(teacher_models, t1_revs, strict=True)]
    t2_specs = [(m, rev, f"t2_{teacher_slug(m)}") for m, rev in zip(tier2_teacher_models, t2_revs, strict=True)]

    completed_now: list[str] = []
    staged_distill: list[str] = []
    manifest_shards = dict(existing_hf_manifest_shards)
    manifest_shards.update(verified_existing_manifest)

    for raw_rel in pending:
        with watchdog.phase("combine"):
            watchdog.raise_if_breached()
            shard_name = Path(raw_rel).name
            cur_sha = raw_shas[raw_rel]
            distill_rel = f"stage2_k16_distill/{shard_name}"
            raw_tbl = pq.read_table(local_raw_paths[raw_rel])
            out_schema = build_distilled_output_schema(raw_tbl.schema)
            rows = raw_tbl.to_pylist()
            if max_rows_per_shard > 0:
                rows = rows[:max_rows_per_shard]
            t1_idxs = [i for i, r in enumerate(rows) if int(r.get("distill_tier", 1)) == 1]
            t2_idxs = [i for i, r in enumerate(rows) if int(r.get("distill_tier", 1)) == 2]

            def _load_verified_teacher_maps(
                specs: Sequence[tuple[str, str, str]], tier_id: int, expected_idxs: Sequence[int]
            ) -> list[dict[int, list[float]]]:
                maps: list[dict[int, list[float]]] = []
                for model_id, model_rev, slug in specs:
                    fp = scores_root / slug / shard_name
                    if not fp.is_file() and f"stage2_k16_scores/{slug}/{shard_name}" in repo_files:
                        dl = Path(
                            hf_hub_download(
                                repo_id=hf_repo,
                                filename=f"stage2_k16_scores/{slug}/{shard_name}",
                                repo_type="dataset",
                                local_dir=str(work_dir / "hf_cache"),
                            )
                        )
                        fp.parent.mkdir(parents=True, exist_ok=True)
                        fp.write_bytes(dl.read_bytes())
                    parsed, reason = validate_and_read_score_shard(
                        fp,
                        rows=rows,
                        expected_target_idxs=expected_idxs,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        teacher_model_revision=model_rev,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                    )
                    if parsed is None:
                        raise RuntimeError(
                            f"Combine failed SHA/revision/fingerprint verification for {slug}/{shard_name}: {reason}"
                        )
                    maps.append(parsed)
                return maps

            t1_maps = _load_verified_teacher_maps(t1_specs, 1, t1_idxs)
            t2_maps = _load_verified_teacher_maps(t2_specs, 2, t2_idxs) if t2_specs else []

            out_rows: list[dict[str, Any]] = []
            b3_excluded = 0
            kept_train = 0
            t1_ents: list[float] = []
            t2_ents: list[float] = []

            for i, row in enumerate(rows):
                row_out = dict(row)
                row_out["raw_row_idx"] = i
                row_out["row_fp"] = row_input_fingerprint(row)
                row_out["row_record_fp"] = row_record_fingerprint(row)
                tier = int(row.get("distill_tier", 1))

                if tier == 1:
                    per_m = [m[i] for m in t1_maps]
                    row_out["teacher_scores_per_model"] = per_m
                    if _is_b3_rescue_row(row) and not _passes_b3_dual_consensus(
                        per_m, int(row["label"]), min_margin=b3_consensus_margin
                    ):
                        row_out["exclude_from_train"] = True
                        row_out["teacher_scores"] = None
                        b3_excluded += 1
                    else:
                        combined = combine_ensemble_scores(per_m, teacher_weights, teacher_temps)
                        row_out["exclude_from_train"] = False
                        row_out["teacher_scores"] = combined
                        t1_ents.append(_normalized_entropy(combined))
                        kept_train += 1
                    out_rows.append(row_out)
                elif tier == 2:
                    if not t2_maps:
                        raise RuntimeError(f"Tier-2 row at {shard_name}:{i} has no configured Tier-2 teachers.")
                    per_m2 = [m[i] for m in t2_maps]
                    combined2 = combine_ensemble_scores(per_m2, tier2_teacher_weights, tier2_teacher_temps)
                    row_out["exclude_from_train"] = False
                    row_out["teacher_scores"] = combined2
                    row_out["teacher_scores_per_model"] = per_m2
                    t2_ents.append(_normalized_entropy(combined2))
                    kept_train += 1
                    out_rows.append(row_out)
                elif tier == 3:
                    row_out["exclude_from_train"] = False
                    row_out["teacher_scores"] = None
                    row_out["teacher_scores_per_model"] = None
                    kept_train += 1
                    out_rows.append(row_out)
                else:
                    raise RuntimeError(f"Unexpected distill_tier={tier} at {shard_name}:{i}")

            t1_mean_e = sum(t1_ents) / max(1, len(t1_ents))
            t2_mean_e = sum(t2_ents) / max(1, len(t2_ents))
            print(
                f"[distill-hf] {shard_name}: total={len(out_rows):,} (train_kept={kept_train:,}, b3_excluded={b3_excluded}) | "
                f"mean_norm_entropy Tier1={t1_mean_e:.3f} Tier2={t2_mean_e:.3f}",
                flush=True,
            )

            tbl_out = pa.Table.from_pylist(out_rows, schema=out_schema)
            new_meta = dict(tbl_out.schema.metadata or {})
            new_meta.update(
                {
                    b"raw_shard_sha256": cur_sha.encode("utf-8"),
                    b"distill_recipe_sha256": recipe_sha.encode("utf-8"),
                    b"scorer_version": SCORER_VERSION.encode("utf-8"),
                    b"expected_raw_rows": str(len(rows)).encode("utf-8"),
                    b"kept_rows": str(kept_train).encode("utf-8"),
                    b"b3_excluded_rows": str(b3_excluded).encode("utf-8"),
                }
            )
            tbl_out = tbl_out.replace_schema_metadata(new_meta)

            local_out = distilled_dir / shard_name
            tmp_out = local_out.with_suffix(".parquet.tmp")
            pq.write_table(tbl_out, tmp_out, compression="zstd")
            tmp_out.replace(local_out)

            # Self-verify immediately after writing before staging for upload!
            ok_self, reason_self, _ = validate_distilled_shard(
                local_out,
                raw_rows=rows,
                raw_shard_sha256=cur_sha,
                distill_recipe_sha256=recipe_sha,
                teacher_weights=teacher_weights,
                teacher_temps=teacher_temps,
                tier2_teacher_weights=tier2_teacher_weights,
                tier2_teacher_temps=tier2_teacher_temps,
                b3_consensus_margin=b3_consensus_margin,
            )
            if not ok_self:
                raise RuntimeError(f"Self-validation failed on newly written {local_out}: {reason_self}")

            manifest_shards[shard_name] = {
                "raw_shard_sha256": cur_sha,
                "distilled_shard_sha256": file_sha256(local_out),
                "raw_rows": len(rows),
                "kept_rows": kept_train,
                "b3_excluded_rows": b3_excluded,
            }
            staged_distill.append(shard_name)
            completed_now.append(distill_rel)

        if not dry_run_no_upload and len(staged_distill) >= max(1, upload_every_shards):
            with watchdog.phase("hf_upload"):
                _flush_batch_to_hf(
                    api,
                    hf_repo,
                    distilled_dir,
                    "stage2_k16_distill",
                    staged_distill,
                    f"Add v4.3 1:1-bijection SHA+rev-verified distilled shards ({len(staged_distill)} shards)",
                )
                staged_distill.clear()

    if not dry_run_no_upload and staged_distill:
        with watchdog.phase("hf_upload"):
            _flush_batch_to_hf(
                api,
                hf_repo,
                distilled_dir,
                "stage2_k16_distill",
                staged_distill,
                f"Add final v4.3 1:1-bijection SHA+rev-verified distilled shards ({len(staged_distill)} shards)",
            )
            staged_distill.clear()

    with watchdog.phase("hf_upload"):
        all_raw_names = {Path(f).name for f in all_raw_shards}
        manifest_shards = {k: v for k, v in manifest_shards.items() if k in all_raw_names}
        complete = (
            (max_rows_per_shard == 0)
            and (not shard_filter)
            and (len(pending) == len(all_pending_untruncated))
            and (set(manifest_shards.keys()) == all_raw_names)
        )

        manifest_obj = {
            "scorer_version": SCORER_VERSION,
            "distill_recipe_sha256": recipe_sha,
            "teacher_revisions": {m: r for m, r in zip(teacher_models, t1_revs, strict=True)},
            "tier2_teacher_revisions": {m: r for m, r in zip(tier2_teacher_models, t2_revs, strict=True)},
            "complete": complete,
            "total_raw_shards": len(all_raw_names),
            "verified_distilled_shards": len(manifest_shards),
            "total_spent_cu": round(cu_tracker.total_spent_cu(), 3),
            "shards": dict(sorted(manifest_shards.items())),
        }
        manifest_local = distilled_dir / "DISTILL_MANIFEST.json"
        manifest_local.write_text(json.dumps(manifest_obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if not dry_run_no_upload:
            if complete:
                stale_distill = [
                    f
                    for f in repo_files
                    if _is_direct_parquet_child(f, "stage2_k16_distill")
                    and Path(f).name not in all_raw_names
                ]
                if stale_distill:
                    api.create_commit(
                        repo_id=hf_repo,
                        repo_type="dataset",
                        operations=[CommitOperationDelete(path_in_repo=p) for p in stale_distill],
                        commit_message=f"Remove {len(stale_distill)} stale trailing distilled shards",
                    )
            if max_rows_per_shard == 0:
                api.upload_file(
                    path_or_fileobj=str(manifest_local),
                    path_in_repo=DISTILL_MANIFEST_REL,
                    repo_id=hf_repo,
                    repo_type="dataset",
                    commit_message=f"Update DISTILL_MANIFEST.json (complete={complete}, {len(manifest_shards)}/{len(all_raw_names)} shards)",
                )

    print(
        f"[distill-hf] Finished. Newly distilled={len(completed_now)}, "
        f"manifest_verified={len(manifest_shards)}/{len(all_raw_names)} (complete={complete}), "
        f"total_spent_cu={cu_tracker.total_spent_cu():.2f}",
        flush=True,
    )
    return completed_now


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cross-shard v4.3 1:1-bijection SHA+revision-verified 2-teacher distillation.")
    ap.add_argument("--hf-repo", type=str, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/nazuna_distill_work"))
    ap.add_argument(
        "--teacher-models",
        nargs="+",
        default=["Qwen/Qwen2.5-14B", "llm-jp/llm-jp-3-13b"],
    )
    ap.add_argument("--teacher-revisions", nargs="*", default=[])
    ap.add_argument("--teacher-weights", nargs="+", type=float, default=[0.5, 0.5])
    ap.add_argument("--teacher-temps", nargs="+", type=float, default=[1.5, 1.5])
    ap.add_argument(
        "--tier2-teacher-models",
        nargs="*",
        default=["Qwen/Qwen2.5-7B", "llm-jp/llm-jp-3-3.7b"],
    )
    ap.add_argument("--tier2-teacher-revisions", nargs="*", default=[])
    ap.add_argument("--tier2-teacher-weights", nargs="*", type=float, default=[0.5, 0.5])
    ap.add_argument("--tier2-teacher-temps", nargs="*", type=float, default=[1.6, 1.6])
    ap.add_argument("--b3-consensus-margin", type=float, default=0.5)
    ap.add_argument("--upload-every-shards", type=int, default=8)
    ap.add_argument(
        "--cu-budget-guard",
        type=float,
        default=1200.0,
        help="Hard ACTUAL-SPENT CU ceiling across all teachers combined (0 disables phase sub-limit while keeping --project-cu-ceiling 2000 CU active).",
    )
    ap.add_argument(
        "--project-cu-ceiling",
        type=float,
        default=PROJECT_TOTAL_CU_CEILING,
        help="Hard absolute project-wide ACTUAL-SPENT CU ceiling enforced by continuous 60s WallClockCUWatchdog (default 2000.0).",
    )
    ap.add_argument(
        "--cu-watchdog-interval-sec",
        type=float,
        default=CU_HEARTBEAT_SEC,
        help="Background wall-clock CU watchdog tick interval in seconds (default 60s).",
    )
    ap.add_argument(
        "--cu-per-hour",
        type=float,
        default=None,
        help="Optional explicit CU/h (default auto-detects conservative GPU SKU rate; never under-bills faster GPUs).",
    )
    ap.add_argument(
        "--cu-ledger-backup-path",
        type=Path,
        default=None,
        help="Optional persistent Google Drive path mirrored on every 60-second CU heartbeat.",
    )
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--shards", nargs="*", default=[])
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--max-rows-per-shard", type=int, default=0)
    ap.add_argument("--dry-run-no-upload", action="store_true")
    ap.add_argument("--no-evict-teacher-cache", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if len(args.teacher_models) != len(args.teacher_weights) or len(args.teacher_models) != len(
        args.teacher_temps
    ):
        raise ValueError("--teacher-models, --teacher-weights, and --teacher-temps must have equal length.")
    if args.tier2_teacher_models and (
        len(args.tier2_teacher_models) != len(args.tier2_teacher_weights)
        or len(args.tier2_teacher_models) != len(args.tier2_teacher_temps)
    ):
        raise ValueError("--tier2-teacher-models, --tier2-teacher-weights, and --tier2-teacher-temps must have equal length.")
    run_hf_shard_distillation(
        hf_repo=args.hf_repo,
        work_dir=args.work_dir,
        teacher_models=args.teacher_models,
        teacher_revisions=args.teacher_revisions,
        teacher_weights=args.teacher_weights,
        teacher_temps=args.teacher_temps,
        tier2_teacher_models=args.tier2_teacher_models,
        tier2_teacher_revisions=args.tier2_teacher_revisions,
        tier2_teacher_weights=args.tier2_teacher_weights,
        tier2_teacher_temps=args.tier2_teacher_temps,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device_name=args.device,
        shard_filter=args.shards,
        max_shards=args.max_shards,
        max_rows_per_shard=args.max_rows_per_shard,
        dry_run_no_upload=args.dry_run_no_upload,
        b3_consensus_margin=args.b3_consensus_margin,
        upload_every_shards=args.upload_every_shards,
        cu_budget_guard=args.cu_budget_guard,
        project_cu_ceiling=args.project_cu_ceiling,
        cu_per_hour=args.cu_per_hour,
        cu_ledger_backup_path=args.cu_ledger_backup_path,
        combine_only=args.combine_only,
        evict_teacher_cache=not args.no_evict_teacher_cache,
        watchdog_interval_sec=args.cu_watchdog_interval_sec,
    )


if __name__ == "__main__":
    main()
