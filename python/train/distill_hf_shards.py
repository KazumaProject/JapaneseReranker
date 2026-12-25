"""Cross-shard Tiered LCP-Exact 2-Teacher Distillation over HF Parquet Shards (Design v4.2).

Key v4.2 guarantees (hardened across Rounds #1-#4 adversarial reviews):
  1. **100% Native-Japanese 2-Teacher Calibration**:
       - Tier-1 (distill_tier==1): Qwen/Qwen2.5-14B (0.5) + llm-jp/llm-jp-3-13b (0.5), T=1.5
       - Tier-2 (distill_tier==2): Qwen/Qwen2.5-7B (0.5) + llm-jp/llm-jp-3-3.7b (0.5), T=1.6
       - Tier-3 (distill_tier==3, style_orthography): 0 CU (teacher_scores=None, masked in Stage 2)
  2. **Global Cumulative CU Budget Enforcement Across ALL 4 Teachers + Restarts**:
       - Persists actual elapsed CU per teacher + session overhead in ``stage2_k16_scores/cu_ledger.json``
         (merging remote + local via ``max()`` per key; raising on corrupted ledger JSON).
       - Projects remaining CU across ALL un-distilled shards in ``stage2_k16_raw/`` (even when
         ``--max-shards`` is set) and ALWAYS flushes scored shards + ``cu_ledger.json`` in ``finally:``
         before propagating any budget breach or error.
  3. **Cryptographic Input SHA-256 & Per-Row Candidate-Order Fingerprinting**:
       - Every score shard & distilled shard embeds ``raw_shard_sha256``, ``distill_recipe_sha256``,
         ``scorer_version``, ``expected_raw_rows``/``kept_rows``, and per-row ``row_fp``.
       - Explicit PyArrow output schema prevents ``pa.null()``/0-column crashes on all-Tier-3 or
         all-B3-dropped shards.
       - On resume, ``validate_distilled_shard`` recomputes ``row_input_fingerprint`` from actual
         distilled row fields and verifies ``kept_rows`` & Tier-1/2/3 invariants.
  4. **Non-Clobbering Completeness Manifest (``stage2_k16_distill/DISTILL_MANIFEST.json``)** &
     automatic HF hub cache eviction between teacher passes (~77 GB disk protection on Colab).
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
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import CommitOperationDelete, HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.precompute_teacher import score_candidates_lcp_prefix_shared
from python.utils.device import get_default_dtype, select_device

SCORER_VERSION = "lcp_v4_2"
DISTILL_MANIFEST_REL = "stage2_k16_distill/DISTILL_MANIFEST.json"
CU_LEDGER_REL = "stage2_k16_scores/cu_ledger.json"

_DEFAULT_TIER_ROWS_PER_SEC: dict[int, float] = {
    1: 12.0,
    2: 28.0,
}


def teacher_slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()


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


def compute_distill_recipe_sha256(
    *,
    teacher_models: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    tier2_teacher_models: Sequence[str],
    tier2_teacher_weights: Sequence[float],
    tier2_teacher_temps: Sequence[float],
    b3_consensus_margin: float,
    max_seq_len: int,
) -> str:
    payload = json.dumps(
        {
            "scorer_version": SCORER_VERSION,
            "tier1_models": list(teacher_models),
            "tier1_weights": [float(x) for x in teacher_weights],
            "tier1_temps": [float(x) for x in teacher_temps],
            "tier2_models": list(tier2_teacher_models),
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
    """Build explicit PyArrow schema preventing pa.null() or 0-column inference on Tier-3/empty shards."""
    drop = {"row_fp", "teacher_scores", "teacher_scores_per_model"}
    fields: list[pa.Field] = []
    for f in raw_schema:
        if f.name in drop:
            continue
        if f.name == "style_alt_indices" and pa.types.is_null(f.type):
            fields.append(pa.field("style_alt_indices", pa.list_(pa.int64()), nullable=True))
        else:
            fields.append(f)
    fields.append(pa.field("row_fp", pa.int64(), nullable=False))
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
    tier_id: int,
    max_seq_len: int,
) -> tuple[dict[int, list[float]] | None, str | None]:
    """Validate score shard metadata + per-row candidate-order fingerprint."""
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


def validate_distilled_shard(
    distill_path: Path,
    *,
    raw_rows: Sequence[Mapping[str, Any]],
    raw_shard_sha256: str,
    distill_recipe_sha256: str,
) -> tuple[bool, str | None, int]:
    """Verify distilled shard metadata, kept_rows, recomputed row_fp, and Tier-1/2/3 score invariants."""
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

    required = {"row_fp", "distill_tier", "style", "left", "right", "reading", "candidates", "teacher_scores"}
    if not required.issubset(set(pf.schema_arrow.names)):
        return False, "missing_required_columns", 0

    try:
        tbl = pq.read_table(distill_path, columns=sorted(required))
    except Exception as exc:
        return False, f"parquet_body_read_error:{exc}", 0

    n_rows = tbl.num_rows
    if meta.get("kept_rows") != str(n_rows):
        return False, f"kept_rows_mismatch(meta={meta.get('kept_rows')} vs actual={n_rows})", 0

    raw_fps = {row_input_fingerprint(r) for r in raw_rows}
    rows_d = tbl.to_pylist()
    for i, r in enumerate(rows_d):
        cands = r.get("candidates")
        if not isinstance(cands, list) or not cands:
            return False, f"invalid_candidates_at_{i}", 0
        fp_col = r.get("row_fp")
        if fp_col is None or isinstance(fp_col, bool):
            return False, f"invalid_row_fp_at_{i}", 0
        try:
            recomputed = row_input_fingerprint(r)
        except Exception as exc:
            return False, f"fingerprint_error_at_{i}:{exc}", 0
        if int(fp_col) != recomputed:
            return False, f"recomputed_row_fp_mismatch_at_{i}", 0
        if recomputed not in raw_fps:
            return False, f"row_fp_not_in_current_raw_shard_at_{i}", 0

        tier_val = r.get("distill_tier")
        if tier_val is None or isinstance(tier_val, bool):
            return False, f"invalid_distill_tier_at_{i}", 0
        t = int(tier_val)
        ts = r.get("teacher_scores")
        if t in (1, 2):
            ok_sc, _ = _is_valid_finite_score_list(ts, len(cands))
            if not ok_sc:
                return False, f"invalid_teacher_scores_for_tier_{t}_at_{i}", 0
        elif t == 3:
            if ts is not None:
                return False, f"tier3_must_have_null_teacher_scores_at_{i}", 0
        else:
            return False, f"unexpected_tier_{t}_at_{i}", 0
    return True, None, n_rows


class GlobalDistillCUBudgetTracker:
    """Enforces a SINGLE global cumulative CU ceiling across ALL 4 teachers + session overhead + restarts."""

    def __init__(
        self,
        *,
        total_budget_cu: float,
        cu_per_hour: float,
        teacher_plan: Sequence[tuple[int, str, int]],  # (tier_id, slug, remaining_rows across ALL raw shards)
        ledger_path: Path,
        remote_ledger_data: Mapping[str, Any] | None = None,
    ) -> None:
        self.total_budget_cu = float(total_budget_cu)
        self.cu_per_hour = float(cu_per_hour)
        self.ledger_path = ledger_path
        self.tier_by_slug: dict[str, int] = {slug: tid for tid, slug, _ in teacher_plan}
        self.remaining_rows: dict[str, int] = {slug: int(rem) for _, slug, rem in teacher_plan}
        self.spent_cu_by_slug: dict[str, float] = {}
        self.measured_rate_by_slug: dict[str, float] = {}
        self._load_and_merge_ledgers(remote_ledger_data)

    def _merge_ledger_dict(self, data: Mapping[str, Any], *, source: str) -> None:
        if not isinstance(data, Mapping):
            raise ValueError(f"Corrupted distillation CU ledger ({source}): root must be JSON object.")
        for slug, val in (data.get("spent_cu_by_slug") or {}).items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) < 0.0:
                raise ValueError(f"Corrupted spent_cu_by_slug[{slug!r}] in {source}: {val!r}")
            s = str(slug)
            self.spent_cu_by_slug[s] = max(self.spent_cu_by_slug.get(s, 0.0), float(val))
        for slug, val in (data.get("measured_rate_by_slug") or {}).items():
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"Corrupted measured_rate_by_slug[{slug!r}] in {source}: {val!r}")
            if float(val) > 0.0:
                s = str(slug)
                prev = self.measured_rate_by_slug.get(s)
                self.measured_rate_by_slug[s] = float(val) if prev is None else min(prev, float(val))

    def _load_and_merge_ledgers(self, remote_ledger_data: Mapping[str, Any] | None) -> None:
        if remote_ledger_data is not None:
            self._merge_ledger_dict(remote_ledger_data, source="hf_remote")
        if self.ledger_path.is_file():
            raw = self.ledger_path.read_text(encoding="utf-8")
            try:
                local_data = json.loads(raw)
            except Exception as exc:
                raise ValueError(
                    f"Corrupted local distillation CU ledger {self.ledger_path}; refusing to reset CU to 0: {exc}"
                ) from exc
            self._merge_ledger_dict(local_data, source=str(self.ledger_path))

    def save_ledger(self) -> None:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "total_budget_cu": self.total_budget_cu,
            "cu_per_hour": self.cu_per_hour,
            "spent_cu_total": round(self.total_spent_cu(), 4),
            "spent_cu_by_slug": {k: round(v, 4) for k, v in sorted(self.spent_cu_by_slug.items())},
            "measured_rate_by_slug": {k: round(v, 4) for k, v in sorted(self.measured_rate_by_slug.items())},
            "remaining_rows_by_slug": dict(sorted(self.remaining_rows.items())),
        }
        tmp = self.ledger_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.ledger_path)

    def total_spent_cu(self) -> float:
        return sum(self.spent_cu_by_slug.values())

    def record_overhead(self, elapsed_sec: float) -> None:
        if elapsed_sec <= 0.0:
            return
        cu = (elapsed_sec / 3600.0) * self.cu_per_hour
        self.spent_cu_by_slug["session_overhead"] = self.spent_cu_by_slug.get("session_overhead", 0.0) + cu
        self.save_ledger()

    def _estimate_rate_for_slug(self, slug: str) -> float:
        if slug in self.measured_rate_by_slug and self.measured_rate_by_slug[slug] > 0.0:
            return self.measured_rate_by_slug[slug]
        tier = self.tier_by_slug[slug]
        same_tier = [
            r for s, r in self.measured_rate_by_slug.items() if self.tier_by_slug.get(s) == tier and r > 0.0
        ]
        if same_tier:
            return min(same_tier) * 0.95
        if tier == 2:
            t1_rates = [
                r for s, r in self.measured_rate_by_slug.items() if self.tier_by_slug.get(s) == 1 and r > 0.0
            ]
            if t1_rates:
                return min(t1_rates) * 1.8
        return _DEFAULT_TIER_ROWS_PER_SEC.get(tier, 12.0)

    def record_shard_and_check(
        self,
        *,
        slug: str,
        rows_scored: int,
        elapsed_sec: float,
    ) -> dict[str, float]:
        """Record actual CU spent on one shard and enforce the GLOBAL 4-teacher CU ceiling."""
        shard_cu = (max(elapsed_sec, 0.0) / 3600.0) * self.cu_per_hour
        self.spent_cu_by_slug[slug] = self.spent_cu_by_slug.get(slug, 0.0) + shard_cu
        self.remaining_rows[slug] = max(0, self.remaining_rows.get(slug, 0) - int(rows_scored))
        if rows_scored > 0 and elapsed_sec > 0.0:
            rate = rows_scored / elapsed_sec
            prev = self.measured_rate_by_slug.get(slug)
            self.measured_rate_by_slug[slug] = rate if prev is None else (0.7 * prev + 0.3 * rate)

        self.save_ledger()
        return self.check_budget(active_slug=slug)

    def check_budget(self, *, active_slug: str | None = None) -> dict[str, float]:
        spent_total = self.total_spent_cu()
        rem_active = 0.0
        rem_others = 0.0
        for slug, rem_rows in self.remaining_rows.items():
            if rem_rows <= 0:
                continue
            rate = max(self._estimate_rate_for_slug(slug), 1e-6)
            est_cu = (rem_rows / rate / 3600.0) * self.cu_per_hour
            if slug == active_slug:
                rem_active += est_cu
            else:
                rem_others += est_cu

        projected_total = spent_total + rem_active + rem_others
        summary = {
            "spent_total_cu": round(spent_total, 2),
            "remaining_active_cu": round(rem_active, 2),
            "remaining_other_teachers_cu": round(rem_others, 2),
            "projected_total_all_teachers_cu": round(projected_total, 2),
            "budget_limit_cu": round(self.total_budget_cu, 2),
        }
        print(
            f"[cu-budget] ALL-TEACHERS: spent={summary['spent_total_cu']:.1f} + "
            f"cur_rem={summary['remaining_active_cu']:.1f} + "
            f"other_teachers_rem={summary['remaining_other_teachers_cu']:.1f} = "
            f"projected_total={summary['projected_total_all_teachers_cu']:.1f} CU / "
            f"limit={summary['budget_limit_cu']:.1f} CU",
            flush=True,
        )
        if self.total_budget_cu > 0.0:
            if spent_total > self.total_budget_cu:
                raise RuntimeError(
                    f"GLOBAL distillation CU budget exceeded (actual spent {spent_total:.1f} CU > "
                    f"limit {self.total_budget_cu:.1f} CU across all 4 teachers). Aborting cleanly."
                )
            if projected_total > self.total_budget_cu:
                raise RuntimeError(
                    f"GLOBAL distillation CU budget guard tripped across ALL teachers: "
                    f"spent={spent_total:.1f} + cur_rem={rem_active:.1f} + other_rem={rem_others:.1f} = "
                    f"projected {projected_total:.1f} CU > limit {self.total_budget_cu:.1f} CU. "
                    f"Check batch_size/FlashAttention-2 before continuing."
                )
        return summary


def _evict_hf_model_cache(model_id: str) -> None:
    """Evict a finished teacher's HF hub cache directory to avoid filling Colab disk (~77GB across 4 models)."""
    cache_root = Path(os.environ.get("HF_HUB_CACHE") or (Path.home() / ".cache" / "huggingface" / "hub"))
    folder_name = "models--" + model_id.replace("/", "--")
    target = cache_root / folder_name
    if target.is_dir():
        shutil.rmtree(target, ignore_errors=True)
        print(f"[distill-hf] Evicted finished teacher cache: {target}", flush=True)


def _load_teacher(model_id: str, device: torch.device, dtype: torch.dtype) -> tuple[Any, Any]:
    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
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


def _unload_teacher(model: Any, tokenizer: Any, device: torch.device) -> None:
    del model, tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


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
) -> tuple[dict[int, list[float]], float, float]:
    """Score selected row indices with LCP-Exact Prefix-Shared scoring; returns (scores, rows_per_sec, elapsed_sec)."""
    if not row_indices:
        return {}, 0.0, 0.0
    t0 = time.monotonic()
    n = len(row_indices)
    out: dict[int, list[float]] = {}
    super_size = max(batch_size * 16, 128)
    done = 0

    for s_start in range(0, n, super_size):
        sub_idxs = list(row_indices[s_start : s_start + super_size])
        sub_idxs.sort(
            key=lambda i: (
                len(rows[i].get("left", "")),
                len(rows[i].get("right", "")) + max((len(c) for c in rows[i].get("candidates", [])), default=0),
            )
        )
        for b_off in range(0, len(sub_idxs), batch_size):
            b_idxs = sub_idxs[b_off : b_off + batch_size]
            batch_recs = [rows[i] for i in b_idxs]
            batch_scores = score_candidates_lcp_prefix_shared(
                model,
                tokenizer,
                batch_recs,
                device=device,
                dtype=dtype,
                max_seq_len=max_seq_len,
                max_suffix_batch=max(batch_size * 16, 128),
            )
            for idx, sc in zip(b_idxs, batch_scores, strict=True):
                if len(sc) != len(rows[idx].get("candidates") or []):
                    raise RuntimeError(f"Candidate score length mismatch for {model_label} at row {idx}")
                if not all(math.isfinite(x) for x in sc):
                    raise RuntimeError(f"Non-finite teacher score for {model_label} at row {idx}: {sc}")
                out[idx] = sc
            done += len(b_idxs)
            if (done // max(batch_size, 1)) % 100 == 0 or done >= n:
                elapsed = max(time.monotonic() - t0, 1e-6)
                rate = done / elapsed
                eta_min = (n - done) / max(rate, 1e-6) / 60.0
                print(
                    f"[distill] {model_label}: {done:,}/{n:,} ({100.0 * done / n:.1f}%) | "
                    f"{rate:.1f} rows/s | ETA {eta_min:.1f} min",
                    flush=True,
                )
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


def run_hf_shard_distillation(
    *,
    hf_repo: str,
    work_dir: Path,
    teacher_models: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    tier2_teacher_models: Sequence[str] = ("Qwen/Qwen2.5-7B", "llm-jp/llm-jp-3-3.7b"),
    tier2_teacher_weights: Sequence[float] = (0.5, 0.5),
    tier2_teacher_temps: Sequence[float] = (1.6, 1.6),
    batch_size: int = 16,
    max_seq_len: int = 192,
    device_name: str | None = None,
    shard_filter: Sequence[str] = (),
    max_shards: int = 0,
    max_rows_per_shard: int = 0,
    dry_run_no_upload: bool = False,
    b3_consensus_margin: float = 0.5,
    upload_every_shards: int = 8,
    cu_budget_guard: float = 0.0,
    cu_per_hour: float = 15.0,
    combine_only: bool = False,
    evict_teacher_cache: bool = True,
) -> list[str]:
    """Run crash-proof, SHA-verified cross-shard 2-teacher distillation over HF stage2_k16_raw/*.parquet."""
    t_session_start = time.monotonic()
    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
    all_raw_shards = sorted(f for f in repo_files if _is_direct_parquet_child(f, "stage2_k16_raw"))
    if not all_raw_shards:
        raise FileNotFoundError(f"No stage2_k16_raw/*.parquet files found in HF dataset {hf_repo}")

    raw_shards = list(all_raw_shards)
    if shard_filter:
        allowed = set(shard_filter)
        raw_shards = [f for f in raw_shards if Path(f).name in allowed or f in allowed]

    recipe_sha = compute_distill_recipe_sha256(
        teacher_models=teacher_models,
        teacher_weights=teacher_weights,
        teacher_temps=teacher_temps,
        tier2_teacher_models=tier2_teacher_models,
        tier2_teacher_weights=tier2_teacher_weights,
        tier2_teacher_temps=tier2_teacher_temps,
        b3_consensus_margin=b3_consensus_margin,
        max_seq_len=max_seq_len,
    )

    work_dir.mkdir(parents=True, exist_ok=True)
    scores_root = work_dir / "scores"
    scores_root.mkdir(parents=True, exist_ok=True)
    distilled_dir = work_dir / "distilled"
    distilled_dir.mkdir(parents=True, exist_ok=True)

    # Load any existing valid HF manifest entries so partial runs NEVER clobber verified entries!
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

    for raw_rel in raw_shards:
        shard_name = Path(raw_rel).name
        local_raw = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=raw_rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_cache"),
            )
        )
        local_raw_paths[raw_rel] = local_raw
        cur_sha = file_sha256(local_raw)
        raw_shas[raw_rel] = cur_sha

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
            )
            if ok:
                verified_existing_manifest[shard_name] = {
                    "raw_shard_sha256": cur_sha,
                    "distilled_shard_sha256": file_sha256(dl_distill),
                    "raw_rows": len(raw_rows),
                    "kept_rows": kept_cnt,
                }
                print(f"[distill-hf] VERIFIED existing distilled shard: {distill_rel} (sha={cur_sha[:12]})", flush=True)
                continue
            print(
                f"[distill-hf] INVALIDATING stale distilled shard {distill_rel}: {reason} -> will re-distill",
                flush=True,
            )

        all_pending_untruncated.append(raw_rel)

    # Evict every pending/invalidated shard from existing_hf_manifest_shards so partial runs
    # can NEVER mark stale un-re-distilled shards as complete=True!
    for raw_rel in all_pending_untruncated:
        existing_hf_manifest_shards.pop(Path(raw_rel).name, None)

    pending = (
        all_pending_untruncated[:max_shards]
        if max_shards > 0
        else list(all_pending_untruncated)
    )

    teacher_specs: list[tuple[int, str, str]] = [
        (1, m, f"t1_{teacher_slug(m)}") for m in teacher_models
    ] + [
        (2, m, f"t2_{teacher_slug(m)}") for m in tier2_teacher_models
    ]

    need_by_slug: dict[str, list[tuple[str, list[int]]]] = {slug: [] for _, _, slug in teacher_specs}
    # Count remaining rows across ALL un-distilled raw shards (NOT just pending[:max_shards]!)
    # so MAX_SHARDS_PER_RUN cannot defeat the global 4-teacher CU projection guard!
    remaining_rows_all_by_slug: dict[str, int] = {slug: 0 for _, _, slug in teacher_specs}
    pending_set = set(pending)

    for raw_rel in all_pending_untruncated:
        shard_name = Path(raw_rel).name
        cur_sha = raw_shas[raw_rel]
        rows = _load_shard_rows(raw_rel)
        row_fps_all = {i: row_input_fingerprint(r) for i, r in enumerate(rows)}
        t1_idxs = [i for i, r in enumerate(rows) if int(r.get("distill_tier", 1)) == 1]
        t2_idxs = [i for i, r in enumerate(rows) if int(r.get("distill_tier", 1)) == 2]
        tier_idx_map = {1: t1_idxs, 2: t2_idxs}
        in_current_batch = raw_rel in pending_set

        for tier_id, model_id, slug in teacher_specs:
            target_idxs = tier_idx_map[tier_id]
            local_slug_dir = scores_root / slug
            local_slug_dir.mkdir(parents=True, exist_ok=True)
            local_fp = local_slug_dir / shard_name
            remote_rel = f"stage2_k16_scores/{slug}/{shard_name}"

            if in_current_batch:
                if local_fp.is_file():
                    cached, reason = validate_and_read_score_shard(
                        local_fp,
                        rows=rows,
                        expected_target_idxs=target_idxs,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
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
                        rows=rows,
                        expected_target_idxs=target_idxs,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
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
                        row_fps_all,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                        expected_row_count=len(rows),
                    )
            else:
                # Future shards beyond max_shards: conservatively include in global CU projection
                # whenever the distilled shard is pending (even if a stale score file exists on HF)
                if target_idxs:
                    remaining_rows_all_by_slug[slug] += len(target_idxs)

    # Always download HF remote CU ledger and merge with local via max() per slug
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
        cu_per_hour=cu_per_hour,
        teacher_plan=[(tid, slug, remaining_rows_all_by_slug[slug]) for tid, _, slug in teacher_specs],
        ledger_path=ledger_local,
        remote_ledger_data=remote_ledger_data,
    )
    cu_tracker.record_overhead(time.monotonic() - t_session_start)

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
        device = select_device(device_name)
        dtype = torch.bfloat16 if device.type in ("cuda", "mps") else get_default_dtype(device)

        for tier_id, model_id, slug in teacher_specs:
            need_shards = need_by_slug[slug]
            if not need_shards:
                print(
                    f"[distill-hf] Tier-{tier_id} teacher {model_id}: all {len(pending)} pending shards verified cached.",
                    flush=True,
                )
                continue

            cu_tracker.check_budget(active_slug=slug)

            local_slug_dir = scores_root / slug
            repo_slug_dir = f"stage2_k16_scores/{slug}"
            print(
                f"[distill-hf] === Tier-{tier_id} Teacher {model_id} ({slug}) "
                f"across {len(need_shards)} shards (global remaining={remaining_rows_all_by_slug[slug]:,} rows) on {device} ({dtype}) ===",
                flush=True,
            )
            t_load = time.monotonic()
            model, tokenizer = _load_teacher(model_id, device, dtype)
            cu_tracker.record_overhead(time.monotonic() - t_load)

            staged_uploads: list[str] = []
            teacher_succeeded = False
            try:
                for raw_rel, target_idxs in need_shards:
                    shard_name = Path(raw_rel).name
                    cur_sha = raw_shas[raw_rel]
                    rows = _load_shard_rows(raw_rel)
                    row_fps = {i: row_input_fingerprint(rows[i]) for i in target_idxs}
                    scored, _rate, elapsed_s = _score_rows_with_loaded_teacher(
                        model,
                        tokenizer,
                        rows,
                        target_idxs,
                        model_label=f"{model_id} [{shard_name}]",
                        device=device,
                        dtype=dtype,
                        batch_size=batch_size,
                        max_seq_len=max_seq_len,
                    )
                    _write_score_shard(
                        local_slug_dir / shard_name,
                        scored,
                        row_fps,
                        raw_shard_sha256=cur_sha,
                        teacher_model_id=model_id,
                        tier_id=tier_id,
                        max_seq_len=max_seq_len,
                        expected_row_count=len(rows),
                    )
                    staged_uploads.append(shard_name)

                    # Check global CU budget (finally will flush staged_uploads + ledger even if tripped!)
                    cu_tracker.record_shard_and_check(
                        slug=slug,
                        rows_scored=len(target_idxs),
                        elapsed_sec=elapsed_s,
                    )

                    if not dry_run_no_upload and len(staged_uploads) >= max(1, upload_every_shards):
                        t_up = time.monotonic()
                        _flush_batch_to_hf(
                            api,
                            hf_repo,
                            local_slug_dir,
                            repo_slug_dir,
                            staged_uploads,
                            f"Persist {slug} v4.2 SHA-verified scores ({len(staged_uploads)} shards)",
                        )
                        for sname in staged_uploads:
                            repo_files.add(f"{repo_slug_dir}/{sname}")
                        staged_uploads.clear()
                        cu_tracker.record_overhead(time.monotonic() - t_up)
                        _upload_cu_ledger(f"Update distillation CU ledger after {slug}")
                teacher_succeeded = True
            finally:
                # Always persist any paid scored shards & CU ledger before propagating errors/budget trips!
                if not dry_run_no_upload and staged_uploads:
                    try:
                        _flush_batch_to_hf(
                            api,
                            hf_repo,
                            local_slug_dir,
                            repo_slug_dir,
                            staged_uploads,
                            f"Persist {slug} v4.2 SHA-verified scores ({len(staged_uploads)} shards, flush-on-exit)",
                        )
                        for sname in staged_uploads:
                            repo_files.add(f"{repo_slug_dir}/{sname}")
                        staged_uploads.clear()
                    except Exception as flush_exc:
                        print(f"[distill-hf] WARNING: failed to flush scores on exit: {flush_exc}", flush=True)
                try:
                    _upload_cu_ledger(f"Flush distillation CU ledger for {slug}")
                except Exception as led_exc:
                    print(f"[distill-hf] WARNING: failed to flush CU ledger on exit: {led_exc}", flush=True)
                _unload_teacher(model, tokenizer, device)
                if teacher_succeeded and evict_teacher_cache:
                    _evict_hf_model_cache(model_id)

    # Pass 3: Fast CPU combine with explicit PyArrow schema + strict per-row SHA/fingerprint verification
    t1_specs = [(m, f"t1_{teacher_slug(m)}") for m in teacher_models]
    t2_specs = [(m, f"t2_{teacher_slug(m)}") for m in tier2_teacher_models]

    completed_now: list[str] = []
    staged_distill: list[str] = []
    manifest_shards = dict(existing_hf_manifest_shards)
    manifest_shards.update(verified_existing_manifest)

    for raw_rel in pending:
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
            specs: Sequence[tuple[str, str]], tier_id: int, expected_idxs: Sequence[int]
        ) -> list[dict[int, list[float]]]:
            maps: list[dict[int, list[float]]] = []
            for model_id, slug in specs:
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
                    tier_id=tier_id,
                    max_seq_len=max_seq_len,
                )
                if parsed is None:
                    raise RuntimeError(
                        f"Combine failed SHA/fingerprint verification for {slug}/{shard_name}: {reason}"
                    )
                maps.append(parsed)
            return maps

        t1_maps = _load_verified_teacher_maps(t1_specs, 1, t1_idxs)
        t2_maps = _load_verified_teacher_maps(t2_specs, 2, t2_idxs) if t2_specs else []

        kept_rows: list[dict[str, Any]] = []
        b3_dropped = 0
        t1_ents: list[float] = []
        t2_ents: list[float] = []

        for i, row in enumerate(rows):
            row_out = dict(row)
            row_out["row_fp"] = row_input_fingerprint(row)
            tier = int(row.get("distill_tier", 1))
            if tier == 1:
                per_m = [m[i] for m in t1_maps]
                if (
                    row.get("pillar") == "zero_ctx_short_k16"
                    and not row.get("left")
                    and not row.get("right")
                    and int(row.get("label", 0)) >= 1
                ):
                    if not _passes_b3_dual_consensus(per_m, int(row["label"]), min_margin=b3_consensus_margin):
                        b3_dropped += 1
                        continue
                combined = combine_ensemble_scores(per_m, teacher_weights, teacher_temps)
                row_out["teacher_scores"] = combined
                row_out["teacher_scores_per_model"] = per_m
                t1_ents.append(_normalized_entropy(combined))
                kept_rows.append(row_out)
            elif tier == 2:
                if not t2_maps:
                    raise RuntimeError(f"Tier-2 row at {shard_name}:{i} has no configured Tier-2 teachers.")
                per_m2 = [m[i] for m in t2_maps]
                combined2 = combine_ensemble_scores(per_m2, tier2_teacher_weights, tier2_teacher_temps)
                row_out["teacher_scores"] = combined2
                row_out["teacher_scores_per_model"] = per_m2
                t2_ents.append(_normalized_entropy(combined2))
                kept_rows.append(row_out)
            elif tier == 3:
                row_out["teacher_scores"] = None
                row_out["teacher_scores_per_model"] = None
                kept_rows.append(row_out)
            else:
                raise RuntimeError(f"Unexpected distill_tier={tier} at {shard_name}:{i}")

        t1_mean_e = sum(t1_ents) / max(1, len(t1_ents))
        t2_mean_e = sum(t2_ents) / max(1, len(t2_ents))
        print(
            f"[distill-hf] {shard_name}: kept={len(kept_rows):,}/{len(rows):,} (b3_consensus_dropped={b3_dropped}) | "
            f"mean_norm_entropy Tier1={t1_mean_e:.3f} Tier2={t2_mean_e:.3f}",
            flush=True,
        )

        # Explicit schema guarantees zero pa.null() or 0-column crashes on all-Tier-3 or empty shards
        tbl_out = pa.Table.from_pylist(kept_rows, schema=out_schema)
        new_meta = dict(tbl_out.schema.metadata or {})
        new_meta.update(
            {
                b"raw_shard_sha256": cur_sha.encode("utf-8"),
                b"distill_recipe_sha256": recipe_sha.encode("utf-8"),
                b"scorer_version": SCORER_VERSION.encode("utf-8"),
                b"expected_raw_rows": str(len(rows)).encode("utf-8"),
                b"kept_rows": str(len(kept_rows)).encode("utf-8"),
            }
        )
        tbl_out = tbl_out.replace_schema_metadata(new_meta)

        local_out = distilled_dir / shard_name
        tmp_out = local_out.with_suffix(".parquet.tmp")
        pq.write_table(tbl_out, tmp_out, compression="zstd")
        tmp_out.replace(local_out)

        manifest_shards[shard_name] = {
            "raw_shard_sha256": cur_sha,
            "distilled_shard_sha256": file_sha256(local_out),
            "raw_rows": len(rows),
            "kept_rows": len(kept_rows),
        }
        staged_distill.append(shard_name)
        completed_now.append(distill_rel)

        if not dry_run_no_upload and len(staged_distill) >= max(1, upload_every_shards):
            _flush_batch_to_hf(
                api,
                hf_repo,
                distilled_dir,
                "stage2_k16_distill",
                staged_distill,
                f"Add v4.2 SHA-verified 2-teacher distilled shards ({len(staged_distill)} shards)",
            )
            staged_distill.clear()

    if not dry_run_no_upload and staged_distill:
        _flush_batch_to_hf(
            api,
            hf_repo,
            distilled_dir,
            "stage2_k16_distill",
            staged_distill,
            f"Add final v4.2 SHA-verified 2-teacher distilled shards ({len(staged_distill)} shards)",
        )
        staged_distill.clear()

    all_raw_names = {Path(f).name for f in all_raw_shards}
    # Prune any manifest keys not in current stage2_k16_raw/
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
    ap = argparse.ArgumentParser(description="Cross-shard v4.2 SHA-verified 2-teacher tiered LCP-exact distillation.")
    ap.add_argument("--hf-repo", type=str, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/nazuna_distill_work"))
    ap.add_argument(
        "--teacher-models",
        nargs="+",
        default=["Qwen/Qwen2.5-14B", "llm-jp/llm-jp-3-13b"],
    )
    ap.add_argument("--teacher-weights", nargs="+", type=float, default=[0.5, 0.5])
    ap.add_argument("--teacher-temps", nargs="+", type=float, default=[1.5, 1.5])
    ap.add_argument(
        "--tier2-teacher-models",
        nargs="*",
        default=["Qwen/Qwen2.5-7B", "llm-jp/llm-jp-3-3.7b"],
    )
    ap.add_argument("--tier2-teacher-weights", nargs="*", type=float, default=[0.5, 0.5])
    ap.add_argument("--tier2-teacher-temps", nargs="*", type=float, default=[1.6, 1.6])
    ap.add_argument("--b3-consensus-margin", type=float, default=0.5)
    ap.add_argument("--upload-every-shards", type=int, default=8)
    ap.add_argument(
        "--cu-budget-guard",
        type=float,
        default=950.0,
        help="Global cumulative CU ceiling across ALL 4 teachers combined (0 disables).",
    )
    ap.add_argument("--cu-per-hour", type=float, default=15.0)
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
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
        teacher_weights=args.teacher_weights,
        teacher_temps=args.teacher_temps,
        tier2_teacher_models=args.tier2_teacher_models,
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
        cu_per_hour=args.cu_per_hour,
        combine_only=args.combine_only,
        evict_teacher_cache=not args.no_evict_teacher_cache,
    )


if __name__ == "__main__":
    main()
