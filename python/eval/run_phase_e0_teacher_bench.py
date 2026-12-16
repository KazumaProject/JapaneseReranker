"""Phase E0: Strict Teacher Comparison & A100 Throughput Benchmark Runner.

Scope (STRICTLY Phase E0 ONLY — no CPT, no Stage-2 training, no data scaling, no Sumire integration):
  1. Verifies exact SHA-256 checksums of frozen ``blind_dev_3k.jsonl`` and ``strat_calib_2k.jsonl``,
     preserving exact row order and exact candidate order (no adding/removing/reordering).
  2. Guards against touching isolated Holdout or official benchmarks (AJIMEE / Anthy).
  3. Pins exact 40-char HuggingFace commit revisions for existing and new Apache-2.0 teachers.
  4. Separately measures:
       - ``model_load_s`` (tokenizer + model load to GPU)
       - ``scoring_s`` / ``rec_per_s`` by GPU type, batch size, K in {5, 10, 12, 16}, and input
         length bucket (short <=8ch, medium 9-16ch, long >=17ch)
       - OOM presence and peak VRAM
  5. Enforces a hard cumulative CU ceiling (default 15.0 CU): if the next teacher is projected to
     exceed the cap, saves partial results and stops cleanly without launching it.
  6. Calibrates fusion weight beta and temperatures STRICTLY on ``strat_calib_2k`` and reports on
     ``blind_dev_3k``: Viterbi-only baseline, Pure/Fused Top-1, Cond Top-1, MRR, ECE, and exact
     improved/regressed counts + Paired Bootstrap 95% CI + McNemar p vs existing teachers.
  7. Runs single teachers FIRST; evaluates ensembles ONLY AFTER single teachers finish (0 extra CU
     directly from saved per-row raw score JSONLs).
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.precompute_teacher import _score_flat_sequences, encode_teacher_pool
from python.utils.device import from_pretrained_dtype_kwargs

# Pinned 40-character HuggingFace commit revisions (verified 2026-12-15, all Apache-2.0, non-gated)
E0_TEACHER_SPECS: dict[str, dict[str, str]] = {
    "T0_llmjp_1_8b": {
        "repo_id": "llm-jp/llm-jp-3-1.8b",
        "revision": "60acda32e07c72b82ce5a73d60b21b3d65e0c810",
        "role": "existing_v2_v5_teacher",
        "license": "apache-2.0",
    },
    "T0_qwen25_7b": {
        "repo_id": "Qwen/Qwen2.5-7B",
        "revision": "d149729398750b98c0af14eb82c78cfe92750796",
        "role": "existing_v6_gen_teacher",
        "license": "apache-2.0",
    },
    "T1_qwen25_14b": {
        "repo_id": "Qwen/Qwen2.5-14B",
        "revision": "97e1e76335b7017d8f67c08a19d103c0504298c9",
        "role": "new_candidate_single",
        "license": "apache-2.0",
    },
    "T2_qwen3_14b": {
        "repo_id": "Qwen/Qwen3-14B-Base",
        "revision": "0b0bd3732e2c374d483664439ea334928b65f304",
        "role": "new_candidate_single",
        "license": "apache-2.0",
    },
    "T3_llmjp31_13b": {
        "repo_id": "llm-jp/llm-jp-3.1-13b",
        "revision": "05095521911e6404e91d8bdeae0adf41fd696347",
        "role": "new_candidate_single",
        "license": "apache-2.0",
    },
}

DEFAULT_EXECUTION_ORDER: list[str] = [
    "T0_llmjp_1_8b",
    "T0_qwen25_7b",
    "T1_qwen25_14b",
    "T2_qwen3_14b",
    "T3_llmjp31_13b",
]

FROZEN_BLIND_DEV_SHA256 = "46c5922a4d9ec0a26c74064784d87e907bc2b6bab41c8f514dc99162996692e6"
FROZEN_STRAT_CALIB_SHA256 = "b4dcf6170bf17a17fd46d0b4a3c83f775446ff888ffd7a1f6aaf54f511a251c0"

FORBIDDEN_EVAL_TOKENS = ("holdout", "ajimee", "anthy")

# Identical scoring hyperparameters across ALL teachers
SCORING_CONDITIONS: dict[str, Any] = {
    "max_seq_len": 192,
    "max_left_chars": 64,
    "max_right_chars": 24,
    "length_penalty_alpha": 0.0,
    "masking": "pool_uniform_left_trunc_plus_min_token_lcp_first_cand_pos",
    "autocast_dtype": "bfloat16",
    "tie_tolerance_nat": 1e-5,
    "tie_break_rule": "higher score wins; ties within 1e-5 nat broken by lower candidate index",
    "viterbi_cost_scale": 1000.0,
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_not_forbidden_dataset(path: Path) -> None:
    low = str(path).lower()
    for tok in FORBIDDEN_EVAL_TOKENS:
        if tok in low:
            raise ValueError(f"Phase E0 is FORBIDDEN from accessing {path} (matched '{tok}').")


def load_frozen_split(path: Path, expected_sha256: str | None = None) -> tuple[list[dict[str, Any]], str]:
    assert_not_forbidden_dataset(path)
    if not path.is_file():
        raise FileNotFoundError(f"Frozen split not found: {path}")
    actual_sha = sha256_file(path)
    if expected_sha256 and actual_sha != expected_sha256:
        raise ValueError(f"SHA-256 mismatch for {path}: expected {expected_sha256}, got {actual_sha}")
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows, actual_sha


def length_bucket(reading: str) -> str:
    n = len(reading)
    if n <= 8:
        return "short_le8"
    if n <= 16:
        return "medium_9_16"
    return "long_ge17"


def detect_device_and_gpu_info(requested_device: str | None = None) -> tuple[torch.device, dict[str, Any]]:
    if requested_device:
        dev = torch.device(requested_device)
    elif torch.cuda.is_available():
        dev = torch.device("cuda")
    elif torch.backends.mps.is_available():
        dev = torch.device("mps")
    else:
        dev = torch.device("cpu")

    info: dict[str, Any] = {
        "device_type": dev.type,
        "gpu_name": "cpu",
        "vram_gib": 0.0,
        "is_a100": False,
        "autocast_dtype": "bfloat16" if dev.type in ("cuda", "mps") else "float32",
    }
    if dev.type == "cuda":
        props = torch.cuda.get_device_properties(0)
        name = str(props.name)
        info["gpu_name"] = name
        info["vram_gib"] = round(props.total_memory / (1024**3), 2)
        info["is_a100"] = "A100" in name.upper()
    elif dev.type == "mps":
        info["gpu_name"] = "Apple Silicon MPS"
    return dev, info


def _autocast(device: torch.device, dtype: torch.dtype):
    if device.type in ("cuda", "mps") and dtype == torch.bfloat16:
        return torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def _peak_vram_gib(device: torch.device) -> float:
    if device.type == "cuda":
        return round(torch.cuda.max_memory_allocated() / (1024**3), 3)
    return 0.0


def _reset_vram_stats(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_teacher(
    repo_or_path: str,
    revision: str | None,
    device: torch.device,
    local_files_only: bool = False,
) -> tuple[Any, Any, float]:
    """Load tokenizer + model and return (model, tokenizer, model_load_s)."""
    t0 = time.perf_counter()
    kwargs: dict[str, Any] = {"local_files_only": local_files_only}
    if revision:
        kwargs["revision"] = revision
    tok = AutoTokenizer.from_pretrained(repo_or_path, **kwargs)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    load_dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        repo_or_path,
        **from_pretrained_dtype_kwargs(load_dtype),
        **kwargs,
    )
    model.to(device)
    model.eval()
    _sync_device(device)
    load_s = time.perf_counter() - t0
    return model, tok, round(load_s, 3)


def score_records_chunked(
    model: Any,
    tokenizer: Any,
    records: list[dict[str, Any]],
    *,
    device: torch.device,
    max_batch_seqs: int = 128,
    k_limit: int | None = None,
) -> tuple[list[list[float]], float]:
    """Score records using exact Phase P0 boundary-invariant encode_teacher_pool + length-sorted batching.

    Preserves exact record order and exact candidate order (no candidate addition/deletion/reordering
    when ``k_limit is None``). Returns (per_row_scores, pure_scoring_s).
    """
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32

    # 1. Encode all candidate pools preserving exact candidate order
    flat_items: list[tuple[int, int, list[int], list[bool]]] = []
    counts: list[int] = []
    for r_idx, rec in enumerate(records):
        cands = list(rec["candidates"])
        if k_limit is not None:
            cands = cands[:k_limit]
        counts.append(len(cands))
        left_ctx = str(rec.get("left", ""))[-SCORING_CONDITIONS["max_left_chars"] :]
        right_ctx = str(rec.get("right", ""))[: SCORING_CONDITIONS["max_right_chars"]]
        seqs, masks = encode_teacher_pool(
            tokenizer,
            left_ctx,
            cands,
            right_ctx,
            max_seq_len=SCORING_CONDITIONS["max_seq_len"],
        )
        for c_idx, (seq, mask) in enumerate(zip(seqs, masks, strict=True)):
            flat_items.append((r_idx, c_idx, seq, mask))

    # 2. Sort sequences by length for minimal padding waste, score under bfloat16 autocast, restore order
    order = sorted(range(len(flat_items)), key=lambda i: len(flat_items[i][2]))
    results: list[list[float]] = [[0.0] * c for c in counts]

    _sync_device(device)
    t0 = time.perf_counter()
    with torch.inference_mode(), _autocast(device, dtype):
        for start in range(0, len(order), max_batch_seqs):
            chunk_idx = order[start : start + max_batch_seqs]
            c_seqs = [flat_items[i][2] for i in chunk_idx]
            c_masks = [flat_items[i][3] for i in chunk_idx]
            scores = _score_flat_sequences(
                model,
                c_seqs,
                c_masks,
                pad_id=pad_id,
                device=device,
                dtype=dtype,
            )
            for idx_item, sc in zip(chunk_idx, scores, strict=True):
                r_idx, c_idx, _, _ = flat_items[idx_item]
                val = float(sc)
                if not math.isfinite(val):
                    raise RuntimeError(f"Non-finite teacher score ({val}) at row={r_idx}, cand={c_idx}")
                results[r_idx][c_idx] = val
    _sync_device(device)
    scoring_s = time.perf_counter() - t0
    return results, scoring_s


def select_stratified_pilot(rows: list[dict[str, Any]], per_bucket: int = 32) -> dict[str, list[dict[str, Any]]]:
    buckets: dict[str, list[dict[str, Any]]] = {"short_le8": [], "medium_9_16": [], "long_ge17": []}
    for r in rows:
        b = length_bucket(str(r.get("reading", "")))
        if len(buckets[b]) < per_bucket:
            buckets[b].append(r)
        if all(len(v) >= per_bucket for v in buckets.values()):
            break
    return buckets


def run_pilot_for_teacher(
    teacher_id: str,
    repo_or_path: str,
    revision: str | None,
    calib_rows: list[dict[str, Any]],
    *,
    device: torch.device,
    gpu_info: dict[str, Any],
    batch_sizes: list[int],
    k_values: list[int],
    per_bucket: int = 32,
    cu_per_hour: float = 12.5,
    local_files_only: bool = False,
) -> dict[str, Any]:
    """Short pilot measuring OOM, model_load_s, scoring rec/s by (batch_size, K, len_bucket), and CU estimate."""
    _reset_vram_stats(device)
    oom_load = False
    try:
        model, tok, load_s = load_teacher(repo_or_path, revision, device, local_files_only=local_files_only)
    except torch.cuda.OutOfMemoryError:
        oom_load = True
        return {
            "teacher_id": teacher_id,
            "repo_or_path": repo_or_path,
            "revision": revision,
            "gpu_info": gpu_info,
            "oom_on_load": True,
            "model_load_s": None,
            "benchmarks": [],
        }

    buckets = select_stratified_pilot(calib_rows, per_bucket=per_bucket)
    all_pilot = buckets["short_le8"] + buckets["medium_9_16"] + buckets["long_ge17"]

    # Warmup 4 rows
    _ = score_records_chunked(model, tok, all_pilot[:4], device=device, max_batch_seqs=min(batch_sizes), k_limit=min(k_values))

    benchmarks: list[dict[str, Any]] = []
    best_k16_bs: int | None = None
    best_k16_rec_s: float = 0.0

    for bs in batch_sizes:
        for k in k_values:
            _reset_vram_stats(device)
            oom = False
            by_bucket: dict[str, Any] = {}
            total_scoring_s = 0.0
            total_n = 0
            try:
                for bname, brows in buckets.items():
                    if not brows:
                        continue
                    _, dt = score_records_chunked(model, tok, brows, device=device, max_batch_seqs=bs, k_limit=k)
                    by_bucket[bname] = {
                        "n": len(brows),
                        "scoring_s": round(dt, 4),
                        "rec_per_s": round(len(brows) / max(dt, 1e-6), 2),
                    }
                    total_scoring_s += dt
                    total_n += len(brows)
                peak_vram = _peak_vram_gib(device)
            except torch.cuda.OutOfMemoryError:
                oom = True
                peak_vram = _peak_vram_gib(device)
                torch.cuda.empty_cache()

            rec_per_s = round(total_n / max(total_scoring_s, 1e-6), 2) if not oom and total_n > 0 else 0.0
            entry = {
                "batch_size_seqs": bs,
                "k": k,
                "n_records": total_n,
                "oom": oom,
                "peak_vram_gib": peak_vram,
                "scoring_s": round(total_scoring_s, 4) if not oom else None,
                "rec_per_s": rec_per_s if not oom else None,
                "by_length_bucket": by_bucket,
            }
            benchmarks.append(entry)
            if not oom and k == max(k_values) and rec_per_s > best_k16_rec_s:
                best_k16_rec_s = rec_per_s
                best_k16_bs = bs

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Estimate full 5,000-row (StratCalib 2k + BlindDev 3k) wall time & CU at best K=16 batch size
    est_5k_scoring_s = (5000.0 / best_k16_rec_s) if best_k16_rec_s > 0 else None
    est_5k_total_s = (load_s + est_5k_scoring_s) if est_5k_scoring_s is not None else None
    est_5k_cu = round((est_5k_total_s / 3600.0) * cu_per_hour, 3) if est_5k_total_s is not None else None

    return {
        "teacher_id": teacher_id,
        "repo_or_path": repo_or_path,
        "revision": revision,
        "gpu_info": gpu_info,
        "oom_on_load": oom_load,
        "model_load_s": load_s,
        "best_k16_batch_size_seqs": best_k16_bs,
        "best_k16_rec_per_s": round(best_k16_rec_s, 2),
        "est_full_5000_total_s": round(est_5k_total_s, 1) if est_5k_total_s is not None else None,
        "est_full_5000_cu_at_rate": est_5k_cu,
        "cu_per_hour_assumed": cu_per_hour,
        "benchmarks": benchmarks,
    }


def score_full_split_resumable(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    out_jsonl: Path,
    *,
    device: torch.device,
    max_batch_seqs: int = 128,
    chunk_records: int = 200,
) -> dict[str, Any]:
    """Score an entire split with exact row/candidate order preserved and atomic chunk append resume."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    done_count = 0
    if out_jsonl.is_file():
        with out_jsonl.open("r", encoding="utf-8") as fh:
            done_count = sum(1 for l in fh if l.strip())
    if done_count > len(rows):
        raise ValueError(f"Resume file {out_jsonl} has {done_count} > {len(rows)} rows.")

    scoring_s_total = 0.0
    bucket_time: dict[str, float] = {"short_le8": 0.0, "medium_9_16": 0.0, "long_ge17": 0.0}
    bucket_n: dict[str, int] = {"short_le8": 0, "medium_9_16": 0, "long_ge17": 0}
    _reset_vram_stats(device)

    if done_count < len(rows):
        with out_jsonl.open("a", encoding="utf-8") as fout:
            for start in range(done_count, len(rows), chunk_records):
                batch_rows = rows[start : start + chunk_records]
                scores_list, dt = score_records_chunked(
                    model, tokenizer, batch_rows, device=device, max_batch_seqs=max_batch_seqs, k_limit=None
                )
                scoring_s_total += dt
                per_rec_dt = dt / max(len(batch_rows), 1)
                for offset, (rec, scs) in enumerate(zip(batch_rows, scores_list, strict=True)):
                    idx = start + offset
                    assert len(scs) == len(rec["candidates"]), "Candidate count mismatch!"
                    b = length_bucket(str(rec.get("reading", "")))
                    bucket_time[b] += per_rec_dt
                    bucket_n[b] += 1
                    fout.write(
                        json.dumps(
                            {
                                "row_idx": idx,
                                "doc_hash": rec.get("doc_hash"),
                                "bucket": rec.get("bucket"),
                                "len_bucket": b,
                                "label": int(rec["label"]),
                                "raw_scores": scs,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                fout.flush()

    scored_now = len(rows) - done_count
    return {
        "out_jsonl": str(out_jsonl),
        "out_sha256": sha256_file(out_jsonl),
        "total_rows": len(rows),
        "resumed_rows": done_count,
        "newly_scored_rows": scored_now,
        "scoring_s": round(scoring_s_total, 3),
        "rec_per_s": round(scored_now / max(scoring_s_total, 1e-6), 2) if scored_now > 0 else None,
        "peak_vram_gib": _peak_vram_gib(device),
        "max_batch_seqs": max_batch_seqs,
    }


# ---------------------------------------------------------------------------
# Calibration (StratCalib ONLY) & Analysis (BlindDev 3k, 0 CU pure CPU)
# ---------------------------------------------------------------------------


def _top1_idx(scores: list[float], tie_tol: float = 1e-5) -> int:
    best_i, best_s = 0, scores[0]
    for i, s in enumerate(scores[1:], 1):
        if s > best_s + tie_tol:
            best_i, best_s = i, s
    return best_i


def _rank_of_label(scores: list[float], label: int, tie_tol: float = 1e-5) -> int:
    # Deterministic order: higher score wins, ties within tie_tol broken by lower index
    order = sorted(range(len(scores)), key=lambda i: (-round(scores[i] / tie_tol) * tie_tol, i))
    return order.index(label) + 1


def _softmax(scores: list[float], temp: float = 1.0) -> list[float]:
    t = max(temp, 1e-4)
    scaled = [s / t for s in scores]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    z = sum(exps)
    return [e / z for e in exps]


def _fuse_linear(raw_scores: list[float], vit_costs: list[float], beta: float) -> list[float]:
    if beta == 0.0:
        return list(raw_scores)
    min_c = min(vit_costs)
    return [s - beta * ((c - min_c) / 1000.0) for s, c in zip(raw_scores, vit_costs, strict=True)]


def calibrate_on_strat_calib(
    calib_rows: list[dict[str, Any]],
    calib_scores: list[list[float]],
) -> dict[str, float]:
    """Calibrate beta (Fused Top-1) and temperatures T_pure / T_fused (NLL) STRICTLY on StratCalib 2k."""
    best_beta = 0.0
    best_hits = -1
    # Grid search beta in [0.00, 3.00] step 0.05
    for step in range(61):
        beta = round(step * 0.05, 2)
        hits = 0
        for r, scs in zip(calib_rows, calib_scores, strict=True):
            lbl = int(r["label"])
            if lbl < 0:
                continue
            fused = _fuse_linear(scs, r["viterbi_costs"], beta)
            if _top1_idx(fused) == lbl:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_beta = beta

    def _fit_temp(beta: float) -> float:
        best_t = 1.0
        best_nll = float("inf")
        for step in range(1, 81):  # 0.1 .. 8.0
            t = round(step * 0.1, 2)
            nll = 0.0
            cnt = 0
            for r, scs in zip(calib_rows, calib_scores, strict=True):
                lbl = int(r["label"])
                if lbl < 0:
                    continue
                fused = _fuse_linear(scs, r["viterbi_costs"], beta)
                probs = _softmax(fused, temp=t)
                nll -= math.log(max(probs[lbl], 1e-12))
                cnt += 1
            mean_nll = nll / max(cnt, 1)
            if mean_nll < best_nll:
                best_nll = mean_nll
                best_t = t
        return best_t

    return {
        "beta": best_beta,
        "temp_pure": _fit_temp(0.0),
        "temp_fused": _fit_temp(best_beta),
        "calib_fused_top1_pct": round(100.0 * best_hits / len(calib_rows), 2),
    }


def compute_ece(confidences: list[float], corrects: list[int], n_bins: int = 10) -> float:
    n = len(confidences)
    if n == 0:
        return 0.0
    ece = 0.0
    for b in range(n_bins):
        lo = b / n_bins
        hi = (b + 1) / n_bins
        idxs = [i for i, c in enumerate(confidences) if (lo <= c <= hi if b == n_bins - 1 else lo <= c < hi)]
        if not idxs:
            continue
        avg_conf = sum(confidences[i] for i in idxs) / len(idxs)
        avg_acc = sum(corrects[i] for i in idxs) / len(idxs)
        ece += (len(idxs) / n) * abs(avg_acc - avg_conf)
    return round(ece, 4)


def evaluate_scores_on_split(
    rows: list[dict[str, Any]],
    scores_list: list[list[float]],
    *,
    beta: float,
    temp: float,
) -> dict[str, Any]:
    n = len(rows)
    gp = 0
    hits_vec: list[int] = []
    mrr_all = 0.0
    mrr_gp = 0.0
    confs_all: list[float] = []
    corr_all: list[int] = []
    confs_gp: list[float] = []
    corr_gp: list[int] = []

    for r, raw in zip(rows, scores_list, strict=True):
        lbl = int(r["label"])
        eff = _fuse_linear(raw, r["viterbi_costs"], beta)
        pred = _top1_idx(eff)
        probs = _softmax(eff, temp=temp)
        conf = probs[pred]
        is_hit = int(0 <= lbl < len(eff) and pred == lbl)
        hits_vec.append(is_hit)
        confs_all.append(conf)
        corr_all.append(is_hit)
        if 0 <= lbl < len(eff):
            gp += 1
            rank = _rank_of_label(eff, lbl)
            mrr_all += 1.0 / rank
            mrr_gp += 1.0 / rank
            confs_gp.append(conf)
            corr_gp.append(is_hit)

    top1_hits = sum(hits_vec)
    return {
        "n": n,
        "gold_present": gp,
        "top1_hits": top1_hits,
        "top1_pct": round(100.0 * top1_hits / n, 2),
        "cond_top1_pct": round(100.0 * top1_hits / max(gp, 1), 2),
        "mrr_all": round(mrr_all / n, 4),
        "mrr_gold_present": round(mrr_gp / max(gp, 1), 4),
        "ece_gold_present": compute_ece(confs_gp, corr_gp),
        "ece_all_rows": compute_ece(confs_all, corr_all),
        "hits_vec": hits_vec,
    }


def paired_comparison(
    hits_a: list[int],
    hits_b: list[int],
    *,
    n_resamples: int = 4000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare system A minus baseline B: improved/regressed counts, 95% bootstrap CI, exact McNemar p."""
    assert len(hits_a) == len(hits_b)
    n = len(hits_a)
    improved = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 1 and b == 0)
    regressed = sum(1 for a, b in zip(hits_a, hits_b, strict=True) if a == 0 and b == 1)
    delta_pt = round(100.0 * (sum(hits_a) - sum(hits_b)) / n, 2)

    rng = random.Random(seed)
    diffs = [a - b for a, b in zip(hits_a, hits_b, strict=True)]
    boot: list[float] = []
    for _ in range(n_resamples):
        s = sum(diffs[rng.randrange(n)] for _ in range(n))
        boot.append(100.0 * s / n)
    boot.sort()
    ci_lo = round(boot[int(0.025 * n_resamples)], 2)
    ci_hi = round(boot[int(0.975 * n_resamples)], 2)

    # Exact two-sided McNemar binomial p-value
    m = improved + regressed
    if m == 0:
        p_val = 1.0
    else:
        k = min(improved, regressed)
        tail = sum(math.comb(m, i) for i in range(k + 1)) * (0.5**m)
        p_val = min(1.0, 2.0 * tail)

    return {
        "delta_pt": delta_pt,
        "improved": improved,
        "regressed": regressed,
        "net": improved - regressed,
        "ci95": [ci_lo, ci_hi],
        "mcnemar_p": round(p_val, 5),
        "significant_95": (ci_lo > 0.0) or (ci_hi < 0.0),
    }


def _load_saved_scores(
    jsonl_path: Path,
    source_rows: list[dict[str, Any]],
) -> tuple[list[list[float]], dict[str, Any]]:
    """Load saved per-row scores with strict row_idx/doc_hash/label/candidate-count integrity audit."""
    expected_n = len(source_rows)
    raw_lines = [l for l in jsonl_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    if len(raw_lines) != expected_n:
        raise ValueError(f"Expected {expected_n} rows in {jsonl_path}, got {len(raw_lines)}")

    by_idx: dict[int, dict[str, Any]] = {}
    dup_ids: list[int] = []
    out_of_range_ids: list[int] = []
    for line_no, line in enumerate(raw_lines):
        rec = json.loads(line)
        if "row_idx" not in rec:
            raise ValueError(f"Missing 'row_idx' at line {line_no} in {jsonl_path}")
        ridx = int(rec["row_idx"])
        if not (0 <= ridx < expected_n):
            out_of_range_ids.append(ridx)
            continue
        if ridx in by_idx:
            dup_ids.append(ridx)
            continue
        by_idx[ridx] = rec

    missing_ids = [i for i in range(expected_n) if i not in by_idx]
    if dup_ids or out_of_range_ids or missing_ids:
        raise ValueError(
            f"Row ID integrity failure in {jsonl_path}: "
            f"duplicates={len(dup_ids)} (sample={dup_ids[:5]}), "
            f"out_of_range={len(out_of_range_ids)}, missing={len(missing_ids)}"
        )

    scores: list[list[float]] = []
    doc_hash_mismatches = 0
    label_mismatches = 0
    cand_len_mismatches = 0
    non_finite_scores = 0

    for idx, src in enumerate(source_rows):
        rec = by_idx[idx]
        src_hash = src.get("doc_hash")
        rec_hash = rec.get("doc_hash")
        if src_hash is not None and rec_hash != src_hash:
            doc_hash_mismatches += 1
        if int(rec["label"]) != int(src["label"]):
            label_mismatches += 1
        scs = [float(x) for x in rec["raw_scores"]]
        if len(scs) != len(src["candidates"]):
            cand_len_mismatches += 1
        if any(not math.isfinite(x) for x in scs):
            non_finite_scores += 1
        scores.append(scs)

    if doc_hash_mismatches or label_mismatches or cand_len_mismatches or non_finite_scores:
        raise ValueError(
            f"Content alignment failure in {jsonl_path}: "
            f"doc_hash_mismatches={doc_hash_mismatches}, label_mismatches={label_mismatches}, "
            f"cand_len_mismatches={cand_len_mismatches}, non_finite_scores={non_finite_scores}"
        )

    audit = {
        "file": str(jsonl_path),
        "n_rows": expected_n,
        "unique_row_ids": len(by_idx),
        "duplicate_row_ids": 0,
        "missing_row_ids": 0,
        "doc_hash_mismatches": 0,
        "label_mismatches": 0,
        "cand_len_mismatches": 0,
        "non_finite_scores": 0,
        "passed": True,
    }
    return scores, audit


def _combine_ensemble_scores(
    scores_a: list[list[float]],
    scores_b: list[list[float]],
    mode: str,
    weight_a: float = 0.5,
    clip_min: float = -12.0,
) -> list[list[float]]:
    out: list[list[float]] = []
    wb = 1.0 - weight_a
    for sa, sb in zip(scores_a, scores_b, strict=True):
        if mode == "moe":
            pa = _softmax(sa, temp=1.0)
            pb = _softmax(sb, temp=1.0)
            out.append([math.log(max(weight_a * a + wb * b, 1e-12)) for a, b in zip(pa, pb, strict=True)])
        elif mode == "winsorized_poe":
            la = [math.log(max(p, 1e-12)) for p in _softmax(sa, temp=1.0)]
            lb = [math.log(max(p, 1e-12)) for p in _softmax(sb, temp=1.0)]
            out.append([weight_a * max(a, clip_min) + wb * max(b, clip_min) for a, b in zip(la, lb, strict=True)])
        else:
            raise ValueError(f"Unknown ensemble mode: {mode}")
    return out


def _render_markdown_report(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Phase E0 Teacher Comparison & Throughput Report",
        "",
        f"- **Phase**: `{report['phase']}` (E0 ONLY — no CPT / Stage-2 / data scaling / E1 / Sumire integration)",
        f"- **BlindDev 3k**: `n={report['inputs']['blind_dev_3k']['n']}`, `sha256={report['inputs']['blind_dev_3k']['sha256']}`",
        f"- **StratCalib 2k**: `n={report['inputs']['strat_calib_2k']['n']}`, `sha256={report['inputs']['strat_calib_2k']['sha256']}`",
        f"- **Completed singles**: `{report['completed_singles']}`",
        f"- **Uncompleted singles**: `{report['uncompleted_singles']}`",
        f"- **H-B3 clean vocab note**: `{report['hb3_clean_vocab_status']}`",
        "",
        "## Single-Teacher Comparison Table (BlindDev 3k, identical rows & candidate order)",
        "",
        "| System | GPU (A100?) | Pure Top-1 | Fused Top-1 (beta) | Cond Top-1 (Pure/Fused) | MRR (Pure/Fused) | ECE gp (Pure/Fused) | vs T0_llmjp_1_8b Fused (+imp/-reg, Δ, p) | vs T0_qwen25_7b Fused (+imp/-reg, Δ, p) | Load (s) | Speed (rec/s) | Est CU | Status |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---|",
    ]

    def _fmt_cmp(comps: dict[str, Any], key: str) -> str:
        c = comps.get(key)
        if not c:
            return "—"
        sig = "*" if c.get("significant_95") else ""
        return f"+{c['improved']}/-{c['regressed']} ({c['delta_pt']:+.2f}pt{sig}, p={c['mcnemar_p']:.4f})"

    for tid, data in report["single_teacher_results"].items():
        pure = data["pure"]
        fused = data["fused"]
        cal = data["calibration_on_strat_calib"]
        meta = data.get("run_meta", {})
        ginfo = meta.get("gpu_info", {})
        gpu_str = ginfo.get("gpu_name", "CPU")
        if ginfo and ginfo.get("device_type") != "cpu":
            gpu_str = f"{gpu_str} ({'A100' if ginfo.get('is_a100') else 'NON-A100'})"
        load_s = meta.get("model_load_s", "—")
        bd_rec_s = meta.get("blind_dev", {}).get("rec_per_s", "—")
        est_cu = meta.get("est_cu_this_teacher", 0.0)
        comps = data.get("paired_comparisons", {})
        lines.append(
            f"| `{tid}` | {gpu_str} | {pure['top1_pct']:.2f}% | {fused['top1_pct']:.2f}% (β={cal.get('beta', 0.0):.2f}) "
            f"| {pure['cond_top1_pct']:.2f}% / {fused['cond_top1_pct']:.2f}% "
            f"| {pure['mrr_all']:.4f} / {fused['mrr_all']:.4f} "
            f"| {pure['ece_gold_present']:.4f} / {fused['ece_gold_present']:.4f} "
            f"| {_fmt_cmp(comps, 'vs_T0_llmjp_1_8b_fused')} | {_fmt_cmp(comps, 'vs_T0_qwen25_7b_fused')} "
            f"| {load_s} | {bd_rec_s} | {est_cu} | DONE |"
        )
    for tid in report["uncompleted_singles"]:
        lines.append(f"| `{tid}` | — | — | — | — | — | — | — | — | — | — | — | UNCOMPLETED |")

    if report["ensemble_results"]:
        lines.extend([
            "",
            "## Post-Single Ensembles (0.00 Extra CU — Pure CPU from Saved Raw Scores)",
            "",
            "| Ensemble | Mode | Pure Top-1 | Fused Top-1 (beta) | ECE gp (Pure/Fused) | vs T0_qwen25_7b Fused (+imp/-reg, Δ, p) | Extra CU |",
            "|---|---|---:|---:|---:|---|---:|",
        ])
        for eid, data in report["ensemble_results"].items():
            pure = data["pure"]
            fused = data["fused"]
            cal = data["calibration_on_strat_calib"]
            comps = data.get("paired_comparisons", {})
            lines.append(
                f"| `{eid}` | {data['mode']} | {pure['top1_pct']:.2f}% | {fused['top1_pct']:.2f}% (β={cal['beta']:.2f}) "
                f"| {pure['ece_gold_present']:.4f} / {fused['ece_gold_present']:.4f} "
                f"| {_fmt_cmp(comps, 'vs_T0_qwen25_7b_fused')} | 0.00 |"
            )

    lines.extend([
        "",
        "## Replacement Verdict (Objective Gate)",
        "",
        f"- **Decision**: `{report['replacement_verdict']['decision']}`",
        f"- **Rationale**: {report['replacement_verdict']['rationale']}",
        "",
    ])
    return "\n".join(lines)


def run_analyze(
    blind_dev_path: Path,
    strat_calib_path: Path,
    scores_dir: Path,
    output_report_json: Path,
    teacher_ids: list[str],
    *,
    include_ensembles: bool = False,
    blind_dev_sha256: str | None = None,
    strat_calib_sha256: str | None = None,
    max_rows_smoke: int = 0,
) -> dict[str, Any]:
    """Pure-CPU (0 CU) calibration on StratCalib 2k and frozen evaluation on BlindDev 3k."""
    bd_rows, bd_sha = load_frozen_split(blind_dev_path, expected_sha256=blind_dev_sha256)
    sc_rows, sc_sha = load_frozen_split(strat_calib_path, expected_sha256=strat_calib_sha256)
    if max_rows_smoke > 0:
        bd_rows = bd_rows[:max_rows_smoke]
        sc_rows = sc_rows[:max_rows_smoke]

    # 1. Dictionary-cost-only (Viterbi) baseline
    vit_calib_scores = [[-float(c) / 1000.0 for c in r["viterbi_costs"]] for r in sc_rows]
    vit_bd_scores = [[-float(c) / 1000.0 for c in r["viterbi_costs"]] for r in bd_rows]
    vit_cal = calibrate_on_strat_calib(sc_rows, vit_calib_scores)
    vit_eval = evaluate_scores_on_split(bd_rows, vit_bd_scores, beta=0.0, temp=vit_cal["temp_pure"])

    results: dict[str, Any] = {
        "Viterbi_DictOnly": {
            "role": "dictionary_cost_only_baseline",
            "calibration_on_strat_calib": {"beta": 0.0, "temp_pure": vit_cal["temp_pure"]},
            "pure": {k: v for k, v in vit_eval.items() if k != "hits_vec"},
            "fused": {k: v for k, v in vit_eval.items() if k != "hits_vec"},
        }
    }
    hits_pure: dict[str, list[int]] = {"Viterbi_DictOnly": vit_eval["hits_vec"]}
    hits_fused: dict[str, list[int]] = {"Viterbi_DictOnly": vit_eval["hits_vec"]}
    loaded_calib: dict[str, list[list[float]]] = {}
    loaded_bd: dict[str, list[list[float]]] = {}
    completed_singles: list[str] = []
    uncompleted_singles: list[str] = []

    # 2. Single teachers FIRST
    for tid in teacher_ids:
        sc_p = scores_dir / f"{tid}_strat_calib_2k_scores.jsonl"
        bd_p = scores_dir / f"{tid}_blind_dev_3k_scores.jsonl"
        if not (sc_p.is_file() and bd_p.is_file()):
            uncompleted_singles.append(tid)
            continue
        sc_scs, sc_audit = _load_saved_scores(sc_p, sc_rows)
        bd_scs, bd_audit = _load_saved_scores(bd_p, bd_rows)
        loaded_calib[tid] = sc_scs
        loaded_bd[tid] = bd_scs
        completed_singles.append(tid)

        cal = calibrate_on_strat_calib(sc_rows, sc_scs)
        ev_pure = evaluate_scores_on_split(bd_rows, bd_scs, beta=0.0, temp=cal["temp_pure"])
        ev_fused = evaluate_scores_on_split(bd_rows, bd_scs, beta=cal["beta"], temp=cal["temp_fused"])
        hits_pure[tid] = ev_pure["hits_vec"]
        hits_fused[tid] = ev_fused["hits_vec"]

        meta_p = scores_dir / f"{tid}_run_meta.json"
        meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.is_file() else {}
        results[tid] = {
            "spec": E0_TEACHER_SPECS.get(tid, {"repo_id": tid}),
            "run_meta": meta,
            "calibration_on_strat_calib": cal,
            "pure": {k: v for k, v in ev_pure.items() if k != "hits_vec"},
            "fused": {k: v for k, v in ev_fused.items() if k != "hits_vec"},
            "integrity_audit": {
                "strat_calib": sc_audit,
                "blind_dev": bd_audit,
            },
            "score_files": {
                "strat_calib_jsonl": str(sc_p),
                "strat_calib_sha256": sha256_file(sc_p),
                "blind_dev_jsonl": str(bd_p),
                "blind_dev_sha256": sha256_file(bd_p),
            },
        }

    # 3. Optional ensembles (ONLY when all requested single teachers finished AND flag enabled; 0 CU!)
    ensemble_results: dict[str, Any] = {}
    if include_ensembles and not uncompleted_singles:
        ens_pairs: list[tuple[str, str]] = []
        qwen_cands = [t for t in ("T2_qwen3_14b", "T1_qwen25_14b") if t in loaded_bd]
        if qwen_cands and "T3_llmjp31_13b" in loaded_bd:
            best_qwen = max(qwen_cands, key=lambda t: results[t]["pure"]["top1_pct"])
            ens_pairs.append((best_qwen, "T3_llmjp31_13b"))
        elif len(completed_singles) >= 2:
            ens_pairs.append((completed_singles[0], completed_singles[1]))
        for mem_a, mem_b in ens_pairs:
            for emode in ("moe", "winsorized_poe"):
                eid = f"ENS_{mem_a}_plus_{mem_b}_{emode}"
                sc_ens = _combine_ensemble_scores(loaded_calib[mem_a], loaded_calib[mem_b], mode=emode)
                bd_ens = _combine_ensemble_scores(loaded_bd[mem_a], loaded_bd[mem_b], mode=emode)
                cal = calibrate_on_strat_calib(sc_rows, sc_ens)
                ev_pure = evaluate_scores_on_split(bd_rows, bd_ens, beta=0.0, temp=cal["temp_pure"])
                ev_fused = evaluate_scores_on_split(bd_rows, bd_ens, beta=cal["beta"], temp=cal["temp_fused"])
                hits_pure[eid] = ev_pure["hits_vec"]
                hits_fused[eid] = ev_fused["hits_vec"]
                ensemble_results[eid] = {
                    "members": [mem_a, mem_b],
                    "mode": emode,
                    "extra_cu_cost": 0.0,
                    "calibration_on_strat_calib": cal,
                    "pure": {k: v for k, v in ev_pure.items() if k != "hits_vec"},
                    "fused": {k: v for k, v in ev_fused.items() if k != "hits_vec"},
                }

    # 4. Paired comparisons vs Viterbi and vs each existing teacher (T0_llmjp_1_8b, T0_qwen25_7b)
    baselines = [b for b in ("Viterbi_DictOnly", "T0_llmjp_1_8b", "T0_qwen25_7b") if b in hits_pure]
    for tid in list(results.keys()) + list(ensemble_results.keys()):
        target_dict = results[tid] if tid in results else ensemble_results[tid]
        comps: dict[str, Any] = {}
        for base in baselines:
            if tid == base:
                continue
            comps[f"vs_{base}_pure"] = paired_comparison(hits_pure[tid], hits_pure[base])
            comps[f"vs_{base}_fused"] = paired_comparison(hits_fused[tid], hits_fused[base])
        target_dict["paired_comparisons"] = comps

    # 5. Objective replacement verdict (must beat ALL completed existing teachers; never force a winner)
    existing_present = [t for t in ("T0_llmjp_1_8b", "T0_qwen25_7b") if t in results]
    new_present = [t for t in ("T1_qwen25_14b", "T2_qwen3_14b", "T3_llmjp31_13b") if t in results]
    verdict_decision = "INCONCLUSIVE_OR_INCOMPLETE"
    verdict_rationale = "Not all existing and candidate single teachers have completed yet."
    if existing_present and new_present:
        sig_winners = []
        for tid in new_present:
            comps = results[tid].get("paired_comparisons", {})
            beats_all = True
            min_delta_f = float("inf")
            for ex in existing_present:
                cmp_f = comps.get(f"vs_{ex}_fused")
                if not (cmp_f and cmp_f["delta_pt"] > 0 and cmp_f["ci95"][0] > 0 and cmp_f["mcnemar_p"] < 0.05):
                    beats_all = False
                    break
                min_delta_f = min(min_delta_f, cmp_f["delta_pt"])
            if beats_all:
                sig_winners.append((tid, min_delta_f))
        if sig_winners:
            sig_winners.sort(key=lambda x: x[1], reverse=True)
            best_id, min_df = sig_winners[0]
            verdict_decision = f"REPLACE_ALL_EXISTING_SUPPORTED:{best_id}"
            verdict_rationale = (
                f"{best_id} significantly outperforms ALL existing teachers ({', '.join(existing_present)}) "
                f"on BlindDev 3k (min Fused {min_df:+.2f}pt, 95% CI > 0, McNemar p < 0.05)."
            )
        else:
            verdict_decision = "NO_CLEAR_SINGLE_WINNER_OVER_ALL_EXISTING"
            verdict_rationale = (
                f"No new single teacher significantly outperformed ALL existing teachers ({', '.join(existing_present)}) "
                "with 95% CI > 0 and McNemar p < 0.05 on BlindDev 3k. Do not force full single-teacher replacement."
            )

    report = {
        "schema_version": "1.1.0",
        "phase": "E0_TEACHER_COMPARISON_ONLY",
        "smoke_mode_rows": max_rows_smoke,
        "hb3_clean_vocab_status": "UNMEASURED_AND_EXCLUDED_FROM_E0 (21 tokens swapped vs legacy H-B3; legacy Pixel 6/parity NOT inherited)",
        "inputs": {
            "blind_dev_3k": {"path": str(blind_dev_path), "sha256": bd_sha, "n": len(bd_rows)},
            "strat_calib_2k": {"path": str(strat_calib_path), "sha256": sc_sha, "n": len(sc_rows)},
        },
        "scoring_conditions": SCORING_CONDITIONS,
        "completed_singles": completed_singles,
        "uncompleted_singles": uncompleted_singles,
        "single_teacher_results": results,
        "ensemble_results": ensemble_results,
        "replacement_verdict": {
            "decision": verdict_decision,
            "rationale": verdict_rationale,
        },
    }
    output_report_json.parent.mkdir(parents=True, exist_ok=True)
    output_report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_path = output_report_json.with_name("phase_e0_report.md")
    md_path.write_text(_render_markdown_report(report), encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase E0 Teacher Comparison & A100 Throughput Benchmark")
    ap.add_argument("--stage", choices=("pilot", "score", "analyze"), required=True)
    ap.add_argument("--blind-dev", type=Path, required=True)
    ap.add_argument("--strat-calib", type=Path, required=True)
    ap.add_argument("--blind-dev-sha256", type=str, default=FROZEN_BLIND_DEV_SHA256)
    ap.add_argument("--strat-calib-sha256", type=str, default=FROZEN_STRAT_CALIB_SHA256)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--teachers", nargs="+", default=DEFAULT_EXECUTION_ORDER)
    ap.add_argument("--custom-model-path", type=str, default=None, help="Local HF model dir for MPS/CPU E2E smoke test")
    ap.add_argument("--custom-teacher-id", type=str, default="CUSTOM_SMOKE")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[64, 128, 256])
    ap.add_argument("--k-values", type=int, nargs="+", default=[5, 10, 12, 16])
    ap.add_argument("--pilot-per-bucket", type=int, default=32)
    ap.add_argument("--max-batch-seqs", type=int, default=128)
    ap.add_argument("--max-rows-smoke", type=int, default=0, help="If >0, slice first N rows for E2E smoke test ONLY")
    ap.add_argument("--cu-per-hour", type=float, default=12.5)
    ap.add_argument("--cu-budget-limit", type=float, default=15.0)
    ap.add_argument("--cu-spent-so-far", type=float, default=0.0)
    ap.add_argument("--include-ensembles", action="store_true")
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args(argv)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    bd_rows, bd_sha = load_frozen_split(args.blind_dev, expected_sha256=args.blind_dev_sha256 or None)
    sc_rows, sc_sha = load_frozen_split(args.strat_calib, expected_sha256=args.strat_calib_sha256 or None)
    if args.max_rows_smoke > 0:
        bd_rows = bd_rows[: args.max_rows_smoke]
        sc_rows = sc_rows[: args.max_rows_smoke]

    if args.stage == "analyze":
        tids = [args.custom_teacher_id] if args.custom_model_path else args.teachers
        rep = run_analyze(
            args.blind_dev,
            args.strat_calib,
            args.output_dir,
            args.output_dir / "phase_e0_analysis_report.json",
            tids,
            include_ensembles=args.include_ensembles,
            blind_dev_sha256=args.blind_dev_sha256 or None,
            strat_calib_sha256=args.strat_calib_sha256 or None,
            max_rows_smoke=args.max_rows_smoke,
        )
        print(
            json.dumps(
                {
                    "completed": rep["completed_singles"],
                    "uncompleted": rep["uncompleted_singles"],
                    "ensembles": list(rep["ensemble_results"].keys()),
                    "verdict": rep["replacement_verdict"]["decision"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        return

    device, gpu_info = detect_device_and_gpu_info(args.device)
    targets: list[tuple[str, str, str | None]] = []
    if args.custom_model_path:
        targets.append((args.custom_teacher_id, args.custom_model_path, None))
    else:
        for tid in args.teachers:
            spec = E0_TEACHER_SPECS[tid]
            targets.append((tid, spec["repo_id"], spec["revision"]))

    if args.stage == "pilot":
        pilot_results: list[dict[str, Any]] = []
        for tid, repo, rev in targets:
            print(f"[E0-pilot] teacher={tid} repo={repo} rev={rev} gpu={gpu_info['gpu_name']}", flush=True)
            res = run_pilot_for_teacher(
                tid,
                repo,
                rev,
                sc_rows,
                device=device,
                gpu_info=gpu_info,
                batch_sizes=args.batch_sizes,
                k_values=args.k_values,
                per_bucket=args.pilot_per_bucket,
                cu_per_hour=args.cu_per_hour,
                local_files_only=args.local_files_only,
            )
            pilot_results.append(res)
            (args.output_dir / f"{tid}_pilot.json").write_text(
                json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"  load={res['model_load_s']}s best_bs={res.get('best_k16_batch_size_seqs')} "
                f"k16_rec_s={res.get('best_k16_rec_per_s')} est_5k_cu={res.get('est_full_5000_cu_at_rate')}",
                flush=True,
            )
        summary = {
            "stage": "pilot",
            "gpu_info": gpu_info,
            "blind_dev_sha256": bd_sha,
            "strat_calib_sha256": sc_sha,
            "scoring_conditions": SCORING_CONDITIONS,
            "pilots": pilot_results,
        }
        (args.output_dir / "phase_e0_pilot_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        return

    if args.stage == "score":
        cu_spent = float(args.cu_spent_so_far)
        for tid, repo, rev in targets:
            sc_out = args.output_dir / f"{tid}_strat_calib_2k_scores.jsonl"
            bd_out = args.output_dir / f"{tid}_blind_dev_3k_scores.jsonl"
            meta_out = args.output_dir / f"{tid}_run_meta.json"
            if sc_out.is_file() and bd_out.is_file() and meta_out.is_file():
                n_sc = sum(1 for l in sc_out.read_text(encoding="utf-8").splitlines() if l.strip())
                n_bd = sum(1 for l in bd_out.read_text(encoding="utf-8").splitlines() if l.strip())
                if n_sc == len(sc_rows) and n_bd == len(bd_rows):
                    prev_meta = json.loads(meta_out.read_text(encoding="utf-8"))
                    cu_spent += float(prev_meta.get("est_cu_this_teacher", 0.0))
                    print(
                        f"[E0-score] SKIP {tid} (already complete: calib={n_sc}, bd={n_bd}, prev_cu={prev_meta.get('est_cu_this_teacher', 0.0)})",
                        flush=True,
                    )
                    continue

            # Check pilot CU estimate before starting this teacher
            pilot_p = args.output_dir / f"{tid}_pilot.json"
            est_cu = 0.0
            bs = args.max_batch_seqs
            if pilot_p.is_file():
                pdata = json.loads(pilot_p.read_text(encoding="utf-8"))
                if pdata.get("oom_on_load") or (pdata.get("benchmarks") and not pdata.get("best_k16_batch_size_seqs")):
                    print(f"[E0-score] SKIP {tid}: pilot reported OOM on all K=16 configs.", flush=True)
                    continue
                est_cu = float(pdata.get("est_full_5000_cu_at_rate") or 0.0)
                if pdata.get("best_k16_batch_size_seqs"):
                    bs = int(pdata["best_k16_batch_size_seqs"])
            if cu_spent + est_cu > args.cu_budget_limit:
                print(
                    f"[E0-score] BUDGET GUARD STOP before {tid}: spent={cu_spent:.2f} + est={est_cu:.2f} > limit={args.cu_budget_limit:.2f} CU.",
                    flush=True,
                )
                break

            t_wall0 = time.perf_counter()
            model, tok, load_s = load_teacher(repo, rev, device, local_files_only=args.local_files_only)
            sc_meta = score_full_split_resumable(
                model,
                tok,
                sc_rows,
                sc_out,
                device=device,
                max_batch_seqs=bs,
            )
            bd_meta = score_full_split_resumable(
                model,
                tok,
                bd_rows,
                bd_out,
                device=device,
                max_batch_seqs=bs,
            )
            wall_s = time.perf_counter() - t_wall0
            run_cu_est = round((wall_s / 3600.0) * args.cu_per_hour, 3)
            cu_spent += run_cu_est
            run_meta = {
                "teacher_id": tid,
                "repo_or_path": repo,
                "revision": rev,
                "gpu_info": gpu_info,
                "model_load_s": load_s,
                "strat_calib": sc_meta,
                "blind_dev": bd_meta,
                "wall_s": round(wall_s, 2),
                "est_cu_this_teacher": run_cu_est,
                "cumulative_est_cu": round(cu_spent, 3),
                "scoring_conditions": SCORING_CONDITIONS,
            }
            (args.output_dir / f"{tid}_run_meta.json").write_text(
                json.dumps(run_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            print(
                f"[E0-score] DONE {tid}: load={load_s}s calib_rec_s={sc_meta['rec_per_s']} "
                f"bd_rec_s={bd_meta['rec_per_s']} wall={wall_s:.1f}s est_cu={run_cu_est} cum_cu={cu_spent:.2f}",
                flush=True,
            )
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
