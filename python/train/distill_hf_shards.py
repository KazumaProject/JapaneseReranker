"""Cross-shard Tiered LCP-Exact 2-Teacher Distillation over HF Parquet Shards (Design v4.1).

Key v4.1 guarantees (resolving V4-C2, V4-H2, V4-M1):
  1. **100% Native-Japanese 2-Teacher Calibration (V4-H2)**:
       - Tier-1 (distill_tier==1, 2.0M rows): Qwen/Qwen2.5-14B (0.5) + llm-jp/llm-jp-3-13b (0.5), T=1.5
       - Tier-2 (distill_tier==2, 1.75M rows): Qwen/Qwen2.5-7B (0.5) + llm-jp/llm-jp-3-3.7b (0.5), T=1.6
       - Tier-3 (distill_tier==3, 0.25M style_orthography): 0 CU (teacher_scores=None, masked in Stage 2)
  2. **Crash-Proof 8-Shard Batched HF Persistence (V4-C2)**:
       - Each teacher saves compact raw scores to ``stage2_k16_scores/{teacher_slug}/shard_XXX.parquet``
         and pushes every ``upload_every_shards`` (default 8) shards in a SINGLE commit (<=20 commits
         per teacher, well under HF 128 commits/h limit; max disconnect loss < 8 shards).
       - On Colab resume, already-pushed per-teacher score shards are auto-downloaded & skipped.
  3. **LCP-Exact Prefix-Shared Scoring**:
       - Preserves exact cross-boundary tokenization while sharing prefix KV cache across K=16
         candidates (~2x faster, <5e-3 nat parity vs full forward).
  4. **B3 Zero-Ctx Dual-Teacher Consensus Filter**:
       - Drops Train B3 rescue rows where either Tier-1 teacher fails to rank ``label`` #1 with
         margin >= ``b3_consensus_margin`` (0.5 nat).
  5. **CU Micro-Benchmark Telemetry Guard**:
       - Logs real ``rows/s`` and projected total CU; aborts cleanly if projected CU exceeds
         ``--cu-budget-guard``.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import math
import re
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.precompute_teacher import score_candidates_lcp_prefix_shared
from python.utils.device import get_default_dtype, select_device


def teacher_slug(model_id: str) -> str:
    return re.sub(r"[^a-zA-Z0-9._-]+", "_", model_id).strip("_").lower()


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


def _write_score_shard(path: Path, scored: dict[int, list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    idxs = sorted(scored.keys())
    tbl = pa.table(
        {
            "row_idx": pa.array(idxs, type=pa.int32()),
            "scores": pa.array([scored[i] for i in idxs], type=pa.list_(pa.float32())),
        }
    )
    tmp = path.with_suffix(".parquet.tmp")
    pq.write_table(tbl, tmp, compression="zstd")
    tmp.replace(path)


def _read_score_shard(path: Path) -> dict[int, list[float]]:
    if not path.is_file():
        return {}
    tbl = pq.read_table(path)
    idxs = tbl.column("row_idx").to_pylist()
    scs = tbl.column("scores").to_pylist()
    return {int(i): [float(x) for x in s] for i, s in zip(idxs, scs, strict=True)}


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
) -> tuple[dict[int, list[float]], float]:
    """Score selected row indices with LCP-Exact Prefix-Shared scoring; returns (scores, rows_per_sec)."""
    if not row_indices:
        return {}, 0.0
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
    return out, n / elapsed_tot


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
) -> list[str]:
    """Run crash-proof cross-shard 2-teacher tiered distillation over HF stage2_k16_raw/*.parquet."""
    api = HfApi()
    repo_files = set(api.list_repo_files(repo_id=hf_repo, repo_type="dataset"))
    raw_shards = sorted(
        f for f in repo_files if f.startswith("stage2_k16_raw/") and f.endswith(".parquet")
    )
    if not raw_shards:
        raise FileNotFoundError(f"No stage2_k16_raw/*.parquet files found in HF dataset {hf_repo}")

    if shard_filter:
        allowed = set(shard_filter)
        raw_shards = [f for f in raw_shards if Path(f).name in allowed or f in allowed]

    pending: list[str] = []
    for raw_rel in raw_shards:
        distill_rel = f"stage2_k16_distill/{Path(raw_rel).name}"
        if distill_rel in repo_files:
            print(f"[distill-hf] SKIP already distilled on HF: {distill_rel}", flush=True)
            continue
        pending.append(raw_rel)
        if max_shards > 0 and len(pending) >= max_shards:
            break

    if not pending:
        print("[distill-hf] All requested shards already distilled on HF.", flush=True)
        return []

    work_dir.mkdir(parents=True, exist_ok=True)
    scores_root = work_dir / "scores"
    scores_root.mkdir(parents=True, exist_ok=True)

    # Download pending raw shards
    local_raw_paths: dict[str, Path] = {}
    for raw_rel in pending:
        local_raw_paths[raw_rel] = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=raw_rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_cache"),
            )
        )

    def _load_shard_rows(raw_rel: str) -> list[dict[str, Any]]:
        rows = pq.read_table(local_raw_paths[raw_rel]).to_pylist()
        if max_rows_per_shard > 0:
            rows = rows[:max_rows_per_shard]
        return rows

    def _score_tier_pass(tier_id: int, models: Sequence[str]) -> None:
        if not models or combine_only:
            return
        device = select_device(device_name)
        dtype = torch.bfloat16 if device.type in ("cuda", "mps") else get_default_dtype(device)

        for m_idx, model_id in enumerate(models):
            slug = f"t{tier_id}_{teacher_slug(model_id)}"
            local_slug_dir = scores_root / slug
            local_slug_dir.mkdir(parents=True, exist_ok=True)
            repo_slug_dir = f"stage2_k16_scores/{slug}"

            # Check which shards already exist locally or on HF
            need_shards: list[tuple[str, list[int]]] = []
            for raw_rel in pending:
                shard_name = Path(raw_rel).name
                local_fp = local_slug_dir / shard_name
                remote_rel = f"{repo_slug_dir}/{shard_name}"
                if local_fp.is_file():
                    continue
                if remote_rel in repo_files:
                    dl_path = Path(
                        hf_hub_download(
                            repo_id=hf_repo,
                            filename=remote_rel,
                            repo_type="dataset",
                            local_dir=str(work_dir / "hf_cache"),
                        )
                    )
                    local_fp.write_bytes(dl_path.read_bytes())
                    continue
                rows = _load_shard_rows(raw_rel)
                target_idxs = [i for i, r in enumerate(rows) if int(r.get("distill_tier", 1)) == tier_id]
                if target_idxs:
                    need_shards.append((raw_rel, target_idxs))
                else:
                    # Write empty score shard so combine pass knows it was cleanly handled
                    _write_score_shard(local_fp, {})

            if not need_shards:
                print(f"[distill-hf] Tier-{tier_id} teacher {model_id}: all {len(pending)} shards already cached/on HF.", flush=True)
                continue

            print(
                f"[distill-hf] === Tier-{tier_id} Teacher {m_idx + 1}/{len(models)}: {model_id} "
                f"across {len(need_shards)} shards on {device} ({dtype}) ===",
                flush=True,
            )
            model, tokenizer = _load_teacher(model_id, device, dtype)
            staged_uploads: list[str] = []
            checked_cu_guard = False
            try:
                for raw_rel, target_idxs in need_shards:
                    shard_name = Path(raw_rel).name
                    rows = _load_shard_rows(raw_rel)
                    scored, rate = _score_rows_with_loaded_teacher(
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
                    _write_score_shard(local_slug_dir / shard_name, scored)
                    staged_uploads.append(shard_name)

                    if not checked_cu_guard and rate > 0.0:
                        checked_cu_guard = True
                        est_rows_all = len(target_idxs) * len(need_shards)
                        est_hours = est_rows_all / rate / 3600.0
                        est_cu = est_hours * cu_per_hour
                        print(
                            f"[cu-telemetry] {slug}: measured={rate:.2f} rows/s | "
                            f"remaining_rows={est_rows_all:,} | projected={est_hours:.2f}h (~{est_cu:.1f} CU)",
                            flush=True,
                        )
                        if cu_budget_guard > 0.0 and est_cu > cu_budget_guard:
                            raise RuntimeError(
                                f"CU budget guard tripped for {slug}: projected {est_cu:.1f} CU > guard {cu_budget_guard:.1f} CU. "
                                f"Check batch_size/FlashAttention-2 before continuing."
                            )

                    if not dry_run_no_upload and len(staged_uploads) >= max(1, upload_every_shards):
                        _flush_batch_to_hf(
                            api,
                            hf_repo,
                            local_slug_dir,
                            repo_slug_dir,
                            staged_uploads,
                            f"Persist {slug} scores ({len(staged_uploads)} shards)",
                        )
                        for sname in staged_uploads:
                            repo_files.add(f"{repo_slug_dir}/{sname}")
                        staged_uploads.clear()

                if not dry_run_no_upload and staged_uploads:
                    _flush_batch_to_hf(
                        api,
                        hf_repo,
                        local_slug_dir,
                        repo_slug_dir,
                        staged_uploads,
                        f"Persist final {slug} scores ({len(staged_uploads)} shards)",
                    )
                    for sname in staged_uploads:
                        repo_files.add(f"{repo_slug_dir}/{sname}")
                    staged_uploads.clear()
            finally:
                _unload_teacher(model, tokenizer, device)

    # Pass 1: Tier-1 teachers (2-teacher 14B + 13B)
    _score_tier_pass(1, teacher_models)
    # Pass 2: Tier-2 teachers (2-teacher 7B + 3.7B)
    _score_tier_pass(2, tier2_teacher_models)

    # Pass 3: Fast CPU combine + B3 dual-teacher consensus filter + batched upload to stage2_k16_distill/
    t1_slugs = [f"t1_{teacher_slug(m)}" for m in teacher_models]
    t2_slugs = [f"t2_{teacher_slug(m)}" for m in tier2_teacher_models]
    distilled_dir = work_dir / "distilled"
    distilled_dir.mkdir(parents=True, exist_ok=True)

    completed_now: list[str] = []
    staged_distill: list[str] = []
    for raw_rel in pending:
        shard_name = Path(raw_rel).name
        distill_rel = f"stage2_k16_distill/{shard_name}"
        rows = _load_shard_rows(raw_rel)

        # Ensure all per-teacher score files are present locally (download from HF if combine_only)
        t1_maps: list[dict[int, list[float]]] = []
        for slug in t1_slugs:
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
            t1_maps.append(_read_score_shard(fp))

        t2_maps: list[dict[int, list[float]]] = []
        for slug in t2_slugs:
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
            t2_maps.append(_read_score_shard(fp))

        kept_rows: list[dict[str, Any]] = []
        b3_dropped = 0
        t1_ents: list[float] = []
        t2_ents: list[float] = []

        for i, row in enumerate(rows):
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
                row["teacher_scores"] = combined
                row["teacher_scores_per_model"] = per_m
                t1_ents.append(_normalized_entropy(combined))
                kept_rows.append(row)
            elif tier == 2 and t2_maps and all(i in m for m in t2_maps):
                per_m2 = [m[i] for m in t2_maps]
                combined2 = combine_ensemble_scores(per_m2, tier2_teacher_weights, tier2_teacher_temps)
                row["teacher_scores"] = combined2
                row["teacher_scores_per_model"] = per_m2
                t2_ents.append(_normalized_entropy(combined2))
                kept_rows.append(row)
            else:
                row["teacher_scores"] = None
                row["teacher_scores_per_model"] = None
                kept_rows.append(row)

        t1_mean_e = sum(t1_ents) / max(1, len(t1_ents))
        t2_mean_e = sum(t2_ents) / max(1, len(t2_ents))
        print(
            f"[distill-hf] {shard_name}: kept={len(kept_rows):,}/{len(rows):,} (b3_consensus_dropped={b3_dropped}) | "
            f"mean_norm_entropy Tier1={t1_mean_e:.3f} Tier2={t2_mean_e:.3f}",
            flush=True,
        )

        local_out = distilled_dir / shard_name
        tmp_out = local_out.with_suffix(".parquet.tmp")
        pq.write_table(pa.Table.from_pylist(kept_rows), tmp_out, compression="zstd")
        tmp_out.replace(local_out)
        staged_distill.append(shard_name)
        completed_now.append(distill_rel)

        if not dry_run_no_upload and len(staged_distill) >= max(1, upload_every_shards):
            _flush_batch_to_hf(
                api,
                hf_repo,
                distilled_dir,
                "stage2_k16_distill",
                staged_distill,
                f"Add v4.1 2-teacher distilled shards ({len(staged_distill)} shards)",
            )
            staged_distill.clear()

    if not dry_run_no_upload and staged_distill:
        _flush_batch_to_hf(
            api,
            hf_repo,
            distilled_dir,
            "stage2_k16_distill",
            staged_distill,
            f"Add final v4.1 2-teacher distilled shards ({len(staged_distill)} shards)",
        )
        staged_distill.clear()

    print(f"[distill-hf] Finished. Newly distilled shards: {len(completed_now)}", flush=True)
    return completed_now


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Cross-shard v4.1 2-teacher tiered LCP-exact distillation over HF Parquet shards.")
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
    ap.add_argument("--cu-budget-guard", type=float, default=0.0)
    ap.add_argument("--cu-per-hour", type=float, default=15.0)
    ap.add_argument("--combine-only", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-seq-len", type=int, default=192)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--shards", nargs="*", default=[])
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--max-rows-per-shard", type=int, default=0)
    ap.add_argument("--dry-run-no-upload", action="store_true")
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
    )


if __name__ == "__main__":
    main()
