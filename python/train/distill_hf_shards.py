"""Resumable multi-teacher distillation over Hugging Face Parquet shards (Colab A100/L4).

For each ``stage2_k16_raw/shard_XXX.parquet`` in ``--hf-repo``:
  1. Checks if ``stage2_k16_distill/shard_XXX.parquet`` already exists on HF -> skips if done.
  2. Downloads the raw shard locally.
  3. Scores every candidate (K<=16) sequentially with each teacher in ``--teacher-models``
     (default: ``Qwen/Qwen2.5-14B`` + ``llm-jp/llm-jp-3-13b``) in ``bf16`` with active-logit
     projection (zero full-vocab logit allocation) and combines temperature-scaled log-softmax
     distributions into ``teacher_scores`` (plus raw ``teacher_scores_per_model``).
  4. Writes the distilled Parquet shard atomically and uploads it immediately to HF so Colab
     session interruptions lose at most the single in-progress shard.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import HfApi, hf_hub_download
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.precompute_teacher import score_candidates_with_teacher_model
from python.utils.device import get_default_dtype, select_device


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


def distill_parquet_shard(
    raw_parquet: Path,
    out_parquet: Path,
    *,
    teacher_models: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    batch_size: int = 16,
    max_seq_len: int = 192,
    device_name: str | None = None,
    max_rows: int = 0,
) -> int:
    table = pq.read_table(raw_parquet)
    rows: list[dict[str, Any]] = table.to_pylist()
    if max_rows > 0:
        rows = rows[:max_rows]
    if not rows:
        raise ValueError(f"Empty raw shard: {raw_parquet}")

    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else get_default_dtype(device)

    all_per_model: list[list[list[float]]] = [[] for _ in teacher_models]

    for m_idx, model_id in enumerate(teacher_models):
        t0 = time.monotonic()
        print(f"[distill] Loading teacher {m_idx + 1}/{len(teacher_models)}: {model_id} on {device} ({dtype})", flush=True)
        tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
        load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
        if __import__("importlib.util").util.find_spec("accelerate") is not None:
            load_kwargs["low_cpu_mem_usage"] = True
        model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        model.to(device)
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)

        n = len(rows)
        scored_rows: list[list[float]] = [[] for _ in range(n)]
        super_size = batch_size * 16
        done = 0
        for s_start in range(0, n, super_size):
            s_end = min(n, s_start + super_size)
            # Sort by sequence length inside each super-batch to minimize padding waste.
            order = sorted(
                range(s_start, s_end),
                key=lambda i: (
                    len(rows[i].get("left", ""))
                    + len(rows[i].get("right", ""))
                    + max((len(c) for c in rows[i].get("candidates", [])), default=0)
                ),
            )
            for b_off in range(0, len(order), batch_size):
                idxs = order[b_off : b_off + batch_size]
                batch = [rows[i] for i in idxs]
                batch_scores = score_candidates_with_teacher_model(
                    model,
                    tokenizer,
                    batch,
                    device=device,
                    dtype=dtype,
                    max_seq_len=max_seq_len,
                )
                for i, sc in zip(idxs, batch_scores, strict=True):
                    if not all(math.isfinite(x) for x in sc):
                        raise RuntimeError(f"Non-finite teacher score for {model_id} at row {i}: {sc}")
                    scored_rows[i] = sc
                done += len(idxs)
                if (done // batch_size) % 100 == 0 or done >= n:
                    elapsed = max(time.monotonic() - t0, 1e-6)
                    rate = done / elapsed
                    eta_min = (n - done) / max(rate, 1e-6) / 60.0
                    print(
                        f"[distill] {model_id}: {done:,}/{n:,} ({100.0 * done / n:.1f}%) | "
                        f"{rate:.1f} rows/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

        all_per_model[m_idx] = scored_rows
        del model
        del tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

    for i, row in enumerate(rows):
        per_m = [all_per_model[m][i] for m in range(len(teacher_models))]
        row["teacher_scores"] = combine_ensemble_scores(per_m, teacher_weights, teacher_temps)
        row["teacher_scores_per_model"] = per_m

    out_parquet.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_parquet.with_suffix(".parquet.tmp")
    pq.write_table(pa.Table.from_pylist(rows), tmp, compression="zstd")
    tmp.replace(out_parquet)
    return len(rows)


def run_hf_shard_distillation(
    *,
    hf_repo: str,
    work_dir: Path,
    teacher_models: Sequence[str],
    teacher_weights: Sequence[float],
    teacher_temps: Sequence[float],
    batch_size: int = 16,
    max_seq_len: int = 192,
    device_name: str | None = None,
    shard_filter: Sequence[str] = (),
    max_shards: int = 0,
    max_rows_per_shard: int = 0,
    dry_run_no_upload: bool = False,
) -> list[str]:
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

    completed_now: list[str] = []
    work_dir.mkdir(parents=True, exist_ok=True)

    for raw_rel in raw_shards:
        shard_name = Path(raw_rel).name
        distill_rel = f"stage2_k16_distill/{shard_name}"
        if distill_rel in repo_files:
            print(f"[distill-hf] SKIP already distilled on HF: {distill_rel}", flush=True)
            continue

        print(f"[distill-hf] Downloading {raw_rel} from {hf_repo}...", flush=True)
        local_raw = Path(
            hf_hub_download(
                repo_id=hf_repo,
                filename=raw_rel,
                repo_type="dataset",
                local_dir=str(work_dir / "hf_cache"),
            )
        )
        local_out = work_dir / "distilled" / shard_name
        n_rows = distill_parquet_shard(
            local_raw,
            local_out,
            teacher_models=teacher_models,
            teacher_weights=teacher_weights,
            teacher_temps=teacher_temps,
            batch_size=batch_size,
            max_seq_len=max_seq_len,
            device_name=device_name,
            max_rows=max_rows_per_shard,
        )
        if not dry_run_no_upload:
            print(f"[distill-hf] Uploading {distill_rel} ({n_rows:,} rows) to {hf_repo}...", flush=True)
            api.upload_file(
                path_or_fileobj=str(local_out),
                path_in_repo=distill_rel,
                repo_id=hf_repo,
                repo_type="dataset",
                commit_message=f"Add distilled shard {shard_name} ({n_rows} rows)",
            )
            repo_files.add(distill_rel)
        completed_now.append(distill_rel)
        if max_shards > 0 and len(completed_now) >= max_shards:
            break

    print(f"[distill-hf] Finished. Newly distilled shards: {len(completed_now)}", flush=True)
    return completed_now


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Resumable multi-teacher distillation over HF Parquet shards.")
    ap.add_argument("--hf-repo", type=str, required=True)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/nazuna_distill_work"))
    ap.add_argument(
        "--teacher-models",
        nargs="+",
        default=["Qwen/Qwen2.5-14B", "llm-jp/llm-jp-3-13b"],
    )
    ap.add_argument("--teacher-weights", nargs="+", type=float, default=[0.5, 0.5])
    ap.add_argument("--teacher-temps", nargs="+", type=float, default=[1.5, 1.5])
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
    run_hf_shard_distillation(
        hf_repo=args.hf_repo,
        work_dir=args.work_dir,
        teacher_models=args.teacher_models,
        teacher_weights=args.teacher_weights,
        teacher_temps=args.teacher_temps,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device_name=args.device,
        shard_filter=args.shards,
        max_shards=args.max_shards,
        max_rows_per_shard=args.max_rows_per_shard,
        dry_run_no_upload=args.dry_run_no_upload,
    )


if __name__ == "__main__":
    main()
