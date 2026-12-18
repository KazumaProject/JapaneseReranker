"""Colab End-to-End Pipeline for 1M Hugging Face Japanese IME Ranking Dataset.

Stages:
  1. score_teacher : Stream raw Parquet shards from KazumaNaka/nazuna-ranking-dataset-v2,
                     score all K=16 candidates with a Japanese teacher (BF16 autocast on CUDA/MPS),
                     upload Zstd Parquet shards with `teacher_scores` to a Private HF Dataset repo,
                     and immediately delete local temporary shard files.
  2. train_ranker  : Load scored shards from HF (or local smoke dir), run ranking-specialized
                     Stage-2 fine-tuning (`train_stage2`) starting from Drive `v6_xsmall`/`v6_small`,
                     produce WiSE-FT interpolated checkpoints, and save to Drive (+ optional HF Model).

Guarantees:
  - Runs BF16 autocast on BOTH `cuda` and `mps` (no CUDA-only disable).
  - Strictly zero Viterbi double-counting (`use_viterbi_fusion=False`, pure LM teacher scores).
  - Mechanical shard-level resume + wall-clock budget guard (exit code 42).
  - Never uses AJIMEE or Anthy for training, scoring, or calibration.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib
import json
import math
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REQUIRED_PACKAGES: tuple[tuple[str, str], ...] = (
    ("torch", "torch"),
    ("transformers", "transformers"),
    ("tokenizers", "tokenizers"),
    ("sentencepiece", "sentencepiece"),
    ("safetensors", "safetensors"),
    ("pyarrow", "pyarrow"),
    ("huggingface_hub", "huggingface-hub"),
    ("yaml", "pyyaml"),
    ("numpy", "numpy"),
    ("typing_extensions", "typing-extensions"),
)

EXIT_CODE_BUDGET_STOP = 42


def _check_dependencies() -> None:
    missing: list[str] = []
    for mod_name, pip_name in REQUIRED_PACKAGES:
        try:
            importlib.import_module(mod_name)
        except Exception as exc:
            missing.append(f"{mod_name} ({pip_name}): {type(exc).__name__}: {exc}")
    if missing:
        print("[PREFLIGHT_FAILED] Missing packages:\n  - " + "\n  - ".join(missing), file=sys.stderr, flush=True)
        raise SystemExit(2)


_check_dependencies()

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors

from python.eval.run_phase_e0_teacher_bench import (
    E0_TEACHER_SPECS,
    load_teacher,
    score_records_chunked,
)
from python.train.modeling import autocast_context, load_or_init_model
from python.train.train_stage2 import (
    Stage2Config,
    Stage2ListwiseCollator,
    Stage2ListwiseDataset,
    compute_stage2_loss_from_active_logits,
    train_stage2,
)
from python.tokenizer.train_tokenizer import load_tokenizer
from python.utils.device import get_default_dtype, select_device

SCORED_PARQUET_SCHEMA = pa.schema([
    ("id", pa.string()),
    ("category", pa.string()),
    ("difficulty", pa.string()),
    ("style", pa.string()),
    ("left", pa.string()),
    ("reading", pa.string()),
    ("right", pa.string()),
    ("target", pa.string()),
    ("candidates", pa.list_(pa.string())),
    ("viterbi_scores", pa.list_(pa.float32())),
    ("label", pa.int32()),
    ("source", pa.string()),
    ("teacher_scores", pa.list_(pa.float32())),
    ("teacher_id", pa.string()),
])


def parse_shard_indices(spec: str, total_shards: int = 20) -> list[int]:
    spec = spec.strip()
    if not spec or spec.lower() == "all":
        return list(range(total_shards))
    out: list[int] = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
            out.extend(range(lo, hi + 1))
        else:
            out.append(int(part))
    return sorted(set(i for i in out if 0 <= i < total_shards))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def commit_with_retry(
    api: HfApi,
    *,
    repo_id: str,
    repo_type: str,
    operations: list[CommitOperationAdd],
    commit_message: str,
    check_path_in_repo: str | None = None,
    max_attempts: int = 5,
) -> None:
    for attempt in range(1, max_attempts + 1):
        try:
            api.create_commit(
                repo_id=repo_id,
                repo_type=repo_type,
                operations=operations,
                commit_message=commit_message,
            )
            return
        except Exception as exc:
            print(
                f"[hf][warn] Commit attempt {attempt}/{max_attempts} failed ({type(exc).__name__}: {exc})",
                flush=True,
            )
            time.sleep(min(60, 10 * attempt))
            if check_path_in_repo:
                try:
                    remote = set(api.list_repo_files(repo_id=repo_id, repo_type=repo_type))
                    if check_path_in_repo in remote:
                        print(f"[hf] Confirmed {check_path_in_repo} landed on remote.", flush=True)
                        return
                except Exception:
                    pass
    raise RuntimeError(f"Failed HF commit after {max_attempts} attempts: {commit_message}")


def run_stage1_score_teacher(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    device = select_device(args.device)
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    print(f"[stage1] device={device} | autocast_dtype={dtype} | teacher={args.teacher_id}", flush=True)

    # Resolve teacher spec (supports E0_TEACHER_SPECS key OR direct HF repo / local path)
    if args.teacher_id in E0_TEACHER_SPECS:
        spec = E0_TEACHER_SPECS[args.teacher_id]
        teacher_repo = spec["repo_id"]
        teacher_rev = spec["revision"]
    else:
        teacher_repo = args.teacher_id
        teacher_rev = None

    shard_indices = parse_shard_indices(args.shards, total_shards=args.total_shards)
    local_out_dir = Path(args.local_scored_dir) if args.local_scored_dir else None
    if local_out_dir is not None:
        local_out_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    remote_scored: set[str] = set()
    if not args.no_hf_upload:
        api.create_repo(repo_id=args.scored_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
        remote_scored = set(api.list_repo_files(repo_id=args.scored_dataset_repo, repo_type="dataset"))
        print(
            f"[stage1] HF scored repo ready: https://huggingface.co/datasets/{args.scored_dataset_repo} "
            f"(existing={len(remote_scored)})",
            flush=True,
        )

    pending_shards: list[int] = []
    for s_idx in shard_indices:
        rel_path = f"data/train-{s_idx:05d}-of-{args.total_shards:05d}.parquet"
        if not args.no_hf_upload and rel_path in remote_scored and not args.overwrite:
            print(f"[stage1] Skipping already scored remote shard: {rel_path}", flush=True)
            continue
        if local_out_dir is not None and (local_out_dir / f"train-{s_idx:05d}-of-{args.total_shards:05d}.parquet").is_file() and not args.overwrite:
            print(f"[stage1] Skipping already scored local shard: {rel_path}", flush=True)
            continue
        pending_shards.append(s_idx)

    if not pending_shards:
        print("[stage1] All requested shards are already scored. Nothing to do!", flush=True)
        return 0

    local_only = Path(teacher_repo).is_dir()
    model, tok, load_s = load_teacher(teacher_repo, teacher_rev, device=device, local_files_only=local_only)
    print(f"[stage1] Loaded teacher '{teacher_repo}' in {load_s:.1f}s (device={device})", flush=True)

    try:
        for s_idx in pending_shards:
            if args.max_wall_seconds > 0 and (time.monotonic() - t_start) >= args.max_wall_seconds:
                print(f"[stage1][BUDGET_STOP] Wall clock {time.monotonic() - t_start:.1f}s >= {args.max_wall_seconds}s", flush=True)
                return EXIT_CODE_BUDGET_STOP

            rel_path = f"data/train-{s_idx:05d}-of-{args.total_shards:05d}.parquet"
            t_shard = time.monotonic()
            with tempfile.TemporaryDirectory(prefix=f"stage1_s{s_idx:02d}_") as td:
                tdp = Path(td)
                raw_pq = Path(
                    hf_hub_download(
                        repo_id=args.raw_dataset_repo,
                        repo_type="dataset",
                        filename=rel_path,
                        local_dir=str(tdp),
                    )
                )
                tbl = pq.read_table(raw_pq)
                rows = tbl.to_pylist()
                if args.max_rows_per_shard > 0:
                    rows = rows[: args.max_rows_per_shard]
                print(f"[stage1] Scoring {rel_path} ({len(rows):,} rows, K={args.top_k})...", flush=True)

                chunk_size = max(32, int(args.score_chunk_rows))
                scored_rows: list[dict[str, Any]] = []
                teacher_top1_hits = 0
                for off in range(0, len(rows), chunk_size):
                    if args.max_wall_seconds > 0 and (time.monotonic() - t_start) >= args.max_wall_seconds:
                        print(f"[stage1][BUDGET_STOP] Mid-shard budget stop before row {off}; exiting cleanly (code 42).", flush=True)
                        return EXIT_CODE_BUDGET_STOP
                    chunk = rows[off : off + chunk_size]
                    scores_batch, score_s = score_records_chunked(
                        model,
                        tok,
                        chunk,
                        device=device,
                        max_batch_seqs=args.max_batch_seqs,
                        k_limit=args.top_k,
                    )
                    for rec, sc in zip(chunk, scores_batch, strict=True):
                        cands = list(rec["candidates"])[: args.top_k]
                        vits = [float(v) for v in rec["viterbi_scores"][: len(cands)]]
                        if len(sc) != len(cands):
                            raise RuntimeError(f"Teacher score count mismatch: {len(sc)} vs {len(cands)}")
                        if any(not math.isfinite(x) for x in sc):
                            raise RuntimeError(f"Non-finite teacher score encountered on id={rec.get('id')}")
                        lbl = int(rec["label"])
                        if 0 <= lbl < len(sc):
                            best_t = max(range(len(sc)), key=lambda i: sc[i])
                            if best_t == lbl:
                                teacher_top1_hits += 1
                        out_rec = {
                            "id": str(rec["id"]),
                            "category": str(rec["category"]),
                            "difficulty": str(rec["difficulty"]),
                            "style": str(rec.get("style", "")),
                            "left": str(rec.get("left", "")),
                            "reading": str(rec["reading"]),
                            "right": str(rec.get("right", "")),
                            "target": str(rec["target"]),
                            "candidates": cands,
                            "viterbi_scores": vits,
                            "label": lbl,
                            "source": str(rec.get("source", "")),
                            "teacher_scores": [float(x) for x in sc],
                            "teacher_id": str(args.teacher_id),
                        }
                        scored_rows.append(out_rec)
                    if (off // chunk_size) % 10 == 0 or off + len(chunk) >= len(rows):
                        done = len(scored_rows)
                        rate = done / max(time.monotonic() - t_shard, 1e-3)
                        print(
                            f"  [shard {s_idx:02d}] {done:,}/{len(rows):,} | {rate:.1f} rows/s | "
                            f"pure_teacher_top1={100.0 * teacher_top1_hits / max(done, 1):.2f}%",
                            flush=True,
                        )

                out_pq = (
                    (local_out_dir / f"train-{s_idx:05d}-of-{args.total_shards:05d}.parquet")
                    if local_out_dir is not None
                    else (tdp / f"scored_{s_idx:05d}.parquet")
                )
                out_tbl = pa.Table.from_pylist(scored_rows, schema=SCORED_PARQUET_SCHEMA)
                pq.write_table(out_tbl, out_pq, compression="zstd", compression_level=6)
                size_mib = out_pq.stat().st_size / (1024 * 1024)
                sha = sha256_file(out_pq)
                print(
                    f"[stage1] Wrote {out_pq.name} ({len(scored_rows):,} rows, {size_mib:.2f} MiB, "
                    f"pure_teacher_top1={100.0 * teacher_top1_hits / max(len(scored_rows), 1):.2f}%, sha256={sha[:12]})",
                    flush=True,
                )

                if not args.no_hf_upload:
                    commit_with_retry(
                        api,
                        repo_id=args.scored_dataset_repo,
                        repo_type="dataset",
                        operations=[CommitOperationAdd(path_in_repo=rel_path, path_or_fileobj=str(out_pq))],
                        commit_message=f"Add teacher-scored shard {s_idx:05d}/{args.total_shards:05d} ({args.teacher_id}, {len(scored_rows)} rows)",
                        check_path_in_repo=rel_path,
                    )
                    print(f"[stage1] Uploaded {rel_path} to {args.scored_dataset_repo} & deleted local temp shard!", flush=True)
    finally:
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()
    return 0


def verify_bf16_gradients(
    *,
    base_model_dir: Path,
    jsonl_path: Path,
    device: torch.device,
    max_candidates: int,
) -> dict[str, Any]:
    """Verify BF16 autocast forward + backward on CUDA/MPS yields finite loss and non-zero gradients."""
    dtype = torch.bfloat16 if device.type in ("cuda", "mps") else get_default_dtype(device)
    tokenizer = load_tokenizer(base_model_dir)
    model = load_or_init_model(base_model_dir, tokenizer).to(device=device, dtype=torch.float32)
    model.train()

    rows: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= 2:
                break
    assert rows, "No rows available for gradient check!"

    ds = Stage2ListwiseDataset(
        records=rows,
        tokenizer=tokenizer,
        mode="prose",
        seq_len=192,
        max_candidates=max_candidates,
    )
    collator = Stage2ListwiseCollator(tokenizer=tokenizer, seq_len=192)
    batch = collator([ds[i] for i in range(len(ds))])
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    cand_mask = batch["cand_mask"].to(device)
    sample_indices = batch["sample_indices"].to(device)
    cand_indices = batch["cand_indices"].to(device)
    labels = batch["labels"].to(device)
    teacher_scores = batch["teacher_scores"].to(device) if "teacher_scores" in batch else None
    teacher_mask = batch["teacher_mask"].to(device) if "teacher_mask" in batch else None
    active_mask = cand_mask > 0.5
    model.zero_grad(set_to_none=True)

    with autocast_context(device, dtype):
        hidden = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state[:, :-1, :]
        active_logits = model.lm_head(hidden[active_mask])
        loss, _list_loss, _lm_loss, _scores = compute_stage2_loss_from_active_logits(
            active_logits,
            input_ids,
            cand_mask,
            sample_indices,
            cand_indices,
            labels,
            alpha=0.0,
            tau=1.0,
            lm_lambda=0.10,
            teacher_scores=teacher_scores,
            teacher_mask=teacher_mask,
            teacher_kd_lambda=0.60,
            teacher_tau=1.4,
            hard_neg_margin=2.0,
            hard_neg_margin_lambda=0.35,
            teacher_entropy_weighting=True,
            stop_teacher_on_confident_mismatch=True,
        )
    assert torch.isfinite(loss), f"Non-finite loss in BF16 grad check: {loss}"
    loss.backward()

    nonzero_params = 0
    total_trainable = 0
    lm_head_grad_norm = 0.0
    max_grad_norm = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        total_trainable += 1
        if p.grad is not None:
            gn = float(p.grad.detach().float().norm().item())
            assert math.isfinite(gn), f"Non-finite grad on {name}"
            if gn > 0.0:
                nonzero_params += 1
                max_grad_norm = max(max_grad_norm, gn)
                if "lm_head" in name or "embed_tokens" in name:
                    lm_head_grad_norm = max(lm_head_grad_norm, gn)

    assert nonzero_params > 0, "FATAL: All trainable gradients are zero (possible .detach() leak)!"
    assert lm_head_grad_norm > 0.0, "FATAL: lm_head/embed_tokens gradient is zero!"
    result = {
        "device": str(device),
        "autocast_dtype": str(dtype),
        "loss": round(float(loss.detach().item()), 4),
        "nonzero_grad_params": nonzero_params,
        "total_trainable_params": total_trainable,
        "lm_head_grad_norm": round(lm_head_grad_norm, 6),
        "max_grad_norm": round(max_grad_norm, 6),
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    print(f"[grad-check] PASS: {json.dumps(result)}", flush=True)
    return result


def build_wise_ft_checkpoint(
    base_dir: Path,
    trained_dir: Path,
    out_dir: Path,
    alpha: float,
) -> Path:
    """Exact FP32 linear weight interpolation saved as BF16 HF checkpoint."""
    out_dir.mkdir(parents=True, exist_ok=True)
    base_sd = load_safetensors(str(base_dir / "model.safetensors"))
    trained_sd = load_safetensors(str(trained_dir / "model.safetensors"))
    merged: dict[str, torch.Tensor] = {}
    for k, v_tr in trained_sd.items():
        if k in base_sd and base_sd[k].shape == v_tr.shape and v_tr.is_floating_point():
            blended = (1.0 - alpha) * base_sd[k].float() + alpha * v_tr.float()
            merged[k] = blended.to(dtype=base_sd[k].dtype)
        else:
            merged[k] = v_tr
    save_safetensors(merged, str(out_dir / "model.safetensors"))
    for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer.model", "tokenizer_config.json"):
        src = trained_dir / fname
        if not src.is_file():
            src = base_dir / fname
        if src.is_file():
            shutil.copy2(src, out_dir / fname)
    print(f"[wise-ft] Saved alpha={alpha:.2f} merged checkpoint to {out_dir}", flush=True)
    return out_dir


def run_stage2_train_ranker(args: argparse.Namespace) -> int:
    t_start = time.monotonic()
    device = select_device(args.device)
    base_dir = Path(args.base_model_dir)
    for req in ("config.json", "model.safetensors", "tokenizer.model"):
        p = base_dir / req
        assert p.is_file(), f"Missing required base checkpoint file: {p}"

    output_root = Path(args.output_dir)
    output_root.mkdir(parents=True, exist_ok=True)
    student_out = output_root / "student_trained"
    shard_indices = parse_shard_indices(args.shards, total_shards=args.total_shards)

    with tempfile.TemporaryDirectory(prefix="stage2_train_data_") as td:
        tdp = Path(td)
        jsonl_path = tdp / "train_scored_mix.jsonl"
        total_written = 0

        with jsonl_path.open("w", encoding="utf-8") as out_f:
            for s_idx in shard_indices:
                rel_path = f"data/train-{s_idx:05d}-of-{args.total_shards:05d}.parquet"
                if args.local_scored_dir:
                    pq_file = Path(args.local_scored_dir) / f"train-{s_idx:05d}-of-{args.total_shards:05d}.parquet"
                    assert pq_file.is_file(), f"Missing local scored shard: {pq_file}"
                else:
                    pq_file = Path(
                        hf_hub_download(
                            repo_id=args.scored_dataset_repo,
                            repo_type="dataset",
                            filename=rel_path,
                            local_dir=str(tdp),
                        )
                    )
                tbl = pq.read_table(pq_file)
                rows = tbl.to_pylist()
                if args.max_rows_per_shard > 0:
                    rows = rows[: args.max_rows_per_shard]
                for r in rows:
                    cands = list(r["candidates"])[: args.top_k]
                    tscores = [float(t) for t in r["teacher_scores"][: len(cands)]]
                    vscores = [float(v) for v in r["viterbi_scores"][: len(cands)]]
                    lbl = int(r["label"])
                    if len(cands) < 2 or not (0 <= lbl < len(cands)):
                        continue
                    if len(tscores) != len(cands) or any(not math.isfinite(x) for x in tscores):
                        continue
                    rec = {
                        "left": r.get("left", ""),
                        "right": r.get("right", ""),
                        "reading": r["reading"],
                        "target": r["target"],
                        "candidates": cands,
                        "viterbi_scores": vscores,
                        "teacher_scores": tscores,
                        "label": lbl,
                        "style": r.get("style", ""),
                    }
                    out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    total_written += 1
                if not args.local_scored_dir:
                    pq_file.unlink(missing_ok=True)
                print(f"[stage2] Loaded shard {s_idx:02d} -> cumulative train rows = {total_written:,}", flush=True)

        assert total_written > 0, "No valid training rows loaded!"

        grad_report: dict[str, Any] | None = None
        if args.verify_grad_check:
            grad_report = verify_bf16_gradients(
                base_model_dir=base_dir,
                jsonl_path=jsonl_path,
                device=device,
                max_candidates=args.top_k,
            )

        remaining_wall = None
        if args.max_wall_seconds > 0:
            remaining_wall = max(60.0, args.max_wall_seconds - (time.monotonic() - t_start))

        resume_ckpt: Path | None = None
        if args.resume_from_checkpoint:
            resume_ckpt = Path(args.resume_from_checkpoint)
            assert (resume_ckpt / "training_state.pt").is_file(), (
                f"Missing training_state.pt in resume checkpoint: {resume_ckpt}"
            )
        elif args.auto_resume and (student_out / "training_state.pt").is_file():
            resume_ckpt = student_out
            print(f"[stage2] Auto-resuming from existing checkpoint: {resume_ckpt}", flush=True)

        cfg = Stage2Config(
            input_paths=(jsonl_path,),
            tokenizer_dir=base_dir,
            output_dir=student_out,
            model_path_or_config=base_dir,
            resume_from_checkpoint=resume_ckpt,
            mode="prose",
            seq_len=192,
            max_left_chars=64,
            max_right_chars=24,
            max_candidates=args.top_k,
            length_penalty_alpha=0.0,
            temperature_tau=1.0,
            lm_loss_lambda=0.10,
            use_viterbi_fusion=False,
            teacher_kd_lambda=args.teacher_kd_lambda,
            teacher_tau=args.teacher_tau,
            ref_kl_lambda=args.ref_kl_lambda,
            hard_neg_margin=args.hard_neg_margin,
            hard_neg_margin_lambda=args.hard_neg_margin_lambda,
            batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum,
            max_lr=args.max_lr,
            min_lr_ratio=0.05,
            weight_decay=0.01,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps if args.max_steps > 0 else None,
            epochs=args.epochs,
            max_grad_norm=1.0,
            save_every_steps=args.save_every_steps,
            device=args.device,
            seed=args.seed,
            embed_lr_scale=0.1,
            freeze_embeddings=False,
            stop_teacher_on_confident_mismatch=True,
            teacher_mismatch_threshold=0.2,
            teacher_entropy_weighting=True,
            max_wall_seconds=remaining_wall,
        )
        print(
            f"[stage2] Starting train_stage2: rows={total_written:,}, K={args.top_k}, "
            f"lr={args.max_lr}, epochs={args.epochs}, max_steps={cfg.max_steps}, device={device}",
            flush=True,
        )
        train_res = train_stage2(cfg)
        print(
            f"[stage2] Finished train_stage2: steps={train_res.global_step}, "
            f"final_loss={train_res.final_loss:.4f}, stopped_by_wall_budget={train_res.stopped_by_wall_budget}, "
            f"checkpoint={student_out}",
            flush=True,
        )

    if train_res.stopped_by_wall_budget:
        partial_summary = {
            "stage": "train_ranker",
            "device": str(device),
            "base_model_dir": str(base_dir),
            "train_rows": total_written,
            "global_step": int(train_res.global_step),
            "final_loss": float(train_res.final_loss),
            "stopped_by_wall_budget": True,
            "elapsed_sec": round(time.monotonic() - t_start, 1),
            "student_dir": str(student_out),
            "grad_check": grad_report,
        }
        (output_root / "train_summary.json").write_text(
            json.dumps(partial_summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(
            f"[stage2][BUDGET_STOP] Saved resumable checkpoint at {student_out} (step={train_res.global_step}); "
            "skipping final WiSE-FT / HF upload until training completes.",
            flush=True,
        )
        return EXIT_CODE_BUDGET_STOP

    # Produce WiSE-FT merged checkpoints (alpha=0.60 and alpha=0.80)
    wise_dirs: dict[str, str] = {}
    for alpha in (0.60, 0.80):
        tag = f"wise_a{int(round(alpha * 100)):02d}"
        w_dir = build_wise_ft_checkpoint(base_dir, student_out, output_root / tag, alpha=alpha)
        wise_dirs[tag] = str(w_dir)

    summary = {
        "stage": "train_ranker",
        "device": str(device),
        "base_model_dir": str(base_dir),
        "train_rows": total_written,
        "global_step": int(train_res.global_step),
        "final_loss": float(train_res.final_loss),
        "elapsed_sec": round(time.monotonic() - t_start, 1),
        "student_dir": str(student_out),
        "wise_ft_dirs": wise_dirs,
        "grad_check": grad_report,
    }
    (output_root / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[stage2] Summary saved to {output_root / 'train_summary.json'}", flush=True)

    if args.push_model_repo and not args.no_hf_upload:
        api = HfApi()
        api.create_repo(repo_id=args.push_model_repo, repo_type="model", private=True, exist_ok=True)
        for sub_name, sub_dir in [("full", student_out), ("wise_a60", output_root / "wise_a60"), ("wise_a80", output_root / "wise_a80")]:
            api.upload_folder(
                folder_path=str(sub_dir),
                path_in_repo=f"{args.run_id}/{sub_name}",
                repo_id=args.push_model_repo,
                repo_type="model",
                commit_message=f"Upload {args.run_id}/{sub_name} (steps={train_res.global_step})",
            )
        print(f"[stage2] Uploaded checkpoints to https://huggingface.co/{args.push_model_repo}", flush=True)

    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="HF 1M Ranking Dataset Teacher KD + Stage-2 Ranker Colab Runner")
    sub = p.add_subparsers(dest="stage", required=True)

    s1 = sub.add_parser("score_teacher")
    s1.add_argument("--raw-dataset-repo", default="KazumaNaka/nazuna-ranking-dataset-v2")
    s1.add_argument("--scored-dataset-repo", default="KazumaNaka/nazuna-ranking-dataset-v2-scored")
    s1.add_argument("--teacher-id", default="T0_llmjp_1_8b")
    s1.add_argument("--shards", default="0-3")
    s1.add_argument("--total-shards", type=int, default=20)
    s1.add_argument("--top-k", type=int, default=16)
    s1.add_argument("--max-rows-per-shard", type=int, default=0)
    s1.add_argument("--score-chunk-rows", type=int, default=512)
    s1.add_argument("--max-batch-seqs", type=int, default=128)
    s1.add_argument("--max-wall-seconds", type=float, default=0.0)
    s1.add_argument("--device", default=None)
    s1.add_argument("--local-scored-dir", default="")
    s1.add_argument("--no-hf-upload", action="store_true")
    s1.add_argument("--overwrite", action="store_true")

    s2 = sub.add_parser("train_ranker")
    s2.add_argument("--scored-dataset-repo", default="KazumaNaka/nazuna-ranking-dataset-v2-scored")
    s2.add_argument("--local-scored-dir", default="")
    s2.add_argument("--base-model-dir", required=True)
    s2.add_argument("--output-dir", required=True)
    s2.add_argument("--run-id", default="hf1m_run")
    s2.add_argument("--shards", default="0-3")
    s2.add_argument("--total-shards", type=int, default=20)
    s2.add_argument("--top-k", type=int, default=16)
    s2.add_argument("--max-rows-per-shard", type=int, default=0)
    s2.add_argument("--batch-size", type=int, default=8)
    s2.add_argument("--grad-accum", type=int, default=2)
    s2.add_argument("--max-lr", type=float, default=1.5e-5)
    s2.add_argument("--warmup-steps", type=int, default=200)
    s2.add_argument("--epochs", type=int, default=1)
    s2.add_argument("--max-steps", type=int, default=0)
    s2.add_argument("--save-every-steps", type=int, default=1000)
    s2.add_argument("--teacher-kd-lambda", type=float, default=0.60)
    s2.add_argument("--teacher-tau", type=float, default=1.4)
    s2.add_argument("--ref-kl-lambda", type=float, default=0.05)
    s2.add_argument("--hard-neg-margin", type=float, default=2.0)
    s2.add_argument("--hard-neg-margin-lambda", type=float, default=0.35)
    s2.add_argument("--max-wall-seconds", type=float, default=0.0)
    s2.add_argument("--device", default=None)
    s2.add_argument("--seed", type=int, default=20261218)
    s2.add_argument("--verify-grad-check", action="store_true")
    s2.add_argument("--resume-from-checkpoint", default="")
    s2.add_argument("--auto-resume", action="store_true")
    s2.add_argument("--push-model-repo", default="")
    s2.add_argument("--no-hf-upload", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    import huggingface_hub
    import safetensors
    import transformers

    print(
        f"[env] python={sys.version.split()[0]} | torch={torch.__version__} | "
        f"transformers={transformers.__version__} | huggingface_hub={huggingface_hub.__version__} | "
        f"pyarrow={pa.__version__} | safetensors={safetensors.__version__}",
        flush=True,
    )
    args = build_parser().parse_args(argv)
    if args.stage == "score_teacher":
        return run_stage1_score_teacher(args)
    if args.stage == "train_ranker":
        return run_stage2_train_ranker(args)
    raise ValueError(f"Unknown stage: {args.stage}")


if __name__ == "__main__":
    raise SystemExit(main())
