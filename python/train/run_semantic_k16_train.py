"""End-to-end Colab training runner for Nazuna Semantic-K16 v4.1 (2,000 CU Production Scale).

Stages (resolving all 23 adversarial findings across Rounds #1-#3):
  1. Download Base V6 checkpoint (``KazumaNaka/nazuna``) & HF dataset (``--hf-repo``), preferring
     pre-tokenized uint16 Stage 1.5 shards (``stage1_5_tokens_{tier}/``) for zero-overhead startup.
  2. Stage 1.5: 4.0B-token single-document semantic continued pretraining (zero cross-doc attention,
     uint16 memmap, 4096-token chunked FP32 KL loss, Base V6 Online KD ``kd_alpha=0.25``, periodic
     10k-step Dev Val + weight-norm telemetry) + Stage 1.5 Dev Val Gate.
  3. Stage 2: 4.0M unique K=16 rows x 1.0 epoch (fork-safe Arrow IPC mmap, decoupled
     ``ref_model_path=stage1_5_ckpt`` vs ``eval_baseline_model_path=base_v6``, Style-Teacher
     deconfliction, resumable sampler, batched GPU 7-slice Dev Val).
  4. Stage 3: Dual-Anchor 2D WiSE-FT GPU sweep (``anchor in {stage1_5, base_v6}`` x ``alphas`` x
     ``embed_alphas``) measured against Base V6 on Dev Selection Val.
  5. Optional imatrix (16,000 balanced lines, 512 chunks) + Q8_0 shared-embedding mixed GGUF export
     and optional HF model push.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch
from huggingface_hub import HfApi, snapshot_download

from python.eval.validation import load_rows, paired_metrics
from python.tokenizer.train_tokenizer import load_tokenizer
from python.train.modeling import load_or_init_model
from python.train.train_stage1_lm import Stage1LMConfig, train_stage1_lm
from python.train.train_stage2 import (
    Stage2Config,
    train_stage2,
    validation_hits_batched,
)
from python.utils.device import get_default_dtype, select_device

TIER_SPECS: dict[str, dict[str, Any]] = {
    "xsmall": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "xsmall",
        "stage2_config": "configs/train_semantic_k16_xsmall.yaml",
        "stage1_5_lr": 8.0e-5,
        "stage1_5_max_steps": 68360,
        "stage1_5_batch_size": 128,
        "stage1_5_grad_accum": 4,
        "stage1_5_embed_lr_scale": 0.20,
        "stage1_5_weight_decay": 0.05,
        "export_tier": "xsmall",
    },
    "small": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "small",
        "stage2_config": "configs/train_semantic_k16_small.yaml",
        "stage1_5_lr": 5.0e-5,
        "stage1_5_max_steps": 68360,
        "stage1_5_batch_size": 128,
        "stage1_5_grad_accum": 4,
        "stage1_5_embed_lr_scale": 0.15,
        "stage1_5_weight_decay": 0.05,
        "export_tier": "small",
    },
}


def _find_latest_checkpoint(parent: Path) -> Path | None:
    if not parent.is_dir():
        return None
    ckpts: list[tuple[int, Path]] = []
    for p in parent.iterdir():
        if p.is_dir() and p.name.startswith("checkpoint-"):
            try:
                step = int(p.name.split("-", 1)[1])
                if (p / "training_state.pt").is_file() or (p / "model.safetensors").is_file():
                    ckpts.append((step, p))
            except ValueError:
                continue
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


def _ensure_dataset(
    tier: str,
    hf_dataset_repo: str | None,
    local_dataset_dir: Path | None,
    work_dir: Path,
    *,
    use_raw_stage2_if_no_distill: bool = False,
) -> tuple[Path, Path | None, Path, list[Path]]:
    """Return (stage1_5_input_dir, stage1_5_text_dir_or_none, stage2_dir, val_files)."""
    pretok_subdir = f"stage1_5_tokens_{tier}"
    if local_dataset_dir is not None and local_dataset_dir.is_dir():
        root = local_dataset_dir
    elif hf_dataset_repo:
        root = work_dir / "dataset_hf"
        api = HfApi()
        repo_files = set(api.list_repo_files(repo_id=hf_dataset_repo, repo_type="dataset"))
        has_pretok = any(f.startswith(f"{pretok_subdir}/") and f.endswith(".parquet") for f in repo_files)
        patterns = [
            f"{pretok_subdir}/*.parquet" if has_pretok else "stage1_5_semantic/*.parquet",
            "stage2_k16_distill/*.parquet",
            "stage2_k16_val/*.parquet",
            "manifest.json",
        ]
        # Grab up to 2 text shards too for imatrix calibration if pre-tokenized shards are used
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

    if s2_distill_dir.is_dir() and any(s2_distill_dir.glob("*.parquet")):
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
    text_dir_opt = s15_text_dir if (s15_text_dir.is_dir() and any(s15_text_dir.glob("*.parquet"))) else None
    return s15_input_dir, text_dir_opt, s2_dir, val_files


def _evaluate_checkpoint_on_val(
    ckpt_dir: Path,
    tokenizer_dir: Path,
    val_files: Sequence[Path],
    s2_cfg: Stage2Config,
    device_name: str | None,
) -> tuple[list[bool], list[bool], list[tuple[str, int, int]], list[Any]]:
    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(tokenizer_dir)
    model = load_or_init_model(ckpt_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
    val_rows: list[Any] = []
    val_slices: list[tuple[str, int, int]] = []
    for vf in val_files:
        st = len(val_rows)
        val_rows.extend(load_rows(vf))
        val_slices.append((vf.stem, st, len(val_rows)))
    fused_hits, pure_hits = validation_hits_batched(model, tok, val_rows, s2_cfg, None, device, dtype)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()
    return fused_hits, pure_hits, val_slices, val_rows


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
) -> tuple[Path, dict[str, Any]]:
    """V4-H1: Dual-Anchor 2D WiSE-FT GPU sweep (stage1_5 & base_v6) measured against Base V6."""
    from python.export.merge_wise_ft import interpolate, load_checkpoint, tokenizer_files

    files = tokenizer_files(base_model_dir)
    if files != tokenizer_files(ft_model_dir):
        raise ValueError("Tokenizer files differ between Base V6 and FT checkpoint.")

    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(base_model_dir)

    val_rows: list[Any] = []
    val_slices: list[tuple[str, int, int]] = []
    for vf in val_files:
        st = len(val_rows)
        val_rows.extend(load_rows(vf))
        val_slices.append((vf.stem, st, len(val_rows)))

    base_cpu = load_checkpoint(base_model_dir)
    ft_cpu = load_checkpoint(ft_model_dir)

    base_gpu = base_cpu.to(device=device, dtype=dtype).eval()
    base_fused, base_pure = validation_hits_batched(base_gpu, tok, val_rows, s2_cfg, None, device, dtype)
    base_cpu = base_gpu.to("cpu")

    anchors: list[tuple[str, Any]] = [("base_v6", base_cpu)]
    if stage1_5_model_dir is not None and (stage1_5_model_dir / "config.json").is_file() and stage1_5_model_dir != base_model_dir:
        anchors.insert(0, ("stage1_5", load_checkpoint(stage1_5_model_dir)))

    sweep_records: list[dict[str, Any]] = []
    evaluated_pure_ft = False
    for anchor_name, anchor_cpu in anchors:
        for e_alpha in embed_alphas:
            for alpha in alphas:
                if abs(float(alpha) - 1.0) < 1e-6 and abs(float(e_alpha) - 1.0) < 1e-6:
                    if evaluated_pure_ft:
                        continue
                    evaluated_pure_ft = True
                merged_cpu = interpolate(anchor_cpu, ft_cpu, float(alpha), float(e_alpha))
                merged_gpu = merged_cpu.to(device=device, dtype=dtype).eval()
                f_hits, p_hits = validation_hits_batched(merged_gpu, tok, val_rows, s2_cfg, None, device, dtype)
                del merged_gpu
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()

                gm_f = paired_metrics(val_rows, f_hits, base_fused)
                gm_p = paired_metrics(val_rows, p_hits, base_pure)
                slices_rep: dict[str, dict[str, Any]] = {}
                all_slices_non_regressing = True
                for sname, s0, s1 in val_slices:
                    if s1 <= s0:
                        continue
                    sf = paired_metrics(val_rows[s0:s1], f_hits[s0:s1], base_fused[s0:s1])
                    sp = paired_metrics(val_rows[s0:s1], p_hits[s0:s1], base_pure[s0:s1])
                    slices_rep[sname] = {
                        "fused": round(sf["strict"], 4),
                        "pure": round(sp["strict"], 4),
                        "w": sf["wins"],
                        "l": sf["losses"],
                        "pure_w": sp["wins"],
                        "pure_l": sp["losses"],
                    }
                    if sf["wins"] < sf["losses"]:
                        all_slices_non_regressing = False

                rec = {
                    "anchor": anchor_name,
                    "alpha": float(alpha),
                    "embed_alpha": float(e_alpha),
                    "fused_top1": round(gm_f["strict"], 5),
                    "pure_top1": round(gm_p["strict"], 5),
                    "fused_net": gm_f["net"],
                    "fused_harm": gm_f["harm"],
                    "pure_net": gm_p["net"],
                    "pure_harm": gm_p["harm"],
                    "all_slices_w_ge_l": all_slices_non_regressing,
                    "slices": slices_rep,
                }
                sweep_records.append(rec)
                print(
                    f"[wise-ft] anchor={anchor_name} alpha={alpha:.2f} emb={e_alpha:.2f}: "
                    f"fused={rec['fused_top1']*100:.2f}% (net={rec['fused_net']:+d}, harm={rec['fused_harm']}) | "
                    f"pure={rec['pure_top1']*100:.2f}% (net={rec['pure_net']:+d})",
                    flush=True,
                )

    eligible = [r for r in sweep_records if r["all_slices_w_ge_l"]] or sweep_records
    best = max(eligible, key=lambda r: (r["pure_top1"], r["fused_top1"], -r["fused_harm"]))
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

    report = {
        "base_fused_top1": round(sum(base_fused) / max(1, len(val_rows)), 5),
        "base_pure_top1": round(sum(base_pure) / max(1, len(val_rows)), 5),
        "selected_anchor": best_anchor,
        "selected_alpha": best_alpha,
        "selected_embed_alpha": best_emb_alpha,
        "selected": best,
        "all_candidates": sweep_records,
    }
    (out_dir / "wise_ft_sweep_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[wise-ft] Selected anchor={best_anchor} alpha={best_alpha:.2f} emb={best_emb_alpha:.2f} -> {out_dir}",
        flush=True,
    )
    return out_dir, report


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    tier = args.tier
    spec = TIER_SPECS[tier]
    repo_root = Path(__file__).resolve().parents[2]
    work_dir = args.work_dir
    output_root = args.output_dir / f"semantic_k16_{tier}"
    output_root.mkdir(parents=True, exist_ok=True)

    base_model_dir = _ensure_base_model(tier, args.base_model_dir, work_dir)
    s15_dir, s15_text_dir, s2_dir, val_files = _ensure_dataset(
        tier,
        args.hf_dataset_repo,
        args.local_dataset_dir,
        work_dir,
        use_raw_stage2_if_no_distill=args.allow_raw_stage2,
    )

    cfg_path = repo_root / spec["stage2_config"]
    s2_eval_cfg = Stage2Config.from_yaml(
        cfg_path,
        input_paths=(s2_dir,),
        tokenizer_dir=base_model_dir,
        output_dir=output_root / "stage2_ckpt",
        model_path_or_config=base_model_dir,
    )

    # Auto VRAM adjustment for L4 24GB vs A100 40/80GB while keeping eff_bs identical
    device = select_device(args.device)
    low_vram_cuda = False
    if device.type == "cuda":
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        low_vram_cuda = vram_gb < 32.0

    # ------------------------------------------------------------------
    # Stage 1.5: 4.0B-token semantic CPT + chunked Base V6 Online KD + periodic Val
    # ------------------------------------------------------------------
    s15_out = output_root / "stage1_5_ckpt"
    s15_done_marker = s15_out / "STAGE1_5_DONE"
    if not args.skip_stage1_5 and not s15_done_marker.is_file():
        resume_s15 = _find_latest_checkpoint(s15_out)
        max_steps_15 = args.stage1_5_max_steps or spec["stage1_5_max_steps"]
        s15_bs = args.stage1_5_batch_size or (spec["stage1_5_batch_size"] // 2 if low_vram_cuda else spec["stage1_5_batch_size"])
        s15_ga = args.stage1_5_grad_accum or (spec["stage1_5_grad_accum"] * 2 if low_vram_cuda else spec["stage1_5_grad_accum"])

        # Prepare periodic Dev Val callback (V4-H1)
        val_tok = load_tokenizer(base_model_dir)
        val_dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
        val_rows_cached: list[Any] = []
        for vf in val_files:
            val_rows_cached.extend(load_rows(vf))

        def _s15_eval_cb(live_model: torch.nn.Module, step: int) -> None:
            f_h, p_h = validation_hits_batched(live_model, val_tok, val_rows_cached, s2_eval_cfg, None, device, val_dtype)
            print(
                f"[stage1_5-val] step={step:,} | fused={sum(f_h)/max(1, len(val_rows_cached))*100:.2f}% | "
                f"pure={sum(p_h)/max(1, len(val_rows_cached))*100:.2f}%",
                flush=True,
            )

        s15_cfg = Stage1LMConfig(
            input_paths=(s15_dir,),
            tokenizer_dir=base_model_dir,
            output_dir=s15_out,
            model_config_path=base_model_dir,
            seq_len=args.stage1_5_seq_len,
            batch_size=s15_bs,
            gradient_accumulation_steps=s15_ga,
            max_lr=args.stage1_5_lr or spec["stage1_5_lr"],
            min_lr_ratio=0.1,
            weight_decay=spec["stage1_5_weight_decay"],
            warmup_steps=min(1000, max(1, max_steps_15 // 10)),
            max_steps=max_steps_15,
            epochs=1,
            max_grad_norm=1.0,
            save_every_steps=args.stage1_5_save_every,
            eval_every_steps=args.stage1_5_eval_every,
            eval_fn=_s15_eval_cb if args.stage1_5_eval_every > 0 else None,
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
        )
        print(
            f"[pipeline] === Stage 1.5 v4.1 ({tier}, bs={s15_bs}x{s15_ga}, kd_alpha={args.stage1_5_kd_alpha}, "
            f"input={s15_dir.name}) === -> {s15_out}",
            flush=True,
        )
        train_stage1_lm(s15_cfg)

        print("[pipeline] === Stage 1.5 Dev Val Gate vs Base V6 ===", flush=True)
        b_f, b_p, _, val_rows = _evaluate_checkpoint_on_val(base_model_dir, base_model_dir, val_files, s2_eval_cfg, args.device)
        s_f, s_p, _, _ = _evaluate_checkpoint_on_val(s15_out, base_model_dir, val_files, s2_eval_cfg, args.device)
        gate_rep = {
            "base_fused_top1": round(sum(b_f) / max(1, len(val_rows)), 4),
            "s15_fused_top1": round(sum(s_f) / max(1, len(val_rows)), 4),
            "base_pure_top1": round(sum(b_p) / max(1, len(val_rows)), 4),
            "s15_pure_top1": round(sum(s_p) / max(1, len(val_rows)), 4),
        }
        (s15_out / "stage1_5_gate.json").write_text(json.dumps(gate_rep, indent=2) + "\n", encoding="utf-8")
        print(f"[pipeline] Stage 1.5 Gate: {json.dumps(gate_rep)}", flush=True)
        s15_done_marker.write_text("ok\n", encoding="utf-8")
    else:
        print(f"[pipeline] Stage 1.5 skipped/already done: {s15_out}", flush=True)

    stage2_init = s15_out if (s15_out / "config.json").is_file() else base_model_dir

    # ------------------------------------------------------------------
    # Stage 2: 4.0M K=16 listwise + Fork-Safe Arrow IPC mmap + Decoupled Ref/Eval (V4-C3, V4-H1)
    # ------------------------------------------------------------------
    s2_out = output_root / "stage2_ckpt"
    s2_done_marker = s2_out / "STAGE2_DONE"
    if not s2_done_marker.is_file():
        base_s2 = Stage2Config.from_yaml(
            cfg_path,
            input_paths=(s2_dir,),
            tokenizer_dir=base_model_dir,
            output_dir=s2_out,
            model_path_or_config=stage2_init,
        )
        resume_s2 = _find_latest_checkpoint(s2_out)
        s2_kwargs: dict[str, Any] = {
            "val_input_paths": tuple(val_files),
            "resume_from_checkpoint": resume_s2,
            "ref_model_path": stage2_init,
            "eval_baseline_model_path": base_model_dir,
            "arrow_ipc_cache_dir": work_dir / f"s2_arrow_ipc_{tier}",
            "device": args.device,
        }
        if low_vram_cuda and args.stage2_batch_size is None and args.stage2_grad_accum is None:
            s2_kwargs["batch_size"] = max(1, base_s2.batch_size // 2)
            s2_kwargs["gradient_accumulation_steps"] = base_s2.gradient_accumulation_steps * 2
        if args.stage2_max_steps is not None:
            s2_kwargs["max_steps"] = args.stage2_max_steps
        if args.stage2_eval_every is not None:
            s2_kwargs["eval_every_steps"] = args.stage2_eval_every
        if args.stage2_save_every is not None:
            s2_kwargs["save_every_steps"] = args.stage2_save_every
        if args.stage2_batch_size is not None:
            s2_kwargs["batch_size"] = args.stage2_batch_size
        if args.stage2_grad_accum is not None:
            s2_kwargs["gradient_accumulation_steps"] = args.stage2_grad_accum

        s2_cfg: Stage2Config = replace(base_s2, **s2_kwargs)
        print(
            f"[pipeline] === Stage 2 v4.1 ({tier}, K=16, Ref-KL={stage2_init.name}, Eval-Base=Base V6) === -> {s2_out}",
            flush=True,
        )
        train_stage2(s2_cfg)
        s2_done_marker.write_text("ok\n", encoding="utf-8")
    else:
        print(f"[pipeline] Stage 2 already done: {s2_out}", flush=True)

    best_s2 = s2_out / "best" if (s2_out / "best" / "config.json").is_file() else s2_out

    # ------------------------------------------------------------------
    # Stage 3: Dual-Anchor 2D WiSE-FT GPU Sweep (V4-H1)
    # ------------------------------------------------------------------
    merged_dir = output_root / "wise_ft_merged"
    wise_report: dict[str, Any] | None = None
    if not args.skip_wise_ft:
        alphas = [float(x) for x in args.wise_alphas.split(",") if x.strip()]
        embed_alphas = [float(x) for x in args.wise_embed_alphas.split(",") if x.strip()]
        print(
            f"[pipeline] === Stage 3 Dual-Anchor WiSE-FT 2D Sweep ({tier}): alphas={alphas}, embed_alphas={embed_alphas} ===",
            flush=True,
        )
        final_hf_dir, wise_report = _run_wise_ft_gpu_sweep(
            base_model_dir=base_model_dir,
            stage1_5_model_dir=s15_out if (s15_out / "config.json").is_file() else None,
            ft_model_dir=best_s2,
            val_files=val_files,
            s2_cfg=s2_eval_cfg,
            alphas=alphas,
            embed_alphas=embed_alphas,
            out_dir=merged_dir,
            device_name=args.device,
        )
    else:
        final_hf_dir = best_s2

    # ------------------------------------------------------------------
    # Optional GGUF export (16,000 balanced imatrix lines, 512 chunks)
    # ------------------------------------------------------------------
    gguf_out_dir = output_root / "gguf"
    if not args.skip_gguf:
        export_script = repo_root / "python/export/export_nazuna.sh"
        imatrix_corpus = output_root / "imatrix_calib.txt"
        if not imatrix_corpus.is_file():
            import pyarrow.parquet as pq

            calib_lines: list[str] = []
            if s15_text_dir is not None:
                for pf in sorted(s15_text_dir.glob("*.parquet"))[:4]:
                    for t in pq.read_table(pf, columns=["text"]).column("text").to_pylist():
                        if isinstance(t, str) and len(t) >= 16:
                            calib_lines.append(t)
                        if len(calib_lines) >= 12000:
                            break
                    if len(calib_lines) >= 12000:
                        break
            for vf in val_files:
                for row in load_rows(vf):
                    if row.gold:
                        st_pref = f"{row.style} " if row.style else ""
                        calib_lines.append(f"{st_pref}{row.left}{row.gold}{row.right}".strip())
                    if len(calib_lines) >= 16000:
                        break
                if len(calib_lines) >= 16000:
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
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            print(line, end="", flush=True)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"export_nazuna.sh failed with exit code {rc}")

    if args.push_model_repo:
        api = HfApi()
        api.create_repo(repo_id=args.push_model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(final_hf_dir),
            path_in_repo=f"{tier}/hf",
            repo_id=args.push_model_repo,
            repo_type="model",
            commit_message=f"Upload semantic-k16 v4.1 {tier} HF checkpoint",
        )
        if gguf_out_dir.is_dir():
            api.upload_folder(
                folder_path=str(gguf_out_dir),
                path_in_repo=f"{tier}/gguf",
                repo_id=args.push_model_repo,
                repo_type="model",
                commit_message=f"Upload semantic-k16 v4.1 {tier} GGUF artifacts",
            )

    summary = {
        "tier": tier,
        "base_model_dir": str(base_model_dir),
        "final_hf_dir": str(final_hf_dir),
        "wise_selected_anchor": wise_report["selected_anchor"] if wise_report else None,
        "wise_selected_alpha": wise_report["selected_alpha"] if wise_report else None,
        "wise_selected_embed_alpha": wise_report["selected_embed_alpha"] if wise_report else None,
        "gguf_dir": str(gguf_out_dir) if not args.skip_gguf else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (output_root / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pipeline] COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nazuna Semantic-K16 v4.1 full training pipeline (2,000 CU scale).")
    ap.add_argument("--tier", choices=("xsmall", "small"), required=True)
    ap.add_argument("--hf-dataset-repo", type=str, default=None)
    ap.add_argument("--local-dataset-dir", type=Path, default=None)
    ap.add_argument("--base-model-dir", type=Path, default=None)
    ap.add_argument("--work-dir", type=Path, default=Path("/content/nazuna_train_work"))
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--push-model-repo", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--allow-raw-stage2", action="store_true")
    ap.add_argument("--skip-stage1-5", action="store_true")
    ap.add_argument("--stage1-5-seq-len", type=int, default=192)
    ap.add_argument("--stage1-5-lr", type=float, default=None)
    ap.add_argument("--stage1-5-max-steps", type=int, default=None)
    ap.add_argument("--stage1-5-batch-size", type=int, default=None)
    ap.add_argument("--stage1-5-grad-accum", type=int, default=None)
    ap.add_argument("--stage1-5-save-every", type=int, default=5000)
    ap.add_argument("--stage1-5-eval-every", type=int, default=10000)
    ap.add_argument("--stage1-5-kd-alpha", type=float, default=0.25)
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
