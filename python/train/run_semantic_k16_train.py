"""End-to-end Colab training runner for Nazuna Semantic-K16 (XSmall & Small tiers).

Stages:
  1. Download base V6 checkpoint (``KazumaNaka/nazuna``) & HF dataset (``--hf-repo``)
     including ``stage1_5_semantic/``, ``stage2_k16_distill/``, and ``stage2_k16_val/``.
  2. Stage 1.5: Low-LR semantic continued pretraining on WordNet definitions, Wikipedia leads,
     homophone contrasts, and 50% general prose replay with online token-level KD against
     the base V6 checkpoint (prevents catastrophic forgetting).
  3. Stage 2: K=16 real-candidate listwise + 2-teacher ensemble distillation + Ref-KL +
     Style/Style-Bait + Hiragana guard training with automatic checkpoint resume.
  4. Optional WiSE-FT interpolation against base V6 checkpoint on development Val slices
     (strictly NEVER touching official benchmarks AJIMEE / Anthy).
  5. Optional imatrix + Q8_0 shared-embedding mixed GGUF export (via ``export_nazuna.sh``)
     and tokenizer parity verification (``verify_gguf``).
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download

from python.train.train_stage1_lm import Stage1LMConfig, train_stage1_lm
from python.train.train_stage2 import Stage2Config, load_stage2_config, train_stage2

TIER_SPECS: dict[str, dict[str, Any]] = {
    "xsmall": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "xsmall",
        "stage2_config": "configs/train_semantic_k16_xsmall.yaml",
        "stage1_5_lr": 3.0e-5,
        "stage1_5_max_steps": 3000,
        "stage1_5_batch_size": 16,
        "stage1_5_grad_accum": 2,
        "stage1_5_embed_lr_scale": 0.15,
        "export_tier": "xsmall",
    },
    "small": {
        "base_hf_repo": "KazumaNaka/nazuna",
        "base_hf_subdir": "small",
        "stage2_config": "configs/train_semantic_k16_small.yaml",
        "stage1_5_lr": 2.0e-5,
        "stage1_5_max_steps": 2500,
        "stage1_5_batch_size": 8,
        "stage1_5_grad_accum": 4,
        "stage1_5_embed_lr_scale": 0.10,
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


def _ensure_base_model(
    tier: str,
    base_model_dir: Path | None,
    work_dir: Path,
) -> Path:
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
    hf_dataset_repo: str | None,
    local_dataset_dir: Path | None,
    work_dir: Path,
    *,
    use_raw_stage2_if_no_distill: bool = False,
) -> tuple[Path, Path, list[Path]]:
    if local_dataset_dir is not None and local_dataset_dir.is_dir():
        root = local_dataset_dir
    elif hf_dataset_repo:
        root = work_dir / "dataset_hf"
        snapshot_download(
            repo_id=hf_dataset_repo,
            repo_type="dataset",
            allow_patterns=[
                "stage1_5_semantic/*.parquet",
                "stage2_k16_distill/*.parquet",
                "stage2_k16_val/*.parquet",
                "manifest.json",
            ]
            + (["stage2_k16_raw/*.parquet"] if use_raw_stage2_if_no_distill else []),
            local_dir=str(root),
        )
    else:
        raise ValueError("Either --hf-dataset-repo or --local-dataset-dir must be specified.")

    s15_dir = root / "stage1_5_semantic"
    s2_distill_dir = root / "stage2_k16_distill"
    s2_raw_dir = root / "stage2_k16_raw"
    val_dir = root / "stage2_k16_val"

    if not s15_dir.is_dir() or not any(s15_dir.glob("*.parquet")):
        raise FileNotFoundError(f"Missing stage1_5_semantic/*.parquet under {root}")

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
    return s15_dir, s2_dir, val_files


def run_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.monotonic()
    tier = args.tier
    spec = TIER_SPECS[tier]
    repo_root = Path(__file__).resolve().parents[2]
    work_dir = args.work_dir
    output_root = args.output_dir / f"semantic_k16_{tier}"
    output_root.mkdir(parents=True, exist_ok=True)

    base_model_dir = _ensure_base_model(tier, args.base_model_dir, work_dir)
    s15_dir, s2_dir, val_files = _ensure_dataset(
        args.hf_dataset_repo,
        args.local_dataset_dir,
        work_dir,
        use_raw_stage2_if_no_distill=args.allow_raw_stage2,
    )

    # ------------------------------------------------------------------
    # Stage 1.5: Semantic continued pretraining with base V6 online KD
    # ------------------------------------------------------------------
    s15_out = output_root / "stage1_5_ckpt"
    s15_done_marker = s15_out / "STAGE1_5_DONE"
    if not args.skip_stage1_5 and not s15_done_marker.is_file():
        resume_s15 = _find_latest_checkpoint(s15_out)
        s15_cfg = Stage1LMConfig(
            input_paths=(s15_dir,),
            tokenizer_dir=base_model_dir,
            output_dir=s15_out,
            model_config_path=base_model_dir,
            seq_len=args.stage1_5_seq_len,
            batch_size=args.stage1_5_batch_size or spec["stage1_5_batch_size"],
            gradient_accumulation_steps=args.stage1_5_grad_accum or spec["stage1_5_grad_accum"],
            max_lr=args.stage1_5_lr or spec["stage1_5_lr"],
            min_lr_ratio=0.1,
            weight_decay=0.01,
            warmup_steps=min(200, (args.stage1_5_max_steps or spec["stage1_5_max_steps"]) // 10),
            max_steps=args.stage1_5_max_steps or spec["stage1_5_max_steps"],
            epochs=1,
            max_grad_norm=1.0,
            save_every_steps=args.stage1_5_save_every,
            resume_from_checkpoint=resume_s15,
            device=args.device,
            seed=args.seed,
            teacher_model_path=base_model_dir,
            kd_alpha=args.stage1_5_kd_alpha,
            kd_temp=1.5,
            embed_lr_scale=spec["stage1_5_embed_lr_scale"],
        )
        print(f"[pipeline] === Stage 1.5 ({tier}) === -> {s15_out}", flush=True)
        train_stage1_lm(s15_cfg)
        s15_done_marker.write_text("ok\n", encoding="utf-8")
    else:
        print(f"[pipeline] Stage 1.5 skipped/already done: {s15_out}", flush=True)

    stage2_init = s15_out if (s15_out / "config.json").is_file() else base_model_dir

    # ------------------------------------------------------------------
    # Stage 2: K=16 listwise + 2-teacher distillation + Ref-KL
    # ------------------------------------------------------------------
    s2_out = output_root / "stage2_ckpt"
    s2_done_marker = s2_out / "STAGE2_DONE"
    if not s2_done_marker.is_file():
        cfg_path = repo_root / spec["stage2_config"]
        base_s2 = load_stage2_config(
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
            "device": args.device,
        }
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
        from dataclasses import replace

        s2_cfg: Stage2Config = replace(base_s2, **s2_kwargs)
        print(f"[pipeline] === Stage 2 ({tier}, K=16) === -> {s2_out}", flush=True)
        train_stage2(s2_cfg)
        s2_done_marker.write_text("ok\n", encoding="utf-8")
    else:
        print(f"[pipeline] Stage 2 already done: {s2_out}", flush=True)

    best_s2 = s2_out / "best" if (s2_out / "best" / "config.json").is_file() else s2_out

    # ------------------------------------------------------------------
    # WiSE-FT interpolation (keeps V6 strengths while adding semantic gains)
    # ------------------------------------------------------------------
    merged_dir = output_root / "wise_ft_merged"
    if not args.skip_wise_ft:
        from python.export.merge_wise_ft import main as merge_wise_ft_main

        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        print(
            f"[pipeline] === WiSE-FT merge ({tier}): alpha={args.wise_alpha}, embed_alpha={args.wise_embed_alpha} ===",
            flush=True,
        )
        merge_wise_ft_main(
            [
                "--base-model",
                str(base_model_dir),
                "--ft-model",
                str(best_s2),
                "--output-dir",
                str(merged_dir),
                "--alpha",
                str(args.wise_alpha),
                "--embed-alpha",
                str(args.wise_embed_alpha),
            ]
        )
        final_hf_dir = merged_dir
    else:
        final_hf_dir = best_s2

    # ------------------------------------------------------------------
    # Optional GGUF export (imatrix + Q8_0 shared embedding mixed Q4_K_M + Q8_0)
    # ------------------------------------------------------------------
    gguf_out_dir = output_root / "gguf"
    if not args.skip_gguf:
        export_script = repo_root / "python/export/export_nazuna.sh"
        imatrix_corpus = output_root / "imatrix_calib.txt"
        if not imatrix_corpus.is_file():
            import pyarrow.parquet as pq

            calib_lines: list[str] = []
            for pf in sorted(s15_dir.glob("*.parquet"))[:2]:
                for t in pq.read_table(pf, columns=["text"]).column("text").to_pylist():
                    if isinstance(t, str) and len(t) >= 20:
                        calib_lines.append(t)
                    if len(calib_lines) >= 4000:
                        break
                if len(calib_lines) >= 4000:
                    break
            imatrix_corpus.write_text("\n".join(calib_lines) + "\n", encoding="utf-8")

        env = dict(os.environ, IMATRIX_CORPUS=str(imatrix_corpus), PYTHON_BIN=sys.executable)
        cmd = ["bash", str(export_script), str(final_hf_dir), str(gguf_out_dir), spec["export_tier"]]
        print(f"[pipeline] === GGUF export ({tier}) ===: {' '.join(cmd)}", flush=True)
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

    # Optional upload of final HF checkpoint & GGUF to user HF model repo
    if args.push_model_repo:
        api = HfApi()
        api.create_repo(repo_id=args.push_model_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            folder_path=str(final_hf_dir),
            path_in_repo=f"{tier}/hf",
            repo_id=args.push_model_repo,
            repo_type="model",
            commit_message=f"Upload semantic-k16 {tier} HF checkpoint",
        )
        if gguf_out_dir.is_dir():
            api.upload_folder(
                folder_path=str(gguf_out_dir),
                path_in_repo=f"{tier}/gguf",
                repo_id=args.push_model_repo,
                repo_type="model",
                commit_message=f"Upload semantic-k16 {tier} GGUF artifacts",
            )

    summary = {
        "tier": tier,
        "base_model_dir": str(base_model_dir),
        "final_hf_dir": str(final_hf_dir),
        "gguf_dir": str(gguf_out_dir) if not args.skip_gguf else None,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    (output_root / "run_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[pipeline] COMPLETE: {json.dumps(summary, ensure_ascii=False)}", flush=True)
    return summary


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Nazuna Semantic-K16 full training pipeline.")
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
    ap.add_argument("--stage1-5-seq-len", type=int, default=256)
    ap.add_argument("--stage1-5-lr", type=float, default=None)
    ap.add_argument("--stage1-5-max-steps", type=int, default=None)
    ap.add_argument("--stage1-5-batch-size", type=int, default=None)
    ap.add_argument("--stage1-5-grad-accum", type=int, default=None)
    ap.add_argument("--stage1-5-save-every", type=int, default=1000)
    ap.add_argument("--stage1-5-kd-alpha", type=float, default=0.30)
    ap.add_argument("--stage2-max-steps", type=int, default=None)
    ap.add_argument("--stage2-eval-every", type=int, default=None)
    ap.add_argument("--stage2-save-every", type=int, default=None)
    ap.add_argument("--stage2-batch-size", type=int, default=None)
    ap.add_argument("--stage2-grad-accum", type=int, default=None)
    ap.add_argument("--skip-wise-ft", action="store_true")
    ap.add_argument("--wise-alpha", type=float, default=0.70)
    ap.add_argument("--wise-embed-alpha", type=float, default=0.30)
    ap.add_argument("--skip-gguf", action="store_true")
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    run_pipeline(parse_args(argv))


if __name__ == "__main__":
    main()
