"""Multi-Tier Bilingual Mobile Reranker Orchestrator (Nano 29M / Balanced 35M / Pro 75M).

Designed for both Google Colab GPU (`cuda` + `bfloat16`) and clean isolated Apple Silicon (`mps` + `bfloat16`)
E2E verification with ZERO `sudachipy` / `fugashi` / `scipy` dependencies.

Guarantees:
  1. Explicit `bfloat16` autocast & non-zero gradient audit (`lm_head` + transformer blocks) on BOTH
     `cuda` and `mps` before each tier's training begins.
  2. Cryptographic SHA-256 fingerprint-verified session resume (`--run-id`), mid-tier `checkpoint-<step>`
     auto-resume, automatic OOM batch-halving recovery, and cooperative wall-clock / CU budget stop
     (`exit code 42`).
  3. WiSE-FT weight-space interpolation preserving tied (`v6_xsmall`) and untied (`v2_29m`, `v6_small`)
     architectures so pure-Japanese AJIMEE/Anthy accuracy is anchored while adding bilingual mixed ranking.
  4. Live-streamed (`subprocess.Popen`) GGUF `Q8_0` & `Q4_K_M` export producing exact Sumire Android
     filenames (`nazuna-bilingual-nano-q4_k_m.gguf`, `nazuna-xsmall-q4_k_m.gguf`,
     `nazuna-bilingual-pro-q4_k_m.gguf`) + `verify_gguf_file` metadata validation.
  5. Full evaluation across all 6 official benchmark splits (`ajimee_v1`, `ajimee_v2_all`,
     `ajimee_v2_dev`, `ajimee_v2_test`, `anthy_bidir`, `anthy_left`) + separate `heldout_bilingual_val`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from python.eval.eval_official_benchmarks import (
    evaluate_split,
    format_markdown_report,
    load_official_benchmark_splits,
)
from python.eval.scorer import PyTorchFimScorer
from python.export.merge_wise_ft import interpolate, load_checkpoint, tokenizer_files
from python.export.verify_gguf import find_llama_cpp_paths, verify_gguf_file
from python.tokenizer.train_tokenizer import FIM_SPECIAL_TOKENS, load_tokenizer
from python.train.modeling import TRAINING_STATE_FILENAME, autocast_context, load_or_init_model
from python.train.train_stage2 import (
    Stage2Config,
    Stage2ListwiseCollator,
    Stage2ListwiseDataset,
    compute_stage2_loss_from_active_logits,
    load_stage2_records,
    train_stage2,
)
from python.utils.device import select_device

REPO_ROOT = Path(__file__).resolve().parents[2]
EXIT_CODE_BUDGET_STOP = 42


@dataclass(frozen=True)
class MobileTierSpec:
    tier_id: str
    display_name: str
    base_subdir: str
    config_relpath: str
    gguf_tier_slug: str
    expected_q4_filename: str
    expected_q8_filename: str


MOBILE_TIER_SPECS: dict[str, MobileTierSpec] = {
    "nano_29m": MobileTierSpec(
        tier_id="nano_29m",
        display_name="Nazuna Bilingual Nano (29M FIM)",
        base_subdir="v2_29m",
        config_relpath="configs/train_bilingual_nano_29m.yaml",
        gguf_tier_slug="bilingual-nano",
        expected_q4_filename="nazuna-bilingual-nano-q4_k_m.gguf",
        expected_q8_filename="nazuna-bilingual-nano-q8_0.gguf",
    ),
    "balanced_35m": MobileTierSpec(
        tier_id="balanced_35m",
        display_name="Nazuna Bilingual Balanced / XSmall (35M Prose)",
        base_subdir="v6_xsmall",
        config_relpath="configs/train_bilingual_balanced_35m.yaml",
        gguf_tier_slug="xsmall",
        expected_q4_filename="nazuna-xsmall-q4_k_m.gguf",
        expected_q8_filename="nazuna-xsmall-q8_0.gguf",
    ),
    "pro_75m": MobileTierSpec(
        tier_id="pro_75m",
        display_name="Nazuna Bilingual Pro / Small (75M Prose)",
        base_subdir="v6_small",
        config_relpath="configs/train_bilingual_pro_75m.yaml",
        gguf_tier_slug="bilingual-pro",
        expected_q4_filename="nazuna-bilingual-pro-q4_k_m.gguf",
        expected_q8_filename="nazuna-bilingual-pro-q8_0.gguf",
    ),
}


class BudgetStopError(RuntimeError):
    """Raised when cooperative wall-clock or CU ceiling is reached."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_stream_cmd(cmd: Sequence[str], *, env: dict[str, str] | None = None, cwd: Path | None = None) -> None:
    """Execute subprocess with live merged stdout/stderr streaming (never silent subprocess.run)."""
    print(f"[cmd] {' '.join(str(c) for c in cmd)}", flush=True)
    proc = subprocess.Popen(
        [str(c) for c in cmd],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
        env=env,
        cwd=str(cwd) if cwd is not None else None,
    )
    assert proc.stdout is not None
    lines_tail: list[str] = []
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines_tail.append(line)
        if len(lines_tail) > 40:
            lines_tail.pop(0)
    rc = proc.wait()
    if rc != 0:
        tail_str = "".join(lines_tail[-20:])
        raise RuntimeError(f"Command failed with rc={rc}: {' '.join(str(c) for c in cmd)}\n{tail_str}")


def _check_budget(
    *,
    session_start_epoch: float,
    max_wall_seconds: float,
    cu_budget_limit: float,
    cu_per_hour: float,
    safety_margin_s: float,
    stage_label: str,
) -> float:
    elapsed_s = max(0.0, time.time() - session_start_epoch)
    est_cu = (elapsed_s / 3600.0) * max(0.0, cu_per_hour)
    if max_wall_seconds > 0.0 and (elapsed_s + safety_margin_s) >= max_wall_seconds:
        raise BudgetStopError(
            f"Wall-clock budget guard triggered before {stage_label}: "
            f"elapsed={elapsed_s:.1f}s + margin={safety_margin_s:.1f}s >= limit={max_wall_seconds:.1f}s"
        )
    if cu_budget_limit > 0.0 and cu_per_hour > 0.0:
        projected_cu = ((elapsed_s + safety_margin_s) / 3600.0) * cu_per_hour
        if projected_cu >= cu_budget_limit:
            raise BudgetStopError(
                f"CU budget guard triggered before {stage_label}: "
                f"projected_cu={projected_cu:.2f} >= limit={cu_budget_limit:.2f} CU"
            )
    return round(est_cu, 4)


def verify_bf16_autocast_and_gradients(
    *,
    base_model_dir: Path,
    cfg: Stage2Config,
    sample_records: Sequence[dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Run an explicit bfloat16 autocast forward+backward audit on CUDA or MPS before full training.

    Verifies:
      1. `bfloat16` autocast activates cleanly on `cuda` AND `mps` (never gated on `cuda` only).
      2. Master weights remain `float32` while autocast activations run in `bfloat16`.
      3. `total_loss` requires grad, is finite, and produces strictly non-zero finite gradients
         on BOTH `lm_head` and transformer attention/MLP layers.
    """
    use_bf16 = device.type in ("cuda", "mps")
    audit_dtype = torch.bfloat16 if use_bf16 else torch.float32
    tokenizer = load_tokenizer(base_model_dir)
    ds = Stage2ListwiseDataset(
        records=sample_records[: max(2, min(4, len(sample_records)))],
        tokenizer=tokenizer,
        mode=cfg.mode,
        seq_len=cfg.seq_len,
        max_candidates=cfg.max_candidates,
        max_left_chars=cfg.max_left_chars,
        max_right_chars=cfg.max_right_chars,
    )
    collator = Stage2ListwiseCollator(tokenizer=tokenizer, seq_len=cfg.seq_len)
    batch = collator([ds[i] for i in range(len(ds))])

    model = load_or_init_model(base_model_dir, tokenizer=tokenizer)
    model.to(device=device, dtype=torch.float32)
    model.train()
    model.zero_grad(set_to_none=True)

    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)
    cand_mask = batch["cand_mask"].to(device)
    sample_indices = batch["sample_indices"].to(device)
    cand_indices = batch["cand_indices"].to(device)
    labels = batch["labels"].to(device)
    viterbi_scores = batch["viterbi_scores"].to(device) if "viterbi_scores" in batch else None
    viterbi_mask = batch["viterbi_mask"].to(device) if "viterbi_mask" in batch else None
    has_context = batch["has_context"].to(device) if "has_context" in batch else None
    is_noisy = batch["is_noisy"].to(device) if "is_noisy" in batch else None
    active_mask = cand_mask > 0.5

    with autocast_context(device, audit_dtype):
        hidden = model.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state[:, :-1, :]
        active_logits = model.lm_head(hidden[active_mask])
        if use_bf16 and active_logits.dtype != torch.bfloat16:
            raise RuntimeError(
                f"Expected bfloat16 autocast logits on {device}, got {active_logits.dtype}"
            )
        total_loss, _, _, _ = compute_stage2_loss_from_active_logits(
            active_logits=active_logits,
            input_ids=input_ids,
            cand_mask=cand_mask,
            sample_indices=sample_indices,
            cand_indices=cand_indices,
            labels=labels,
            alpha=cfg.length_penalty_alpha,
            tau=cfg.temperature_tau,
            lm_lambda=cfg.lm_loss_lambda,
            viterbi_scores=viterbi_scores,
            viterbi_mask=viterbi_mask,
            fusion_cost_weight=cfg.fusion_cost_weight if cfg.use_viterbi_fusion else 0.0,
            fusion_cost_scale=cfg.fusion_cost_scale,
            use_context_adaptive_fusion=cfg.use_context_adaptive_fusion and cfg.use_viterbi_fusion,
            has_context=has_context,
            is_noisy=is_noisy,
            fusion_cost_weight_with_context=cfg.fusion_cost_weight_with_context,
            fusion_cost_weight_noisy=cfg.fusion_cost_weight_noisy,
        )

    if not total_loss.requires_grad or not torch.isfinite(total_loss):
        raise RuntimeError(f"Invalid audit loss on {device}: loss={total_loss}, requires_grad={total_loss.requires_grad}")
    total_loss.backward()

    head_grad_norm = 0.0
    body_grad_norm = 0.0
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None or not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Missing or non-finite gradient on parameter {name}")
        gn = float(p.grad.detach().float().norm().item())
        if "lm_head" in name or (model.config.tie_word_embeddings and "embed_tokens" in name):
            head_grad_norm += gn
        elif "layers.0." in name or "layers.1." in name:
            body_grad_norm += gn

    if head_grad_norm <= 0.0 or body_grad_norm <= 0.0:
        raise RuntimeError(
            f"Zero-gradient bug detected! head_grad_norm={head_grad_norm}, body_grad_norm={body_grad_norm}"
        )

    logits_dtype_str = str(active_logits.dtype)
    loss_val = round(float(total_loss.detach().item()), 5)
    del model, batch, hidden, active_logits, total_loss
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    audit_info = {
        "device": str(device),
        "autocast_dtype": str(audit_dtype),
        "active_logits_dtype": logits_dtype_str,
        "audit_loss": loss_val,
        "head_grad_norm": round(head_grad_norm, 6),
        "body_grad_norm": round(body_grad_norm, 6),
    }
    print(f"[bf16-audit] PASS: {json.dumps(audit_info)}", flush=True)
    return audit_info


def _find_latest_resumable_checkpoint(ckpt_root: Path) -> Path | None:
    if not ckpt_root.is_dir():
        return None
    candidates: list[tuple[int, Path]] = []
    for sub in ckpt_root.glob("checkpoint-*"):
        if not sub.is_dir():
            continue
        if not (sub / "config.json").is_file() or not (sub / TRAINING_STATE_FILENAME).is_file():
            continue
        try:
            step_num = int(sub.name.split("-", 1)[1])
        except (IndexError, ValueError):
            continue
        candidates.append((step_num, sub))
    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def _ensure_llama_cpp_ready(llama_cpp_dir: Path | None) -> Path:
    paths = find_llama_cpp_paths(llama_cpp_dir)
    if paths.is_ready:
        return paths.root_dir
    setup_script = REPO_ROOT / "python" / "export" / "setup_llama_cpp.sh"
    env = dict(os.environ)
    if llama_cpp_dir is not None:
        env["LLAMA_CPP_DIR"] = str(llama_cpp_dir)
    run_stream_cmd(["bash", str(setup_script)], env=env, cwd=REPO_ROOT)
    paths = find_llama_cpp_paths(llama_cpp_dir)
    if not paths.is_ready:
        raise RuntimeError(f"llama.cpp tools still missing after setup_llama_cpp.sh: {paths}")
    return paths.root_dir


def _write_temp_subset_jsonl(src_path: Path, dst_path: Path, max_rows: int) -> Path:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    kept = 0
    with src_path.open("r", encoding="utf-8") as fin, dst_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            if not line.strip():
                continue
            fout.write(line)
            kept += 1
            if kept >= max_rows:
                break
    return dst_path


def run_multi_tier_pipeline(args: argparse.Namespace) -> dict[str, Any]:
    session_start = args.session_start_epoch if args.session_start_epoch > 0 else time.time()
    device = select_device(args.device)
    eval_dtype = (
        torch.bfloat16
        if (args.dtype in ("auto", "bf16") and device.type in ("cuda", "mps"))
        else torch.float32
    )

    run_dir = args.output_dir / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    gguf_out_dir = run_dir / "gguf"
    gguf_out_dir.mkdir(parents=True, exist_ok=True)

    # Validate required input paths upfront before spending accelerator compute
    for required_file in (
        args.train_jsonl,
        args.val_jsonl,
        args.ajimee_v1_v2,
        args.anthy_bidir,
        args.anthy_left,
    ):
        if not required_file.is_file():
            raise FileNotFoundError(f"Required input file not found: {required_file}")

    tier_ids = [t.strip() for t in args.tiers]
    for tid in tier_ids:
        if tid not in MOBILE_TIER_SPECS:
            raise ValueError(f"Unknown tier {tid!r}; choose from {list(MOBILE_TIER_SPECS)}")
        base_dir = args.base_models_dir / MOBILE_TIER_SPECS[tid].base_subdir
        if not (base_dir / "config.json").is_file() or not (base_dir / "model.safetensors").is_file():
            raise FileNotFoundError(f"Missing base HF checkpoint for {tid}: {base_dir}")

    train_sha = sha256_file(args.train_jsonl)
    val_sha = sha256_file(args.val_jsonl)

    effective_train_jsonl = args.train_jsonl
    effective_val_jsonl = args.val_jsonl
    if args.max_train_rows > 0:
        effective_train_jsonl = _write_temp_subset_jsonl(
            args.train_jsonl, run_dir / "_smoke_inputs" / "bilingual_train_subset.jsonl", args.max_train_rows
        )
    if args.max_rows_smoke > 0:
        effective_val_jsonl = _write_temp_subset_jsonl(
            args.val_jsonl, run_dir / "_smoke_inputs" / "bilingual_val_subset.jsonl", args.max_rows_smoke
        )

    audit_records = load_stage2_records([effective_train_jsonl])[:8]

    official_splits = load_official_benchmark_splits(
        ajimee_v1_v2_path=args.ajimee_v1_v2,
        anthy_bidir_path=args.anthy_bidir,
        anthy_left_path=args.anthy_left,
        max_rows_smoke=args.max_rows_smoke,
    )
    bilingual_val_rows = [
        json.loads(line)
        for line in effective_val_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    llama_root: Path | None = None
    if not args.skip_gguf:
        llama_root = _ensure_llama_cpp_ready(args.llama_cpp_dir)

    tier_reports: dict[str, Any] = {}
    markdown_sections: list[str] = []

    for tid in tier_ids:
        spec = MOBILE_TIER_SPECS[tid]
        _check_budget(
            session_start_epoch=session_start,
            max_wall_seconds=args.max_wall_seconds,
            cu_budget_limit=args.cu_budget_limit,
            cu_per_hour=args.cu_per_hour,
            safety_margin_s=args.budget_safety_margin_s,
            stage_label=f"tier:{tid}",
        )

        tier_dir = run_dir / tid
        tier_dir.mkdir(parents=True, exist_ok=True)
        base_dir = args.base_models_dir / spec.base_subdir
        base_sha = sha256_file(base_dir / "model.safetensors")
        cfg_path = REPO_ROOT / spec.config_relpath

        fingerprint = hashlib.sha256(
            json.dumps(
                {
                    "tier_id": tid,
                    "train_sha256": train_sha,
                    "val_sha256": val_sha,
                    "base_safetensors_sha256": base_sha,
                    "config_sha256": sha256_file(cfg_path),
                    "max_steps_override": args.max_steps,
                    "max_train_rows": args.max_train_rows,
                    "wise_ft_alpha": args.wise_ft_alpha,
                    "wise_ft_embed_alpha": args.wise_ft_embed_alpha,
                },
                sort_keys=True,
            ).encode("utf-8")
        ).hexdigest()

        done_marker = tier_dir / "DONE.json"
        if done_marker.is_file():
            prev = json.loads(done_marker.read_text(encoding="utf-8"))
            q4_file = gguf_out_dir / spec.expected_q4_filename
            gguf_ok = args.skip_gguf or (
                q4_file.is_file() and sha256_file(q4_file) == prev.get("gguf_q4_sha256")
            )
            if prev.get("fingerprint") == fingerprint and gguf_ok:
                print(f"[resume] Tier {tid} already verified complete; reusing {done_marker}", flush=True)
                tier_reports[tid] = prev
                markdown_sections.append(prev["official_markdown"])
                continue
            print(f"[resume] Tier {tid} fingerprint changed; re-running cleanly.", flush=True)

        print(f"\n==================== [{spec.display_name}] ====================", flush=True)
        hf_ft_dir = tier_dir / "hf_ft"
        cfg = Stage2Config.from_yaml(
            cfg_path,
            input_paths=[effective_train_jsonl],
            tokenizer_dir=base_dir,
            output_dir=hf_ft_dir,
            model_path_or_config=base_dir,
        )
        cfg_overrides: dict[str, Any] = {
            "device": str(device),
            "dtype": args.dtype,
            "val_input_paths": (effective_val_jsonl,),
        }
        if args.max_steps > 0:
            cfg_overrides["max_steps"] = args.max_steps
            cfg_overrides["eval_every_steps"] = max(1, args.max_steps)
            cfg_overrides["save_every_steps"] = max(1, args.max_steps)
        if args.batch_size > 0:
            cfg_overrides["batch_size"] = args.batch_size
        if args.grad_accum > 0:
            cfg_overrides["gradient_accumulation_steps"] = args.grad_accum

        latest_ckpt = _find_latest_resumable_checkpoint(hf_ft_dir)
        if latest_ckpt is not None:
            print(f"[resume] Resuming {tid} from {latest_ckpt}", flush=True)
            cfg_overrides["resume_from_checkpoint"] = latest_ckpt
        cfg = dataclasses.replace(cfg, **cfg_overrides)

        # 1. Mandatory BF16 autocast + non-zero head/body gradient verification
        bf16_audit = verify_bf16_autocast_and_gradients(
            base_model_dir=base_dir,
            cfg=cfg,
            sample_records=audit_records,
            device=device,
        )

        # 2. Train Stage 2 with automatic CUDA OOM batch-halving recovery
        cur_cfg = cfg
        train_res = None
        while True:
            try:
                train_res = train_stage2(cur_cfg)
                break
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower() or isinstance(
                    exc, getattr(torch.cuda, "OutOfMemoryError", RuntimeError)
                )
                if is_oom and cur_cfg.batch_size > 1:
                    if device.type == "cuda":
                        torch.cuda.empty_cache()
                    gc.collect()
                    new_bs = max(1, cur_cfg.batch_size // 2)
                    new_ga = cur_cfg.gradient_accumulation_steps * (cur_cfg.batch_size // new_bs)
                    print(
                        f"[oom-recovery] Halving batch_size {cur_cfg.batch_size}->{new_bs}, "
                        f"grad_accum {cur_cfg.gradient_accumulation_steps}->{new_ga}",
                        flush=True,
                    )
                    cur_cfg = dataclasses.replace(
                        cur_cfg,
                        batch_size=new_bs,
                        gradient_accumulation_steps=new_ga,
                    )
                    continue
                raise

        assert train_res is not None
        best_ft_dir = hf_ft_dir / "best" if (hf_ft_dir / "best" / "config.json").is_file() else hf_ft_dir

        # 3. WiSE-FT weight-space interpolation with base model
        final_hf_dir = tier_dir / "hf_final"
        if final_hf_dir.exists():
            shutil.rmtree(final_hf_dir)
        if 0.0 < args.wise_ft_alpha < 1.0:
            print(
                f"[wise-ft] Interpolating {spec.base_subdir} & {best_ft_dir.name} "
                f"(alpha={args.wise_ft_alpha}, embed_alpha={args.wise_ft_embed_alpha})",
                flush=True,
            )
            tok_bytes = tokenizer_files(base_dir)
            base_m = load_checkpoint(base_dir)
            ft_m = load_checkpoint(best_ft_dir)
            merged_m = interpolate(base_m, ft_m, args.wise_ft_alpha, args.wise_ft_embed_alpha)
            final_hf_dir.mkdir(parents=True, exist_ok=True)
            merged_m.save_pretrained(str(final_hf_dir))
            for fname, fdata in tok_bytes.items():
                (final_hf_dir / fname).write_bytes(fdata)
            del base_m, ft_m, merged_m
            gc.collect()
        else:
            shutil.copytree(best_ft_dir, final_hf_dir)

        # 4. Export & verify GGUF (`Q8_0` + `Q4_K_M`) matching exact Sumire Android filenames
        gguf_info: dict[str, Any] = {}
        q4_sha: str | None = None
        if not args.skip_gguf:
            assert llama_root is not None
            export_script = REPO_ROOT / "python" / "export" / "export_nazuna.sh"
            env = dict(
                os.environ,
                PYTHON_BIN=sys.executable,
                LLAMA_CPP_DIR=str(llama_root),
            )
            run_stream_cmd(
                ["bash", str(export_script), str(final_hf_dir), str(gguf_out_dir), spec.gguf_tier_slug],
                env=env,
                cwd=REPO_ROOT,
            )
            q4_path = gguf_out_dir / spec.expected_q4_filename
            q8_path = gguf_out_dir / spec.expected_q8_filename
            if not q4_path.is_file() or not q8_path.is_file():
                raise FileNotFoundError(f"Expected GGUF outputs missing: {q4_path}, {q8_path}")
            specials = FIM_SPECIAL_TOKENS if cfg.mode == "fim" else ()
            v_rep = verify_gguf_file(
                q4_path,
                hf_tokenizer_dir=final_hf_dir,
                expected_special_tokens=specials,
            )
            q4_sha = sha256_file(q4_path)
            q8_sha = sha256_file(q8_path)
            gguf_info = {
                "q4_k_m_path": str(q4_path),
                "q4_k_m_bytes": q4_path.stat().st_size,
                "q4_k_m_mib": round(v_rep.file_size_mib, 2),
                "q4_k_m_sha256": q4_sha,
                "q8_0_path": str(q8_path),
                "q8_0_bytes": q8_path.stat().st_size,
                "q8_0_mib": round(q8_path.stat().st_size / (1024.0 * 1024.0), 2),
                "q8_0_sha256": q8_sha,
                "vocab_size": v_rep.vocab_size,
                "tensor_count": v_rep.tensor_count,
                "hf_parity_checked": v_rep.hf_parity_checked,
            }
            print(f"[gguf-verify] PASS: {json.dumps(gguf_info)}", flush=True)

        # 5. Official Benchmark Evaluation (AJIMEE v1 / AJIMEE v2 ALL,dev,test / Anthy Bidir,Left)
        eval_results: dict[str, dict[str, Any]] = {}
        with PyTorchFimScorer.from_pretrained(
            model_dir=final_hf_dir,
            device=device,
            alpha=0.0,
            seq_len=cfg.seq_len,
        ) as scorer:
            for split_name, rows in official_splits.items():
                eval_results[split_name] = evaluate_split(
                    rows, scorer, device=device, dtype=eval_dtype
                )
            eval_results["heldout_bilingual_val"] = evaluate_split(
                bilingual_val_rows, scorer, device=device, dtype=eval_dtype
            )
            md = format_markdown_report(spec.display_name, scorer.mode, eval_results)

        print(md, flush=True)
        markdown_sections.append(md)

        tier_payload = {
            "tier_id": tid,
            "display_name": spec.display_name,
            "fingerprint": fingerprint,
            "bf16_audit": bf16_audit,
            "train_summary": {
                "steps": train_res.global_step,
                "num_parameters": train_res.num_parameters,
                "initial_loss": round(train_res.initial_loss, 5),
                "final_loss": round(train_res.final_loss, 5),
                "best_step": train_res.best_step,
            },
            "wise_ft_alpha": args.wise_ft_alpha,
            "gguf": gguf_info,
            "gguf_q4_sha256": q4_sha,
            "benchmarks": eval_results,
            "official_markdown": md,
        }
        done_marker.write_text(
            json.dumps(tier_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        if hasattr(os, "sync"):
            os.sync()
        tier_reports[tid] = tier_payload

    est_cu = round(((time.time() - session_start) / 3600.0) * max(0.0, args.cu_per_hour), 4)
    summary_report = {
        "schema_version": "1.0.0",
        "run_id": args.run_id,
        "device": str(device),
        "dtype": args.dtype,
        "est_cu_used": est_cu,
        "inputs": {
            "train_sha256": train_sha,
            "val_sha256": val_sha,
            "max_train_rows": args.max_train_rows,
            "max_rows_smoke": args.max_rows_smoke,
        },
        "tiers": tier_reports,
    }
    report_json = run_dir / "bilingual_multi_tier_report.json"
    report_md = run_dir / "bilingual_multi_tier_report.md"
    full_md = "# Nazuna Bilingual Multi-Tier Official Benchmark Report\n\n" + "\n\n".join(markdown_sections) + "\n"
    report_json.write_text(json.dumps(summary_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report_md.write_text(full_md, encoding="utf-8")
    if hasattr(os, "sync"):
        os.sync()
    return summary_report


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train, export GGUF, and benchmark Nazuna Bilingual Mobile Tiers.")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True)
    ap.add_argument("--base-models-dir", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--ajimee-v1-v2", type=Path, required=True)
    ap.add_argument("--anthy-bidir", type=Path, required=True)
    ap.add_argument("--anthy-left", type=Path, required=True)
    ap.add_argument(
        "--tiers",
        nargs="+",
        default=["nano_29m", "balanced_35m", "pro_75m"],
    )
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="bf16")
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--max-rows-smoke", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=0)
    ap.add_argument("--grad-accum", type=int, default=0)
    ap.add_argument("--wise-ft-alpha", type=float, default=0.65)
    ap.add_argument("--wise-ft-embed-alpha", type=float, default=0.30)
    ap.add_argument("--llama-cpp-dir", type=Path, default=None)
    ap.add_argument("--skip-gguf", action="store_true")
    ap.add_argument("--session-start-epoch", type=float, default=0.0)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--cu-budget-limit", type=float, default=15.0)
    ap.add_argument("--cu-per-hour", type=float, default=12.5)
    ap.add_argument("--budget-safety-margin-s", type=float, default=120.0)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    try:
        run_multi_tier_pipeline(args)
    except BudgetStopError as exc:
        print(f"[BUDGET_STOP rc={EXIT_CODE_BUDGET_STOP}] {exc}", flush=True)
        if hasattr(os, "sync"):
            os.sync()
        sys.exit(EXIT_CODE_BUDGET_STOP)


if __name__ == "__main__":
    main()
