"""Small-scale CONVERT overfit & BF16->GGUF end-to-end sanity verifier for Nazuna v3.

Verifies the 4 prerequisites required before committing Colab CU to Phase 0.5 / Phase 2:
  1. CONVERT training loss drops cleanly on a small 100-200 item dataset using the exact
     production ``stage15_distill.py`` path (``task_target_ratios=(0.0, 0.0, 1.0)``).
  2. Greedy decoding via ``eval_phase0_v3.py`` reproduces the trained targets with high exact
     match, 0 leading-``▁``/space bugs, and 0 special-token leaks.
  3. Prints raw ``(reading, gold, generated, first_piece)`` inspection samples.
  4. Exports the trained checkpoint to GGUF (``f16``, ``Q8_0``, ``Q4_K_M + Q6_K``), patches
     and verifies tokenizer/prompt-injection parity via ``llama-tokenize --no-parse-special``,
     and verifies PyTorch vs GGUF scoring parity on real candidates via ``ime_reranker_cli``.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from python.eval.eval_phase0_v3 import _resolve_gold_surface, evaluate_v3_checkpoint
from python.eval.scorer import PyTorchFimScorer
from python.eval.validation import gguf_scorer, top1
from python.export.minitron_prune import prune_checkpoint_minitron
from python.export.prune_vocab import prune_model_vocab
from python.export.verify_gguf import find_llama_cpp_paths, verify_gguf_file
from python.train.stage15_distill import Stage15Config, run_stage15_interleaved


def run_convert_sanity_check(
    *,
    work_dir: Path,
    source_jsonl: Path,
    corpus_txt: Path,
    model_id: str = "llm-jp/llm-jp-3-150m",
    preset: str = "L1b",
    num_examples: int = 128,
    target_tokens: int = 120_000,
    lr: float = 8e-4,
    device_spec: str | None = None,
    local_files_only: bool = True,
) -> dict[str, Any]:
    work_dir.mkdir(parents=True, exist_ok=True)
    subset_jsonl = work_dir / "convert_sanity_subset.jsonl"

    # Build a small deterministic subset of clear CONVERT examples with non-empty reading AND gold.
    raw_rows = [
        json.loads(line)
        for line in source_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    valid_rows = [
        r for r in raw_rows if str(r.get("reading") or "").strip() and _resolve_gold_surface(r)
    ]
    selected = [
        r for r in valid_rows if len(str(r.get("reading") or "")) <= 24
    ][:num_examples]
    if len(selected) < 16:
        selected = valid_rows[:num_examples]
    if not selected:
        raise ValueError(f"No valid (reading, gold) CONVERT rows found in {source_jsonl}")
    subset_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in selected) + "\n", encoding="utf-8"
    )

    # 1. Build unified V=20,480 vocab + preset skeleton (reused if already built in work_dir).
    base_dir = work_dir / "base_20480"
    if not (base_dir / "kept_ids.json").is_file():
        prune_model_vocab(
            model_id=model_id,
            corpus_paths=[corpus_txt],
            output_dir=base_dir,
            target_vocab_size=20_480,
            max_lines_per_file=50_000,
            tie_embeddings=True,
            v3_control_tokens=True,
            max_jis2_kanji=800,
            local_files_only=local_files_only,
        )

    init_dir = work_dir / f"init_{preset}"
    if not (init_dir / "minitron_stats.json").is_file():
        prune_checkpoint_minitron(
            model_dir=base_dir,
            output_dir=init_dir,
            preset=preset,
            calib_files=[corpus_txt],
            max_calib_samples=128,
            device_spec=device_spec,
        )

    # 2. Pure-CONVERT overfit through exact production stage15_distill.py code path (0 teacher).
    out_dir = work_dir / f"overfit_{preset}"
    cfg = Stage15Config(
        teacher_model="",
        student_dirs=(str(init_dir),),
        output_dirs=(str(out_dir),),
        prose_corpus_paths=(),
        convert_jsonl_paths=(str(subset_jsonl),),
        target_tokens=target_tokens,
        max_seq_len=128,
        batch_size=8,
        aux_batch_size=16,
        micro_steps_per_opt=2,
        task_target_ratios=(0.0, 0.0, 1.0),
        task_loss_weights=(1.0, 1.0, 1.0),
        lr=lr,
        min_lr_ratio=0.05,
        warmup_ratio=0.05,
        convert_typo_prob=0.0,  # Pure clean overfit check
        log_every_steps=10,
        save_every_tokens=0,
        save_every_steps=0,
        resume=False,
        device_spec=device_spec,
    )
    train_summary = run_stage15_interleaved(cfg)

    # 3. Evaluate on the SAME subset with greedy decoding & inspect raw outputs.
    eval_res = evaluate_v3_checkpoint(
        out_dir,
        subset_jsonl,
        max_seq_len=128,
        convert_samples=len(selected),
        convert_debug_samples=12,
        device_spec=device_spec,
    )

    # 4. Export to GGUF (f16, Q8_0, Q4_K_M with USE_V3_MIXED_Q6=1), verify tokenization & PROSE parity.
    gguf_dir = work_dir / "gguf"
    gguf_dir.mkdir(parents=True, exist_ok=True)
    repo_root = Path(__file__).resolve().parents[2]
    export_sh = repo_root / "python" / "export" / "export_nazuna.sh"
    env = dict(os.environ, USE_V3_MIXED_Q6="1", PYTHON_BIN=sys.executable)
    subprocess.run(
        ["bash", str(export_sh), str(out_dir), str(gguf_dir), f"sanity-{preset.lower()}"],
        check=True,
        env=env,
    )
    paths = find_llama_cpp_paths()
    tok_bin = paths.tokenize_bin if paths.can_tokenize else None
    f16_gguf = gguf_dir / f"nazuna-sanity-{preset.lower()}-f16.gguf"
    q8_gguf = gguf_dir / f"nazuna-sanity-{preset.lower()}-q8_0.gguf"
    q4_gguf = gguf_dir / f"nazuna-sanity-{preset.lower()}-q4_k_m.gguf"

    gguf_reports = {}
    for label, gpath in (("f16", f16_gguf), ("q8_0", q8_gguf), ("q4_k_m_v3", q4_gguf)):
        rep = verify_gguf_file(
            gpath,
            hf_tokenizer_dir=out_dir,
            expected_special_tokens=None,
            llama_tokenize_bin=tok_bin,
        )
        gguf_reports[label] = {
            "path": str(gpath),
            "size_mib": round(rep.file_size_mib, 2),
            "vocab_size": rep.vocab_size,
            "hf_parity": rep.hf_parity_checked,
            "tokenize_parity": rep.tokenize_parity_checked,
        }

    # Check PROSE scoring parity between PyTorch BF16, f16 GGUF, Q8_0 GGUF, and Q4_K_M+Q6_K GGUF
    # using untagged neutral PROSE (style="none") so v3 CONTROL style tokenization is identical.
    # Parse subset directly (works even under /tmp/test/... or with CONVERT-only rows lacking candidates).
    cand_rows = [
        r
        for r in selected
        if isinstance(r.get("candidates"), list)
        and len([c for c in r["candidates"] if isinstance(c, str) and c.strip()]) >= 2
    ][:32]
    gguf_parity: dict[str, Any] = {}
    if cand_rows:
        pt_scorer = PyTorchFimScorer.from_pretrained(
            out_dir, device=device_spec, alpha=0.0, seq_len=192, mode="prose", style="none"
        )
        with gguf_scorer(f16_gguf) as sc_f16, gguf_scorer(q8_gguf) as sc_q8, gguf_scorer(q4_gguf) as sc_q4:
            f16_vs_pt_agree = 0
            f16_vs_pt_err = 0.0
            q8_agree = 0
            q4_agree = 0
            q8_err = 0.0
            q4_err = 0.0
            n_cands = 0
            for row in cand_rows:
                inputs = {
                    "left": str(row.get("left") or ""),
                    "right": str(row.get("right") or ""),
                    "reading": str(row.get("reading") or ""),
                    "candidates": [c for c in row["candidates"] if isinstance(c, str) and c.strip()],
                    "style": "none",
                }
                s_pt = pt_scorer.score_candidates(**inputs)
                s_f16 = sc_f16.score_candidates(**inputs)
                s_q8 = sc_q8.score_candidates(**inputs)
                s_q4 = sc_q4.score_candidates(**inputs)
                t_pt = top1(s_pt)
                t_f16 = top1(s_f16)
                f16_vs_pt_agree += int(t_f16 == t_pt)
                q8_agree += int(top1(s_q8) == t_f16)
                q4_agree += int(top1(s_q4) == t_f16)
                for p, a, b, c in zip(s_pt, s_f16, s_q8, s_q4, strict=True):
                    f16_vs_pt_err += abs(p - a)
                    q8_err += abs(a - b)
                    q4_err += abs(a - c)
                    n_cands += 1
            gguf_parity = {
                "rows": len(cand_rows),
                "f16_vs_pytorch_top1_agreement": round(f16_vs_pt_agree / len(cand_rows), 4),
                "f16_vs_pytorch_mean_abs_err": round(f16_vs_pt_err / max(1, n_cands), 4),
                "q8_vs_f16_top1_agreement": round(q8_agree / len(cand_rows), 4),
                "q8_vs_f16_mean_abs_err": round(q8_err / max(1, n_cands), 4),
                "q4_v3_vs_f16_top1_agreement": round(q4_agree / len(cand_rows), 4),
                "q4_v3_vs_f16_mean_abs_err": round(q4_err / max(1, n_cands), 4),
            }

    report = {
        "num_examples": len(selected),
        "train_opt_steps": train_summary["opt_steps"],
        "train_active_tokens": train_summary["tokens_seen"],
        "train_loss_first": train_summary["loss_history"][0]["students"]["student_0"] if train_summary["loss_history"] else None,
        "train_loss_last": train_summary["loss_history"][-1]["students"]["student_0"] if train_summary["loss_history"] else None,
        "convert_exact_match": eval_res["convert_exact_match"],
        "convert_leading_space_bugs": eval_res["convert_leading_space_bugs"],
        "convert_special_leaks": eval_res["convert_special_leaks"],
        "convert_samples": eval_res["convert_samples"],
        "gguf_reports": gguf_reports,
        "gguf_prose_parity": gguf_parity,
    }
    (work_dir / "convert_sanity_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run small-scale CONVERT overfit & GGUF sanity verification.")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--source-jsonl", type=Path, required=True)
    parser.add_argument("--corpus-txt", type=Path, required=True)
    parser.add_argument("--preset", default="L1b")
    parser.add_argument("--num-examples", type=int, default=128)
    parser.add_argument("--target-tokens", type=int, default=120_000)
    parser.add_argument("--lr", type=float, default=8e-4)
    parser.add_argument("--device", default=None)
    parser.add_argument("--local-files-only", action="store_true")
    args = parser.parse_args()

    rep = run_convert_sanity_check(
        work_dir=args.work_dir,
        source_jsonl=args.source_jsonl,
        corpus_txt=args.corpus_txt,
        preset=args.preset,
        num_examples=args.num_examples,
        target_tokens=args.target_tokens,
        lr=args.lr,
        device_spec=args.device,
        local_files_only=args.local_files_only,
    )
    print(json.dumps(rep, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
