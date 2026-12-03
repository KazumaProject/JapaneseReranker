"""Evaluate a reranker checkpoint on the held-out v6 4-pillar generalization suite.

Mirrors Phase 3A's exact context-adaptive raw-nat log-linear fusion:
  - ``is_noisy=True`` -> ``beta_vit = 1.00``
  - ``left or right`` -> ``beta_vit = 0.25``
  - ``left == right == ""`` -> ``beta_vit = 0.50``
and reports both raw LM accuracy and fused accuracy broken down by pillar and context split.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from python.eval.scorer import BaseRerankScorer, ExternalCLIScorer, PyTorchFimScorer
from python.train.style import STYLE_NONE, STYLE_STANDARD


def _fuse_phase3a_raw_nat(
    lm_scores: list[float],
    viterbi_scores: list[float] | None,
    *,
    has_context: bool,
    is_noisy: bool,
    beta_clean: float = 0.50,
    beta_ctx: float = 0.25,
    beta_noisy: float = 1.00,
    cost_scale: float = 1000.0,
) -> list[float]:
    if not viterbi_scores or len(viterbi_scores) != len(lm_scores):
        return list(lm_scores)
    beta = beta_noisy if is_noisy else (beta_ctx if has_context else beta_clean)
    anchor = max(viterbi_scores)
    return [
        lm + beta * max(-20.0, min(20.0, (vit - anchor) / cost_scale))
        for lm, vit in zip(lm_scores, viterbi_scores, strict=True)
    ]


def evaluate_v6_generalization(
    val_path: Path,
    scorer: BaseRerankScorer,
    *,
    style: str = STYLE_STANDARD,
    max_rows: int | None = None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    with val_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
                if max_rows is not None and len(rows) >= max_rows:
                    break
    if not rows:
        raise ValueError(f"No rows found in {val_path}")

    raw_hits = 0
    fused_hits = 0
    vit_hits = 0
    by_pillar: dict[str, list[bool]] = defaultdict(list)
    by_ctx: dict[str, list[bool]] = defaultdict(list)

    for rec in rows:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        reading = str(rec.get("reading", ""))
        cands = list(rec["candidates"])
        label = int(rec["label"])
        vit = rec.get("viterbi_scores")
        pillar = str(rec.get("pillar", "unknown"))
        ctx_mode = str(rec.get("ctx_mode", "unknown"))
        is_noisy = bool(rec.get("is_noisy", False))

        lm_scores = scorer.score_candidates(
            left=left,
            right=right,
            reading=reading,
            candidates=cands,
            style=style,
        )
        fused_scores = _fuse_phase3a_raw_nat(
            lm_scores,
            vit,
            has_context=bool(left or right),
            is_noisy=is_noisy,
        )
        raw_pred = max(range(len(lm_scores)), key=lambda i: lm_scores[i])
        fused_pred = max(range(len(fused_scores)), key=lambda i: fused_scores[i])
        vit_pred = max(range(len(vit)), key=lambda i: vit[i]) if vit else 0

        hit_fused = fused_pred == label
        raw_hits += int(raw_pred == label)
        fused_hits += int(hit_fused)
        vit_hits += int(vit_pred == label)
        by_pillar[pillar].append(hit_fused)
        by_ctx[ctx_mode].append(hit_fused)

    n = len(rows)
    return {
        "style": style or "<untagged>",
        "rows": n,
        "viterbi_top1_acc": round(vit_hits / n, 4),
        "raw_lm_top1_acc": round(raw_hits / n, 4),
        "fused_top1_acc": round(fused_hits / n, 4),
        "by_pillar": {
            k: {"n": len(v), "acc": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_pillar.items())
        },
        "by_ctx_mode": {
            k: {"n": len(v), "acc": round(sum(v) / len(v), 4)}
            for k, v in sorted(by_ctx.items())
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate v6 4-pillar generalization suite.")
    parser.add_argument("--val-path", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--gguf", type=Path, default=None)
    parser.add_argument("--cli-bin", type=Path, default=Path("cpp/build/ime_reranker_cli"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-rows", type=int, default=None)
    args = parser.parse_args()

    if args.gguf is not None:
        cmd = [
            str(args.cli_bin),
            "--model",
            str(args.gguf),
            "--threads",
            str(args.threads),
            "--gpu-layers",
            str(args.ngl),
            "--alpha",
            str(args.alpha),
        ]
        scorer: BaseRerankScorer = ExternalCLIScorer(cmd, alpha=args.alpha)
    elif args.model_dir is not None:
        scorer = PyTorchFimScorer.from_pretrained(
            args.model_dir,
            device=args.device,
            alpha=args.alpha,
            mode="prose",
        )
    else:
        raise ValueError("Specify either --model-dir or --gguf.")

    with scorer:
        report = {
            "standard": evaluate_v6_generalization(
                args.val_path, scorer, style=STYLE_STANDARD, max_rows=args.max_rows
            ),
            "untagged": evaluate_v6_generalization(
                args.val_path, scorer, style=STYLE_NONE, max_rows=args.max_rows
            ),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
