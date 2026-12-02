"""Evaluate orthography style controllability on held-out counterfactual style pairs.

Metrics reported:
  - Overall Top-1 Style Accuracy (all style-conditioned rows)
  - Per-Style Top-1 Accuracy ([表記:標準], [表記:かな], [表記:硬め])
  - Per-Tier Top-1 Accuracy (tier1_func .. tier5_okuri)
  - Counterfactual All-Style Pair Accuracy: % of held-out source sentences where EVERY
    required style prefix selects its exact target orthography (including flipping
    between distinct surface forms on the exact same left/right/candidates).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from python.eval.scorer import BaseRerankScorer, ExternalCLIScorer, PyTorchFimScorer


def evaluate_style_benchmark(
    val_path: Path,
    scorer: BaseRerankScorer,
) -> dict[str, Any]:
    """Run style-switching evaluation on a ``stage3_style_val.jsonl`` file."""
    rows: list[dict[str, Any]] = []
    with val_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    if not rows:
        raise ValueError(f"No rows found in {val_path}")

    total = 0
    correct = 0
    by_style: dict[str, list[bool]] = defaultdict(list)
    by_tier: dict[str, list[bool]] = defaultdict(list)
    by_pair: dict[str, list[tuple[str, int, int]]] = defaultdict(list)

    for rec in rows:
        cands = list(rec["candidates"])
        label = int(rec["label"])
        style = str(rec.get("style", ""))
        tier = str(rec.get("tier", "unknown"))
        pair_id = str(rec.get("pair_id", f"row_{total}"))

        scores = scorer.score_candidates(
            left=str(rec.get("left", "")),
            right=str(rec.get("right", "")),
            reading=str(rec.get("reading", "")),
            candidates=cands,
            style=style,
        )
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        hit = pred_idx == label

        total += 1
        correct += int(hit)
        by_style[style].append(hit)
        by_tier[tier].append(hit)
        by_pair[pair_id].append((style, label, pred_idx))

    pair_total = 0
    pair_all_correct = 0
    pair_flip_total = 0
    pair_flip_correct = 0
    for items in by_pair.values():
        pair_total += 1
        all_ok = all(pred == gold for _, gold, pred in items)
        pair_all_correct += int(all_ok)
        distinct_golds = {gold for _, gold, _ in items}
        if len(distinct_golds) >= 2:
            pair_flip_total += 1
            pair_flip_correct += int(all_ok)

    def _rate(vals: list[bool]) -> float:
        return sum(vals) / len(vals) if vals else 0.0

    return {
        "rows": total,
        "overall_acc": correct / total if total else 0.0,
        "pair_total": pair_total,
        "pair_all_style_acc": pair_all_correct / pair_total if pair_total else 0.0,
        "counterfactual_flip_pairs": pair_flip_total,
        "counterfactual_flip_acc": pair_flip_correct / pair_flip_total if pair_flip_total else 0.0,
        "by_style": {k: {"n": len(v), "acc": _rate(v)} for k, v in sorted(by_style.items())},
        "by_tier": {k: {"n": len(v), "acc": _rate(v)} for k, v in sorted(by_tier.items())},
    }


def evaluate_style_bait_safety(
    bait_val_path: Path,
    scorer: BaseRerankScorer,
) -> dict[str, Any]:
    """Measure Style-Bait Safety Rate: % of trap rows where true semantic gold beats style bait."""
    rows: list[dict[str, Any]] = []
    with bait_val_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if s:
                rows.append(json.loads(s))
    if not rows:
        return {"rows": 0, "safety_acc": 0.0}

    hits = 0
    by_style: dict[str, list[bool]] = defaultdict(list)
    for rec in rows:
        cands = list(rec["candidates"])
        label = int(rec["label"])
        style = str(rec.get("style", ""))
        scores = scorer.score_candidates(
            left=str(rec.get("left", "")),
            right=str(rec.get("right", "")),
            reading=str(rec.get("reading", "")),
            candidates=cands,
            style=style,
        )
        pred_idx = max(range(len(scores)), key=lambda i: scores[i])
        ok = pred_idx == label
        hits += int(ok)
        by_style[style].append(ok)

    return {
        "rows": len(rows),
        "safety_acc": hits / len(rows),
        "by_style": {
            k: {"n": len(v), "acc": sum(v) / len(v)} for k, v in sorted(by_style.items())
        },
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate orthography style switching accuracy.")
    parser.add_argument(
        "--val-path",
        type=Path,
        default=Path("data/bundle/stage3_style_v5_val.jsonl"),
        help="Path to held-out style validation JSONL.",
    )
    parser.add_argument(
        "--bait-val-path",
        type=Path,
        default=None,
        help="Optional held-out Style-Bait trap validation JSONL.",
    )
    parser.add_argument("--model-dir", type=Path, default=None, help="HF model directory.")
    parser.add_argument("--gguf", type=Path, default=None, help="GGUF model path (via C++ CLI).")
    parser.add_argument(
        "--cli-bin",
        type=Path,
        default=Path("cpp/build/ime_reranker_cli"),
        help="Path to ime_reranker_cli binary when using --gguf.",
    )
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--ngl", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=0.0)
    parser.add_argument("--device", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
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
        raise ValueError("Specify either --gguf or --model-dir.")

    with scorer:
        report = evaluate_style_benchmark(args.val_path, scorer)
        if args.bait_val_path is not None and args.bait_val_path.is_file():
            report["style_bait_safety"] = evaluate_style_bait_safety(args.bait_val_path, scorer)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
