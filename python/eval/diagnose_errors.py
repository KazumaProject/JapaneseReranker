"""Diagnose strict Top-1 losses on a fixed candidate pool."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import torch

from python.eval.scorer import PyTorchFimScorer
from python.eval.validation import (
    Row,
    baseline_hits,
    gguf_scorer,
    load_rows,
    paired_metrics,
    top1,
)
from python.rerank.fusion import FusionConfig

CATEGORIES = ("pool_miss", "quant_flip", "fusion_override", "model_miss")
PREDICTIONS = ("fp32_neural_top1", "fp32_fused_top1", "gguf_fused_top1")


def classify_error(
    gold_idx: int, fp32_neural_top1: int, fp32_fused_top1: int, gguf_fused_top1: int
) -> str | None:
    if gold_idx == -1:
        return "pool_miss"
    if gguf_fused_top1 == gold_idx:
        return None
    if fp32_fused_top1 == gold_idx:
        return "quant_flip"
    if fp32_neural_top1 == gold_idx:
        return "fusion_override"
    return "model_miss"


def slices(row: Row) -> tuple[str, ...]:
    if re.fullmatch(r"[ぁ-ゖー]+", row.gold):
        script = "hiragana_only"
    elif re.search(r"[㐀-鿿々𠀀-𲎯]", row.gold):
        script = "kanji"
    else:
        script = "kana_mix"
    return (
        "ctx_present" if row.context else "ctx_empty",
        f"has_right_context={str(bool(row.right)).lower()}",
        "reading_len_short" if len(row.reading) <= 3 else "reading_len_long",
        f"script={script}",
    )


def summarize(counts: Counter) -> dict:
    n = counts["count"]
    errors = n - counts["gguf_fused_top1"]
    return {
        "count": n,
        "total_errors": errors,
        "counts": {k: counts[k] for k in CATEGORIES},
        "error_shares": {k: counts[k] / max(1, errors) for k in CATEGORIES},
        "top1": {k: counts[k] / max(1, n) for k in PREDICTIONS},
    }


def diagnose(rows, fp32, gguf, config, output_dir: Path, baseline=None) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    stats = defaultdict(Counter)
    for key in (
        "ctx_present",
        "ctx_empty",
        "has_right_context=true",
        "has_right_context=false",
        "reading_len_short",
        "reading_len_long",
        "script=hiragana_only",
        "script=kanji",
        "script=kana_mix",
    ):
        stats[key] = Counter()
    hits = []
    with (
        (output_dir / "errors.jsonl").open("w", encoding="utf-8") as errors,
        (output_dir / "predictions.jsonl").open("w", encoding="utf-8") as preds,
    ):
        for row in rows:
            raw, fp_fused = fp32.score_with_fusion(
                row.costs, config, is_noisy=row.noisy, **row.inputs()
            )
            _, quant_fused = gguf.score_with_fusion(
                row.costs, config, is_noisy=row.noisy, **row.inputs()
            )
            picks = (top1(raw), top1(fp_fused), top1(quant_fused))
            category = classify_error(row.gold_idx, *picks)
            hits.append(category is None)
            record = dict(
                example_id=row.example_id,
                **row.inputs(),
                gold=row.gold,
                gold_idx=row.gold_idx,
                **dict(zip(PREDICTIONS, picks, strict=True)),
                category=category,
            )
            line = json.dumps(record, ensure_ascii=False) + "\n"
            preds.write(line)
            if category:
                errors.write(line)
            for key in ("all", *slices(row)):
                stats[key]["count"] += 1
                if category:
                    stats[key][category] += 1
                for name, idx in zip(PREDICTIONS, picks, strict=True):
                    stats[key][name] += int(row.gold_idx >= 0 and idx == row.gold_idx)
    result = summarize(stats.pop("all"))
    result["slices"] = {key: summarize(c) for key, c in stats.items()}
    if baseline is not None:
        result.update(paired_metrics(rows, hits, baseline))
    (output_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("eval-jsonl", "fp32-model", "gguf-model", "fusion-config", "output-dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--baseline-preds", type=Path)
    args = parser.parse_args(argv)
    rows = load_rows(args.eval_jsonl)
    baseline = baseline_hits(rows, args.baseline_preds) if args.baseline_preds else None
    config = FusionConfig.from_yaml(args.fusion_config)
    torch.manual_seed(606)
    fp32 = PyTorchFimScorer.from_pretrained(args.fp32_model, mode="prose", alpha=0, device="cpu")
    fp32.model.float()
    with gguf_scorer(args.gguf_model) as gguf:
        result = diagnose(rows, fp32, gguf, config, args.output_dir, baseline)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
