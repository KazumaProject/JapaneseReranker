"""Generate v4 mid-sentence fragment Stage 2 N-best examples (fixing dangling-prefix bias).

Produces clean, leak-filtered Japanese IME reranking examples where:
  - ~65% start mid-sentence on a particle / adnominal / punctuation boundary with left=""
    (e.g. "な〜", "の〜", "に〜", "を〜", "、〜"), directly eliminating the BOS dangling-prefix
    bias observed on AJIMEE No-Context snippets (e.g. "な頚椎" -> "無頸椎", "に黄金色" -> "2黄金色").
  - ~35% are multi-clause spans with left and/or right context (8-34 chars).

Uses the local Kotlin batch converter with continuous Viterbi scores and strict LeakFilter.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import time
from pathlib import Path
from typing import Any

from sudachipy import Dictionary, Tokenizer

from python.data.generate_v3_long import (
    _BAD_SURFACE_RE,
    _KANJI_RE,
    _PRESERVED_PUNCT,
    _convert_batch_kotlin,
    _extract_leak_filter,
    _morphemes_to_reading,
)

LOGGER = logging.getLogger(__name__)

# Mid-sentence starter morphemes frequently seen at the start of truncated IME/AJIMEE spans.
_MID_STARTERS = frozenset({
    "の", "に", "な", "を", "が", "は", "で", "と", "て", "へ", "も", "や",
    "から", "まで", "より", "、", "（", "「", "た", "だ", "れ", "し",
})


def generate_v4_fragments_dataset(
    corpus_path: Path,
    benchmark_paths: list[Path],
    output_path: Path,
    *,
    target_examples: int = 15_000,
    convert_pool_size: int = 24_000,
    top_k: int = 10,
    threads: int = 8,
    seed: int = 104,
) -> dict[str, Any]:
    """Generate leak-filtered mid-sentence fragment Stage 2 examples."""
    leak_filter = _extract_leak_filter(benchmark_paths)
    rng = random.Random(seed)
    tokenizer = Dictionary().create()
    mode = Tokenizer.SplitMode.C

    LOGGER.info("Scanning %s for clean Japanese sentences...", corpus_path)
    clean_lines: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not (14 <= len(s) <= 120):
                continue
            if _BAD_SURFACE_RE.search(s) or not _KANJI_RE.search(s):
                continue
            clean_lines.append(s)

    rng.shuffle(clean_lines)
    items: list[dict[str, str]] = []
    seen_readings: set[str] = set()
    t0 = time.perf_counter()

    for sent in clean_lines:
        if len(items) >= convert_pool_size:
            break
        if leak_filter.is_leaked(sent):
            continue
        morphemes = list(tokenizer.tokenize(sent, mode))
        n_m = len(morphemes)
        if n_m < 5:
            continue

        # Find candidate mid-sentence starter indices (particles/adnominals/punct).
        mid_starts = [
            i for i in range(1, n_m - 2)
            if morphemes[i].surface() in _MID_STARTERS
        ]
        if not mid_starts:
            continue

        start = rng.choice(mid_starts)
        max_end = min(n_m, start + rng.randint(4, 14))
        span = morphemes[start:max_end]
        target = "".join(m.surface() for m in span)
        if not (6 <= len(target) <= 34) or not _KANJI_RE.search(target):
            continue

        reading = _morphemes_to_reading(span)
        if reading is None or not (8 <= len(reading) <= 40):
            continue
        if reading in seen_readings:
            continue
        seen_readings.add(reading)

        # 65% dangling-prefix left="" (teaches BOS + mid-sentence particle fluency),
        # 35% true left/right context for calibration.
        if rng.random() < 0.65:
            left = ""
            right = "" if rng.random() < 0.7 else "".join(m.surface() for m in morphemes[max_end:])[:24]
            archetype = "dangling_mid_no_left"
        else:
            left = "".join(m.surface() for m in morphemes[:start])[-64:]
            right = "".join(m.surface() for m in morphemes[max_end:])[:24]
            archetype = "mid_with_ctx"

        items.append({
            "left": left,
            "right": right,
            "reading": reading,
            "target": target,
            "archetype": archetype,
        })

    LOGGER.info("Sampled %d unique v4 fragment spans in %.1fs.", len(items), time.perf_counter() - t0)
    readings = [it["reading"] for it in items]
    converted = _convert_batch_kotlin(readings, top_k=top_k, threads=threads)

    records: list[dict[str, Any]] = []
    for it in items:
        conv = converted.get(it["reading"])
        if not conv:
            continue
        cands = [str(c) for c in conv.get("candidates", [])[:top_k]]
        costs = conv.get("costs", [])[: len(cands)]
        if len(cands) < 2 or it["target"] not in cands:
            continue
        rec: dict[str, Any] = {
            "left": it["left"],
            "right": it["right"],
            "reading": it["reading"],
            "target": it["target"],
            "candidates": cands,
            "label": cands.index(it["target"]),
            "granularity": it["archetype"],
        }
        if len(costs) == len(cands):
            rec["viterbi_scores"] = [-float(c) for c in costs]
        records.append(rec)

    rng2 = random.Random(seed + 1)
    if len(records) > target_examples:
        hard = [r for r in records if r["label"] > 0]
        easy = [r for r in records if r["label"] == 0]
        rng2.shuffle(hard)
        rng2.shuffle(easy)
        n_hard = min(len(hard), int(target_examples * 0.60))
        selected = hard[:n_hard] + easy[: target_examples - n_hard]
        rng2.shuffle(selected)
    else:
        selected = records
        rng2.shuffle(selected)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in selected:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    stats = {
        "pool_sampled": len(items),
        "oracle_hits": len(records),
        "final_examples": len(selected),
        "hard_ratio": sum(1 for r in selected if r["label"] > 0) / max(len(selected), 1),
        "dangling_no_left_count": sum(1 for r in selected if r["left"] == ""),
        "punct_ratio": sum(1 for r in selected if any(c in _PRESERVED_PUNCT for c in r["reading"])) / max(len(selected), 1),
        "output_path": str(output_path),
    }
    return stats


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description="Generate v4 mid-sentence fragment Stage 2 dataset.")
    parser.add_argument("--corpus", type=Path, default=Path("data/bundle/stage1_lm_corpus.txt"))
    parser.add_argument(
        "--benchmarks",
        type=Path,
        nargs="+",
        default=[Path("benchmarks/ajimee.jsonl"), Path("benchmarks/anthy.jsonl")],
    )
    parser.add_argument("--output", type=Path, default=Path("data/bundle/stage2_nbest_v4_frag.jsonl"))
    parser.add_argument("--target-examples", type=int, default=15_000)
    parser.add_argument("--convert-pool-size", type=int, default=24_000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=104)
    args = parser.parse_args()
    stats = generate_v4_fragments_dataset(
        corpus_path=args.corpus,
        benchmark_paths=args.benchmarks,
        output_path=args.output,
        target_examples=args.target_examples,
        convert_pool_size=args.convert_pool_size,
        top_k=args.top_k,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
