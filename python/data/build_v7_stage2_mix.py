"""Build a balanced, grafted-kanji-aware Stage 2 v7 training mix for Nazuna v2 (18k)."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")


def load_grafted_kanji(vocab_dir: Path) -> set[str]:
    tj = json.loads((vocab_dir / "tokenizer.json").read_text(encoding="utf-8"))
    g_ids = set(json.loads((vocab_dir / "grafted_token_ids.json").read_text(encoding="utf-8")))
    vocab = tj["model"]["vocab"]
    return {
        vocab[i][0]
        for i in g_ids
        if len(vocab[i][0]) == 1 and _KANJI_RE.match(vocab[i][0])
    }


def sample_with_grafted_priority(
    path: Path,
    grafted_chars: set[str],
    n_grafted: int,
    n_general: int,
    rng: random.Random,
) -> list[str]:
    grafted_pool: list[str] = []
    general_pool: list[str] = []
    seen_g = 0
    seen_o = 0

    with path.open("r", encoding="utf-8") as fh:
        for raw in fh:
            line = raw.strip()
            if not line:
                continue
            if any(c in line for c in grafted_chars):
                seen_g += 1
                if len(grafted_pool) < n_grafted:
                    grafted_pool.append(line)
                elif n_grafted > 0:
                    j = rng.randrange(seen_g)
                    if j < n_grafted:
                        grafted_pool[j] = line
            else:
                seen_o += 1
                if len(general_pool) < n_general:
                    general_pool.append(line)
                elif n_general > 0:
                    j = rng.randrange(seen_o)
                    if j < n_general:
                        general_pool[j] = line
    return grafted_pool + general_pool


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--vocab-dir", type=Path, required=True)
    parser.add_argument("--sumire-distill", type=Path, required=True)
    parser.add_argument("--bundle-dir", type=Path, default=Path("/Users/kazuma/JapaneseReranker/data/bundle"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=606)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    g_chars = load_grafted_kanji(args.vocab_dir)

    sumire_lines = [l.strip() for l in args.sumire_distill.read_text(encoding="utf-8").splitlines() if l.strip()]
    parts: list[tuple[str, list[str]]] = [
        ("sumire_exact_x2", sumire_lines * 2),
        (
            "v6_gen_distill",
            sample_with_grafted_priority(args.bundle_dir / "stage2_nbest_v6_gen_distill.jsonl", g_chars, 9000, 5000, rng),
        ),
        (
            "v3_long_distill",
            sample_with_grafted_priority(args.bundle_dir / "stage2_nbest_v3_long_distill.jsonl", g_chars, 4000, 2000, rng),
        ),
        (
            "v4_frag_distill",
            sample_with_grafted_priority(args.bundle_dir / "stage2_nbest_v4_frag_distill.jsonl", g_chars, 2000, 1000, rng),
        ),
        (
            "v2_distill",
            sample_with_grafted_priority(args.bundle_dir / "stage2_nbest_v2_distill.jsonl", g_chars, 4500, 2500, rng),
        ),
        (
            "style_v5_train",
            sample_with_grafted_priority(args.bundle_dir / "stage3_style_v5_train.jsonl", g_chars, 2000, 5000, rng),
        ),
    ]

    merged: list[str] = []
    for name, lines in parts:
        print(f"  {name:18s}: {len(lines):6,}", flush=True)
        merged.extend(lines)

    rng.shuffle(merged)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as fh:
        for line in merged:
            fh.write(line + "\n")
    print(f"Wrote {len(merged):,} mixed Stage 2 v7 records -> {args.output}", flush=True)


if __name__ == "__main__":
    main()
