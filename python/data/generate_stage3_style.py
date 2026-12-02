"""Generate Stage 3 orthography style-conditioning dataset (train + held-out val).

Builds a leak-filtered, balanced counterfactual Stage 3 dataset from existing Stage 2
Kotlin N-best records:
  1. Counterfactual orthography pairs: real records where >= 2 orthography variants
     anchored on the true gold candidate coexist inside ``candidates`` (Tiers 1-5:
     formal nouns/auxiliaries, soft adjectives/verbs, Arabic vs Kanji numerals,
     katakana vs kanji everyday words, okurigana standardization). Each source item
     emits paired views under ``[表記:標準]``, ``[表記:かな]``, and ``[表記:硬め]``
     with the exact same ``(left, right, candidates)`` so gradients focus directly
     on the style prefix.
  2. General semantic replay (~40%): non-variant records (including long punctuated
     sentences, mid-sentence fragments, and teacher-distilled examples) split 60%
     untagged (``style=""``) and 40% randomly tagged with the 3 styles to prevent
     catastrophic forgetting and preserve untagged backward compatibility.
  3. Disjoint held-out style validation set (``stage3_style_val.jsonl``) split by
     sentence SHA-256 hash so zero contexts overlap between train and val.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from python.data.generate_v3_long import _extract_leak_filter
from python.train.style import (
    BUILTIN_STYLE_PREFIXES,
    STYLE_NONE,
    MatchedOrthographyGroup,
    find_orthography_matches,
)

DEFAULT_INPUT_FILES: tuple[Path, ...] = (
    Path("data/bundle/stage2_nbest_v2_distill.jsonl"),
    Path("data/bundle/stage2_nbest_v3_long.jsonl"),
    Path("data/bundle/stage2_nbest_v4_frag.jsonl"),
)
DEFAULT_BENCHMARK_FILES: tuple[Path, ...] = (
    Path("benchmarks/ajimee.jsonl"),
    Path("benchmarks/anthy.jsonl"),
)

# Prefer rarer tiers when a single sentence triggers multiple orthography rules.
_TIER_PRIORITY: dict[str, int] = {
    "tier5_okuri": 0,
    "tier4_kata": 1,
    "tier3_num": 2,
    "tier2_adj": 3,
    "tier1_func": 4,
}


def _stable_bucket(left: str, gold: str, right: str) -> int:
    digest = hashlib.sha256(f"{left}|{gold}|{right}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 100


def _pick_best_match(matches: list[MatchedOrthographyGroup]) -> MatchedOrthographyGroup:
    return min(matches, key=lambda m: (_TIER_PRIORITY.get(m.tier, 99), m.rule_id))


def _build_style_record(
    src: dict[str, Any],
    *,
    style: str,
    label: int,
    keep_teacher: bool,
    extra_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    out: dict[str, Any] = {
        "left": str(src.get("left", "")),
        "right": str(src.get("right", "")),
        "reading": str(src.get("reading", "")),
        "candidates": list(src["candidates"]),
        "label": int(label),
        "style": style,
    }
    if "viterbi_scores" in src and src["viterbi_scores"] is not None:
        out["viterbi_scores"] = list(src["viterbi_scores"])
    if keep_teacher and "teacher_scores" in src and src["teacher_scores"] is not None:
        out["teacher_scores"] = list(src["teacher_scores"])
    if extra_meta:
        out.update(extra_meta)
    return out


def generate_stage3_style_dataset(
    input_paths: Sequence[Path],
    output_train_path: Path,
    output_val_path: Path,
    *,
    benchmark_paths: Sequence[Path] = DEFAULT_BENCHMARK_FILES,
    max_per_rule_train: int = 250,
    max_numeral_train: int = 1200,
    rare_tier_upsample_floor: int = 350,
    max_per_rule_val: int = 15,
    max_per_tier_val: int = 60,
    replay_target: int = 36_000,
    replay_untagged_ratio: float = 0.60,
    val_hash_pct: int = 5,
    seed: int = 303,
) -> dict[str, Any]:
    """Generate balanced Stage 3 style training and held-out validation JSONL files."""
    rng = random.Random(seed)
    existing_benchmarks = [Path(p) for p in benchmark_paths if Path(p).is_file()]
    leak_filter = _extract_leak_filter(existing_benchmarks) if existing_benchmarks else None

    train_by_rule: dict[str, list[tuple[dict[str, Any], MatchedOrthographyGroup]]] = defaultdict(list)
    val_by_rule: dict[str, list[tuple[dict[str, Any], MatchedOrthographyGroup]]] = defaultdict(list)
    replay_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)

    skipped_leak = 0
    total_scanned = 0

    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Input JSONL not found: {path}")
        source_tag = path.stem
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                total_scanned += 1
                rec = json.loads(s)
                cands = rec.get("candidates", [])
                label = int(rec.get("label", -1))
                if not cands or not (0 <= label < len(cands)) or len(cands) < 2:
                    continue
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                gold = str(cands[label])
                full_text = f"{left}{gold}{right}"
                if leak_filter is not None and leak_filter.is_leaked(full_text):
                    skipped_leak += 1
                    continue

                bucket = _stable_bucket(left, gold, right)
                matches = find_orthography_matches(left, right, cands, label)
                if matches:
                    best = _pick_best_match(matches)
                    if bucket < val_hash_pct:
                        val_by_rule[best.rule_id].append((rec, best))
                    else:
                        train_by_rule[best.rule_id].append((rec, best))
                else:
                    if bucket >= val_hash_pct:
                        replay_pools[source_tag].append(rec)

    # 1. Build balanced held-out validation set (disjoint sentence hashes, all 5 tiers covered).
    val_by_tier: dict[str, list[tuple[dict[str, Any], MatchedOrthographyGroup]]] = defaultdict(list)
    for rid in sorted(val_by_rule.keys()):
        items = list(val_by_rule[rid])
        rng.shuffle(items)
        cap = max_per_tier_val if rid == "numeral_unit" else max_per_rule_val
        for rec, match in items[:cap]:
            val_by_tier[match.tier].append((rec, match))

    val_selected: list[tuple[dict[str, Any], MatchedOrthographyGroup]] = []
    for tier in sorted(val_by_tier.keys()):
        items = val_by_tier[tier]
        rng.shuffle(items)
        val_selected.extend(items[:max_per_tier_val])
    rng.shuffle(val_selected)

    val_rows: list[dict[str, Any]] = []
    val_tier_counts: Counter[str] = Counter()
    for pair_idx, (rec, match) in enumerate(val_selected):
        val_tier_counts[match.tier] += 1
        for style in BUILTIN_STYLE_PREFIXES:
            if style not in match.style_to_cand_idx:
                continue
            val_rows.append(
                _build_style_record(
                    rec,
                    style=style,
                    label=match.style_to_cand_idx[style],
                    keep_teacher=False,
                    extra_meta={
                        "pair_id": f"val_{pair_idx:04d}",
                        "rule_id": match.rule_id,
                        "tier": match.tier,
                    },
                )
            )

    # 2. Build balanced counterfactual training rows.
    train_style_rows: list[dict[str, Any]] = []
    train_tier_source_counts: Counter[str] = Counter()
    train_rule_source_counts: Counter[str] = Counter()
    tier_buckets: dict[str, list[tuple[dict[str, Any], MatchedOrthographyGroup]]] = defaultdict(list)

    for rid, items in train_by_rule.items():
        rng.shuffle(items)
        cap = max_numeral_train if rid == "numeral_unit" else max_per_rule_train
        chosen = items[:cap]
        for rec, match in chosen:
            tier_buckets[match.tier].append((rec, match))

    # Mild upsampling only for genuinely rare tiers (e.g., tier5_okuri) up to floor (max 3x).
    for tier, items in list(tier_buckets.items()):
        if 0 < len(items) < rare_tier_upsample_floor:
            needed = min(rare_tier_upsample_floor - len(items), len(items) * 2)
            extra = [rng.choice(items) for _ in range(needed)]
            items.extend(extra)
        for rec, match in items:
            train_tier_source_counts[match.tier] += 1
            train_rule_source_counts[match.rule_id] += 1
            for style in BUILTIN_STYLE_PREFIXES:
                if style not in match.style_to_cand_idx:
                    continue
                train_style_rows.append(
                    _build_style_record(
                        rec,
                        style=style,
                        label=match.style_to_cand_idx[style],
                        keep_teacher=False,
                    )
                )

    # 3. Build general semantic replay (60% untagged, 40% randomly style-tagged).
    # Preserve strong long-sentence (v3_long) and fragment (v4_frag) coverage alongside v2_distill.
    replay_rows: list[dict[str, Any]] = []
    pool_names = sorted(replay_pools.keys())
    selected_replay: list[dict[str, Any]] = []

    if len(pool_names) == 1:
        pool = replay_pools[pool_names[0]]
        rng.shuffle(pool)
        selected_replay.extend(pool[:replay_target])
    else:
        # Allocate up to 25% each to smaller specialized pools (v3_long / v4_frag), remainder to main pool.
        remaining = replay_target
        sorted_by_size = sorted(pool_names, key=lambda name: len(replay_pools[name]))
        for idx, name in enumerate(sorted_by_size):
            pool = replay_pools[name]
            rng.shuffle(pool)
            if idx < len(sorted_by_size) - 1:
                quota = min(len(pool), max(1, replay_target // 5), remaining)
            else:
                quota = min(len(pool), remaining)
            selected_replay.extend(pool[:quota])
            remaining -= quota

    replay_style_counts: Counter[str] = Counter()
    for rec in selected_replay:
        if rng.random() < replay_untagged_ratio:
            style = STYLE_NONE
        else:
            style = rng.choice(BUILTIN_STYLE_PREFIXES)
        replay_style_counts[style or "<untagged>"] += 1
        replay_rows.append(
            _build_style_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=True,
            )
        )

    all_train_rows = train_style_rows + replay_rows
    rng.shuffle(all_train_rows)

    output_train_path.parent.mkdir(parents=True, exist_ok=True)
    with output_train_path.open("w", encoding="utf-8") as fh:
        for row in all_train_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    output_val_path.parent.mkdir(parents=True, exist_ok=True)
    with output_val_path.open("w", encoding="utf-8") as fh:
        for row in val_rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total_scanned": total_scanned,
        "skipped_leak": skipped_leak,
        "train_total": len(all_train_rows),
        "train_style_rows": len(train_style_rows),
        "train_replay_rows": len(replay_rows),
        "train_tier_source_counts": dict(train_tier_source_counts),
        "train_unique_rules": len(train_rule_source_counts),
        "replay_style_counts": dict(replay_style_counts),
        "val_pairs": len(val_selected),
        "val_rows": len(val_rows),
        "val_tier_counts": dict(val_tier_counts),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Stage 3 orthography style-conditioning train/val JSONL datasets."
    )
    parser.add_argument(
        "--inputs",
        nargs="+",
        type=Path,
        default=list(DEFAULT_INPUT_FILES),
        help="Input Stage 2 JSONL files.",
    )
    parser.add_argument(
        "--benchmarks",
        nargs="*",
        type=Path,
        default=list(DEFAULT_BENCHMARK_FILES),
        help="Benchmark JSONL files used for strict leak exclusion.",
    )
    parser.add_argument(
        "--output-train",
        type=Path,
        default=Path("data/bundle/stage3_style_orthography.jsonl"),
        help="Output path for Stage 3 training JSONL.",
    )
    parser.add_argument(
        "--output-val",
        type=Path,
        default=Path("data/bundle/stage3_style_val.jsonl"),
        help="Output path for held-out Stage 3 validation JSONL.",
    )
    parser.add_argument("--max-per-rule-train", type=int, default=250)
    parser.add_argument("--max-numeral-train", type=int, default=1200)
    parser.add_argument("--replay-target", type=int, default=36_000)
    parser.add_argument("--seed", type=int, default=303)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stats = generate_stage3_style_dataset(
        input_paths=args.inputs,
        output_train_path=args.output_train,
        output_val_path=args.output_val,
        benchmark_paths=args.benchmarks,
        max_per_rule_train=args.max_per_rule_train,
        max_numeral_train=args.max_numeral_train,
        replay_target=args.replay_target,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
