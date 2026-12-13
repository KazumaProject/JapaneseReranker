"""Assemble the unified v6 training & held-out validation datasets.

Combines:
  1. Distilled 4-pillar v6 generalization records (``stage2_nbest_v6_gen_distill.jsonl``,
     scored by a 7B–9B teacher) — 95% train + 5% disjoint held-out ``v6_gen_val``.
  2. Full semantic replay from ``v3_long_distill``, ``v4_frag_distill``, and sampled ``v2_distill``.
  3. Revised IME-aligned multi-rule canonical style pairs (~15% total share, down from v5's 27%)
     so semantics and context dominate over orthography tags.
  4. Expanded Style-Bait hard negatives (including kanji content-verb protection traps under
     ``[表記:標準]``).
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

from python.data.generate_v5_style import _build_record, _primary_tier_and_rule
from python.data.generate_v6_generalization import build_v6_leak_filter
from python.train.style import (
    BUILTIN_STYLE_PREFIXES,
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_NONE,
    STYLE_STANDARD,
    CanonicalOrthographyGroup,
    find_canonical_orthography_group,
    find_style_bait_styles,
)

DEFAULT_LEGACY_DISTILL_FILES: tuple[Path, ...] = (
    Path("data/bundle/stage2_nbest_v2_distill.jsonl"),
    Path("data/bundle/stage2_nbest_v3_long_distill.jsonl"),
    Path("data/bundle/stage2_nbest_v4_frag_distill.jsonl"),
)
DEFAULT_V6_GEN_FILE = Path("data/bundle/stage2_nbest_v6_gen_distill.jsonl")
DEFAULT_BENCHMARK_FILES: tuple[Path, ...] = (
    Path("benchmarks/ajimee.jsonl"),
    Path("benchmarks/anthy.jsonl"),
)


def _stable_bucket(left: str, gold: str, right: str) -> int:
    digest = hashlib.sha256(f"{left}|{gold}|{right}".encode()).digest()
    return int.from_bytes(digest[:4], "big") % 100


def _sample_v6_style_for_semantic_row(rng: random.Random) -> str:
    """Assign realistic IME style tags to semantic/generalization rows:
    55% untagged, 30% [表記:標準] (default IME runtime mode!), 7.5% [表記:かな], 7.5% [表記:硬め].
    """
    u = rng.random()
    if u < 0.55:
        return STYLE_NONE
    if u < 0.85:
        return STYLE_STANDARD
    if u < 0.925:
        return STYLE_KANA
    return STYLE_FORMAL


def build_v6_datasets(
    *,
    v6_gen_path: Path,
    legacy_input_paths: Sequence[Path],
    output_train_path: Path,
    output_style_val_path: Path,
    output_bait_val_path: Path,
    output_gen_val_path: Path,
    benchmark_paths: Sequence[Path] = DEFAULT_BENCHMARK_FILES,
    extra_exclude_paths: Sequence[Path] = (),
    max_per_rule_train: int = 160,
    max_numeral_train: int = 700,
    rare_tier_upsample_floor: int = 240,
    max_per_rule_val: int = 15,
    max_per_tier_val: int = 60,
    bait_train_target: int = 15_000,
    bait_val_target: int = 350,
    gen_val_per_pillar: int = 200,
    replay_v2_target: int = 28_000,
    val_hash_pct: int = 5,
    sumire_exact_path: Path | None = None,
    sumire_exact_upsample: int = 3,
    seed: int = 606,
) -> dict[str, Any]:
    """Build unified v6 training set and 3 disjoint held-out validation sets."""
    rng = random.Random(seed)
    leak_filter = build_v6_leak_filter(benchmark_paths, extra_exclude_paths)

    # ------------------------------------------------------------------
    # 1. Load & split new 4-pillar v6 generalization records (95% train / 5% held-out val)
    # ------------------------------------------------------------------
    gen_train_rows: list[dict[str, Any]] = []
    gen_val_by_pillar: dict[str, list[dict[str, Any]]] = defaultdict(list)
    gen_pillar_train_counts: Counter[str] = Counter()
    skipped_leak = 0

    if not Path(v6_gen_path).is_file():
        raise FileNotFoundError(f"v6 generalization JSONL not found: {v6_gen_path}")

    with Path(v6_gen_path).open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not s:
                continue
            rec = json.loads(s)
            cands = rec.get("candidates", [])
            label = int(rec.get("label", -1))
            if not cands or not (0 <= label < len(cands)) or len(cands) < 2:
                continue
            left = str(rec.get("left", ""))
            right = str(rec.get("right", ""))
            gold = str(cands[label])
            if leak_filter.is_leaked(f"{left}{gold}{right}"):
                skipped_leak += 1
                continue

            pillar = str(rec.get("pillar", "general"))
            ctx_mode = str(rec.get("ctx_mode", "unknown"))
            is_noisy = bool(rec.get("is_noisy", False))
            bucket = _stable_bucket(left, gold, right)

            if bucket < val_hash_pct:
                gen_val_by_pillar[pillar].append(
                    _build_record(
                        rec,
                        style=STYLE_STANDARD,
                        label=label,
                        keep_teacher=False,
                        extra_meta={
                            "pillar": pillar,
                            "ctx_mode": ctx_mode,
                            "is_noisy": is_noisy,
                        },
                    )
                )
            else:
                chosen_style = _sample_v6_style_for_semantic_row(rng)
                gen_pillar_train_counts[pillar] += 1
                gen_train_rows.append(
                    _build_record(
                        rec,
                        style=chosen_style,
                        label=label,
                        keep_teacher=True,
                        extra_meta={
                            "pillar": pillar,
                            "ctx_mode": ctx_mode,
                            "is_noisy": is_noisy,
                        },
                    )
                )

    gen_val_rows: list[dict[str, Any]] = []
    gen_val_pillar_counts: Counter[str] = Counter()
    for pillar, items in sorted(gen_val_by_pillar.items()):
        rng.shuffle(items)
        chosen = items[:gen_val_per_pillar]
        gen_val_pillar_counts[pillar] = len(chosen)
        gen_val_rows.extend(chosen)
    rng.shuffle(gen_val_rows)

    # ------------------------------------------------------------------
    # 2. Scan legacy distilled datasets for style pairs, Style-Bait, and semantic replay
    # ------------------------------------------------------------------
    train_style_by_rule: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = (
        defaultdict(list)
    )
    val_style_by_rule: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = (
        defaultdict(list)
    )
    bait_train_pool: list[tuple[dict[str, Any], str]] = []
    bait_val_pool: list[tuple[dict[str, Any], str]] = []
    replay_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for raw_path in legacy_input_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Legacy distill JSONL not found: {path}")
        source_tag = path.stem
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                cands = rec.get("candidates", [])
                label = int(rec.get("label", -1))
                if not cands or not (0 <= label < len(cands)) or len(cands) < 2:
                    continue
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                gold = str(cands[label])
                if leak_filter.is_leaked(f"{left}{gold}{right}"):
                    skipped_leak += 1
                    continue

                bucket = _stable_bucket(left, gold, right)
                group = find_canonical_orthography_group(left, right, cands, label)
                if group is not None:
                    _, primary_rule = _primary_tier_and_rule(group)
                    if bucket < val_hash_pct:
                        val_style_by_rule[primary_rule].append((rec, group))
                    else:
                        train_style_by_rule[primary_rule].append((rec, group))
                    continue

                bait_styles = find_style_bait_styles(left, right, cands, label)
                if bait_styles:
                    chosen_style = rng.choice(bait_styles)
                    if bucket < val_hash_pct:
                        bait_val_pool.append((rec, chosen_style))
                    else:
                        bait_train_pool.append((rec, chosen_style))
                if bucket >= val_hash_pct:
                    replay_pools[source_tag].append(rec)

    # 3. Held-out canonical style val
    val_by_tier: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = defaultdict(list)
    for rid in sorted(val_style_by_rule.keys()):
        items = list(val_style_by_rule[rid])
        rng.shuffle(items)
        cap = max_per_tier_val if rid == "numeral_unit" else max_per_rule_val
        for rec, group in items[:cap]:
            tier, _ = _primary_tier_and_rule(group)
            val_by_tier[tier].append((rec, group))

    val_selected: list[tuple[dict[str, Any], CanonicalOrthographyGroup]] = []
    for tier in sorted(val_by_tier.keys()):
        items = val_by_tier[tier]
        rng.shuffle(items)
        val_selected.extend(items[:max_per_tier_val])
    rng.shuffle(val_selected)

    style_val_rows: list[dict[str, Any]] = []
    for pair_idx, (rec, group) in enumerate(val_selected):
        tier, primary_rule = _primary_tier_and_rule(group)
        for style in BUILTIN_STYLE_PREFIXES:
            if style not in group.style_to_cand_idx:
                continue
            style_val_rows.append(
                _build_record(
                    rec,
                    style=style,
                    label=group.style_to_cand_idx[style],
                    keep_teacher=False,
                    style_alt_indices=list(group.all_variant_indices),
                    extra_meta={
                        "pair_id": f"v6val_{pair_idx:04d}",
                        "rule_id": primary_rule,
                        "tier": tier,
                    },
                )
            )

    # 4. Held-out Style-Bait val (including content-verb protection traps)
    rng.shuffle(bait_val_pool)
    bait_val_rows: list[dict[str, Any]] = []
    for idx, (rec, style) in enumerate(bait_val_pool[:bait_val_target]):
        bait_val_rows.append(
            _build_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=False,
                extra_meta={"bait_id": f"v6bait_{idx:04d}"},
            )
        )

    # 5. Balanced style training rows (~15% total share, preventing style dominance over semantics)
    tier_buckets: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = defaultdict(list)
    for rid, items in train_style_by_rule.items():
        rng.shuffle(items)
        cap = max_numeral_train if rid == "numeral_unit" else max_per_rule_train
        for rec, group in items[:cap]:
            tier, _ = _primary_tier_and_rule(group)
            tier_buckets[tier].append((rec, group))

    train_style_rows: list[dict[str, Any]] = []
    for tier, items in list(tier_buckets.items()):
        if 0 < len(items) < rare_tier_upsample_floor:
            needed = min(rare_tier_upsample_floor - len(items), len(items) * 2)
            items.extend(rng.choice(items) for _ in range(needed))
        for rec, group in items:
            for style in BUILTIN_STYLE_PREFIXES:
                if style not in group.style_to_cand_idx:
                    continue
                train_style_rows.append(
                    _build_record(
                        rec,
                        style=style,
                        label=group.style_to_cand_idx[style],
                        keep_teacher=False,
                        style_alt_indices=list(group.all_variant_indices),
                    )
                )

    # 6. Style-Bait training rows (semantics > style, including content-verb traps!)
    rng.shuffle(bait_train_pool)
    bait_train_rows: list[dict[str, Any]] = []
    for rec, style in bait_train_pool[:bait_train_target]:
        bait_train_rows.append(
            _build_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=True,
            )
        )

    # 7. Semantic replay (all v3_long + all v4_frag + sampled v2_distill)
    selected_replay: list[dict[str, Any]] = []
    replay_source_counts: Counter[str] = Counter()
    for name, pool in sorted(replay_pools.items()):
        rng.shuffle(pool)
        if "v3_long" in name or "v4_frag" in name:
            chosen = list(pool)
        else:
            chosen = pool[:replay_v2_target]
        replay_source_counts[name] = len(chosen)
        selected_replay.extend(chosen)

    replay_rows: list[dict[str, Any]] = []
    for rec in selected_replay:
        replay_rows.append(
            _build_record(
                rec,
                style=_sample_v6_style_for_semantic_row(rng),
                label=int(rec["label"]),
                keep_teacher=True,
            )
        )

    sumire_rows: list[dict[str, Any]] = []
    if sumire_exact_path is not None:
        if not Path(sumire_exact_path).is_file():
            raise FileNotFoundError(f"Sumire-exact Stage 2 JSONL not found: {sumire_exact_path}")
        with Path(sumire_exact_path).open("r", encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                rec = json.loads(s)
                cands = rec.get("candidates", [])
                label = int(rec.get("label", -1))
                if not cands or not (0 <= label < len(cands)) or len(cands) < 2:
                    continue
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                gold = str(cands[label])
                if leak_filter.is_leaked(f"{left}{gold}{right}"):
                    skipped_leak += 1
                    continue
                for _ in range(max(1, sumire_exact_upsample)):
                    sumire_rows.append(
                        _build_record(
                            rec,
                            style=_sample_v6_style_for_semantic_row(rng),
                            label=label,
                            keep_teacher=True,
                        )
                    )

    all_train_rows = gen_train_rows + train_style_rows + bait_train_rows + replay_rows + sumire_rows
    rng.shuffle(all_train_rows)

    for out_p, rows in (
        (output_train_path, all_train_rows),
        (output_style_val_path, style_val_rows),
        (output_bait_val_path, bait_val_rows),
        (output_gen_val_path, gen_val_rows),
    ):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_tot = max(1, len(all_train_rows))
    return {
        "skipped_leak": skipped_leak,
        "train_total": len(all_train_rows),
        "train_v6_gen_rows": len(gen_train_rows),
        "train_v6_gen_pct": round(len(gen_train_rows) / n_tot * 100.0, 1),
        "train_style_rows": len(train_style_rows),
        "train_style_pct": round(len(train_style_rows) / n_tot * 100.0, 1),
        "train_bait_rows": len(bait_train_rows),
        "train_bait_pct": round(len(bait_train_rows) / n_tot * 100.0, 1),
        "train_replay_rows": len(replay_rows),
        "train_replay_pct": round(len(replay_rows) / n_tot * 100.0, 1),
        "train_sumire_exact_rows": len(sumire_rows),
        "train_sumire_exact_pct": round(len(sumire_rows) / n_tot * 100.0, 1),
        "v6_gen_pillar_train_counts": dict(gen_pillar_train_counts),
        "replay_source_counts": dict(replay_source_counts),
        "style_val_rows": len(style_val_rows),
        "bait_val_rows": len(bait_val_rows),
        "gen_val_rows": len(gen_val_rows),
        "gen_val_pillar_counts": dict(gen_val_pillar_counts),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build unified v6 train and held-out val datasets.")
    parser.add_argument("--v6-gen", type=Path, default=DEFAULT_V6_GEN_FILE)
    parser.add_argument(
        "--legacy-inputs",
        nargs="+",
        type=Path,
        default=list(DEFAULT_LEGACY_DISTILL_FILES),
    )
    parser.add_argument("--benchmarks", nargs="*", type=Path, default=list(DEFAULT_BENCHMARK_FILES))
    parser.add_argument("--extra-exclude", nargs="*", type=Path, default=[])
    parser.add_argument("--output-train", type=Path, default=Path("data/bundle/stage3_v6_train.jsonl"))
    parser.add_argument("--output-style-val", type=Path, default=Path("data/bundle/stage3_v6_style_val.jsonl"))
    parser.add_argument("--output-bait-val", type=Path, default=Path("data/bundle/stage3_v6_bait_val.jsonl"))
    parser.add_argument("--output-gen-val", type=Path, default=Path("data/bundle/stage3_v6_gen_val.jsonl"))
    parser.add_argument("--sumire-exact", type=Path, default=None)
    parser.add_argument("--sumire-exact-upsample", type=int, default=3)
    parser.add_argument("--seed", type=int, default=606)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stats = build_v6_datasets(
        v6_gen_path=args.v6_gen,
        legacy_input_paths=args.legacy_inputs,
        output_train_path=args.output_train,
        output_style_val_path=args.output_style_val,
        output_bait_val_path=args.output_bait_val,
        output_gen_val_path=args.output_gen_val,
        benchmark_paths=args.benchmarks,
        extra_exclude_paths=args.extra_exclude,
        sumire_exact_path=args.sumire_exact,
        sumire_exact_upsample=args.sumire_exact_upsample,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
