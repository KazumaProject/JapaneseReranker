"""Generate v5 multi-rule canonical style + Style-Bait + semantic replay datasets.

Fixes all Stage 3 diagnostic findings:
  1. Multi-Rule Canonicalization: applies ALL matching orthography rules simultaneously
     so zero contradictory single-rule labels are emitted.
  2. Exact ``style_alt_indices`` annotation: marks semantically equivalent alternative
     orthographies in each candidate list so Stage 2/3 can apply margin-capped hinge loss
     on style alternatives while keeping uncapped CE on true semantic errors.
  3. Style-Bait Hard Negatives (~10%): real Kotlin candidate lists where a semantically
     WRONG homophone happens to match a style marker (e.g. ``解凍して下さい`` vs
     ``回答してください`` under ``[表記:硬め]``), explicitly teaching ``semantics > style``.
  4. Healthy 70% Semantic / 30% Style Balance: preserves full ``v3_long_distill`` and
     ``v4_frag_distill`` coverage alongside ``v2_distill`` with 1.8B teacher scores intact.
  5. Disjoint held-out validation sets: ``stage3_style_v5_val.jsonl`` (multi-rule
     canonical style switching) AND ``stage3_style_v5_bait_val.jsonl`` (Style-Bait safety).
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
    CanonicalOrthographyGroup,
    find_canonical_orthography_group,
    find_style_bait_styles,
)

DEFAULT_INPUT_FILES: tuple[Path, ...] = (
    Path("data/bundle/stage2_nbest_v2_distill.jsonl"),
    Path("data/bundle/stage2_nbest_v3_long_distill.jsonl"),
    Path("data/bundle/stage2_nbest_v4_frag_distill.jsonl"),
)
DEFAULT_BENCHMARK_FILES: tuple[Path, ...] = (
    Path("benchmarks/ajimee.jsonl"),
    Path("benchmarks/anthy.jsonl"),
)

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


def _primary_tier_and_rule(group: CanonicalOrthographyGroup) -> tuple[str, str]:
    best_tier = min(group.tiers, key=lambda t: _TIER_PRIORITY.get(t, 99))
    return best_tier, group.rule_ids[0]


def _build_record(
    src: dict[str, Any],
    *,
    style: str,
    label: int,
    keep_teacher: bool,
    style_alt_indices: Sequence[int] | None = None,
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
    if style_alt_indices:
        alts = sorted({int(i) for i in style_alt_indices if int(i) != int(label)})
        if alts:
            out["style_alt_indices"] = alts
    if extra_meta:
        out.update(extra_meta)
    return out


def generate_v5_style_dataset(
    input_paths: Sequence[Path],
    output_train_path: Path,
    output_val_path: Path,
    output_bait_val_path: Path,
    *,
    benchmark_paths: Sequence[Path] = DEFAULT_BENCHMARK_FILES,
    max_per_rule_train: int = 240,
    max_numeral_train: int = 1100,
    rare_tier_upsample_floor: int = 350,
    max_per_rule_val: int = 15,
    max_per_tier_val: int = 60,
    bait_train_target: int = 14_000,
    bait_val_target: int = 300,
    replay_v2_target: int = 40_000,
    replay_untagged_ratio: float = 0.55,
    val_hash_pct: int = 5,
    seed: int = 505,
) -> dict[str, Any]:
    """Build v5 multi-rule canonical style + Style-Bait + long/fragment replay datasets."""
    rng = random.Random(seed)
    existing_benchmarks = [Path(p) for p in benchmark_paths if Path(p).is_file()]
    leak_filter = _extract_leak_filter(existing_benchmarks) if existing_benchmarks else None

    train_style_by_rule: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = (
        defaultdict(list)
    )
    val_style_by_rule: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = (
        defaultdict(list)
    )
    bait_train_pool: list[tuple[dict[str, Any], str]] = []
    bait_val_pool: list[tuple[dict[str, Any], str]] = []
    replay_pools: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total_scanned = 0
    skipped_leak = 0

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
                if leak_filter is not None and leak_filter.is_leaked(f"{left}{gold}{right}"):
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

                # Non-canonical-variant records: check for Style-Bait traps first, then replay.
                bait_styles = find_style_bait_styles(left, right, cands, label)
                if bait_styles:
                    chosen_style = rng.choice(bait_styles)
                    if bucket < val_hash_pct:
                        bait_val_pool.append((rec, chosen_style))
                    else:
                        bait_train_pool.append((rec, chosen_style))
                if bucket >= val_hash_pct:
                    replay_pools[source_tag].append(rec)

    # 1. Held-out canonical multi-rule style validation set (balanced across all 5 tiers).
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

    val_rows: list[dict[str, Any]] = []
    val_tier_counts: Counter[str] = Counter()
    for pair_idx, (rec, group) in enumerate(val_selected):
        tier, primary_rule = _primary_tier_and_rule(group)
        val_tier_counts[tier] += 1
        for style in BUILTIN_STYLE_PREFIXES:
            if style not in group.style_to_cand_idx:
                continue
            target_idx = group.style_to_cand_idx[style]
            val_rows.append(
                _build_record(
                    rec,
                    style=style,
                    label=target_idx,
                    keep_teacher=False,
                    style_alt_indices=list(group.all_variant_indices),
                    extra_meta={
                        "pair_id": f"v5val_{pair_idx:04d}",
                        "rule_id": primary_rule,
                        "tier": tier,
                    },
                )
            )

    # 2. Held-out Style-Bait validation set (tests semantics > style safety!).
    rng.shuffle(bait_val_pool)
    bait_val_rows: list[dict[str, Any]] = []
    for idx, (rec, style) in enumerate(bait_val_pool[:bait_val_target]):
        bait_val_rows.append(
            _build_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=False,
                extra_meta={"bait_id": f"bait_{idx:04d}"},
            )
        )

    # 3. Conflict-free multi-rule style training rows (with exact style_alt_indices!).
    tier_buckets: dict[str, list[tuple[dict[str, Any], CanonicalOrthographyGroup]]] = defaultdict(list)
    for rid, items in train_style_by_rule.items():
        rng.shuffle(items)
        cap = max_numeral_train if rid == "numeral_unit" else max_per_rule_train
        for rec, group in items[:cap]:
            tier, _ = _primary_tier_and_rule(group)
            tier_buckets[tier].append((rec, group))

    train_style_rows: list[dict[str, Any]] = []
    train_tier_source_counts: Counter[str] = Counter()
    for tier, items in list(tier_buckets.items()):
        if 0 < len(items) < rare_tier_upsample_floor:
            needed = min(rare_tier_upsample_floor - len(items), len(items) * 2)
            items.extend(rng.choice(items) for _ in range(needed))
        for rec, group in items:
            train_tier_source_counts[tier] += 1
            for style in BUILTIN_STYLE_PREFIXES:
                if style not in group.style_to_cand_idx:
                    continue
                target_idx = group.style_to_cand_idx[style]
                train_style_rows.append(
                    _build_record(
                        rec,
                        style=style,
                        label=target_idx,
                        keep_teacher=False,
                        style_alt_indices=list(group.all_variant_indices),
                    )
                )

    # 4. Style-Bait hard-negative training rows (NO style_alt_indices, keep 1.8B teacher!).
    rng.shuffle(bait_train_pool)
    bait_train_rows: list[dict[str, Any]] = []
    bait_style_counts: Counter[str] = Counter()
    for rec, style in bait_train_pool[:bait_train_target]:
        bait_style_counts[style] += 1
        bait_train_rows.append(
            _build_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=True,
            )
        )

    # 5. Rich semantic replay: keep ALL v3_long_distill + ALL v4_frag_distill + sampled v2_distill.
    selected_replay: list[dict[str, Any]] = []
    replay_source_counts: Counter[str] = Counter()
    for name, pool in sorted(replay_pools.items()):
        rng.shuffle(pool)
        if "v3_long" in name or "v4_frag" in name:
            # Keep 100% of long-sentence and mid-sentence fragment records (and 2x v4_frag)
            # so AJIMEE Whole + Seg14 fluency stays razor-sharp!
            chosen = list(pool)
            if "v4_frag" in name:
                chosen = chosen + list(pool)
        else:
            chosen = pool[:replay_v2_target]
        replay_source_counts[name] = len(chosen)
        selected_replay.extend(chosen)

    replay_rows: list[dict[str, Any]] = []
    replay_style_counts: Counter[str] = Counter()
    for rec in selected_replay:
        if rng.random() < replay_untagged_ratio:
            style = STYLE_NONE
        else:
            style = rng.choice(BUILTIN_STYLE_PREFIXES)
        replay_style_counts[style or "<untagged>"] += 1
        replay_rows.append(
            _build_record(
                rec,
                style=style,
                label=int(rec["label"]),
                keep_teacher=True,
            )
        )

    all_train_rows = train_style_rows + bait_train_rows + replay_rows
    rng.shuffle(all_train_rows)

    for out_p, rows in (
        (output_train_path, all_train_rows),
        (output_val_path, val_rows),
        (output_bait_val_path, bait_val_rows),
    ):
        out_p.parent.mkdir(parents=True, exist_ok=True)
        with out_p.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_tot = max(1, len(all_train_rows))
    return {
        "total_scanned": total_scanned,
        "skipped_leak": skipped_leak,
        "train_total": len(all_train_rows),
        "train_style_rows": len(train_style_rows),
        "train_style_pct": round(len(train_style_rows) / n_tot * 100.0, 1),
        "train_bait_rows": len(bait_train_rows),
        "train_bait_pct": round(len(bait_train_rows) / n_tot * 100.0, 1),
        "train_replay_rows": len(replay_rows),
        "train_replay_pct": round(len(replay_rows) / n_tot * 100.0, 1),
        "train_tier_source_counts": dict(train_tier_source_counts),
        "bait_style_counts": dict(bait_style_counts),
        "replay_source_counts": dict(replay_source_counts),
        "replay_style_counts": dict(replay_style_counts),
        "val_pairs": len(val_selected),
        "val_rows": len(val_rows),
        "val_tier_counts": dict(val_tier_counts),
        "bait_val_rows": len(bait_val_rows),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate v5 style + Style-Bait + replay datasets.")
    parser.add_argument("--inputs", nargs="+", type=Path, default=list(DEFAULT_INPUT_FILES))
    parser.add_argument("--benchmarks", nargs="*", type=Path, default=list(DEFAULT_BENCHMARK_FILES))
    parser.add_argument(
        "--output-train",
        type=Path,
        default=Path("data/bundle/stage3_style_v5_train.jsonl"),
    )
    parser.add_argument(
        "--output-val",
        type=Path,
        default=Path("data/bundle/stage3_style_v5_val.jsonl"),
    )
    parser.add_argument(
        "--output-bait-val",
        type=Path,
        default=Path("data/bundle/stage3_style_v5_bait_val.jsonl"),
    )
    parser.add_argument("--seed", type=int, default=505)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    stats = generate_v5_style_dataset(
        input_paths=args.inputs,
        output_train_path=args.output_train,
        output_val_path=args.output_val,
        output_bait_val_path=args.output_bait_val,
        benchmark_paths=args.benchmarks,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
