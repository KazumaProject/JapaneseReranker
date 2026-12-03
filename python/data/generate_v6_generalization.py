"""Generate v6 4-pillar generalization dataset for Japanese IME bidirectional reranking.

Addresses the 4 structural blind spots discovered in v5 across general Japanese prose
(strictly leak-filtered against AJIMEE, Anthy, Suite D, and any held-out benchmark):

  1. ``omission_homophone`` (~30%): Real Sumire dakuten/handakuten/sokuon/youon omission
     competitions (e.g. ``こうけい`` -> ``光景`` vs ``合計`` at +1900/omission cost) in BOTH
     rescue and clean-retention directions.
  2. ``counter_collocation`` (~30%): Automatically corpus-mined ambiguous readings with >=2
     distinct kanji/katakana surfaces (verbs & homophone nouns), Zipf-balanced across rare
     and common senses with balanced left-only / right-only / bidirectional contexts.
  3. ``right_only_focus`` (~20%): Dedicated ``left=""`` + ``right!=""`` (right-context-only)
     clause/word splits to eliminate v5's BOS-without-left blind spot.
  4. ``flick_typo_mixed`` (~20%): 12-key flick typo + clean mixed candidate pools:
     - 55% noisy typo rescue (``is_noisy=True``, true target at +1800..+3000 Viterbi penalty)
     - 45% clean anti-hijack guard (``is_noisy=False``, clean word beats higher-frequency
       1-edit flick neighbor, including zero-context katakana/kanji standalone words).
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from sudachipy import Dictionary, Tokenizer

from python.data.generate_fim import MAX_LEFT_CHARS, MAX_RIGHT_CHARS, LeakFilter
from python.data.generate_v3_long import (
    _BAD_SURFACE_RE,
    _KANJI_RE,
    _convert_batch_kotlin,
    _extract_leak_filter,
    _morphemes_to_reading,
)

LOGGER = logging.getLogger(__name__)

_KATAKANA_RE = re.compile(r"[\u30a1-\u30f6ー]")
_HIRAGANA_ONLY_RE = re.compile(r"^[\u3041-\u3096ー]+$")

# Exact Sumire OmissionSearch modifier stripping map (dakuten / handakuten / small kana).
_OMISSION_MAP: dict[str, str] = {
    "が": "か", "ぎ": "き", "ぐ": "く", "げ": "け", "ご": "こ",
    "ざ": "さ", "じ": "し", "ず": "す", "ぜ": "せ", "ぞ": "そ",
    "だ": "た", "ぢ": "ち", "づ": "つ", "で": "て", "ど": "と",
    "ば": "は", "び": "ひ", "ぶ": "ふ", "べ": "へ", "ぼ": "ほ",
    "ぱ": "は", "ぴ": "ひ", "ぷ": "ふ", "ぺ": "へ", "ぽ": "ほ",
    "ゔ": "う",
    "ぁ": "あ", "ぃ": "い", "ぅ": "う", "ぇ": "え", "ぉ": "お",
    "っ": "つ", "ゃ": "や", "ゅ": "ゆ", "ょ": "よ", "ゎ": "わ",
}

# Japanese 12-key flick groups (same-key flick direction slips).
_FLICK_GROUPS: tuple[str, ...] = (
    "あいうえお",
    "かきくけこ",
    "さしすせそ",
    "たちつてと",
    "なにぬねの",
    "はひふへほ",
    "まみむめも",
    "やゆよ",
    "らりるれろ",
    "わをんー",
)
_CHAR_TO_FLICK_NEIGHBORS: dict[str, tuple[str, ...]] = {}
for _grp in _FLICK_GROUPS:
    for _ch in _grp:
        _CHAR_TO_FLICK_NEIGHBORS[_ch] = tuple(c for c in _grp if c != _ch)

# High-frequency adjacent-key thumb tap slips on 12-key layout (3x4 grid neighbors).
_ADJACENT_KEY_SLIPS: dict[str, tuple[str, ...]] = {
    "あ": ("か", "た"), "い": ("き", "ち"), "う": ("く", "つ"), "え": ("け", "て"), "お": ("こ", "と"),
    "か": ("あ", "さ", "な"), "き": ("い", "し", "に"), "く": ("う", "す", "ぬ"), "け": ("え", "せ", "ね"), "こ": ("お", "そ", "の"),
    "さ": ("か", "は"), "し": ("き", "ひ"), "す": ("く", "ふ"), "せ": ("け", "へ"), "そ": ("こ", "ほ"),
    "た": ("あ", "な", "ま"), "ち": ("い", "に", "み"), "つ": ("う", "ぬ", "む"), "て": ("え", "ね", "め"), "と": ("お", "の", "も"),
    "な": ("か", "た", "は", "や"), "に": ("き", "ち", "ひ"), "ぬ": ("く", "つ", "ふ", "ゆ"), "ね": ("け", "て", "へ"), "の": ("こ", "と", "ほ", "よ"),
    "は": ("さ", "な", "ら"), "ひ": ("し", "に", "り"), "ふ": ("す", "ぬ", "る"), "へ": ("せ", "ね", "れ"), "ほ": ("そ", "の", "ろ"),
    "ま": ("た", "や"), "み": ("ち", "り"), "む": ("つ", "ゆ"), "め": ("て", "れ"), "も": ("と", "よ"),
    "ら": ("は", "や"), "り": ("ひ", "み"), "る": ("ふ", "ゆ"), "れ": ("へ", "め"), "ろ": ("ほ", "よ"),
}

DEFAULT_OMISSION_PENALTY = 1900.0
DEFAULT_FLICK_TYPO_PENALTY_RANGE = (1800.0, 3000.0)


def strip_kana_modifiers(reading: str) -> tuple[str, int]:
    """Strip dakuten, handakuten, sokuon, and small youon matching Sumire OmissionSearch."""
    out: list[str] = []
    omissions = 0
    for ch in reading:
        mapped = _OMISSION_MAP.get(ch)
        if mapped is not None:
            out.append(mapped)
            omissions += 1
        else:
            out.append(ch)
    return "".join(out), omissions


def generate_flick_typo_reading(
    reading: str,
    rng: random.Random,
    *,
    num_edits: int = 1,
) -> tuple[str, int] | None:
    """Apply ``num_edits`` realistic 12-key flick-direction or adjacent-key slips to ``reading``."""
    chars = list(reading)
    if len(chars) < 2:
        return None

    candidate_positions: list[int] = []
    for idx, ch in enumerate(chars):
        base = _OMISSION_MAP.get(ch, ch)
        if base in _CHAR_TO_FLICK_NEIGHBORS or base in _ADJACENT_KEY_SLIPS:
            candidate_positions.append(idx)
    if not candidate_positions:
        return None

    k = min(max(1, num_edits), len(candidate_positions))
    chosen_positions = rng.sample(candidate_positions, k)
    edits_done = 0
    for pos in chosen_positions:
        orig = chars[pos]
        base = _OMISSION_MAP.get(orig, orig)
        flick_opts = _CHAR_TO_FLICK_NEIGHBORS.get(base, ())
        adj_opts = _ADJACENT_KEY_SLIPS.get(base, ())
        # 65% same-key flick slip (e.g. な<->ぬ, ぐ<->ご), 35% adjacent-row tap slip (e.g. へ<->せ).
        if flick_opts and (not adj_opts or rng.random() < 0.65):
            repl = rng.choice(flick_opts)
        elif adj_opts:
            repl = rng.choice(adj_opts)
        else:
            continue
        if repl != orig:
            chars[pos] = repl
            edits_done += 1

    mutated = "".join(chars)
    if edits_done == 0 or mutated == reading:
        return None
    return mutated, edits_done


def merge_production_pool(
    base_cands: Sequence[str],
    base_costs: Sequence[float],
    extra_cands: Sequence[str],
    extra_costs: Sequence[float],
    *,
    extra_penalty: float,
    target: str,
    max_k: int = 10,
) -> tuple[list[str], list[float], int] | None:
    """Merge base & extra (omission/typo) candidate pools with realistic Viterbi cost offsets.

    Returns ``(candidates, viterbi_scores, label)`` where ``viterbi_scores = -cost`` (higher is
    better, matching Stage 2 convention), or ``None`` if ``target`` is missing or pool < 2.
    """
    best_cost_by_surface: dict[str, float] = {}
    for cand, cost in zip(base_cands, base_costs, strict=False):
        s = str(cand)
        if not s:
            continue
        c_val = float(cost)
        prev = best_cost_by_surface.get(s)
        if prev is None or c_val < prev:
            best_cost_by_surface[s] = c_val

    for cand, cost in zip(extra_cands, extra_costs, strict=False):
        s = str(cand)
        if not s:
            continue
        c_val = float(cost) + float(extra_penalty)
        prev = best_cost_by_surface.get(s)
        if prev is None or c_val < prev:
            best_cost_by_surface[s] = c_val

    if target not in best_cost_by_surface or len(best_cost_by_surface) < 2:
        return None

    ordered = sorted(best_cost_by_surface.items(), key=lambda kv: (kv[1], kv[0]))
    top = ordered[:max_k]
    if all(surf != target for surf, _ in top):
        # Guarantee gold target stays inside max_k pool by replacing the worst slot.
        top = top[: max_k - 1] + [(target, best_cost_by_surface[target])]
        top.sort(key=lambda kv: (kv[1], kv[0]))

    cands_out = [surf for surf, _ in top]
    vit_out = [-cost for _, cost in top]
    label = cands_out.index(target)
    return cands_out, vit_out, label


def build_v6_leak_filter(
    benchmark_paths: Sequence[Path],
    extra_exclude_paths: Sequence[Path] = (),
) -> LeakFilter:
    """Build a strict LeakFilter covering AJIMEE, Anthy, Suite D, and any extra held-out files."""
    existing_benchmarks = [Path(p) for p in benchmark_paths if Path(p).is_file()]
    lf = _extract_leak_filter(existing_benchmarks)

    extra_texts: list[str] = []
    for raw_p in extra_exclude_paths:
        p = Path(raw_p)
        if not p.is_file():
            continue
        if p.suffix == ".jsonl":
            with p.open("r", encoding="utf-8") as fh:
                for line in fh:
                    s = line.strip()
                    if not s:
                        continue
                    try:
                        rec = json.loads(s)
                    except json.JSONDecodeError:
                        continue
                    for key in ("target", "expected", "gold", "sentence", "text"):
                        v = rec.get(key)
                        if isinstance(v, str) and v:
                            extra_texts.append(v)
                    left = str(rec.get("left", rec.get("left_context", rec.get("leftContext", ""))))
                    right = str(rec.get("right", rec.get("right_context", rec.get("rightContext", ""))))
                    tgt = str(rec.get("target", rec.get("expected", "")))
                    if not tgt:
                        for list_key in ("expected_surfaces", "acceptable_surfaces", "acceptable_answers"):
                            vals = rec.get(list_key)
                            if isinstance(vals, list) and vals:
                                tgt = str(vals[0])
                                for item_s in vals:
                                    if isinstance(item_s, str) and item_s:
                                        extra_texts.append(f"{left}{item_s}{right}")
                                break
                    if left or right or tgt:
                        extra_texts.append(f"{left}{tgt}{right}")
        else:
            for line in p.read_text(encoding="utf-8").splitlines():
                s = line.strip()
                if s:
                    extra_texts.append(s)

    if extra_texts:
        lf.add_texts(extra_texts)
        LOGGER.info(
            "LeakFilter augmented with %d extra held-out texts (total shingles=%d).",
            len(extra_texts),
            lf.num_shingles,
        )
    return lf


def _has_kanji_or_katakana(text: str) -> bool:
    return bool(_KANJI_RE.search(text) or _KATAKANA_RE.search(text))


def _choose_context_slice(
    full_left: str,
    full_right: str,
    mode: str,
) -> tuple[str, str]:
    if mode == "right_only":
        return "", full_right[:MAX_RIGHT_CHARS]
    if mode == "left_only":
        return full_left[-MAX_LEFT_CHARS:], ""
    if mode == "zero_ctx":
        return "", ""
    return full_left[-MAX_LEFT_CHARS:], full_right[:MAX_RIGHT_CHARS]


def _extract_candidate_spans_from_corpus(
    corpus_path: Path,
    leak_filter: LeakFilter,
    *,
    max_lines_scan: int = 250_000,
    seed: int = 606,
) -> dict[str, list[dict[str, Any]]]:
    """Scan Japanese prose corpus once and collect candidate spans for all 4 v6 pillars."""
    rng = random.Random(seed)
    tokenizer = Dictionary().create()
    mode_c = Tokenizer.SplitMode.C

    LOGGER.info("Scanning %s (up to %d lines) for v6 4-pillar spans...", corpus_path, max_lines_scan)
    clean_lines: list[str] = []
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            s = line.strip()
            if not (12 <= len(s) <= 130):
                continue
            if _BAD_SURFACE_RE.search(s) or not _has_kanji_or_katakana(s):
                continue
            clean_lines.append(s)
            if len(clean_lines) >= max_lines_scan * 2:
                break

    rng.shuffle(clean_lines)
    clean_lines = clean_lines[:max_lines_scan]
    LOGGER.info("Tokenizing %d clean Japanese sentences with Sudachi...", len(clean_lines))

    # Collect raw spans per reading for Pillar 2 (counter-collocation homophone mining)
    # and direct pools for Pillars 1, 3, and 4.
    homophone_occurrences: dict[str, dict[str, list[dict[str, str]]]] = defaultdict(
        lambda: defaultdict(list)
    )
    omission_items: list[dict[str, Any]] = []
    right_only_items: list[dict[str, Any]] = []
    flick_typo_items: list[dict[str, Any]] = []
    standalone_clean_items: list[dict[str, Any]] = []

    t0 = time.perf_counter()
    for line_idx, sent in enumerate(clean_lines):
        if leak_filter.is_leaked(sent):
            continue
        morphemes = list(tokenizer.tokenize(sent, mode_c))
        n_m = len(morphemes)
        if n_m < 4:
            continue

        # Extract 1–3 content spans per sentence (words, verbs, short phrases).
        num_picks = min(3, max(1, n_m // 4))
        for _ in range(num_picks):
            start = rng.randrange(0, n_m)
            span_len = rng.choices([1, 2, 3], weights=[0.55, 0.30, 0.15], k=1)[0]
            end = min(n_m, start + span_len)
            span = morphemes[start:end]
            target = "".join(m.surface() for m in span)
            if not (2 <= len(target) <= 14) or not _has_kanji_or_katakana(target):
                continue

            # Prefer content-bearing head morphemes (nouns, verbs, adjectives, katakana).
            pos0 = span[0].part_of_speech()[0]
            if pos0 not in ("名詞", "動詞", "形容詞", "形状詞", "副詞"):
                continue

            reading = _morphemes_to_reading(span)
            if reading is None or not _HIRAGANA_ONLY_RE.match(reading):
                continue
            if not (2 <= len(reading) <= 16):
                continue

            full_left = "".join(m.surface() for m in morphemes[:start])
            full_right = "".join(m.surface() for m in morphemes[end:])

            # Pillar 2 index: single/two-morpheme readings with length 2..8 for homophone mining.
            if 2 <= len(reading) <= 8 and (full_left or full_right):
                occ_list = homophone_occurrences[reading][target]
                if len(occ_list) < 25:
                    occ_list.append(
                        {
                            "left": full_left[-MAX_LEFT_CHARS:],
                            "right": full_right[:MAX_RIGHT_CHARS],
                            "reading": reading,
                            "target": target,
                        }
                    )

            # Pillar 1: Omission-homophone spans (readings with 1..3 dakuten/handakuten/sokuon/youon).
            stripped, n_omit = strip_kana_modifiers(reading)
            if 1 <= n_omit <= 3 and stripped != reading and (full_left or full_right):
                if len(omission_items) < 40_000:
                    ctx_choices = []
                    if full_right:
                        ctx_choices.append(("right_only", 0.35))
                    if full_left:
                        ctx_choices.append(("left_only", 0.35))
                    if full_left and full_right:
                        ctx_choices.append(("bi", 0.30))
                    if ctx_choices:
                        modes, weights = zip(*ctx_choices, strict=True)
                        chosen_mode = rng.choices(modes, weights=weights, k=1)[0]
                        lc, rc = _choose_context_slice(full_left, full_right, chosen_mode)
                        omission_items.append(
                            {
                                "left": lc,
                                "right": rc,
                                "clean_reading": reading,
                                "omitted_reading": stripped,
                                "num_omissions": n_omit,
                                "target": target,
                                "ctx_mode": chosen_mode,
                            }
                        )

            # Pillar 3: Dedicated right-context-only spans (left="", right>=2 chars).
            if len(full_right) >= 2 and 2 <= len(reading) <= 10 and len(right_only_items) < 35_000:
                right_only_items.append(
                    {
                        "left": "",
                        "right": full_right[:MAX_RIGHT_CHARS],
                        "reading": reading,
                        "omitted_reading": stripped if (1 <= n_omit <= 2 and stripped != reading) else "",
                        "num_omissions": n_omit,
                        "target": target,
                    }
                )

            # Pillar 4: Realistic 12-key flick typo + clean anti-hijack spans.
            if 3 <= len(reading) <= 12 and len(flick_typo_items) < 35_000:
                n_edits = 1 if (len(reading) <= 6 or rng.random() < 0.78) else 2
                typo_res = generate_flick_typo_reading(reading, rng, num_edits=n_edits)
                if typo_res is not None:
                    noisy_reading, actual_edits = typo_res
                    # Pick context mode (including 15% zero-context for standalone protection).
                    u = rng.random()
                    if u < 0.15 or (not full_left and not full_right):
                        ctx_mode = "zero_ctx"
                    elif u < 0.40 and full_right:
                        ctx_mode = "right_only"
                    elif u < 0.75 and full_left:
                        ctx_mode = "left_only"
                    elif full_left and full_right:
                        ctx_mode = "bi"
                    else:
                        ctx_mode = "left_only" if full_left else "right_only"
                    lc, rc = _choose_context_slice(full_left, full_right, ctx_mode)
                    flick_typo_items.append(
                        {
                            "left": lc,
                            "right": rc,
                            "clean_reading": reading,
                            "noisy_reading": noisy_reading,
                            "num_edits": actual_edits,
                            "target": target,
                            "ctx_mode": ctx_mode,
                        }
                    )

            # Zero-context standalone katakana & common noun protection pool.
            if (
                span_len == 1
                and 3 <= len(reading) <= 10
                and (_KATAKANA_RE.search(target) or len(target) >= 2)
                and len(standalone_clean_items) < 12_000
            ):
                typo_res = generate_flick_typo_reading(reading, rng, num_edits=1)
                if typo_res is not None:
                    standalone_clean_items.append(
                        {
                            "left": "",
                            "right": "",
                            "clean_reading": reading,
                            "noisy_reading": typo_res[0],
                            "num_edits": 1,
                            "target": target,
                            "ctx_mode": "zero_ctx",
                        }
                    )

        if (line_idx + 1) % 50_000 == 0:
            LOGGER.info(
                "Scanned %d/%d lines (%.1fs) | omit=%d right=%d typo=%d homophone_keys=%d",
                line_idx + 1,
                len(clean_lines),
                time.perf_counter() - t0,
                len(omission_items),
                len(right_only_items),
                len(flick_typo_items),
                len(homophone_occurrences),
            )

    # Mine balanced counter-collocation spans: readings with >= 2 distinct surfaces.
    counter_collocation_items: list[dict[str, Any]] = []
    ambiguous_readings = [
        (reading, surf_map)
        for reading, surf_map in homophone_occurrences.items()
        if len(surf_map) >= 2
    ]
    rng.shuffle(ambiguous_readings)

    for reading, surf_map in ambiguous_readings:
        # Cap each surface to at most 4 examples per reading so rare senses equal common ones!
        surfaces = list(surf_map.keys())
        rng.shuffle(surfaces)
        per_surface_cap = 4
        for surf in surfaces:
            occs = list(surf_map[surf])
            rng.shuffle(occs)
            competing = [s for s in surfaces if s != surf]
            for occ in occs[:per_surface_cap]:
                # Balance left_only / right_only / bidirectional explicitly.
                has_l = bool(occ["left"])
                has_r = bool(occ["right"])
                if has_l and has_r:
                    ctx_mode = rng.choices(["left_only", "right_only", "bi"], weights=[0.40, 0.30, 0.30], k=1)[0]
                elif has_l:
                    ctx_mode = "left_only"
                elif has_r:
                    ctx_mode = "right_only"
                else:
                    continue
                lc, rc = _choose_context_slice(occ["left"], occ["right"], ctx_mode)
                counter_collocation_items.append(
                    {
                        "left": lc,
                        "right": rc,
                        "reading": reading,
                        "target": surf,
                        "competing_surfaces": competing[:4],
                        "ctx_mode": ctx_mode,
                    }
                )
        if len(counter_collocation_items) >= 45_000:
            break

    LOGGER.info(
        "Corpus extraction complete in %.1fs: omit=%d, counter_colloc=%d (%d ambiguous readings), "
        "right_only=%d, flick_typo=%d, standalone=%d",
        time.perf_counter() - t0,
        len(omission_items),
        len(counter_collocation_items),
        len(ambiguous_readings),
        len(right_only_items),
        len(flick_typo_items),
        len(standalone_clean_items),
    )
    return {
        "omission": omission_items,
        "counter_collocation": counter_collocation_items,
        "right_only": right_only_items,
        "flick_typo": flick_typo_items,
        "standalone": standalone_clean_items,
    }


def generate_v6_generalization_dataset(
    corpus_path: Path,
    benchmark_paths: Sequence[Path],
    output_path: Path,
    *,
    extra_exclude_paths: Sequence[Path] = (),
    target_examples: int = 45_000,
    max_lines_scan: int = 250_000,
    top_k: int = 10,
    threads: int = 8,
    seed: int = 606,
    converter_fn: Callable[[list[str], int, int], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    """Generate the leak-filtered v6 4-pillar generalization Stage 2 JSONL dataset."""
    rng = random.Random(seed)
    leak_filter = build_v6_leak_filter(benchmark_paths, extra_exclude_paths)
    extracted = _extract_candidate_spans_from_corpus(
        corpus_path,
        leak_filter,
        max_lines_scan=max_lines_scan,
        seed=seed,
    )

    # Target per-pillar budgets (30% omission, 30% counter_collocation, 20% right_only, 20% flick_typo).
    budget_omit = int(target_examples * 0.30)
    budget_colloc = int(target_examples * 0.30)
    budget_right = int(target_examples * 0.20)
    budget_typo = target_examples - budget_omit - budget_colloc - budget_right

    # Oversample before Kotlin conversion to absorb oracle misses cleanly.
    omit_pool = extracted["omission"][: int(budget_omit * 2.2)]
    colloc_pool = extracted["counter_collocation"][: int(budget_colloc * 2.2)]
    right_pool = extracted["right_only"][: int(budget_right * 2.2)]
    typo_pool = extracted["flick_typo"][: int(budget_typo * 1.8)]
    standalone_pool = extracted["standalone"][: int(budget_typo * 0.8)]

    # Collect ALL unique readings needed across all 4 pillars for ONE fast parallel batch call.
    readings_set: set[str] = set()
    for it in omit_pool:
        readings_set.add(it["clean_reading"])
        readings_set.add(it["omitted_reading"])
    for it in colloc_pool:
        readings_set.add(it["reading"])
    for it in right_pool:
        readings_set.add(it["reading"])
        if it["omitted_reading"]:
            readings_set.add(it["omitted_reading"])
    for it in typo_pool:
        readings_set.add(it["clean_reading"])
        readings_set.add(it["noisy_reading"])
    for it in standalone_pool:
        readings_set.add(it["clean_reading"])
        readings_set.add(it["noisy_reading"])

    unique_readings = sorted(readings_set)
    LOGGER.info("Batch converting %d unique readings via KotlinBatchConverter...", len(unique_readings))
    if converter_fn is not None:
        converted = converter_fn(unique_readings, top_k, threads)
    else:
        converted = _convert_batch_kotlin(unique_readings, top_k=top_k, threads=threads)

    def _get_conv(r: str) -> tuple[list[str], list[float]] | None:
        rec = converted.get(r)
        if not rec:
            return None
        cands = [str(c) for c in rec.get("candidates", [])[:top_k]]
        costs = [float(x) for x in rec.get("costs", [])[: len(cands)]]
        if len(cands) < 1 or len(costs) != len(cands):
            return None
        return cands, costs

    # ------------------------------------------------------------------
    # Pillar 1: Omission-homophone pools (rescue + clean anti-overcorrection)
    # ------------------------------------------------------------------
    omit_records: list[dict[str, Any]] = []
    for it in omit_pool:
        clean_conv = _get_conv(it["clean_reading"])
        omit_conv = _get_conv(it["omitted_reading"])
        if clean_conv is None or omit_conv is None:
            continue
        c_cands, c_costs = clean_conv
        o_cands, o_costs = omit_conv
        target = it["target"]
        if target not in c_cands:
            continue
        penalty = DEFAULT_OMISSION_PENALTY * float(it["num_omissions"])
        merged = merge_production_pool(
            base_cands=o_cands,
            base_costs=o_costs,
            extra_cands=c_cands,
            extra_costs=c_costs,
            extra_penalty=penalty,
            target=target,
            max_k=top_k,
        )
        if merged is None:
            continue
        cands, vit_scores, label = merged
        omit_records.append(
            {
                "left": it["left"],
                "right": it["right"],
                "reading": it["omitted_reading"],
                "target": target,
                "candidates": cands,
                "viterbi_scores": vit_scores,
                "label": label,
                "pillar": "omission_homophone",
                "ctx_mode": it["ctx_mode"],
                "is_noisy": False,
            }
        )

    # ------------------------------------------------------------------
    # Pillar 2: Balanced counter-collocation homophone disambiguation
    # ------------------------------------------------------------------
    colloc_records: list[dict[str, Any]] = []
    for it in colloc_pool:
        conv = _get_conv(it["reading"])
        if conv is None:
            continue
        cands, costs = conv
        target = it["target"]
        if target not in cands or len(cands) < 2:
            continue
        # Ensure at least one genuine semantic competitor (kanji/katakana) is in the pool.
        if not any(c != target and _has_kanji_or_katakana(c) for c in cands):
            continue
        colloc_records.append(
            {
                "left": it["left"],
                "right": it["right"],
                "reading": it["reading"],
                "target": target,
                "candidates": cands,
                "viterbi_scores": [-c for c in costs],
                "label": cands.index(target),
                "pillar": "counter_collocation",
                "ctx_mode": it["ctx_mode"],
                "is_noisy": False,
            }
        )

    # ------------------------------------------------------------------
    # Pillar 3: Dedicated right-context-only (left="", right!="")
    # ------------------------------------------------------------------
    right_records: list[dict[str, Any]] = []
    for it in right_pool:
        conv = _get_conv(it["reading"])
        if conv is None:
            continue
        cands, costs = conv
        target = it["target"]
        if target not in cands:
            continue
        # For ~40% of modifier-bearing right-only items, also inject omission competitors.
        if it["omitted_reading"] and rng.random() < 0.40:
            o_conv = _get_conv(it["omitted_reading"])
            if o_conv is not None:
                merged = merge_production_pool(
                    base_cands=o_conv[0],
                    base_costs=o_conv[1],
                    extra_cands=cands,
                    extra_costs=costs,
                    extra_penalty=DEFAULT_OMISSION_PENALTY * float(it["num_omissions"]),
                    target=target,
                    max_k=top_k,
                )
                if merged is not None:
                    m_cands, m_vit, m_label = merged
                    right_records.append(
                        {
                            "left": "",
                            "right": it["right"],
                            "reading": it["omitted_reading"],
                            "target": target,
                            "candidates": m_cands,
                            "viterbi_scores": m_vit,
                            "label": m_label,
                            "pillar": "right_only_focus",
                            "ctx_mode": "right_only",
                            "is_noisy": False,
                        }
                    )
                    continue
        if len(cands) < 2:
            continue
        right_records.append(
            {
                "left": "",
                "right": it["right"],
                "reading": it["reading"],
                "target": target,
                "candidates": cands,
                "viterbi_scores": [-c for c in costs],
                "label": cands.index(target),
                "pillar": "right_only_focus",
                "ctx_mode": "right_only",
                "is_noisy": False,
            }
        )

    # ------------------------------------------------------------------
    # Pillar 4: Flick typo rescue (55%, is_noisy=True) + Clean anti-hijack (45%, is_noisy=False)
    # ------------------------------------------------------------------
    typo_rescue_records: list[dict[str, Any]] = []
    clean_guard_records: list[dict[str, Any]] = []

    for it in typo_pool:
        clean_conv = _get_conv(it["clean_reading"])
        noisy_conv = _get_conv(it["noisy_reading"])
        if clean_conv is None or noisy_conv is None:
            continue
        c_cands, c_costs = clean_conv
        n_cands, n_costs = noisy_conv
        target = it["target"]
        if target not in c_cands:
            continue

        # Direction A: Noisy typo rescue (input = noisy_reading, gold = clean target at typo penalty).
        # Avoid unlearnable zero-context rescues where the noisy reading itself is already a valid
        # low-cost word (e.g. `かえろ` -> `帰ろ` with left=right="").
        if it["ctx_mode"] == "zero_ctx" and n_costs[0] < 7000.0:
            continue
        penalty = rng.uniform(*DEFAULT_FLICK_TYPO_PENALTY_RANGE) * float(it["num_edits"])
        merged_rescue = merge_production_pool(
            base_cands=n_cands,
            base_costs=n_costs,
            extra_cands=c_cands[:3],
            extra_costs=c_costs[:3],
            extra_penalty=penalty,
            target=target,
            max_k=top_k,
        )
        if merged_rescue is not None:
            m_cands, m_vit, m_label = merged_rescue
            # Ensure at least one distractor came from the noisy reading.
            if any(c != target for c in m_cands):
                typo_rescue_records.append(
                    {
                        "left": it["left"],
                        "right": it["right"],
                        "reading": it["noisy_reading"],
                        "target": target,
                        "candidates": m_cands,
                        "viterbi_scores": m_vit,
                        "label": m_label,
                        "pillar": "flick_typo_rescue",
                        "ctx_mode": it["ctx_mode"],
                        "is_noisy": True,
                    }
                )

    for it in standalone_pool + typo_pool:
        clean_conv = _get_conv(it["clean_reading"])
        noisy_conv = _get_conv(it["noisy_reading"])
        if clean_conv is None or noisy_conv is None:
            continue
        c_cands, c_costs = clean_conv
        n_cands, n_costs = noisy_conv
        target = it["target"]
        if target not in c_cands:
            continue
        # Direction B: Clean anti-hijack guard (input = clean_reading, distractors include 1-edit
        # flick neighbors at realistic +2200 penalty; gold MUST remain the clean word!).
        # For zero-context standalone guards, require target == clean top-1 so we never create
        # ambiguous zero-context homophone coin-flips (e.g. 分かれる vs 別れる with no context).
        if it["ctx_mode"] == "zero_ctx" and c_cands[0] != target:
            continue
        merged_guard = merge_production_pool(
            base_cands=c_cands,
            base_costs=c_costs,
            extra_cands=n_cands[:3],
            extra_costs=n_costs[:3],
            extra_penalty=2200.0,
            target=target,
            max_k=top_k,
        )
        if merged_guard is not None:
            m_cands, m_vit, m_label = merged_guard
            clean_guard_records.append(
                {
                    "left": it["left"],
                    "right": it["right"],
                    "reading": it["clean_reading"],
                    "target": target,
                    "candidates": m_cands,
                    "viterbi_scores": m_vit,
                    "label": m_label,
                    "pillar": "flick_clean_guard",
                    "ctx_mode": it["ctx_mode"],
                    "is_noisy": False,
                }
            )

    def _select_hard_balanced(
        pool: list[dict[str, Any]],
        cap: int,
        hard_share: float = 0.65,
    ) -> list[dict[str, Any]]:
        if len(pool) <= cap:
            out = list(pool)
            rng.shuffle(out)
            return out
        hard = [r for r in pool if int(r["label"]) > 0]
        easy = [r for r in pool if int(r["label"]) == 0]
        rng.shuffle(hard)
        rng.shuffle(easy)
        n_hard = min(len(hard), int(cap * hard_share))
        n_easy = min(len(easy), cap - n_hard)
        chosen = hard[:n_hard] + easy[:n_easy]
        if len(chosen) < cap:
            extra_hard = hard[n_hard : n_hard + (cap - len(chosen))]
            chosen.extend(extra_hard)
        rng.shuffle(chosen)
        return chosen

    selected_omit = _select_hard_balanced(omit_records, budget_omit, hard_share=0.75)
    selected_colloc = _select_hard_balanced(colloc_records, budget_colloc, hard_share=0.65)
    selected_right = _select_hard_balanced(right_records, budget_right, hard_share=0.65)
    budget_rescue = int(budget_typo * 0.55)
    budget_guard = budget_typo - budget_rescue
    selected_rescue = _select_hard_balanced(typo_rescue_records, budget_rescue, hard_share=0.80)
    selected_guard = _select_hard_balanced(clean_guard_records, budget_guard, hard_share=0.35)

    final_records = (
        selected_omit + selected_colloc + selected_right + selected_rescue + selected_guard
    )
    rng.shuffle(final_records)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        for rec in final_records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    pillar_counts = Counter(str(r["pillar"]) for r in final_records)
    ctx_counts = Counter(str(r["ctx_mode"]) for r in final_records)
    hard_count = sum(1 for r in final_records if int(r["label"]) > 0)
    noisy_count = sum(1 for r in final_records if bool(r.get("is_noisy", False)))

    return {
        "output_path": str(output_path),
        "unique_readings_converted": len(unique_readings),
        "final_examples": len(final_records),
        "hard_ratio": round(hard_count / max(1, len(final_records)), 4),
        "noisy_ratio": round(noisy_count / max(1, len(final_records)), 4),
        "pillar_counts": dict(pillar_counts),
        "ctx_mode_counts": dict(ctx_counts),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate v6 4-pillar generalization Stage 2 dataset."
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("data/bundle/stage1_lm_corpus_v5.txt"),
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        nargs="+",
        default=[Path("benchmarks/ajimee.jsonl"), Path("benchmarks/anthy.jsonl")],
    )
    parser.add_argument(
        "--extra-exclude",
        type=Path,
        nargs="*",
        default=[],
        help="Additional held-out JSONL/text files (e.g. Suite D) to strictly exclude via LeakFilter.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/bundle/stage2_nbest_v6_gen.jsonl"),
    )
    parser.add_argument("--target-examples", type=int, default=45_000)
    parser.add_argument("--max-lines-scan", type=int, default=250_000)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--seed", type=int, default=606)
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = _parse_args()
    stats = generate_v6_generalization_dataset(
        corpus_path=args.corpus,
        benchmark_paths=args.benchmarks,
        extra_exclude_paths=args.extra_exclude,
        output_path=args.output,
        target_examples=args.target_examples,
        max_lines_scan=args.max_lines_scan,
        top_k=args.top_k,
        threads=args.threads,
        seed=args.seed,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
