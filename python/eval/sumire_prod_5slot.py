"""Exact Python port of Sumire production 5-slot pool selection, fusion, and promotion guards.

Mirrors Sumire's Android Kotlin production classes (clean Layer-A exact-reading conversion path,
default ``style="standard"``):
  - ``JointCandidatePoolBuilder.kt``:
      * ``orthographySkeleton()`` (16 orthography equivalences + 9 trailing tense suffixes)
      * 2-pass diverse admission into ``maxPoolSize = 5`` slots (Pass 1: max 1 per skeleton;
        Pass 2: overflow fill from deferred variants up to 5)
  - ``JointCandidateFusion.kt``:
      * ``hasEffectiveExternalContext(left, right)`` (29 weak left boundary delimiters)
      * Clean log-linear fusion: ``wLm=1.0``, ``betaVitCleanWithContext=0.35``,
        ``betaVitCleanSentence=0.40``, ``highViterbiExtraBetaClean=0.80`` above ``1.80`` units
      * Clean promotion hysteresis guards:
          - zero-context clean gate: ``margin >= 1.25`` AND ``rawLmDelta >= 1.80``
          - with-context clean gate: ``margin >= 0.75``
          - short literal hiragana incumbent (1..3 chars, no right ctx): ``margin >= 0.95`` AND ``rawLmDelta >= 1.15``
          - standard long hiragana incumbent (>=4 chars, no right ctx, kanji challenger):
            ``margin >= 3.50`` AND ``rawLmDelta >= 4.20`` (+ ``blockedStandardKanjiVariant`` skip)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

# Exact 16 pairs from JointCandidatePoolBuilder.ORTHOGRAPHY_EQUIVALENCES
ORTHOGRAPHY_EQUIVALENCES: tuple[tuple[str, str], ...] = (
    ("良く", "よく"),
    ("良い", "いい"),
    ("友だち", "友達"),
    ("ともだち", "友達"),
    ("越え", "超え"),
    ("下さい", "ください"),
    ("出来る", "できる"),
    ("分かる", "わかる"),
    ("行く", "いく"),
    ("行か", "いか"),
    ("見る", "みる"),
    ("見ら", "みら"),
    ("来る", "くる"),
    ("言う", "いう"),
    ("事", "こと"),
    ("為", "ため"),
)

# Exact 9 suffixes from JointCandidatePoolBuilder.TRAILING_TENSE_SUFFIXES
TRAILING_TENSE_SUFFIXES: tuple[str, ...] = (
    "ていません",
    "ていました",
    "ています",
    "ませんでした",
    "ました",
    "ません",
    "ます",
    "でした",
    "です",
)

# Exact 29 chars from JointCandidateFusion.WEAK_LEFT_BOUNDARY_CHARS
WEAK_LEFT_BOUNDARY_CHARS: frozenset[str] = frozenset(
    {
        "。", "、", "．", "，", ".", ",", "！", "!", "？", "?",
        "：", ":", "；", ";", "・", "…",
        "「", "『", "（", "(", "[", "［", "【", "<", "＜", "{", "｛",
        '"', "“", "”", "'",
    }
)

SHORT_KANA_GUARD_MAX_LENGTH = 3
_NUMERAL_RE = re.compile(r"[0-9０-９一二三四五六七八九十百千万億兆]")


@dataclass(frozen=True)
class SumireProdFusionConfig:
    """Exact defaults from ``JointCandidateFusion.Config``."""

    max_pool_size: int = 5
    w_lm: float = 1.00
    beta_vit_clean_sentence: float = 0.40
    beta_vit_clean_with_context: float = 0.35
    high_viterbi_delta_threshold_units: float = 1.80
    high_viterbi_extra_beta_clean: float = 0.80
    min_promotion_margin_nats: float = 0.50
    with_context_clean_promotion_margin_nats: float = 0.75
    clean_promotion_margin_nats: float = 1.25
    clean_min_lm_advantage_nats: float = 1.80
    orthography_promotion_margin_nats: float = 0.80
    short_literal_hiragana_promotion_margin_nats: float = 0.95
    short_literal_hiragana_min_lm_advantage_nats: float = 1.15
    standard_hiragana_incumbent_promotion_margin_nats: float = 3.50
    standard_hiragana_incumbent_min_lm_advantage_nats: float = 4.20


def orthography_skeleton(surface: str) -> str:
    """Mirror ``JointCandidatePoolBuilder.orthographySkeleton``."""
    if len(surface) <= 2:
        return surface
    norm = surface
    for src, dst in ORTHOGRAPHY_EQUIVALENCES:
        if src in norm:
            norm = norm.replace(src, dst)
    for suffix in TRAILING_TENSE_SUFFIXES:
        if len(norm) > len(suffix) + 1 and norm.endswith(suffix):
            norm = norm[: len(norm) - len(suffix)] + "§"
            break
    return norm


def select_sumire_prod_5slot_indices(
    candidates: list[str],
    max_pool_size: int = 5,
) -> list[int]:
    """Mirror ``JointCandidatePoolBuilder.buildPool`` 2-pass diverse admission into ``max_pool_size`` slots.

    Pass 1 admits up to 1 candidate per ``orthography_skeleton`` in Layer-A rank order, deferring
    orthography/tense duplicates so distinct homophones further down the N-best list enter the 5 slots.
    Pass 2 backfills remaining slots up to ``max_pool_size`` from deferred unique surfaces.
    """
    if max_pool_size <= 0 or not candidates:
        return []
    admitted: list[int] = []
    seen_surfaces: set[str] = set()
    seen_skeletons: set[str] = set()
    deferred: list[int] = []

    for idx, raw_surf in enumerate(candidates):
        surf = str(raw_surf)
        if not surf.strip() or surf in seen_surfaces:
            continue
        if len(admitted) >= max_pool_size:
            break
        skel = orthography_skeleton(surf)
        if skel in seen_skeletons:
            deferred.append(idx)
            continue
        seen_surfaces.add(surf)
        seen_skeletons.add(skel)
        admitted.append(idx)

    if len(admitted) < max_pool_size:
        for idx in deferred:
            if len(admitted) >= max_pool_size:
                break
            surf = str(candidates[idx])
            if surf in seen_surfaces:
                continue
            seen_surfaces.add(surf)
            admitted.append(idx)
    return admitted


def has_effective_external_context(left_context: str, right_context: str) -> bool:
    """Mirror ``JointCandidateFusion.hasEffectiveExternalContext``."""
    if right_context.strip():
        return True
    if not left_context.strip():
        return False
    last_ch = left_context[-1]
    if last_ch.isspace():
        return False
    return last_ch not in WEAK_LEFT_BOUNDARY_CHARS


def is_all_hiragana(text: str) -> bool:
    return bool(text) and all(("\u3041" <= ch <= "\u3096") or ch == "ー" for ch in text)


def contains_kanji(text: str) -> bool:
    return any(("\u4E00" <= ch <= "\u9FFF") or ch == "々" for ch in text)


def _is_likely_numeral_orthography_pair(surface_a: str, surface_b: str) -> bool:
    """Lightweight check for Arabic-vs-Kanji numeral pair (e.g. ``3週間`` vs ``三週間``)."""
    if surface_a == surface_b:
        return False
    has_ascii_a = any("0" <= c <= "9" or "０" <= c <= "９" for c in surface_a)
    has_ascii_b = any("0" <= c <= "9" or "０" <= c <= "９" for c in surface_b)
    if has_ascii_a == has_ascii_b:
        return False
    return bool(_NUMERAL_RE.search(surface_a) and _NUMERAL_RE.search(surface_b))


def _is_standard_long_hiragana_kanji_guard(
    challenger_surf: str,
    incumbent_surf: str,
    reading: str,
    has_right_context: bool,
) -> bool:
    if has_right_context:
        return False
    if _is_likely_numeral_orthography_pair(challenger_surf, incumbent_surf):
        return False
    return (
        len(reading) > SHORT_KANA_GUARD_MAX_LENGTH
        and incumbent_surf == reading
        and is_all_hiragana(incumbent_surf)
        and contains_kanji(challenger_surf)
    )


def sumire_prod_fuse_and_rank(
    *,
    reading: str,
    left_context: str,
    right_context: str,
    candidates: list[str],
    viterbi_costs: list[float],
    lm_scores: list[float],
    config: SumireProdFusionConfig = SumireProdFusionConfig(),
) -> dict[str, Any]:
    """Run Sumire production 5-slot selection + ``JointCandidateFusion`` + promotion guard.

    Returns dict with:
      - ``pool_indices``: selected original indices in Layer-A pool order (max 5)
      - ``ranked_indices``: original indices ordered by production Rank #1..#m
      - ``top1_index``: final production Rank #1 original index
      - ``promoted``: True iff Rank #1 differs from ``pool_indices[0]``
      - ``guard_blocked``: True iff top fused scorer beat incumbent but was held back by a promotion guard
    """
    pool_idxs = select_sumire_prod_5slot_indices(candidates, max_pool_size=config.max_pool_size)
    if not pool_idxs:
        return {"pool_indices": [], "ranked_indices": [], "top1_index": -1, "promoted": False, "guard_blocked": False}
    if len(pool_idxs) == 1:
        i0 = pool_idxs[0]
        return {"pool_indices": pool_idxs, "ranked_indices": [i0], "top1_index": i0, "promoted": False, "guard_blocked": False}

    has_right = bool(right_context.strip())
    has_ext = has_effective_external_context(left_context, right_context)
    beta_vit = config.beta_vit_clean_with_context if has_ext else config.beta_vit_clean_sentence
    min_vit = min(float(viterbi_costs[i]) for i in pool_idxs)

    scored: list[dict[str, Any]] = []
    for pool_pos, orig_idx in enumerate(pool_idxs):
        d_vit = max(0.0, float(viterbi_costs[orig_idx]) - min_vit) / 1000.0
        high_extra = (
            config.high_viterbi_extra_beta_clean * (d_vit - config.high_viterbi_delta_threshold_units)
            if d_vit > config.high_viterbi_delta_threshold_units
            else 0.0
        )
        lm = float(lm_scores[orig_idx])
        final_s = config.w_lm * lm - beta_vit * d_vit - high_extra
        scored.append(
            {
                "pool_pos": pool_pos,
                "orig_idx": orig_idx,
                "surface": str(candidates[orig_idx]),
                "lm": lm,
                "final": final_s,
            }
        )

    # Sort descending by finalScore (stable tie-break by original Layer-A pool_pos)
    ranked = sorted(scored, key=lambda x: (-x["final"], x["pool_pos"]))
    inc_orig = pool_idxs[0]
    inc_pos = next(pos for pos, item in enumerate(ranked) if item["orig_idx"] == inc_orig)

    guard_blocked = False
    if inc_pos > 0:
        inc = ranked[inc_pos]
        winner_pos: int | None = None
        blocked_std_kanji = False
        for cand_pos in range(inc_pos):
            ch = ranked[cand_pos]
            if blocked_std_kanji and not contains_kanji(ch["surface"]):
                continue
            raw_lm_delta = ch["lm"] - inc["lm"]
            is_num_pair = _is_likely_numeral_orthography_pair(ch["surface"], inc["surface"])
            apply_clean_gate = (not has_ext) and (not is_num_pair)
            is_short_hira = (
                (not has_right)
                and (not is_num_pair)
                and (1 <= len(reading) <= SHORT_KANA_GUARD_MAX_LENGTH)
                and (inc["surface"] == reading)
                and is_all_hiragana(inc["surface"])
            )
            is_long_hira = _is_standard_long_hiragana_kanji_guard(
                ch["surface"], inc["surface"], reading, has_right
            )

            eff_margin = config.orthography_promotion_margin_nats if is_num_pair else config.min_promotion_margin_nats
            if apply_clean_gate:
                eff_margin = max(eff_margin, config.clean_promotion_margin_nats)
            elif has_ext and not is_num_pair:
                eff_margin = max(eff_margin, config.with_context_clean_promotion_margin_nats)
            if is_short_hira:
                eff_margin = max(eff_margin, config.short_literal_hiragana_promotion_margin_nats)
            if is_long_hira:
                eff_margin = max(eff_margin, config.standard_hiragana_incumbent_promotion_margin_nats)

            failed_lm_floor = (
                (apply_clean_gate and raw_lm_delta < config.clean_min_lm_advantage_nats)
                or (is_short_hira and raw_lm_delta < config.short_literal_hiragana_min_lm_advantage_nats)
                or (is_long_hira and raw_lm_delta < config.standard_hiragana_incumbent_min_lm_advantage_nats)
            )
            passed = (not failed_lm_floor) and (ch["final"] >= inc["final"] + eff_margin)
            if passed:
                winner_pos = cand_pos
                break
            guard_blocked = True
            if is_long_hira:
                blocked_std_kanji = True

        if winner_pos is None:
            inc_item = ranked.pop(inc_pos)
            ranked.insert(0, inc_item)
        elif winner_pos > 0:
            win_item = ranked.pop(winner_pos)
            ranked.insert(0, win_item)

    ranked_indices = [item["orig_idx"] for item in ranked]
    return {
        "pool_indices": pool_idxs,
        "ranked_indices": ranked_indices,
        "top1_index": ranked_indices[0],
        "promoted": ranked_indices[0] != inc_orig,
        "guard_blocked": guard_blocked and (ranked_indices[0] == inc_orig),
    }


def evaluate_sumire_prod_5slot(
    rows: list[dict[str, Any]],
    lm_scores_list: list[list[float]],
    *,
    config: SumireProdFusionConfig = SumireProdFusionConfig(),
) -> dict[str, Any]:
    """Evaluate a model's raw LM scores under exact Sumire production 5-slot + fusion + promotion guard."""
    n = len(rows)
    gp = 0
    hits_vec: list[int] = []
    mrr_all = 0.0
    mrr_gp = 0.0
    promoted_cnt = 0
    blocked_cnt = 0

    for r, lm_scs in zip(rows, lm_scores_list, strict=True):
        cands = [str(c) for c in r["candidates"]]
        vits = [float(c) for c in r["viterbi_costs"]]
        res = sumire_prod_fuse_and_rank(
            reading=str(r.get("reading", "")),
            left_context=str(r.get("left", "")),
            right_context=str(r.get("right", "")),
            candidates=cands,
            viterbi_costs=vits,
            lm_scores=lm_scs,
            config=config,
        )
        pool_set = set(res["pool_indices"])
        if res["promoted"]:
            promoted_cnt += 1
        if res["guard_blocked"]:
            blocked_cnt += 1

        if "expected" in r and isinstance(r["expected"], list):
            exp_set = set(str(x) for x in r["expected"])
            gold_in_pool = [i for i in res["pool_indices"] if cands[i] in exp_set]
        else:
            lbl = int(r.get("label", -1))
            gold_in_pool = [lbl] if lbl in pool_set else []

        is_hit = int(res["top1_index"] in gold_in_pool)
        hits_vec.append(is_hit)
        if gold_in_pool:
            gp += 1
            best_rank = min(res["ranked_indices"].index(gi) + 1 for gi in gold_in_pool)
            mrr_all += 1.0 / best_rank
            mrr_gp += 1.0 / best_rank

    top1_hits = sum(hits_vec)
    return {
        "n": n,
        "gold_present": gp,
        "oracle_pct": round(100.0 * gp / max(n, 1), 2),
        "top1_hits": top1_hits,
        "top1_pct": round(100.0 * top1_hits / max(n, 1), 2),
        "cond_top1_pct": round(100.0 * top1_hits / max(gp, 1), 2),
        "mrr_all": round(mrr_all / max(n, 1), 4),
        "mrr_gold_present": round(mrr_gp / max(gp, 1), 4),
        "promoted_count": promoted_cnt,
        "promoted_rate_pct": round(100.0 * promoted_cnt / max(n, 1), 2),
        "guard_blocked_count": blocked_cnt,
        "hits_vec": hits_vec,
    }
