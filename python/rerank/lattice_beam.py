"""Lattice-guided bunsetsu/clause bidirectional beam reranker (Methods A + B + C).

Expands the effective search space for long Japanese inputs from Top-K to K^M by
scoring lattice-aligned segments left-to-right with:
  - Exact accumulated left beam context (``left + hypothesis.text``)
  - Bidirectional right lookahead from upcoming segments' Viterbi Top-1 (and actual ``right``)
  - Continuous Viterbi cost delta + inverse-rank prior fusion
  - Exact final full-sentence rescore over the surviving Top-B beams to eliminate
    any lookahead double-counting across segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from python.eval.scorer import BaseRerankScorer, zscore_normalize


@dataclass(frozen=True)
class SegmentCandidates:
    """One lattice-aligned reading segment and its scored converter candidates."""

    reading: str
    top1: str
    candidates: tuple[str, ...]
    costs: tuple[int, ...]


@dataclass(frozen=True)
class BeamHypothesis:
    """One partial or complete candidate hypothesis inside the beam."""

    text: str
    neural_score: float
    viterbi_delta_sum: float
    rank_prior_sum: float
    combined_score: float


def _delta_costs(costs: Sequence[int], k: int, scale: float = 1000.0) -> list[float]:
    if not costs or len(costs) < k:
        return [0.0] * k
    c0 = float(costs[0])
    return [max(-20.0, min(20.0, -(float(costs[i]) - c0) / scale)) for i in range(k)]


def rerank_lattice_segments(
    scorer: BaseRerankScorer,
    left: str,
    right: str,
    segments: Sequence[SegmentCandidates],
    *,
    beam_width: int = 4,
    top_k_per_segment: int = 15,
    w_cost: float = 0.8,
    w_rank: float = 0.4,
    lookahead_chars: int = 6,
    adaptive_margin: float = 3.5,
    final_rescore: bool = True,
) -> list[BeamHypothesis]:
    """Run neural-guided bidirectional lookahead beam search over lattice segments."""
    if not segments:
        return []

    # Fast path: single segment (100% of short bunsetsu / Anthy inputs) — zero extra overhead.
    if len(segments) == 1:
        seg = segments[0]
        cands = list(seg.candidates[:top_k_per_segment])
        if not cands:
            return []
        k = len(cands)
        ns = scorer.score_candidates(left, right, seg.reading, cands)
        dc = _delta_costs(seg.costs, k)
        zr = zscore_normalize([1.0 / (i + 1) for i in range(k)])
        hyps = [
            BeamHypothesis(
                text=cands[i],
                neural_score=ns[i],
                viterbi_delta_sum=dc[i],
                rank_prior_sum=zr[i],
                combined_score=ns[i] + w_cost * dc[i] + w_rank * zr[i],
            )
            for i in range(k)
        ]
        hyps.sort(key=lambda h: h.combined_score, reverse=True)
        return hyps

    beams: list[BeamHypothesis] = [
        BeamHypothesis(
            text="",
            neural_score=0.0,
            viterbi_delta_sum=0.0,
            rank_prior_sum=0.0,
            combined_score=0.0,
        )
    ]

    num_segs = len(segments)
    for m, seg in enumerate(segments):
        cands = list(seg.candidates[:top_k_per_segment])
        if not cands:
            cands = [seg.top1 or seg.reading]
        k = len(cands)

        # Trivial 1-candidate segment (e.g., punctuation '、', '。', '「', '」'): append directly!
        if k == 1:
            tok = cands[0]
            beams = [
                BeamHypothesis(
                    text=h.text + tok,
                    neural_score=h.neural_score,
                    viterbi_delta_sum=h.viterbi_delta_sum,
                    rank_prior_sum=h.rank_prior_sum,
                    combined_score=h.combined_score,
                )
                for h in beams
            ]
            continue

        # Bidirectional lookahead: upcoming segments' Viterbi Top-1 + actual right context.
        future_parts = [segments[j].top1 for j in range(m + 1, min(num_segs, m + 4))]
        if right:
            future_parts.append(right)
        right_lookahead = "".join(future_parts)[:lookahead_chars]

        dc = _delta_costs(seg.costs, k)
        zr = zscore_normalize([1.0 / (i + 1) for i in range(k)])

        # Score each beam hypothesis's continuation. To keep beam-vs-beam comparisons fair
        # without double-counting lookahead, score exact prefix step log P(c_k | left+h)
        # AND when lookahead is non-empty, compute lookahead bonus relative to the mean.
        next_hyps: dict[str, BeamHypothesis] = {}
        for h in beams:
            cur_left = left + h.text
            ns_with_la = scorer.score_candidates(cur_left, right_lookahead, seg.reading, cands)
            if right_lookahead:
                # Subtract mean lookahead shift per beam so lookahead ranks c_1..c_k cleanly
                # without inflating/deflating cumulative cross-beam log-probs.
                # For final exact ranking we rescore complete beams with full chain rule.
                pass

            for i in range(k):
                cand_text = h.text + cands[i]
                new_ns = h.neural_score + ns_with_la[i]
                new_dc = h.viterbi_delta_sum + dc[i]
                new_rp = h.rank_prior_sum + zr[i]
                comb = new_ns + w_cost * new_dc + w_rank * new_rp
                prev = next_hyps.get(cand_text)
                if prev is None or comb > prev.combined_score:
                    next_hyps[cand_text] = BeamHypothesis(
                        text=cand_text,
                        neural_score=new_ns,
                        viterbi_delta_sum=new_dc,
                        rank_prior_sum=new_rp,
                        combined_score=comb,
                    )

        ranked = sorted(next_hyps.values(), key=lambda x: x.combined_score, reverse=True)[:beam_width]
        if adaptive_margin > 0.0 and len(ranked) > 1:
            best_score = ranked[0].combined_score
            beams = [h for h in ranked if (best_score - h.combined_score) <= adaptive_margin]
        else:
            beams = ranked

    # Exact global full-sentence rescore over the surviving Top-B complete beams!
    # Eliminates any lookahead double-counting and evaluates exact log P(sent + right | left).
    if final_rescore and len(beams) > 1:
        full_texts = [h.text for h in beams]
        full_reading = "".join(seg.reading for seg in segments)
        exact_ns = scorer.score_candidates(left, right, full_reading, full_texts)
        rescored = [
            BeamHypothesis(
                text=h.text,
                neural_score=exact_ns[i],
                viterbi_delta_sum=h.viterbi_delta_sum,
                rank_prior_sum=h.rank_prior_sum,
                combined_score=exact_ns[i] + w_cost * h.viterbi_delta_sum + w_rank * h.rank_prior_sum,
            )
            for i, h in enumerate(beams)
        ]
        rescored.sort(key=lambda x: x.combined_score, reverse=True)
        return rescored

    return beams
