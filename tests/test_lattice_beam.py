"""Unit tests for lattice-guided bidirectional beam reranking."""

from __future__ import annotations

from collections.abc import Sequence

from python.eval.scorer import BaseRerankScorer
from python.rerank.lattice_beam import SegmentCandidates, rerank_lattice_segments


class _MockContextScorer(BaseRerankScorer):
    """Deterministic scorer rewarding contextually coherent candidate transitions."""

    def score_candidates(
        self,
        left: str,
        right: str,
        reading: str,
        candidates: Sequence[str],
    ) -> list[float]:
        scores: list[float] = []
        for cand in candidates:
            full = f"{left}{cand}{right}"
            score = -10.0
            if "旧幕府軍間の" in full:
                score += 6.0
            if "旧幕府軍間の攻防の舞台は" in full:
                score += 8.0
            if "攻防の舞台は日光に移る" in full:
                score += 8.0
            if "川にかかる橋を渡る" in full:
                score += 10.0
            scores.append(score)
        return scores


def test_single_segment_fast_path_matches_direct_fusion() -> None:
    scorer = _MockContextScorer()
    segs = [
        SegmentCandidates(
            reading="はし",
            top1="箸",
            candidates=("箸", "橋", "端"),
            costs=(1000, 1200, 1500),
        )
    ]
    hyps = rerank_lattice_segments(
        scorer, left="川にかかる", right="を渡る", segments=segs, w_cost=1.0, w_rank=0.5
    )
    assert hyps[0].text == "橋"
    assert len(hyps) == 3


def test_multi_segment_beam_recovers_composed_sentence_beyond_top_k() -> None:
    scorer = _MockContextScorer()
    segs = [
        SegmentCandidates(
            reading="きゅうばくふぐんかんの",
            top1="旧幕府軍感の",
            candidates=("旧幕府軍感の", "旧幕府軍間の"),
            costs=(2000, 2300),
        ),
        SegmentCandidates(
            reading="こうぼうのぶたいは",
            top1="工房の舞台は",
            candidates=("工房の舞台は", "攻防の舞台は"),
            costs=(2000, 2200),
        ),
        SegmentCandidates(
            reading="にっこうにうつる",
            top1="日光に映る",
            candidates=("日光に映る", "日光に移る"),
            costs=(2000, 2100),
        ),
    ]
    hyps = rerank_lattice_segments(
        scorer,
        left="",
        right="",
        segments=segs,
        beam_width=3,
        top_k_per_segment=5,
        w_cost=0.5,
        w_rank=0.2,
        lookahead_chars=6,
        adaptive_margin=5.0,
    )
    assert hyps[0].text == "旧幕府軍間の攻防の舞台は日光に移る"


def test_punctuation_literal_segment_passes_through_cleanly() -> None:
    scorer = _MockContextScorer()
    segs = [
        SegmentCandidates(reading="、", top1="、", candidates=("、",), costs=(0,)),
        SegmentCandidates(
            reading="はし",
            top1="橋",
            candidates=("橋", "箸"),
            costs=(1000, 1500),
        ),
    ]
    hyps = rerank_lattice_segments(scorer, left="川にかかる", right="を渡る", segments=segs)
    assert hyps[0].text == "、橋"
