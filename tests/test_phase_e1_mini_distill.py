"""Unit tests for Phase E1-mini 2-arm controlled selective-13B distillation."""

from __future__ import annotations

import pytest

from python.eval import run_phase_e1_mini_distill as e1


def test_zero_viterbi_leakage_into_teacher_targets() -> None:
    """Changing viterbi_costs MUST NOT alter teacher_scores once routing mask is fixed."""
    s1 = [[-1.0, -1.2, -5.0], [-1.0, -6.0, -7.0]]
    s2 = {0: [-2.0, -0.8, -4.0]}
    esc_mask = [True, False]

    arm_a, arm_b = e1.build_pure_teacher_targets(s1, s2, esc_mask)

    # Non-escalated row (idx=1): Arm B MUST equal Arm A identically
    assert arm_b[1] == arm_a[1] == s1[1]
    # Escalated row (idx=0): Arm B MUST be exact 50/50 pure mean (ZERO Viterbi cost!)
    assert arm_a[0] == s1[0]
    assert arm_b[0] == pytest.approx([-1.5, -1.0, -4.5])


def test_routing_mask_uses_fused_margin() -> None:
    rows = [
        {"candidates": ["a", "b"], "viterbi_costs": [1000.0, 2000.0]},  # diff=1000 -> -0.95 shift
        {"candidates": ["a", "b"], "viterbi_costs": [1000.0, 5000.0]},  # diff=4000 -> -3.80 shift
    ]
    # Row 0: pure scores [-1.0, -0.5] -> fused [-1.0, -1.45] -> margin=0.45 < 1.90 -> escalate=True
    # Row 1: pure scores [-1.0, -1.0] -> fused [-1.0, -4.80] -> margin=3.80 >= 1.90 -> escalate=False
    s1 = [[-1.0, -0.5], [-1.0, -1.0]]
    mask = e1.compute_routing_mask(rows, s1, beta_route=0.95, tau_route=1.90)
    assert mask == [True, False]


def test_multi_expected_ajimee_scoring() -> None:
    rows = [
        {"candidates": ["書く", "描く", "角"], "viterbi_costs": [1000, 1000, 2000], "expected": ["描く", "書く"]},
        {"candidates": ["誤り", "別"], "viterbi_costs": [1000, 2000], "expected": ["正解なし"]},
    ]
    scores = [[-2.0, -1.0, -5.0], [-1.0, -2.0]]
    ev = e1.evaluate_multi_expected_split(rows, scores, beta=0.0, temp=1.0)
    assert ev["n"] == 2
    assert ev["gold_present"] == 1
    assert ev["top1_hits"] == 1
    assert ev["oracle_pct"] == 50.0
    assert ev["cond_top1_pct"] == 100.0
