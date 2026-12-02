"""Tests for v5 improvements: multi-rule canonicalization, Style-Bait, margin-capped loss, Stage 1 KD, and leak filter."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from python.data.build_v5_stage1_corpus import (
    build_strict_benchmark_shingles,
    text_has_benchmark_leak,
)
from python.data.generate_v5_style import generate_v5_style_dataset
from python.train.style import (
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_STANDARD,
    canonicalize_text_for_style,
    find_canonical_orthography_group,
    find_style_bait_styles,
)
from python.train.train_stage1_lm import compute_stage1_kd_loss
from python.train.train_stage2 import compute_stage2_loss_from_active_logits


def test_multi_rule_canonicalization_eliminates_contradictions() -> None:
    # Sentence with TWO rules (美味しい + コーヒー): all rules apply simultaneously.
    raw = "美味しい手作りパンとコーヒーの"
    c_kana, r_kana = canonicalize_text_for_style(raw, "", "", STYLE_KANA)
    c_std, _ = canonicalize_text_for_style(raw, "", "", STYLE_STANDARD)
    c_formal, _ = canonicalize_text_for_style(raw, "", "", STYLE_FORMAL)
    assert c_kana == "おいしい手作りパンとコーヒーの"
    assert c_std == "美味しい手作りパンとコーヒーの"
    assert c_formal == "美味しい手作りパンと珈琲の"
    assert {rid for rid, _ in r_kana} == {"oishii", "koohii"}

    # When candidates contain canonical かな & 標準 (but NOT 珈琲), ONLY かな & 標準 are emitted!
    cands = [
        "美味しい手作りパンとコーヒーの",
        "おいしい手作りパンとコーヒーの",
        "美味しい手作りパンと珈琲の",
    ]
    grp = find_canonical_orthography_group("", "", cands, 0)
    assert grp is not None
    assert grp.style_to_cand_idx == {
        STYLE_KANA: 1,
        STYLE_STANDARD: 0,
        STYLE_FORMAL: 2,
    }
    assert grp.all_variant_indices == frozenset({0, 1, 2})

    # If 珈琲 is missing, [表記:硬め] must NOT emit a contradictory コーヒー label!
    cands_partial = [
        "美味しい手作りパンとコーヒーの",
        "おいしい手作りパンとコーヒーの",
    ]
    grp_partial = find_canonical_orthography_group("", "", cands_partial, 0)
    assert grp_partial is not None
    assert STYLE_FORMAL not in grp_partial.style_to_cand_idx
    assert grp_partial.style_to_cand_idx == {STYLE_KANA: 1, STYLE_STANDARD: 0}


def test_find_style_bait_styles_catches_real_traps() -> None:
    # Classic trap: 回答してください vs 解凍して下さい (no 回答して下さい in candidates!)
    traps = find_style_bait_styles(
        "8日までに",
        "",
        ["回答してください", "解凍して下さい", "怪盗してください"],
        0,
    )
    assert STYLE_FORMAL in traps

    # Classic trap: 亡くなった vs なくなった
    traps_naku = find_style_bait_styles("", "年まで", ["亡くなった", "なくなった"], 0)
    assert STYLE_STANDARD in traps_naku
    assert STYLE_KANA in traps_naku


def test_margin_capped_style_loss_stops_pushing_past_margin() -> None:
    # 1 sample, 3 candidates:
    #   idx 0 = positive (desired style)
    #   idx 1 = style_alt (valid alternative orthography, capped at margin=2.0)
    #   idx 2 = semantic wrong candidate (uncapped CE)
    # Build synthetic logits over vocab=5 where candidate token IDs are 1, 2, 3.
    input_ids = torch.tensor([[0, 1], [0, 2], [0, 3]], dtype=torch.long)
    cand_mask = torch.tensor([[1.0], [1.0], [1.0]], dtype=torch.float32)
    sample_indices = torch.tensor([0, 0, 0], dtype=torch.long)
    cand_indices = torch.tensor([0, 1, 2], dtype=torch.long)
    labels = torch.tensor([0], dtype=torch.long)
    style_alt_mask = torch.tensor([[False, True, False]], dtype=torch.bool)

    # Case A: score(0) - score(1) = 4.0 > margin(2.0) -> hinge should be EXACTLY 0!
    logits_satisfied = torch.tensor(
        [
            [0.0, 5.0, 1.0, -5.0, 0.0],  # target=1 -> high logp
            [0.0, 5.0, 1.0, -5.0, 0.0],  # target=2 -> logp lower by 4.0
            [0.0, 5.0, 1.0, -5.0, 0.0],  # target=3 -> logp lower by 10.0
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    loss_sat, list_sat, _, _ = compute_stage2_loss_from_active_logits(
        active_logits=logits_satisfied,
        input_ids=input_ids,
        cand_mask=cand_mask,
        sample_indices=sample_indices,
        cand_indices=cand_indices,
        labels=labels,
        alpha=0.0,
        lm_lambda=0.0,
        style_alt_mask=style_alt_mask,
        style_margin=2.0,
        style_margin_lambda=1.0,
    )
    # Since margin is already satisfied (>= 2.0), total_loss == semantic listwise_loss!
    assert torch.isclose(loss_sat, list_sat, atol=1e-6)
    loss_sat.backward()
    # Gradient w.r.t. row 1 (style_alt candidate) must be ZERO once margin is met!
    assert logits_satisfied.grad is not None
    assert float(logits_satisfied.grad[1].abs().max().item()) == 0.0

    # Case B: score(0) - score(1) = 0.0 < margin(2.0) -> hinge > 0 and pushes row 1 down!
    logits_unsat = torch.tensor(
        [
            [0.0, 3.0, 3.0, -5.0, 0.0],
            [0.0, 3.0, 3.0, -5.0, 0.0],
            [0.0, 3.0, 3.0, -5.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    loss_unsat, list_unsat, _, _ = compute_stage2_loss_from_active_logits(
        active_logits=logits_unsat,
        input_ids=input_ids,
        cand_mask=cand_mask,
        sample_indices=sample_indices,
        cand_indices=cand_indices,
        labels=labels,
        alpha=0.0,
        lm_lambda=0.0,
        style_alt_mask=style_alt_mask,
        style_margin=2.0,
        style_margin_lambda=1.0,
    )
    assert float((loss_unsat - list_unsat).item()) == pytest.approx(2.0, abs=1e-4)
    loss_unsat.backward()
    assert logits_unsat.grad is not None
    assert float(logits_unsat.grad[1, 2].item()) > 0.0


def test_stage1_token_level_kd_loss_matches_teacher_zero_kl() -> None:
    teacher_logits = torch.randn(2, 6, 16)
    student_logits = teacher_logits.clone().detach().requires_grad_(True)
    labels = torch.tensor([[1, 2, 3, 4, 5, -100], [2, 3, 4, 5, 6, 7]], dtype=torch.long)

    total, ce, kd = compute_stage1_kd_loss(
        student_logits, teacher_logits, labels, kd_alpha=0.5, kd_temp=1.5
    )
    assert float(kd.item()) < 1e-6
    assert torch.isclose(total, 0.5 * ce, atol=1e-5)
    total.backward()
    assert student_logits.grad is not None and torch.isfinite(student_logits.grad).all()


def test_strict_benchmark_shingle_filter_and_v5_generator(tmp_path: Path) -> None:
    bench = tmp_path / "bench.jsonl"
    bench.write_text(
        json.dumps(
            {
                "left": "大政翼賛会",
                "right": "に加盟した。",
                "acceptable_answers": ["傘下の日本移動演劇連盟"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    exact, shingles = build_strict_benchmark_shingles([bench])
    assert text_has_benchmark_leak("歴史では大政翼賛会傘下の日本移動演劇連盟が活動した。", exact, shingles)
    assert not text_has_benchmark_leak("今日は晴天で公園を散歩した。", exact, shingles)

    src = tmp_path / "src.jsonl"
    rows = []
    for i in range(40):
        rows.append(
            {
                "left": f"文{i}の連絡",
                "right": "。",
                "reading": "ください",
                "candidates": ["ください", "下さい", "九ださい"],
                "label": 0,
                "teacher_scores": [-1.0, -1.5, -6.0],
            }
        )
        rows.append(
            {
                "left": f"文{i}の8日までに",
                "right": "",
                "reading": "かいとうしてください",
                "candidates": ["回答してください", "解凍して下さい"],
                "label": 0,
                "teacher_scores": [-1.0, -5.0],
            }
        )
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    stats = generate_v5_style_dataset(
        input_paths=[src],
        output_train_path=tmp_path / "train.jsonl",
        output_val_path=tmp_path / "val.jsonl",
        output_bait_val_path=tmp_path / "bait_val.jsonl",
        benchmark_paths=[],
        rare_tier_upsample_floor=0,
        val_hash_pct=20,
        seed=11,
    )
    assert stats["train_style_rows"] > 0
    assert stats["train_bait_rows"] > 0
    assert stats["val_rows"] > 0
    assert stats["bait_val_rows"] > 0
    # Verify style_alt_indices is populated on style rows and absent on bait rows.
    train_recs = [
        json.loads(line) for line in (tmp_path / "train.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert any("style_alt_indices" in r for r in train_recs)
