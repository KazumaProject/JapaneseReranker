"""Unit tests for v6 generalization data generation, matched log-linear fusion, and margin loss."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest
import torch

from python.data.build_v6_dataset import build_v6_datasets
from python.data.generate_v6_generalization import (
    build_v6_leak_filter,
    generate_flick_typo_reading,
    merge_production_pool,
    strip_kana_modifiers,
)
from python.eval.benchmark_v6_generalization import (
    _fuse_phase3a_raw_nat,
    evaluate_v6_generalization,
)
from python.eval.scorer import BaseRerankScorer
from python.train.style import (
    STYLE_KANA,
    STYLE_STANDARD,
    find_canonical_orthography_group,
    find_style_bait_styles,
)
from python.train.train_stage2 import (
    Stage2Config,
    compute_stage2_loss_from_active_logits,
)


def test_strip_kana_modifiers_matches_sumire_omission_search() -> None:
    assert strip_kana_modifiers("ごうけい") == ("こうけい", 1)
    assert strip_kana_modifiers("しっかん") == ("しつかん", 1)
    assert strip_kana_modifiers("びょういん") == ("ひよういん", 2)
    assert strip_kana_modifiers("ぱそこん") == ("はそこん", 1)
    assert strip_kana_modifiers("こうけい") == ("こうけい", 0)


def test_generate_flick_typo_and_merge_production_pool() -> None:
    rng = random.Random(42)
    res = generate_flick_typo_reading("ふるーと", rng, num_edits=1)
    assert res is not None
    mutated, edits = res
    assert edits == 1
    assert mutated != "ふるーと"
    assert len(mutated) == len("ふるーと")

    merged = merge_production_pool(
        base_cands=["光景", "口径", "後継"],
        base_costs=[4200.0, 4800.0, 5100.0],
        extra_cands=["合計", "光景"],
        extra_costs=[3900.0, 4200.0],
        extra_penalty=1900.0,
        target="合計",
        max_k=4,
    )
    assert merged is not None
    cands, vit_scores, label = merged
    assert cands == ["光景", "口径", "後継", "合計"]
    assert label == 3
    assert vit_scores[0] == pytest.approx(-4200.0)
    assert vit_scores[3] == pytest.approx(-5800.0)


def test_content_verb_kanji_protected_under_standard_style_bait() -> None:
    # Content verbs (言った/拭く/着る) competing with pure hiragana must trigger STYLE_STANDARD bait!
    traps_verb = find_style_bait_styles("布でフルートを", "", ["拭く", "吹く", "ふく"], 0)
    assert STYLE_STANDARD in traps_verb

    traps_wear = find_style_bait_styles("服を", "", ["着る", "切る", "きる"], 0)
    assert STYLE_STANDARD in traps_wear

    # Auxiliary verb rule (ていく / て行く) must STILL remain a canonical style group (not false bait).
    grp = find_canonical_orthography_group("歩いて", "", ["ていく", "て行く"], 0)
    assert grp is not None
    assert grp.style_to_cand_idx[STYLE_STANDARD] == 0
    assert grp.style_to_cand_idx[STYLE_KANA] == 0


def test_context_adaptive_loglinear_fusion_and_hard_neg_margin() -> None:
    # 2 rows x 3 candidates each:
    #   Row 0: has_context=True, is_noisy=False -> beta_ctx = 0.25
    #   Row 1: has_context=False, is_noisy=True -> beta_noisy = 1.00
    input_ids = torch.tensor(
        [
            [0, 1], [0, 2], [0, 3],
            [0, 1], [0, 2], [0, 3],
        ],
        dtype=torch.long,
    )
    cand_mask = torch.ones((6, 1), dtype=torch.float32)
    sample_indices = torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long)
    cand_indices = torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.long)
    labels = torch.tensor([0, 0], dtype=torch.long)
    # Candidate 0 is best LM; candidate 1 is close semantic negative.
    logits_close = torch.tensor(
        [
            [0.0, 2.0, 1.8, -5.0, 0.0],
            [0.0, 2.0, 1.8, -5.0, 0.0],
            [0.0, 2.0, 1.8, -5.0, 0.0],
            [0.0, 2.0, 1.8, -5.0, 0.0],
            [0.0, 2.0, 1.8, -5.0, 0.0],
            [0.0, 2.0, 1.8, -5.0, 0.0],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    viterbi_scores = torch.tensor(
        [
            [-4000.0, -4000.0, -7000.0],
            [-4000.0, -4000.0, -7000.0],
        ],
        dtype=torch.float32,
    )
    has_context = torch.tensor([True, False], dtype=torch.bool)
    is_noisy = torch.tensor([False, True], dtype=torch.bool)

    loss_no_margin, _, _, _ = compute_stage2_loss_from_active_logits(
        active_logits=logits_close,
        input_ids=input_ids,
        cand_mask=cand_mask,
        sample_indices=sample_indices,
        cand_indices=cand_indices,
        labels=labels,
        alpha=0.0,
        lm_lambda=0.0,
        viterbi_scores=viterbi_scores,
        fusion_cost_weight=0.50,
        fusion_cost_weight_with_context=0.25,
        fusion_cost_weight_noisy=1.00,
        use_context_adaptive_fusion=True,
        has_context=has_context,
        is_noisy=is_noisy,
        hard_neg_margin=0.0,
        hard_neg_margin_lambda=0.0,
    )
    loss_with_margin, _, _, _ = compute_stage2_loss_from_active_logits(
        active_logits=logits_close,
        input_ids=input_ids,
        cand_mask=cand_mask,
        sample_indices=sample_indices,
        cand_indices=cand_indices,
        labels=labels,
        alpha=0.0,
        lm_lambda=0.0,
        viterbi_scores=viterbi_scores,
        fusion_cost_weight=0.50,
        fusion_cost_weight_with_context=0.25,
        fusion_cost_weight_noisy=1.00,
        use_context_adaptive_fusion=True,
        has_context=has_context,
        is_noisy=is_noisy,
        hard_neg_margin=1.0,
        hard_neg_margin_lambda=0.5,
    )
    # Margin gap is 0.2 < 1.0 -> hinge penalty is (1.0 - 0.2) * 0.5 = 0.4!
    assert float((loss_with_margin - loss_no_margin).item()) == pytest.approx(0.4, abs=1e-4)
    loss_with_margin.backward()
    assert logits_close.grad is not None and torch.isfinite(logits_close.grad).all()


def test_v6_configs_notebook_leak_filter_and_dataset_builder(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    for cfg_name in ("train_v6_xsmall.yaml", "train_v6_small.yaml"):
        cfg = Stage2Config.from_yaml(
            repo_root / "configs" / cfg_name,
            input_paths=[tmp_path / "dummy.jsonl"],
            tokenizer_dir=tmp_path,
            output_dir=tmp_path,
        )
        assert cfg.mode == "prose"
        assert cfg.use_viterbi_fusion is True
        assert cfg.use_context_adaptive_fusion is True
        assert cfg.fusion_cost_weight == pytest.approx(0.50)
        assert cfg.fusion_cost_weight_with_context == pytest.approx(0.25)
        assert cfg.fusion_cost_weight_noisy == pytest.approx(1.00)
        assert cfg.fusion_rank_weight == pytest.approx(0.0)
        assert cfg.hard_neg_margin == pytest.approx(1.0)

    nb = json.loads((repo_root / "notebooks" / "run_colab_train_v6.ipynb").read_text(encoding="utf-8"))
    assert len(nb["cells"]) >= 8

    # Strict leak exclusion for extra held-out Suite D text.
    extra = tmp_path / "suite_d_holdout.jsonl"
    extra.write_text(
        json.dumps({"left": "展望台からの", "target": "光景が素晴らしかった", "right": ""}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    lf = build_v6_leak_filter([], [extra])
    assert lf.is_leaked("展望台からの光景が素晴らしかった。")
    assert not lf.is_leaked("新しい図書館で歴史書を借りた。")

    # End-to-end build_v6_datasets + evaluate_v6_generalization smoke test.
    v6_gen = tmp_path / "v6_gen.jsonl"
    legacy = tmp_path / "legacy.jsonl"
    gen_rows = []
    for i in range(60):
        gen_rows.append(
            {
                "left": f"例文{i}で",
                "right": "金額",
                "reading": "こうけい",
                "candidates": ["光景", "合計", "口径"],
                "viterbi_scores": [-4000.0, -5800.0, -4900.0],
                "teacher_scores": [-6.0, -1.2, -5.5],
                "label": 1,
                "pillar": "omission_homophone" if i % 2 == 0 else "right_only_focus",
                "ctx_mode": "bi" if i % 2 == 0 else "right_only",
                "is_noisy": False,
            }
        )
    v6_gen.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in gen_rows) + "\n", encoding="utf-8")

    leg_rows = []
    for i in range(40):
        leg_rows.append(
            {
                "left": f"連絡{i}を",
                "right": "。",
                "reading": "ください",
                "candidates": ["ください", "下さい", "九ださい"],
                "viterbi_scores": [-3000.0, -3200.0, -7000.0],
                "teacher_scores": [-1.0, -1.4, -8.0],
                "label": 0,
            }
        )
    legacy.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in leg_rows) + "\n", encoding="utf-8")

    stats = build_v6_datasets(
        v6_gen_path=v6_gen,
        legacy_input_paths=[legacy],
        output_train_path=tmp_path / "train.jsonl",
        output_style_val_path=tmp_path / "style_val.jsonl",
        output_bait_val_path=tmp_path / "bait_val.jsonl",
        output_gen_val_path=tmp_path / "gen_val.jsonl",
        benchmark_paths=[],
        rare_tier_upsample_floor=0,
        val_hash_pct=25,
        seed=7,
    )
    assert stats["train_v6_gen_rows"] > 0
    assert stats["gen_val_rows"] > 0

    class _MockScorer(BaseRerankScorer):
        def score_candidates(self, left, right, reading, candidates, style=""):
            return [2.0 if c == "合計" else -1.0 for c in candidates]

    eval_rep = evaluate_v6_generalization(tmp_path / "gen_val.jsonl", _MockScorer())
    assert eval_rep["fused_top1_acc"] == pytest.approx(1.0)
    fused_check = _fuse_phase3a_raw_nat([-1.0, 2.0], [-4000.0, -5800.0], has_context=True, is_noisy=False)
    assert fused_check[1] > fused_check[0]
