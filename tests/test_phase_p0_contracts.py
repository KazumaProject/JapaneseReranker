"""Phase P0 mandatory architectural, parity, teacher boundary, and loss contract tests."""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig, LlamaForCausalLM

from python.train.precompute_teacher import (
    _compute_safe_prefix_lcp,
    _score_flat_sequences,
    _score_record_with_prefix_kv,
    compute_teacher_record_hash,
    encode_teacher_pool,
    score_candidates_with_teacher_model,
)
from python.train.prose import (
    build_prose_candidate_ids,
    build_prose_style_prefix_ids,
    encode_prose_segment,
)
from python.train.train_stage2 import (
    PAD_SCORE_MASK,
    Stage2Config,
    compute_stage2_loss_from_active_logits,
    train_stage2,
)


def _tiny_llama(vocab_size: int = 128) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(cfg).eval()


def test_prose_separates_candidate_and_right_context() -> None:
    tok = AutoTokenizer.from_pretrained(
        "/Users/kazuma/JapaneseReranker/artifacts/hf_models/v6_xsmall",
        local_files_only=True,
    )
    # "この先" + "生き残るには": joint encoding merges "先"+"生" -> "先生", separated must NOT.
    sep_ids = build_prose_candidate_ids(tok, "この先", "生き残るには", has_left=True)
    expected = encode_prose_segment(tok, "この先", with_dummy_prefix=False) + encode_prose_segment(
        tok, "生き残るには", with_dummy_prefix=False
    )
    assert sep_ids == expected


def test_prose_style_prefix_handles_non_v3_and_v3_control_tokens() -> None:
    tok_v6 = AutoTokenizer.from_pretrained(
        "/Users/kazuma/JapaneseReranker/artifacts/hf_models/v6_xsmall",
        local_files_only=True,
    )
    ids_v6 = build_prose_style_prefix_ids(tok_v6, "standard")
    assert len(ids_v6) > 1  # non-v3 splits "[表記:標準]" into multiple Unigram pieces

    # Synthetic v3 tokenizer check via mock vocab wrapper
    class _V3Tok:
        def get_vocab(self) -> dict[str, int]:
            return {
                "<PRE>": 100,
                "<MID>": 101,
                "[表記:標準]": 102,
                "[表記:かな]": 103,
                "[表記:硬め]": 104,
            }

    ids_v3 = build_prose_style_prefix_ids(_V3Tok(), "standard")  # type: ignore[arg-type]
    assert ids_v3 == [102]


def test_teacher_pool_boundary_merge_pairwise_exact_and_kv_parity() -> None:
    tok = AutoTokenizer.from_pretrained(
        "/Users/kazuma/JapaneseReranker/artifacts/hf_models/v6_xsmall",
        local_files_only=True,
    )
    model = AutoModelForCausalLM.from_pretrained(
        "/Users/kazuma/JapaneseReranker/artifacts/hf_models/v6_xsmall",
        local_files_only=True,
        dtype=torch.float32,
    ).eval()
    device = torch.device("cpu")

    for left, cands, right in [
        ("日本", ["語", "ご"], "を話す"),
        ("東京", ["都", "と"], "に住む"),
        ("大学で", ["講義", "抗議", "広義"], "を受ける"),
    ]:
        seqs, masks = encode_teacher_pool(tok, left, cands, right, max_seq_len=64)
        # Exact full-sequence log P(L + c + R) reference from anchor
        full_masks = [[True] * (len(s) - 1) for s in seqs]
        full_logp = _score_flat_sequences(
            model, seqs, full_masks, pad_id=tok.pad_token_id or 0, device=device, dtype=torch.float32
        )
        pool_flat = _score_flat_sequences(
            model, seqs, masks, pad_id=tok.pad_token_id or 0, device=device, dtype=torch.float32
        )
        for i in range(len(cands)):
            for j in range(len(cands)):
                diff_err = abs((pool_flat[i] - pool_flat[j]) - (full_logp[i] - full_logp[j]))
                assert diff_err < 1e-4, f"Pairwise delta error {diff_err} for {left}|{cands}|{right}"

        # Prefix-KV parity against flat batching
        lcp = _compute_safe_prefix_lcp(seqs, masks)
        if lcp >= 2:
            pool_kv = _score_record_with_prefix_kv(
                model,
                seqs,
                masks,
                lcp,
                pad_id=tok.pad_token_id or 0,
                device=device,
                dtype=torch.float32,
            )
            for a, b in zip(pool_flat, pool_kv, strict=True):
                assert abs(a - b) < 1e-3, f"KV parity mismatch: {a} vs {b}"

    # Verify score_records length-sorted flat batching matches single-record order
    recs = [
        {"left": "日本", "right": "を話す", "candidates": ["語", "ご"]},
        {"left": "", "right": "", "candidates": ["今日はいい天気です", "京はいい天気です"]},
    ]
    batch_scores = score_candidates_with_teacher_model(
        model, tok, recs, device=device, dtype=torch.float32, share_prefix_kv=False
    )
    assert len(batch_scores) == 2 and len(batch_scores[0]) == 2 and len(batch_scores[1]) == 2
    h1 = compute_teacher_record_hash("日本", "ご", "を話す", ["語", "ご"])
    assert len(h1) == 64


def test_stage2_loss_gold_missing_kd_denom_and_forward_score_anchor() -> None:
    torch.manual_seed(42)
    vocab = 32
    # 2 rows, 2 candidates each, seq_len=4 (3 shifted positions, 2 active per cand)
    input_ids = torch.randint(1, vocab, (4, 4))
    cand_mask = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    active = cand_mask > 0.5
    logits = torch.randn(4, 4, vocab, requires_grad=True)
    active_logits = logits[:, :-1, :][active]
    sample_indices = torch.tensor([0, 0, 1, 1])
    cand_indices = torch.tensor([0, 1, 0, 1])
    # Row 0 has valid gold, Row 1 is gold_missing (-1)
    labels = torch.tensor([0, -1])
    teacher_scores = torch.tensor([[-1.0, -3.0], [-2.0, -4.0]])
    teacher_mask = torch.tensor([True, True])
    ref_scores = torch.tensor([[-1.5, -2.5], [-2.2, -3.1]])

    total, lw, lm, sm = compute_stage2_loss_from_active_logits(
        active_logits,
        input_ids,
        cand_mask,
        sample_indices,
        cand_indices,
        labels,
        alpha=0.0,
        lm_lambda=0.1,
        teacher_scores=teacher_scores,
        teacher_mask=teacher_mask,
        teacher_kd_lambda=0.5,
        ref_scores=ref_scores,
        score_anchor_lambda=0.1,
        score_anchor_tau=1.0,
    )
    assert torch.isfinite(total) and float(total.item()) > 0.0
    total.backward()
    assert logits.grad is not None and float(logits.grad.abs().sum().item()) > 0.0


def test_stage2_loss_mixed_k_score_anchor_and_kd_finite_grads() -> None:
    """Regression test: Row 0 has K=2, Row 1 has K=3 in the same batch with ScoreAnchor + KD ON."""
    torch.manual_seed(7)
    vocab = 32
    # 5 candidate sequences total: row 0 -> 2 cands, row 1 -> 3 cands (k_max=3, row 0 slot 2 padded!)
    input_ids = torch.randint(1, vocab, (5, 4))
    cand_mask = torch.tensor(
        [
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ]
    )
    active = cand_mask > 0.5
    logits = torch.randn(5, 4, vocab, requires_grad=True)
    active_logits = logits[:, :-1, :][active]
    sample_indices = torch.tensor([0, 0, 1, 1, 1])
    cand_indices = torch.tensor([0, 1, 0, 1, 2])
    labels = torch.tensor([0, 2])
    teacher_scores = torch.tensor(
        [[-1.0, -3.0, PAD_SCORE_MASK], [-4.0, -2.5, -1.2]], dtype=torch.float32
    )
    teacher_mask = torch.tensor([True, True])
    ref_scores = torch.tensor(
        [[-2.0, -1.0, PAD_SCORE_MASK], [-1.5, -2.5, -3.5]], dtype=torch.float32
    )

    total_off, _, _, _ = compute_stage2_loss_from_active_logits(
        active_logits.detach().requires_grad_(True),
        input_ids,
        cand_mask,
        sample_indices,
        cand_indices,
        labels,
        alpha=0.0,
        lm_lambda=0.1,
        teacher_scores=teacher_scores,
        teacher_mask=teacher_mask,
        teacher_kd_lambda=0.5,
        ref_scores=ref_scores,
        score_anchor_lambda=0.0,
        score_anchor_tau=1.0,
    )
    total_on, _, _, _ = compute_stage2_loss_from_active_logits(
        active_logits,
        input_ids,
        cand_mask,
        sample_indices,
        cand_indices,
        labels,
        alpha=0.0,
        lm_lambda=0.1,
        teacher_scores=teacher_scores,
        teacher_mask=teacher_mask,
        teacher_kd_lambda=0.5,
        ref_scores=ref_scores,
        score_anchor_lambda=0.3,
        score_anchor_tau=1.0,
    )
    assert torch.isfinite(total_off)
    assert torch.isfinite(total_on)
    assert float(total_on.item()) > float(total_off.item())
    total_on.backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert float(logits.grad.abs().sum().item()) > 0.0


def test_train_stage2_entrypoint_mixed_k_with_score_anchor(tmp_path: Path) -> None:
    """End-to-end regression test through real train_stage2() with mixed K=2 & K=3 + ScoreAnchor."""
    tok_dir = Path("/Users/kazuma/JapaneseReranker/artifacts/hf_models/v6_xsmall")
    tok = AutoTokenizer.from_pretrained(tok_dir, local_files_only=True)
    tiny_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": len(tok),
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
        "tie_word_embeddings": True,
    }
    cfg_path = tmp_path / "tiny_llama.json"
    cfg_path.write_text(json.dumps(tiny_cfg), encoding="utf-8")

    # Mixed K batch: row 0 has K=2 candidates, row 1 has K=3 candidates
    train_jsonl = tmp_path / "mixed_k_train.jsonl"
    rows = [
        {
            "left": "大学で",
            "right": "を受ける",
            "reading": "こうぎ",
            "candidates": ["講義", "抗議"],
            "costs": [1000.0, 1500.0],
            "teacher_scores": [-1.2, -3.5],
            "label": 0,
            "style": "standard",
        },
        {
            "left": "今日は",
            "right": "です",
            "reading": "いいてんき",
            "candidates": ["いい天気", "いい転機", "良い天気"],
            "costs": [1200.0, 2100.0, 1400.0],
            "teacher_scores": [-0.8, -4.1, -1.1],
            "label": 0,
            "style": "none",
        },
    ]
    train_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8"
    )

    devices = ["cpu"]
    if torch.backends.mps.is_available():
        devices.append("mps")

    for dev in devices:
        out_off = tmp_path / f"out_off_{dev}"
        out_on = tmp_path / f"out_on_{dev}"
        base_kwargs = dict(
            input_paths=(train_jsonl,),
            tokenizer_dir=tok_dir,
            model_path_or_config=cfg_path,
            mode="prose",
            seq_len=64,
            max_candidates=8,
            length_penalty_alpha=0.0,
            lm_loss_lambda=0.1,
            teacher_kd_lambda=0.3,
            ref_kl_lambda=0.0,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=5e-3,
            warmup_steps=0,
            max_steps=2,
            epochs=2,
            device=dev,
            seed=123,
        )
        res_off = train_stage2(
            Stage2Config(output_dir=out_off, score_anchor_lambda=0.0, **base_kwargs)
        )
        res_on = train_stage2(
            Stage2Config(
                output_dir=out_on,
                score_anchor_lambda=0.5,
                score_anchor_tau=1.0,
                **base_kwargs,
            )
        )
        assert res_off.global_step == 2 and res_on.global_step == 2
        assert all(math.isfinite(x) for x in res_off.loss_history)
        assert all(math.isfinite(x) for x in res_on.loss_history)
        # Step 1 starts at model == ref_model (KL=0); after step 1 weights move, step 2 MUST show
        # strictly different loss when ScoreAnchor is active, proving it is wired into train_stage2().
        assert abs(res_on.loss_history[1] - res_off.loss_history[1]) > 1e-6, (
            f"ScoreAnchor did not affect step-2 loss on {dev}: "
            f"on={res_on.loss_history} vs off={res_off.loss_history}"
        )


def test_clean_cpt_extractor_handles_style_candidates_label_and_benchmark_originals(
    tmp_path: Path,
) -> None:
    """Regression test: Style val candidates[label] & raw benchmark original_text MUST be extracted,
    and silent 0-extraction schema mismatch MUST raise ValueError."""
    import pytest
    from python.data.build_phase_p0_clean_cpt_corpus import extract_eval_file

    # 1. Style val schema: gold stored ONLY in candidates[label] + style_alt_indices
    style_p = tmp_path / "style_val.jsonl"
    style_p.write_text(
        json.dumps(
            {
                "left": "「絆」のレベルは",
                "right": "。",
                "reading": "そうとうむずかしいものです",
                "candidates": ["相当難しいものです", "相当難しい物です", "相当むずかしいものです"],
                "label": 0,
                "style_alt_indices": [1, 2],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    res_style = extract_eval_file(style_p)
    assert res_style["meta"]["parsed_coverage_pct"] == 100.0
    assert "「絆」のレベルは相当難しいものです。" in res_style["full_ge10"]
    assert "「絆」のレベルは相当むずかしいものです。" in res_style["full_ge10"]
    assert res_style["meta"]["unique_10gram_shingles"] > 0

    # 2. Raw benchmark JSON list schema with original_text + context_text + expected_output
    bench_p = tmp_path / "ajimee_raw.json"
    bench_p.write_text(
        json.dumps(
            [
                {
                    "context_text": "前文脈",
                    "right_context_text": "",
                    "expected_output": ["変換結果テキストテスト"],
                    "original_text": "前文脈変換結果テキストテスト後続原文を含む長い文。",
                }
            ],
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    res_bench = extract_eval_file(bench_p)
    assert res_bench["meta"]["parsed_coverage_pct"] == 100.0
    assert "前文脈変換結果テキストテスト後続原文を含む長い文。" in res_bench["exact_texts"]

    # 3. Unknown schema MUST raise ValueError instead of silently extracting 0 targets
    bad_p = tmp_path / "bad_schema.jsonl"
    bad_p.write_text(json.dumps({"foo": "bar"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Extraction coverage failure"):
        extract_eval_file(bad_p)
