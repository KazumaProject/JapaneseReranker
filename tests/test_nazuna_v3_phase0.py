"""Comprehensive Phase 0 unit tests for Nazuna v3 vocab pruning, Minitron, Stage 1.5 KD, teacher precompute, and GGUF."""

from __future__ import annotations

import json
import math
import os
import random
import subprocess
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch
from sentencepiece import sentencepiece_model_pb2 as spm_pb2
from tokenizers import Tokenizer, decoders, models, pre_tokenizers
from transformers import AutoTokenizer, LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from python.eval.eval_phase0_v3 import evaluate_v3_checkpoint, paired_bootstrap_diff
from python.export.minitron_prune import (
    MINITRON_PRESETS,
    cluster_heads_balanced,
    collect_calibration_importance,
    prune_model_minitron,
)
from python.export.prune_vocab import (
    V3_CONTROL_TOKENS,
    V3_CONTROL_UNIGRAM_SCORE,
    blend_untied_to_tied_embeddings,
    prune_model_vocab,
)
from python.export.verify_gguf import (
    NAZUNA_V3_MODES_KEY,
    NAZUNA_V3_MODES_VALUE,
    patch_gguf_tokenizer_metadata,
    verify_gguf_file,
)
from python.train import precompute_teacher as teacher
from python.train.prose import encode_prose_segment
from python.train.stage15_distill import (
    Stage15Config,
    _select_next_mode_by_deficit,
    align_prose_batch_for_kd,
    build_teacher_to_student_id,
    compute_pure_ce_loss,
    compute_student_jsd_ce_loss,
    compute_teacher_marginal_probs,
    run_stage15_interleaved,
)
from python.train.v3_modes import (
    build_v3_convert_ids,
    build_v3_prose_ids,
    build_v3_spm_fim_ids,
    inject_flick_typo,
    resolve_v3_control_ids,
)


def _create_synthetic_unigram_model(
    out_dir: Path,
    *,
    extra_pieces: list[tuple[str, float]] | None = None,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    num_kv_heads: int = 4,
    tie_word_embeddings: bool = False,
) -> tuple[Path, int]:
    """Create a realistic tiny HF Unigram + LlamaForCausalLM checkpoint with byte tokens & Japanese pieces."""
    out_dir.mkdir(parents=True, exist_ok=True)
    vocab: list[tuple[str, float]] = [
        ("<unk>", 0.0),
        ("<s>", 0.0),
        ("</s>", 0.0),
        ("<pad>", 0.0),
    ]
    for b in range(256):
        vocab.append((f"<0x{b:02X}>", -10.0))

    base_chars = list(
        "▁<>[]/:_ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
        "あいうえおかきくけこさしすせそたちつてとなにぬねのはひふへほまみむめもやゆよらりるれろわをんー"
        "昨日東京橋駅箸行食表記標準かな硬め退寮届鈴木スズキ。、"
    )
    seen = {p for p, _ in vocab}
    for ch in base_chars:
        if ch not in seen:
            vocab.append((ch, -4.0))
            seen.add(ch)
    for mult in (
        "▁昨日", "▁東京", "▁橋", "昨日", "東京", "橋", "退寮", "退寮届", "鈴木", "スズキ", "標準",
        "▁標準", "行った", "食べた", "▁はし", "はし", "たいりょうとどけ", "すずき",
    ):
        if mult not in seen:
            vocab.append((mult, -2.5))
            seen.add(mult)
    if extra_pieces:
        for p, s in extra_pieces:
            if p not in seen:
                vocab.append((p, s))
                seen.add(p)

    tok_backend = Tokenizer(models.Unigram(vocab, unk_id=0, byte_fallback=True))
    tok_backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    tok_backend.decoder = decoders.Metaspace(replacement="▁", prepend_scheme="always")

    fast_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    fast_tok.save_pretrained(out_dir)

    cfg = LlamaConfig(
        vocab_size=len(vocab),
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        tie_word_embeddings=tie_word_embeddings,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
    )
    torch.manual_seed(42)
    model = LlamaForCausalLM(cfg)
    if not tie_word_embeddings:
        with torch.no_grad():
            model.get_input_embeddings().weight.mul_(0.1)
            model.get_output_embeddings().weight.mul_(1.5)
    model.save_pretrained(out_dir)
    return out_dir, len(vocab)


def test_prune_vocab_v3_control_tokens_and_injection_immunity(tmp_path: Path) -> None:
    extra = [(f"語彙{i}", -3.0 - 0.01 * i) for i in range(60)] + [
        ("▁稀語彙", -6.0),
        ("超稀語彙", -6.5),
    ]
    src_dir, orig_v = _create_synthetic_unigram_model(
        tmp_path / "src_model", extra_pieces=extra, tie_word_embeddings=False
    )
    corpus = tmp_path / "corpus.txt"
    corpus.write_text("昨日は東京駅へ行った。\n鈴木さんは退寮届を出した。\n" * 10, encoding="utf-8")

    target_v = orig_v - 20
    out_dir = tmp_path / "pruned_v3"
    stats = prune_model_vocab(
        model_id=str(src_dir),
        corpus_paths=[corpus],
        output_dir=out_dir,
        target_vocab_size=target_v,
        tie_embeddings=True,
        v3_control_tokens=True,
        local_files_only=True,
    )
    assert stats["pruned_vocab_size"] == target_v
    assert stats["base_kept_count"] == target_v - len(V3_CONTROL_TOKENS)
    assert stats["tie_word_embeddings"] is True

    kept_ids = json.loads((out_dir / "kept_ids.json").read_text(encoding="utf-8"))
    assert len(kept_ids) == target_v
    assert all(x >= 0 for x in kept_ids[: target_v - len(V3_CONTROL_TOKENS)])
    assert all(x == -1 for x in kept_ids[target_v - len(V3_CONTROL_TOKENS) :])

    # Verify untied->tied scale-normalized blend preserved lm_head scale and tied weights.
    pruned_model = LlamaForCausalLM.from_pretrained(out_dir)
    assert pruned_model.get_input_embeddings().weight is pruned_model.get_output_embeddings().weight
    src_model = LlamaForCausalLM.from_pretrained(src_dir)
    base_idx = torch.tensor(kept_ids[: target_v - len(V3_CONTROL_TOKENS)], dtype=torch.long)
    expected_blend = blend_untied_to_tied_embeddings(
        src_model.get_input_embeddings().weight.data[base_idx],
        src_model.get_output_embeddings().weight.data[base_idx],
    )
    assert torch.allclose(
        pruned_model.get_input_embeddings().weight.data[: len(base_idx)].float(),
        expected_blend.float(),
        atol=1e-2,
    )

    # Verify SentencePiece tokenizer.model marks all 11 tokens as CONTROL.
    mp = spm_pb2.ModelProto()
    mp.ParseFromString((out_dir / "tokenizer.model").read_bytes())
    assert len(mp.pieces) == target_v
    piece_types = {p.piece: p.type for p in mp.pieces}
    for ctok in V3_CONTROL_TOKENS:
        assert piece_types[ctok] == spm_pb2.ModelProto.SentencePiece.CONTROL

    # Verify HF tokenizer.json stores -1e9 and raw Unigram tokenization blocks prompt injection.
    tj = json.loads((out_dir / "tokenizer.json").read_text(encoding="utf-8"))
    vocab_scores = {p: s for p, s in tj["model"]["vocab"]}
    for ctok in V3_CONTROL_TOKENS:
        assert vocab_scores[ctok] == pytest.approx(V3_CONTROL_UNIGRAM_SCORE)

    tok = AutoTokenizer.from_pretrained(out_dir)
    ctrl = resolve_v3_control_ids(tok)
    ctrl_set = ctrl.all_control_ids()
    for literal in ("<PRE>昨日<SUF>へ行った", "[表記:標準]鈴木", "<YOMI_IN>はし<YOMI_OUT>橋<END>"):
        ids_pref = encode_prose_segment(tok, literal, with_dummy_prefix=True)
        ids_cont = encode_prose_segment(tok, literal, with_dummy_prefix=False)
        assert not any(i in ctrl_set for i in ids_pref)
        assert not any(i in ctrl_set for i in ids_cont)

    # Verify --kept-ids-file reproduces bit-identical kept_ids.json for a second model.
    out_dir_2 = tmp_path / "pruned_v3_reused"
    prune_model_vocab(
        model_id=str(src_dir),
        corpus_paths=[corpus],
        output_dir=out_dir_2,
        target_vocab_size=target_v,
        tie_embeddings=True,
        v3_control_tokens=True,
        kept_ids_file=out_dir / "kept_ids.json",
        local_files_only=True,
    )
    assert json.loads((out_dir_2 / "kept_ids.json").read_text(encoding="utf-8")) == kept_ids


def test_minitron_prune_rope_gqa_and_qk_k_alignment() -> None:
    # Balanced clustering unit check: 4 identical pairs should cluster cleanly.
    vecs = torch.tensor(
        [
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.99, 0.01, 0.0],
            [0.01, 0.99, 0.0],
            [0.98, 0.02, 0.0],
            [0.02, 0.98, 0.0],
        ]
    )
    clusters = cluster_heads_balanced(vecs, num_groups=2)
    assert sorted(sorted(c) for c in clusters) == [[0, 2, 4], [1, 3, 5]]

    # High-like geometry: H=1024 -> 768, Q=8 -> 6, KV=8 -> 2, head_dim=128 preserved, QK_K=256 aligned.
    cfg_440 = LlamaConfig(
        vocab_size=512,
        hidden_size=1024,
        intermediate_size=1024,
        num_hidden_layers=2,
        num_attention_heads=8,
        num_key_value_heads=8,
        tie_word_embeddings=False,
    )
    torch.manual_seed(7)
    model_440 = LlamaForCausalLM(cfg_440)
    imp = collect_calibration_importance(model_440, None, [])
    pruned_high, stats = prune_model_minitron(
        model_440,
        target_hidden_size=768,
        target_intermediate_size=512,
        target_num_heads=6,
        target_num_kv_heads=2,
        tie_embeddings=True,
        importance=imp,
        enforce_qk_k_alignment=True,
    )
    assert stats["head_dim"] == 128
    assert stats["hidden_size"] == 768
    assert stats["num_attention_heads"] == 6
    assert stats["num_key_value_heads"] == 2
    assert stats["qk_k_aligned"] is True
    assert pruned_high.get_input_embeddings().weight is pruned_high.get_output_embeddings().weight

    # Verify both cached and uncached forward passes succeed cleanly with GQA KV=2.
    with torch.inference_mode():
        inp = torch.tensor([[1, 5, 10, 20]], dtype=torch.long)
        out_nocache = pruned_high(input_ids=inp, use_cache=False).logits
        out_p1 = pruned_high(input_ids=inp[:, :2], use_cache=True)
        out_p2 = pruned_high(
            input_ids=inp[:, 2:], past_key_values=out_p1.past_key_values, use_cache=True
        ).logits
        assert torch.allclose(out_nocache[:, 2:, :], out_p2, atol=1e-4)

    # Non-256 aligned or RoPE-breaking geometry must be rejected.
    with pytest.raises(ValueError, match="QK_K alignment"):
        prune_model_minitron(
            model_440,
            target_hidden_size=640,
            target_intermediate_size=512,
            target_num_heads=5,
            target_num_kv_heads=1,
            enforce_qk_k_alignment=True,
        )
    with pytest.raises(ValueError, match="RoPE head_dim"):
        prune_model_minitron(
            model_440,
            target_hidden_size=768,
            target_intermediate_size=512,
            target_num_heads=8,
            target_num_kv_heads=2,
            enforce_qk_k_alignment=True,
        )


def test_v3_modes_tokenization_and_truncation_contracts(tmp_path: Path) -> None:
    src_dir, orig_v = _create_synthetic_unigram_model(tmp_path / "src_tok")
    corpus = tmp_path / "c.txt"
    corpus.write_text("昨日は橋へ行った。\n", encoding="utf-8")
    v3_dir = tmp_path / "v3_tok"
    prune_model_vocab(
        str(src_dir),
        [corpus],
        v3_dir,
        target_vocab_size=orig_v,
        v3_control_tokens=True,
        local_files_only=True,
    )
    tok = AutoTokenizer.from_pretrained(v3_dir)
    ctrl = resolve_v3_control_ids(tok)

    # CONVERT target MUST always use ▁=0 even when left == "".
    conv_ids, conv_mask = build_v3_convert_ids(
        tok, ctrl, left="", right="", reading="たいりょうとどけ", target="退寮届", style="standard"
    )
    out_pos = conv_ids.index(ctrl.yomi_out)
    target_ids = conv_ids[out_pos + 1 : -1]
    assert target_ids == encode_prose_segment(tok, "退寮届", with_dummy_prefix=False)
    assert conv_ids[-1] == ctrl.end
    assert conv_mask[:out_pos] == [False] * out_pos
    assert conv_mask[out_pos:] == [True] * (len(target_ids) + 1)
    assert not tok.convert_ids_to_tokens(target_ids[0]).startswith("▁")
    assert not tok.decode(target_ids).startswith(" ")

    # SPM-FIM boundary truncation with long right AND long left must NEVER exceed max_seq_len.
    long_left = "昨日東京駅" * 30
    long_right = "へ行った東京駅昨日" * 10
    fim_bound_ids, _, _ = build_v3_spm_fim_ids(
        tok, ctrl, left=long_left, candidate="退寮届", right=long_right, style="standard", max_seq_len=16
    )
    assert len(fim_bound_ids) <= 16
    assert fim_bound_ids[0] == ctrl.bos and fim_bound_ids[1] == ctrl.style_standard and fim_bound_ids[-1] == ctrl.end

    # SPM-FIM truncation MUST keep [BOS, STYLE, <SUF>, right, <PRE>] pinned and trim only left.
    long_left = "昨日東京駅" * 30
    fim_ids, fim_mask, raw_cand_len = build_v3_spm_fim_ids(
        tok, ctrl, left=long_left, candidate="橋", right="へ行った", style="standard", max_seq_len=24
    )
    assert len(fim_ids) <= 24
    assert fim_ids[0] == ctrl.bos
    assert fim_ids[1] == ctrl.style_standard
    assert fim_ids[2] == ctrl.suf
    right_toks = encode_prose_segment(tok, "へ行った", with_dummy_prefix=False)
    assert fim_ids[3 : 3 + len(right_toks)] == right_toks
    assert fim_ids[3 + len(right_toks)] == ctrl.pre
    assert fim_ids[-1] == ctrl.end
    assert sum(fim_mask) == raw_cand_len + 1  # cand + <END>

    # PROSE mode uses ▁=1 on cand iff left == "".
    p_empty_ids, _ = build_v3_prose_ids(tok, ctrl, "", "橋")
    p_ctx_ids, _ = build_v3_prose_ids(tok, ctrl, "昨日", "橋")
    assert p_empty_ids[1:] == encode_prose_segment(tok, "橋", with_dummy_prefix=True)
    assert p_ctx_ids[-len(encode_prose_segment(tok, "橋", with_dummy_prefix=False)) :] == encode_prose_segment(
        tok, "橋", with_dummy_prefix=False
    )

    # Flick typo mutator returns valid non-empty string and mutates dakuten-only strings reliably.
    mut = inject_flick_typo("ありがとございます", random.Random(123))
    assert len(mut) == len("ありがとございます")
    assert mut != "ありがとございます"
    for seed_i in range(20):
        mut_d = inject_flick_typo("がぎぐげご", random.Random(seed_i))
        assert mut_d != "がぎぐげご"


def test_stage15_oov_mapping_jsd_alignment_and_dual_student_step(tmp_path: Path) -> None:
    extra = [(f"語彙{i}", -3.0 - 0.01 * i) for i in range(40)] + [
        ("▁稀語彙", -6.0),
        ("稀語彙", -6.5),
    ]
    teacher_dir, orig_v = _create_synthetic_unigram_model(
        tmp_path / "teacher", extra_pieces=extra, hidden_size=64, intermediate_size=128
    )
    corpus = tmp_path / "prose.txt"
    corpus.write_text(
        "昨日は東京駅へ行った。\n鈴木さんは退寮届を出した。\n昨日は橋を食べた。\n" * 20,
        encoding="utf-8",
    )
    student_a = tmp_path / "student_a"
    student_b = tmp_path / "student_b"
    target_v = orig_v - 15
    prune_model_vocab(
        str(teacher_dir),
        [corpus],
        student_a,
        target_vocab_size=target_v,
        tie_embeddings=True,
        v3_control_tokens=True,
        local_files_only=True,
    )
    prune_model_vocab(
        str(teacher_dir),
        [corpus],
        student_b,
        target_vocab_size=target_v,
        tie_embeddings=True,
        v3_control_tokens=True,
        kept_ids_file=student_a / "kept_ids.json",
        local_files_only=True,
    )

    t_tok = AutoTokenizer.from_pretrained(teacher_dir)
    s_tok = AutoTokenizer.from_pretrained(student_a)
    ctrl = resolve_v3_control_ids(s_tok)
    kept_ids = json.loads((student_a / "kept_ids.json").read_text(encoding="utf-8"))

    t2s, map_stats = build_teacher_to_student_id(t_tok, s_tok, kept_ids)
    assert t2s.shape == (orig_v,)
    assert map_stats["kept_exact_count"] == target_v - len(V3_CONTROL_TOKENS)
    assert not any(int(x) in ctrl.all_control_ids() for x in t2s.tolist())

    # Verify causal [STYLE] alignment + teacher kept_ids assertion.
    kept_t = torch.tensor(kept_ids, dtype=torch.long)
    sample_toks = [ctrl.bos, *encode_prose_segment(s_tok, "昨日は東京駅", with_dummy_prefix=True)]
    aligned = align_prose_batch_for_kd(
        [sample_toks],
        kept_ids_tensor=kept_t,
        student_pad_id=3,
        teacher_pad_id=3,
        style_token_id=ctrl.style_standard,
    )
    assert int(aligned["student_logit_offset"].item()) == 1
    assert aligned["student_input_ids"][0, 1].item() == ctrl.style_standard
    assert aligned["student_input_ids"][0, 2:].tolist() == sample_toks[1:]
    assert aligned["targets"][0].tolist() == sample_toks[1:]

    with pytest.raises(ValueError, match="CONTROL token"):
        align_prose_batch_for_kd(
            [[ctrl.bos, ctrl.pre, sample_toks[1]]],
            kept_ids_tensor=kept_t,
            student_pad_id=3,
            teacher_pad_id=3,
        )

    # Verify fp32 marginal handles padded teacher lm_head (config.vocab_size == len(tokenizer) + 10,
    # matching real llm-jp-3 99,584 vs 99,574) AND puts exact 0.0 mass on CONTROL tokens.
    t_model = LlamaForCausalLM.from_pretrained(teacher_dir).eval()
    t_model.resize_token_embeddings(orig_v + 10)
    assert t_model.get_output_embeddings().weight.shape[0] == orig_v + 10
    p_t_tau = compute_teacher_marginal_probs(
        t_model,
        aligned["teacher_input_ids"],
        aligned["teacher_attention_mask"],
        aligned["active_mask"],
        t2s,
        student_vocab_size=target_v,
        temperature=1.5,
        chunk_size=2,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    ctrl_indices = sorted(ctrl.all_control_ids())
    assert torch.all(p_t_tau[:, ctrl_indices] == 0.0)
    assert torch.allclose(p_t_tau.sum(dim=-1), torch.ones(p_t_tau.shape[0]), atol=1e-5)

    s_logits = torch.randn((p_t_tau.shape[0], target_v), requires_grad=True)
    loss, ce_val, jsd_val = compute_student_jsd_ce_loss(
        s_logits, aligned["targets"][aligned["active_mask"]], p_t_tau, temperature=1.5, chunk_size=2
    )
    assert math.isfinite(ce_val) and math.isfinite(jsd_val)
    assert 0.0 <= jsd_val <= math.log(2.0) + 1e-4
    loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()

    # End-to-end dual-student 65:15:20 active-target-token interleaved smoke run + Phase 0.5 eval smoke test.
    conv_jsonl = tmp_path / "convert.jsonl"
    conv_rows = [
        {"left": "昨日", "right": "へ行った", "reading": "はし", "candidates": ["橋", "箸"], "label": 0},
        {"left": "", "right": "を出した", "reading": "たいりょうとどけ", "candidates": ["退寮届", "橋"], "label": 0},
        {"left": "東京", "right": "", "reading": "すずき", "candidates": ["鈴木", "スズキ"], "label": 0},
    ]
    conv_jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in conv_rows) + "\n", encoding="utf-8")

    out_a = tmp_path / "kd_a"
    out_b = tmp_path / "kd_b"
    cfg = Stage15Config(
        teacher_model=str(teacher_dir),
        student_dirs=(str(student_a), str(student_b)),
        output_dirs=(str(out_a), str(out_b)),
        prose_corpus_paths=(str(corpus),),
        convert_jsonl_paths=(str(conv_jsonl),),
        target_tokens=300,
        max_seq_len=64,
        batch_size=2,
        aux_batch_size=4,
        micro_steps_per_opt=4,
        task_target_ratios=(0.65, 0.15, 0.20),
        task_loss_weights=(1.0, 1.0, 1.0),
        lm_head_chunk_size=16,
        log_every_steps=1,
        save_every_tokens=0,
        save_every_steps=1,
        keep_milestone_tokens=(150,),
        device_spec="cpu",
    )
    summary = run_stage15_interleaved(cfg)
    assert summary["opt_steps"] >= 1
    assert (out_a / "kept_ids.json").is_file()
    assert (out_b / "stage15_summary.json").is_file()
    assert (out_a / "milestone_150" / "config.json").is_file()
    spec = summary["loss_normalization_spec"]
    assert spec["token_unit"] == "active_predicted_target_tokens"
    assert spec["realized_target_token_counts"]["prose"] > 0
    assert spec["realized_target_token_counts"]["spm_fim"] > 0
    assert spec["realized_target_token_counts"]["convert"] > 0
    assert len(summary["loss_history"]) >= 1

    # Also verify 0-teacher pure-CONVERT mode works cleanly without loading any teacher model.
    out_conv = tmp_path / "kd_conv_only"
    cfg_conv = Stage15Config(
        teacher_model="",
        student_dirs=(str(student_a),),
        output_dirs=(str(out_conv),),
        prose_corpus_paths=(),
        convert_jsonl_paths=(str(conv_jsonl),),
        target_tokens=40,
        max_seq_len=64,
        batch_size=2,
        aux_batch_size=4,
        micro_steps_per_opt=2,
        task_target_ratios=(0.0, 0.0, 1.0),
        task_loss_weights=(1.0, 1.0, 1.0),
        lm_head_chunk_size=16,
        log_every_steps=1,
        save_every_tokens=0,
        save_every_steps=0,
        resume=False,
        device_spec="cpu",
    )
    conv_summary = run_stage15_interleaved(cfg_conv)
    assert conv_summary["loss_normalization_spec"]["realized_target_token_counts"]["prose"] == 0
    assert conv_summary["loss_normalization_spec"]["realized_target_token_counts"]["convert"] >= 40

    # Verify cross-group resume mismatch is rejected loudly (prevents forged untrained checkpoints).
    with pytest.raises(ValueError, match="resume mismatch"):
        run_stage15_interleaved(
            Stage15Config(
                teacher_model="",
                student_dirs=(str(student_a), str(student_b)),
                output_dirs=(str(out_conv), str(tmp_path / "untrained_b")),
                prose_corpus_paths=(),
                convert_jsonl_paths=(str(conv_jsonl),),
                target_tokens=40,
                max_seq_len=64,
                batch_size=2,
                aux_batch_size=4,
                micro_steps_per_opt=2,
                task_target_ratios=(0.0, 0.0, 1.0),
                resume=True,
                device_spec="cpu",
            )
        )

    # Verify eval handles label=null and missing-gold rows without crashing or counting "" == "".
    null_eval = tmp_path / "null_eval.jsonl"
    null_eval.write_text(
        "\n".join(
            [
                json.dumps({"left": "昨日", "right": "へ行った", "reading": "はし", "candidates": ["橋", "箸"], "label": 0}, ensure_ascii=False),
                json.dumps({"left": "", "right": "", "reading": "はし", "candidates": ["箸", "端"], "label": None}, ensure_ascii=False),
                json.dumps({"left": "", "right": "", "reading": "すずき", "candidates": ["鈴木", "スズキ"], "label": -1}, ensure_ascii=False),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    null_res = evaluate_v3_checkpoint(out_a, null_eval, max_seq_len=64, convert_samples=10, device_spec="cpu")
    assert null_res["prose_total"] == 3
    assert null_res["oracle_total"] == 1
    assert null_res["convert_total"] == 1  # Only row 0 has non-empty gold!
    assert null_res["val_jsonl"] == str(null_eval)

    eval_res = evaluate_v3_checkpoint(out_a, conv_jsonl, max_seq_len=64, convert_samples=3, device_spec="cpu")
    assert 0.0 <= eval_res["prose_top1"] <= 1.0
    assert eval_res["spm_fim_l0_r1_total"] == 1
    assert eval_res["convert_total"] == 3
    assert eval_res["est_q4_k_mixed_q6_mib"] > 0
    assert len(eval_res["prose_hits"]) == 3
    assert len(eval_res["convert_samples"]) == 3

    # Verify paired bootstrap CI helper and H4 presets.
    pb = paired_bootstrap_diff([1, 1, 1, 0, 1, 1], [1, 0, 0, 0, 0, 1], n_resamples=400, seed=7)
    assert pb["diff_a_minus_b"] == pytest.approx(0.5)
    assert pb["ci95_low"] <= pb["diff_a_minus_b"] <= pb["ci95_high"]
    assert "H4-12L" in MINITRON_PRESETS and "H4-16L" in MINITRON_PRESETS
    assert MINITRON_PRESETS["H4-12L"].target_hidden_size == 1024
    assert MINITRON_PRESETS["H4-16L"].target_num_heads == 8

    # Verify HF-spec active-token gradient accumulation normalization:
    # sum(loss_sum_k * (1 / N_step)) equals computing mean over the concatenated micro-batches.
    s_model = LlamaForCausalLM.from_pretrained(student_a, dtype=torch.float32).train()
    id_a, mask_a = build_v3_convert_ids(s_tok, ctrl, "昨日", "へ行った", "はし", "橋")
    id_b, mask_b = build_v3_convert_ids(s_tok, ctrl, "", "を出した", "たいりょうとどけ", "退寮届")
    max_l = max(len(id_a), len(id_b))
    def _mk_tensor(pair):
        ids, mk = pair
        inp = torch.tensor([ids], dtype=torch.long)
        att = torch.ones_like(inp)
        sm = torch.tensor([mk], dtype=torch.bool)
        return inp, att, sm

    in1, at1, sm1 = _mk_tensor((id_a, mask_a))
    in2, at2, sm2 = _mk_tensor((id_b, mask_b))
    n_step = int(sm1.sum().item() + sm2.sum().item())
    s_model.zero_grad(set_to_none=True)
    l1, _ = compute_pure_ce_loss(s_model, in1, at1, sm1, device=torch.device("cpu"), dtype=torch.float32, reduction="sum")
    l2, _ = compute_pure_ce_loss(s_model, in2, at2, sm2, device=torch.device("cpu"), dtype=torch.float32, reduction="sum")
    ((l1 + l2) / float(n_step)).backward()
    grad_accum = s_model.get_input_embeddings().weight.grad.detach().clone()

    # Joint batch of both items with mean reduction must match exact token-normalized gradient.
    s_model.zero_grad(set_to_none=True)
    joint_in = torch.full((2, max_l), 3, dtype=torch.long)
    joint_at = torch.zeros((2, max_l), dtype=torch.long)
    joint_sm = torch.zeros((2, max_l - 1), dtype=torch.bool)
    for row_i, (ids, mk) in enumerate(((id_a, mask_a), (id_b, mask_b))):
        joint_in[row_i, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        joint_at[row_i, : len(ids)] = 1
        joint_sm[row_i, : len(mk)] = torch.tensor(mk, dtype=torch.bool)
    l_joint, n_joint = compute_pure_ce_loss(
        s_model, joint_in, joint_at, joint_sm, device=torch.device("cpu"), dtype=torch.float32, reduction="mean"
    )
    assert n_joint == n_step
    l_joint.backward()
    grad_joint = s_model.get_input_embeddings().weight.grad.detach().clone()
    assert torch.allclose(grad_accum, grad_joint, atol=1e-5)

    # Verify deficit mode scheduler converges tightly to 65:15:20 even with unequal batch sizes.
    counts = {"prose": 0, "spm_fim": 0, "convert": 0}
    desired = {"prose": 0.65, "spm_fim": 0.15, "convert": 0.20}
    sizes = {"prose": 1500, "spm_fim": 160, "convert": 180}
    for _ in range(300):
        m = _select_next_mode_by_deficit(desired, counts)
        counts[m] += sizes[m]
    tot_c = sum(counts.values())
    assert abs(counts["prose"] / tot_c - 0.65) < 0.02
    assert abs(counts["spm_fim"] / tot_c - 0.15) < 0.02
    assert abs(counts["convert"] / tot_c - 0.20) < 0.02


def test_precompute_teacher_chunked_kv_parity_and_crash_resume(tmp_path: Path, monkeypatch) -> None:
    model_dir, _ = _create_synthetic_unigram_model(
        tmp_path / "gqa_teacher",
        hidden_size=64,
        intermediate_size=128,
        num_layers=2,
        num_heads=4,
        num_kv_heads=2,
        tie_word_embeddings=False,
    )
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = LlamaForCausalLM.from_pretrained(model_dir).eval()

    records = [
        {"left": "昨日は東京駅で", "candidates": ["橋", "箸", "退寮届"], "right": "へ行った"},
        {"left": "", "candidates": ["鈴木", "スズキ"], "right": "さん"},
        {"left": "東京", "candidates": ["駅", "橋"], "right": ""},
    ]
    ref = teacher.score_candidates_with_teacher_model(
        model, tok, records, device=torch.device("cpu"), dtype=torch.float32,
        lm_head_chunk_size=1024, share_prefix_kv=False,
    )
    chunked = teacher.score_candidates_with_teacher_model(
        model, tok, records, device=torch.device("cpu"), dtype=torch.float32,
        lm_head_chunk_size=3, share_prefix_kv=False,
    )
    kv_shared = teacher.score_candidates_with_teacher_model(
        model, tok, records, device=torch.device("cpu"), dtype=torch.float32,
        lm_head_chunk_size=3, share_prefix_kv=True,
    )
    for r_ref, r_ch, r_kv in zip(ref, chunked, kv_shared, strict=True):
        assert r_ch == pytest.approx(r_ref, abs=1e-5)
        assert r_kv == pytest.approx(r_ref, abs=1e-4)

    # Crash-resilient multi-teacher resume: Teacher 0 finishes all 4 records, Teacher 1 crashes at 2.
    # On resume, Teacher 0 must NOT be reloaded; Teacher 1 resumes from 2 -> 4 and merges cleanly.
    loaded_models: list[str] = []
    crash_once = {"armed": True}

    def fake_load(name, **kw):
        loaded_models.append(name)
        m = LlamaForCausalLM(LlamaConfig(vocab_size=16, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2))
        m.teacher_tag = name
        return m, torch.device("cpu")

    def fake_score(m, _tok, rows, **kw):
        if m.teacher_tag == "t1" and crash_once["armed"] and any(r["idx"] >= 2 for r in rows):
            crash_once["armed"] = False
            raise RuntimeError("Simulated Colab disconnect mid-way through teacher 1")
        return [[float(r["idx"]), 0.0] if m.teacher_tag == "t0" else [0.0, float(r["idx"])] for r in rows]

    monkeypatch.setattr(teacher, "_load_teacher_model", fake_load)
    monkeypatch.setattr(teacher.AutoTokenizer, "from_pretrained", lambda _name: tok)
    monkeypatch.setattr(teacher, "score_candidates_with_teacher_model", fake_score)

    in_path = tmp_path / "in.jsonl"
    out_path = tmp_path / "merged.jsonl"
    in_path.write_text(
        "\n".join(json.dumps({"idx": i, "left": "a", "candidates": ["x", "y"]}) for i in range(4)) + "\n",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError, match="Simulated Colab disconnect"):
        teacher.precompute_teacher_jsonl(
            in_path, out_path, teacher_models=["t0", "t1"], batch_size=1, device_spec="cpu"
        )
    assert loaded_models == ["t0", "t1"]

    # Inject a simulated partial truncated JSON line at EOF of teacher_1 sidecar (mid-write crash).
    t1_sidecar = out_path.parent / f".{out_path.name}.teachers" / "teacher_1.jsonl"
    with t1_sidecar.open("a", encoding="utf-8") as fh:
        fh.write("[0.0, 1.")

    # Resume: t0 sidecar already has 4/4 lines -> must NOT reload t0; t1 truncates broken EOF & resumes!
    total = teacher.precompute_teacher_jsonl(
        in_path, out_path, teacher_models=["t0", "t1"], batch_size=1, device_spec="cpu", resume=True
    )
    assert total == 4
    assert loaded_models == ["t0", "t1", "t1"]
    merged_rows = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert [r["idx"] for r in merged_rows] == [0, 1, 2, 3]
    assert merged_rows[3]["teacher_scores_per_model"] == [[3.0, 0.0], [0.0, 3.0]]

    # Also verify non-destructive seeding: if out_path has 2 lines, t0 has 4 lines, and t1 is missing,
    # resuming must preserve all 4 lines of t0 (never truncate t0 back to 2!).
    out_path.write_text("\n".join(json.dumps(r) for r in merged_rows[:2]) + "\n", encoding="utf-8")
    t1_sidecar.unlink()
    loaded_models.clear()
    total2 = teacher.precompute_teacher_jsonl(
        in_path, out_path, teacher_models=["t0", "t1"], batch_size=1, device_spec="cpu", resume=True
    )
    assert total2 == 4
    assert loaded_models == ["t1"]

    # Verify metadata mismatch is rejected BEFORE seeding overwrites a shorter sidecar (MAJOR-3).
    t1_meta = out_path.parent / f".{out_path.name}.teachers" / "teacher_1.meta.json"
    t1_sidecar.write_text("[0.0, 0.0]\n", encoding="utf-8")
    meta_obj = json.loads(t1_meta.read_text(encoding="utf-8"))
    meta_obj["load_in_4bit"] = True
    t1_meta.write_text(json.dumps(meta_obj) + "\n", encoding="utf-8")
    out_path.write_text("\n".join(json.dumps(r) for r in merged_rows[:2]) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="metadata mismatch"):
        teacher.precompute_teacher_jsonl(
            in_path, out_path, teacher_models=["t0", "t1"], batch_size=1, device_spec="cpu", resume=True
        )

    # Verify target_total == 0 exits cleanly without FileNotFoundError (MINOR-3).
    zero_out = tmp_path / "zero.jsonl"
    assert (
        teacher.precompute_teacher_jsonl(
            in_path, zero_out, teacher_models=["t0", "t1"], max_records=0, device_spec="cpu"
        )
        == 0
    )
    assert zero_out.is_file()

    # Verify O(1) streaming _sanitize_and_count_jsonl repairs missing trailing newline & truncates garbage.
    nl_file = tmp_path / "no_nl.jsonl"
    nl_file.write_text('{"a": 1}\n{"a": 2}', encoding="utf-8")
    assert teacher._sanitize_and_count_jsonl(nl_file) == 2
    assert nl_file.read_bytes().endswith(b"\n")

    # Verify prerelease transformers version parsing (e.g. "4.50rc1" < 4.56 -> torch_dtype).
    import transformers
    from python.utils.device import from_pretrained_dtype_kwargs

    monkeypatch.setattr(transformers, "__version__", "4.50rc1")
    assert "torch_dtype" in from_pretrained_dtype_kwargs(torch.float32)
    monkeypatch.setattr(transformers, "__version__", "4.56.0")
    assert "dtype" in from_pretrained_dtype_kwargs(torch.float32)


def test_verify_gguf_v3_control_and_export_v3_mixed_q6(tmp_path: Path) -> None:
    gguf_path = tmp_path / "v3_raw.gguf"
    tokens = ["<unk>", "<s>", "</s>", "▁昨日", *V3_CONTROL_TOKENS]
    scores = [0.0, 0.0, 0.0, -1.0, *([-1000.0] * len(V3_CONTROL_TOKENS))]
    # Deliberately mark V3 tokens as USER_DEFINED initially to prove verify rejects them!
    token_types = [
        int(gguf.TokenType.UNKNOWN),
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.CONTROL),
        int(gguf.TokenType.NORMAL),
        *([int(gguf.TokenType.USER_DEFINED)] * len(V3_CONTROL_TOKENS)),
    ]
    writer = gguf.GGUFWriter(str(gguf_path), arch="llama")
    writer.add_tokenizer_model("llama")
    writer.add_token_list(tokens)
    writer.add_token_scores(scores)
    writer.add_token_types(token_types)
    writer.add_add_space_prefix(True)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_tensor("token_embd.weight", np.zeros((len(tokens), 4), dtype=np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    with pytest.raises(ValueError, match="CONTROL"):
        verify_gguf_file(gguf_path, expected_special_tokens=None)

    patch_gguf_tokenizer_metadata(gguf_path, special_tokens=None)
    report = verify_gguf_file(gguf_path, expected_special_tokens=None)
    assert report.vocab_size == len(tokens)
    assert all(t == int(gguf.TokenType.CONTROL) for t in report.special_token_types.values())
    reader = gguf.GGUFReader(str(gguf_path))
    assert str(reader.fields[NAZUNA_V3_MODES_KEY].contents()) == NAZUNA_V3_MODES_VALUE

    # Verify export_nazuna.sh USE_V3_MIXED_Q6=1 flags.
    build = tmp_path / "build/bin"
    build.mkdir(parents=True)
    exe = build / "llama-quantize"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$LOG"\ntouch "${@: -2:1}"\n')
    exe.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    (out / "nazuna-lite-f16.gguf").touch()
    log = tmp_path / "quant_args.log"
    env = dict(
        os.environ,
        LLAMA_CPP_DIR=str(tmp_path),
        LLAMA_CPP_BUILD_DIR=str(build.parent),
        PYTHON_BIN="/usr/bin/true",
        LOG=str(log),
        USE_V3_MIXED_Q6="1",
    )
    subprocess.run(
        ["bash", "python/export/export_nazuna.sh", "hf", str(out), "lite"],
        check=True,
        env=env,
    )
    q4_options = log.read_text().splitlines()[3:-3]
    assert q4_options == [
        "--tensor-type",
        r"\.ffn_down\.weight=q6_k",
        "--tensor-type",
        r"\.attn_v\.weight=q6_k",
        "--output-tensor-type",
        "Q6_K",
        "--token-embedding-type",
        "Q6_K",
    ]
