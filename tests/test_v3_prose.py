"""Unit tests for v3 Bidirectional Prose Reranker, vocab pruning, and long punctuated data."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from tokenizers import Tokenizer as HFTokenizer
from tokenizers.models import Unigram
from tokenizers.normalizers import Replace
from tokenizers.normalizers import Sequence as NormSequence
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from python.data.generate_v3_long import _morphemes_to_reading
from python.eval.scorer import PyTorchFimScorer
from python.export.prune_vocab import build_sentencepiece_model_proto, select_kept_token_ids
from python.train.prose import (
    build_prose_candidate_ids,
    build_prose_prefix_ids,
    encode_prose_segment,
    truncate_prose_prefix_for_candidate,
)
from python.train.train_stage2 import Stage2Config, train_stage2


def _build_tiny_unigram_tokenizer(tmp_path: Path) -> PreTrainedTokenizerFast:
    vocab = [
        ("<unk>", -10.0),
        ("<s>", -10.0),
        ("</s>", -10.0),
        ("<pad>", -10.0),
        ("▁", -2.0),
        ("川", -2.0),
        ("に", -1.5),
        ("か", -1.5),
        ("る", -1.5),
        ("橋", -2.0),
        ("箸", -2.5),
        ("端", -2.5),
        ("を", -1.5),
        ("渡", -2.0),
        ("っ", -1.5),
        ("た", -1.5),
        ("。", -1.5),
        ("、", -1.5),
        ("「", -2.0),
        ("」", -2.0),
        ("お", -1.5),
        ("は", -1.5),
        ("よ", -1.5),
        ("う", -1.5),
        ("縦", -2.0),
        ("五", -2.0),
        ("十", -2.0),
    ]
    tok = HFTokenizer(Unigram(vocab, unk_id=0, byte_fallback=False))
    tok.normalizer = NormSequence([Replace(" ", "▁")])
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    tok_dir = tmp_path / "tiny_tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(tok_dir))
    return PreTrainedTokenizerFast.from_pretrained(str(tok_dir))


def test_prose_tokenization_prefix_and_continuation(tmp_path: Path) -> None:
    tok = _build_tiny_unigram_tokenizer(tmp_path)
    prefix_ids, has_left = build_prose_prefix_ids(tok, "川にかかる")
    assert has_left is True
    assert prefix_ids[0] == tok.bos_token_id
    # Leading dummy prefix ▁ must be present at start of left context.
    assert prefix_ids[1] == tok.convert_tokens_to_ids("▁")

    cont_ids = build_prose_candidate_ids(tok, "橋", "を渡った。", has_left=True)
    # Continuation must NOT start with dummy prefix ▁.
    assert cont_ids[0] == tok.convert_tokens_to_ids("橋")

    no_left_prefix, has_left_empty = build_prose_prefix_ids(tok, "")
    assert has_left_empty is False
    assert no_left_prefix == [tok.bos_token_id]
    no_left_cand = build_prose_candidate_ids(tok, "橋", "を渡った。", has_left=False)
    assert no_left_cand[0] == tok.convert_tokens_to_ids("▁")

    # Prefix truncation preserves BOS at index 0.
    trimmed = truncate_prose_prefix_for_candidate(
        [1, 10, 11, 12, 13, 14], cand_len=4, seq_len=7, bos_id=1
    )
    assert trimmed == [1, 13, 14]
    assert encode_prose_segment(tok, "", with_dummy_prefix=True) == []


def test_prune_vocab_preserves_specials_bytes_and_top_freq() -> None:
    vocab = [
        ["<unk>", -127.5],
        ["<s>", -127.5],
        ["</s>", -127.5],
        ["<0x00>", -127.5],
        ["<0x41>", -127.5],
        ["あ", -5.0],
        ["橋", -6.0],
        ["rare_ru", -9.0],
        ["東京", -4.0],
    ]
    counts = Counter({6: 500, 8: 200, 7: 1})
    kept = select_kept_token_ids(vocab, special_ids={0, 1, 2}, token_counts=counts, target_vocab_size=8)
    assert 0 in kept and 1 in kept and 2 in kept
    assert 3 in kept and 4 in kept  # byte tokens preserved
    assert 5 in kept  # protected single hiragana
    assert 6 in kept and 8 in kept  # top freq tokens kept
    assert 7 not in kept  # lowest freq non-protected dropped

    pruned_vocab = [(vocab[i][0], float(vocab[i][1])) for i in kept]
    mp = build_sentencepiece_model_proto(
        pruned_vocab,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=-1,
        special_ids={0, 1, 2},
    )
    assert len(mp.pieces) == 8
    assert mp.trainer_spec.byte_fallback is True


def test_stage2_prose_training_and_scorer_end_to_end(tmp_path: Path) -> None:
    tok = _build_tiny_unigram_tokenizer(tmp_path)
    tok_dir = tmp_path / "tiny_tok"

    cfg_json = tmp_path / "tiny_model.json"
    cfg_json.write_text(
        json.dumps(
            {
                "vocab_size": len(tok),
                "hidden_size": 32,
                "intermediate_size": 64,
                "num_hidden_layers": 2,
                "num_attention_heads": 2,
                "num_key_value_heads": 2,
                "max_position_embeddings": 64,
            }
        ),
        encoding="utf-8",
    )

    # Save a tiny base checkpoint so ref_kl_lambda works too.
    base_dir = tmp_path / "base_ckpt"
    base_model = LlamaForCausalLM(LlamaConfig.from_json_file(str(cfg_json)))
    base_model.save_pretrained(str(base_dir))
    tok.save_pretrained(str(base_dir))

    data_path = tmp_path / "stage2_prose.jsonl"
    samples = [
        {
            "left": "川にかかる",
            "right": "を渡った。",
            "reading": "はし",
            "candidates": ["橋", "箸", "端"],
            "label": 0,
            "viterbi_scores": [-1000.0, -1500.0, -2000.0],
            "teacher_scores": [-10.0, -20.0, -18.0],
        },
        {
            "left": "",
            "right": "。",
            "reading": "おはよう",
            "candidates": ["「おはよう」", "おはよう"],
            "label": 0,
            "viterbi_scores": [-1200.0, -1000.0],
            "teacher_scores": [-8.0, -12.0],
        },
    ]
    data_path.write_text(
        "\n".join(json.dumps(s, ensure_ascii=False) for s in samples) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "stage2_out"
    train_cfg = Stage2Config(
        input_paths=(data_path,),
        tokenizer_dir=tok_dir,
        output_dir=out_dir,
        model_path_or_config=base_dir,
        mode="prose",
        seq_len=48,
        max_candidates=5,
        length_penalty_alpha=0.0,
        lm_loss_lambda=0.1,
        use_viterbi_fusion=True,
        fusion_cost_weight=1.0,
        fusion_rank_weight=0.5,
        teacher_kd_lambda=0.3,
        ref_kl_lambda=0.05,
        batch_size=2,
        gradient_accumulation_steps=1,
        max_steps=2,
        device="cpu",
    )
    res = train_stage2(train_cfg)
    assert res.global_step == 2
    assert (out_dir / "config.json").is_file()

    scorer = PyTorchFimScorer.from_pretrained(out_dir, device="cpu", alpha=0.0)
    assert scorer.mode == "prose"
    scores = scorer.score_candidates("川にかかる", "を渡った。", "はし", ["橋", "箸", "端"])
    assert len(scores) == 3
    assert all(isinstance(s, float) for s in scores)


def test_morphemes_to_reading_preserves_japanese_punctuation() -> None:
    from sudachipy import Dictionary, Tokenizer

    tok = Dictionary().create()
    ms = list(tok.tokenize("昨日は、橋を渡った。", Tokenizer.SplitMode.C))
    reading = _morphemes_to_reading(ms)
    assert reading is not None
    assert "、" in reading
    assert "。" in reading
    assert reading.endswith("。")
