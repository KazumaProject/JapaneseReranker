"""Tests for SentencePiece + HuggingFace PreTrainedTokenizerFast training and round-trip."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
import sentencepiece as spm
from transformers import AutoTokenizer, PreTrainedTokenizerFast

from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    FIM_SPECIAL_TOKENS,
    TokenizerConfig,
    load_tokenizer,
    main,
    train_and_save_tokenizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"
TEST_VOCAB_SIZE = 1000


@pytest.fixture(scope="module")
def trained_tokenizer_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out_dir = tmp_path_factory.mktemp("fim_tokenizer")
    config = replace(
        TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH),
        vocab_size=TEST_VOCAB_SIZE,
        hard_vocab_limit=False,
    )
    train_and_save_tokenizer(
        input_paths=SAMPLE_CORPUS,
        output_dir=out_dir,
        config=config,
    )
    return out_dir


def test_yaml_config_matches_plan_spec() -> None:
    cfg = TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH)
    assert cfg.vocab_size == 12000
    assert cfg.model_type == "unigram"
    assert cfg.byte_fallback is True
    assert cfg.split_by_unicode_script is True
    assert cfg.add_dummy_prefix is False
    assert cfg.remove_extra_whitespaces is False
    assert cfg.normalization_rule_name == "identity"
    assert cfg.fim_special_tokens == ("<PRE>", "<SUF>", "<READ>", "<MID>", "<END>")


def test_saved_files_and_hf_reload(trained_tokenizer_dir: Path) -> None:
    assert (trained_tokenizer_dir / "tokenizer.model").is_file()
    assert (trained_tokenizer_dir / "tokenizer.vocab").is_file()
    assert (trained_tokenizer_dir / "tokenizer.json").is_file()
    assert (trained_tokenizer_dir / "tokenizer_config.json").is_file()

    fast_tok = load_tokenizer(trained_tokenizer_dir)
    auto_tok = AutoTokenizer.from_pretrained(str(trained_tokenizer_dir))

    assert isinstance(fast_tok, PreTrainedTokenizerFast)
    assert isinstance(auto_tok, PreTrainedTokenizerFast)
    assert len(fast_tok) == len(auto_tok)

    for tok in FIM_SPECIAL_TOKENS:
        assert tok in fast_tok.all_special_tokens
        assert fast_tok.convert_tokens_to_ids(tok) == auto_tok.convert_tokens_to_ids(tok)


def test_dod_fim_sample_special_tokens_atomic_and_exact_roundtrip(
    trained_tokenizer_dir: Path,
) -> None:
    """Phase 1 DoD: <PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END> keeps all 5 special tokens
    as single tokens and reconstructs the exact original string."""
    tokenizer = load_tokenizer(trained_tokenizer_dir)
    text = "<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END>"

    tokens = tokenizer.tokenize(text)
    ids = tokenizer.encode(text)

    for special in FIM_SPECIAL_TOKENS:
        assert tokens.count(special) == 1, f"Expected single token for {special}, got {tokens}"
        special_id = tokenizer.convert_tokens_to_ids(special)
        assert special_id != tokenizer.unk_token_id
        assert special_id in tokenizer.all_special_ids
        assert ids.count(special_id) == 1

    assert tokens[0] == "<PRE>"
    assert tokens[-1] == "<END>"
    assert tokenizer.decode(ids, skip_special_tokens=False) == text
    assert tokenizer.decode(ids, skip_special_tokens=True) == "昨日へ行ったはし橋"


@pytest.mark.parametrize(
    "text",
    [
        "<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END>",
        "<PRE>昨日<SUF><READ>はし<MID>橋<END>",
        "<PRE><SUF><READ>はし<MID>箸<END>",
        "<PRE>Mac M2 環境で<SUF>テスト<READ>らーめん<MID>ラーメン<END>",
        "全角１２３と半角123と長音ーと   複数スペース",
        "改行あり\nタブ\tあり",
    ],
)
def test_sentencepiece_and_hf_exact_parity(trained_tokenizer_dir: Path, text: str) -> None:
    tokenizer = load_tokenizer(trained_tokenizer_dir)
    sp = spm.SentencePieceProcessor(model_file=str(trained_tokenizer_dir / "tokenizer.model"))

    sp_ids = sp.encode(text, out_type=int)
    hf_ids = tokenizer.encode(text)
    hf_ids_no_special = tokenizer.encode(text, add_special_tokens=False)

    assert hf_ids == sp_ids
    assert hf_ids_no_special == sp_ids
    assert tokenizer.decode(hf_ids, skip_special_tokens=False) == text


def test_byte_fallback_for_unseen_characters_and_emojis(trained_tokenizer_dir: Path) -> None:
    tokenizer = load_tokenizer(trained_tokenizer_dir)
    text = "<PRE>希少漢字𠮷野家<SUF>絵文字🚀✨<READ>よしのや<MID>𠮷野家<END>"

    ids = tokenizer.encode(text)
    tokens = tokenizer.tokenize(text)

    assert tokenizer.unk_token_id not in ids
    assert any(tok.startswith("<0x") and tok.endswith(">") for tok in tokens)
    assert tokenizer.decode(ids, skip_special_tokens=False) == text


def test_prefix_candidate_concatenation_consistency(trained_tokenizer_dir: Path) -> None:
    """Prefix and candidate suffix must tokenize identically whether encoded separately
    (as in Phase 6 KV-cache sharing) or as a single concatenated string."""
    tokenizer = load_tokenizer(trained_tokenizer_dir)
    prefix = "<PRE>昨日<SUF>へ行った<READ>はし<MID>"
    for candidate in ("橋<END>", "箸<END>", "端<END>", "はし<END>"):
        full_ids = tokenizer.encode(prefix + candidate)
        split_ids = tokenizer.encode(prefix) + tokenizer.encode(candidate)
        assert split_ids == full_ids


def test_split_by_unicode_script_prevents_latin_japanese_mixed_tokens(
    trained_tokenizer_dir: Path,
) -> None:
    sp = spm.SentencePieceProcessor(model_file=str(trained_tokenizer_dir / "tokenizer.model"))
    for i in range(sp.get_piece_size()):
        piece = sp.id_to_piece(i)
        if piece.startswith("<") and piece.endswith(">"):
            continue
        cleaned = piece.replace("▁", "")
        has_ascii_alpha = any("A" <= ch <= "Z" or "a" <= ch <= "z" for ch in cleaned)
        has_japanese = any(
            "\u3040" <= ch <= "\u309f"  # Hiragana
            or "\u30a0" <= ch <= "\u30ff"  # Katakana
            or "\u4e00" <= ch <= "\u9fff"  # CJK Unified Ideographs
            for ch in cleaned
        )
        assert not (has_ascii_alpha and has_japanese), (
            f"Found token mixing Latin and Japanese scripts: {piece!r}"
        )


def test_cli_entrypoint_smoke(tmp_path: Path) -> None:
    out_dir = tmp_path / "cli_out"
    main(
        [
            "--input",
            str(SAMPLE_CORPUS),
            "--output",
            str(out_dir),
            "--config",
            str(DEFAULT_CONFIG_PATH),
            "--vocab-size",
            str(TEST_VOCAB_SIZE),
            "--no-hard-vocab-limit",
        ]
    )

    tokenizer = load_tokenizer(out_dir)
    text = "<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END>"
    assert tokenizer.decode(tokenizer.encode(text), skip_special_tokens=False) == text
