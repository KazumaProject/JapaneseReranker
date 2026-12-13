"""Unit tests for JIS1 kanji-protected vocabulary pruning and Ridge-grafted expansion."""

from __future__ import annotations

from collections import Counter

import torch

from python.export.expand_vocab import fit_ridge_projection, select_expanded_base_ids
from python.export.prune_vocab import is_jis1_kanji, is_jis2_kanji, select_kept_token_ids


def test_is_jis1_and_jis2_kanji() -> None:
    # Everyday JIS1 kanji that were previously dropped in 16k v6_xsmall
    for ch in ("飴", "惣", "掃", "購", "抵", "抹", "魅", "橋"):
        assert is_jis1_kanji(ch), f"Expected JIS1 kanji: {ch}"
        assert not is_jis2_kanji(ch)

    # Common JIS2 kanji (e.g. Revised Joyo kanji in JIS2)
    for ch in ("曖", "鬱", "餃", "彙", "筐", "毀"):
        assert is_jis2_kanji(ch), f"Expected JIS2 kanji: {ch}"
        assert not is_jis1_kanji(ch)

    # Non-kanji and multi-char tokens must be False
    for tok in ("あ", "ア", "A", "▁飴", "東京", "…", ""):
        assert not is_jis1_kanji(tok)
        assert not is_jis2_kanji(tok)


def test_select_kept_token_ids_protects_zero_count_jis1_kanji_and_punct() -> None:
    vocab = [
        ["<unk>", -127.5],
        ["<s>", -127.5],
        ["</s>", -127.5],
        ["<0x00>", -127.5],
        ["飴", -11.0],       # JIS1 kanji with zero count
        ["惣", -11.5],       # JIS1 kanji with zero count
        ["…", -9.0],         # Japanese punctuation with zero count
        ["rare_ascii", -5.0],  # Non-protected junk
        ["東京", -4.0],       # High-freq compound
    ]
    counts = Counter({8: 500, 7: 10})
    kept = select_kept_token_ids(vocab, special_ids={0, 1, 2}, token_counts=counts, target_vocab_size=8)
    assert kept == [0, 1, 2, 3, 4, 5, 6, 8]
    assert 7 not in kept


def test_select_expanded_base_ids_is_strict_superset_with_jis1_and_jis2() -> None:
    base_vocab = [
        ["<unk>", -127.5],
        ["<s>", -127.5],
        ["</s>", -127.5],
        ["あ", -5.0],
        ["飴", -10.0],     # missing JIS1
        ["曖", -11.0],     # missing JIS2 (high freq)
        ["鬱", -12.0],     # missing JIS2 (low freq)
        ["東京", -4.0],    # missing Japanese compound
        ["foo_bar", -3.0], # missing ASCII
    ]
    existing = {"<unk>", "<s>", "</s>", "あ"}
    counts = Counter({5: 100, 6: 1, 7: 50, 8: 200})
    kept, summary = select_expanded_base_ids(
        base_vocab,
        existing_pieces=existing,
        token_counts=counts,
        target_vocab_size=7,
        max_jis2_kanji=1,
    )
    # Must keep existing (0,1,2,3) + missing JIS1 (4) + top-1 JIS2 (5) + Japanese compound (7) over ASCII (8).
    assert kept == [0, 1, 2, 3, 4, 5, 7]
    assert summary["added_jis1_kanji"] == 1
    assert summary["added_jis2_kanji"] == 1
    assert summary["added_other_ja_tokens"] == 1


def test_fit_ridge_projection_recovers_linear_map() -> None:
    g = torch.Generator().manual_seed(0)
    src = torch.randn(128, 32, generator=g)
    true_w = torch.randn(32, 16, generator=g) * 0.25
    dst = src @ true_w + 0.01 * torch.randn(128, 16, generator=g)
    w_hat, val_cos, norm_ratio = fit_ridge_projection(src, dst, ridge_lambda=1e-2)
    assert w_hat.shape == (32, 16)
    assert val_cos > 0.99
    assert 0.9 <= norm_ratio <= 1.1
