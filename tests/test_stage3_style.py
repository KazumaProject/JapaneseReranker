"""Tests for extensible orthography style prefixes, Stage 3 data generation, and C++ parity."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from python.data.generate_stage3_style import generate_stage3_style_dataset
from python.eval.scorer import ExternalCLIScorer, PyTorchFimScorer
from python.train.prose import (
    build_prose_prefix_ids,
    build_prose_style_prefix_ids,
    resolve_prose_bos_id,
    truncate_prose_prefix_for_candidate,
)
from python.train.style import (
    STYLE_FORMAL,
    STYLE_KANA,
    STYLE_NONE,
    STYLE_STANDARD,
    find_orthography_matches,
    normalize_style_prefix,
)
from python.train.train_stage2 import Stage2ListwiseDataset


def test_normalize_style_prefix_aliases_and_extensibility() -> None:
    assert normalize_style_prefix(None) == STYLE_NONE
    assert normalize_style_prefix("") == STYLE_NONE
    assert normalize_style_prefix("none") == STYLE_NONE
    assert normalize_style_prefix("default") == STYLE_NONE
    assert normalize_style_prefix("standard") == STYLE_STANDARD
    assert normalize_style_prefix("標準") == STYLE_STANDARD
    assert normalize_style_prefix("kana") == STYLE_KANA
    assert normalize_style_prefix("かな") == STYLE_KANA
    assert normalize_style_prefix("formal") == STYLE_FORMAL
    assert normalize_style_prefix("硬め") == STYLE_FORMAL
    # Arbitrary future extensions pass through cleanly without code changes.
    assert normalize_style_prefix("[分野:IT]") == "[分野:IT]"
    assert normalize_style_prefix("[表記:かな][分野:IT]") == "[表記:かな][分野:IT]"
    assert normalize_style_prefix("【文体:敬語】") == "【文体:敬語】"
    assert normalize_style_prefix("分野:医療") == "[分野:医療]"


def test_find_orthography_matches_all_tiers_and_guards() -> None:
    # Tier 1: formal noun + safety guard against kanji compounds
    m_koto = find_orthography_matches("大事な", "がある", ["こと", "事", "琴"], 0)
    assert len(m_koto) == 1
    assert m_koto[0].rule_id == "koto"
    assert m_koto[0].style_to_cand_idx == {
        STYLE_STANDARD: 0,
        STYLE_KANA: 0,
        STYLE_FORMAL: 1,
    }

    # Safety guard: 事柄 must NOT be matched as 事/こと
    assert find_orthography_matches("重要な", "です", ["事柄", "こと柄"], 0) == []

    # Safety guard: verbal negation 食べない must NOT be matched as 食べ無い
    assert find_orthography_matches("あまり", "です", ["食べない", "食べ無い"], 0) == []
    # Adjective 無い after が MUST match
    m_nai = find_orthography_matches("時間が", "です", ["ない", "無い"], 0)
    assert len(m_nai) == 1 and m_nai[0].rule_id == "nai"

    # Tier 2: soft adjective distinguishes かな vs 標準/硬め
    m_ii = find_orthography_matches("今日は", "天気", ["いい", "良い", "胃"], 0)
    assert len(m_ii) == 1
    assert m_ii[0].style_to_cand_idx == {
        STYLE_KANA: 0,
        STYLE_STANDARD: 1,
        STYLE_FORMAL: 1,
    }

    # Tier 3: Arabic vs Kanji numeral with counter (excluding idiomatic 一度/1度)
    m_num = find_orthography_matches("開始から", "経過", ["2週間", "二週間"], 0)
    assert len(m_num) == 1 and m_num[0].tier == "tier3_num"
    assert m_num[0].style_to_cand_idx == {
        STYLE_KANA: 0,
        STYLE_STANDARD: 0,
        STYLE_FORMAL: 1,
    }
    assert find_orthography_matches("もう", "試す", ["一度", "1度"], 0) == []

    # Tier 4: katakana vs kanji
    m_kata = find_orthography_matches("新しい", "を買う", ["カバン", "鞄"], 0)
    assert len(m_kata) == 1 and m_kata[0].tier == "tier4_kata"

    # Tier 5: okurigana
    m_okuri = find_orthography_matches("部屋を", "予定", ["片付ける", "片づける"], 0)
    assert m_okuri and m_okuri[0].tier == "tier5_okuri"
    assert m_okuri[0].style_to_cand_idx == {
        STYLE_KANA: 1,
        STYLE_STANDARD: 0,
        STYLE_FORMAL: 0,
    }


def test_prose_style_prefix_pinning_and_dataset() -> None:
    model_dir = Path("artifacts/hf_models/v4_xsmall")
    if not model_dir.is_dir():
        pytest.skip("Local v4_xsmall tokenizer not present.")
    tok = AutoTokenizer.from_pretrained(str(model_dir))
    bos_id = resolve_prose_bos_id(tok)

    # Empty style matches untagged behavior identically.
    p_plain, has_l = build_prose_prefix_ids(tok, "今日は", style="")
    p_none, has_l2 = build_prose_prefix_ids(tok, "今日は", style="none")
    assert p_plain == p_none and has_l is True and has_l2 is True

    # Style prefix stays pinned at front even when left context exceeds seq_len budget.
    style_ids = build_prose_style_prefix_ids(tok, "standard")
    assert len(style_ids) >= 3
    long_left = "とても長い日本語の文脈テキストが続きます。" * 4
    prefix_ids, has_long = build_prose_prefix_ids(tok, long_left, style="standard")
    assert has_long is True
    assert prefix_ids[0] == bos_id
    assert prefix_ids[1 : 1 + len(style_ids)] == style_ids

    trimmed = truncate_prose_prefix_for_candidate(
        prefix_ids,
        cand_len=10,
        seq_len=24,
        bos_id=bos_id,
        pinned_prefix_len=1 + len(style_ids),
    )
    assert len(trimmed) == 14
    assert trimmed[: 1 + len(style_ids)] == [bos_id, *style_ids]

    # Empty left with style preserves has_left=False so candidate keeps leading ▁.
    p_empty_left, has_empty = build_prose_prefix_ids(tok, "", style="[分野:IT]")
    assert has_empty is False
    assert p_empty_left[0] == bos_id and len(p_empty_left) > 1

    # Stage2ListwiseDataset reads optional style field cleanly.
    ds = Stage2ListwiseDataset(
        records=[
            {
                "left": "今日は",
                "right": "天気",
                "reading": "いい",
                "candidates": ["いい", "良い"],
                "label": 0,
                "style": "kana",
            },
            {
                "left": "今日は",
                "right": "天気",
                "reading": "いい",
                "candidates": ["いい", "良い"],
                "label": 1,
            },
        ],
        tokenizer=tok,
        mode="prose",
        seq_len=64,
    )
    item_styled = ds[0]
    item_plain = ds[1]
    assert item_styled["prefix_lens"][0] > item_plain["prefix_lens"][0]


def test_generate_stage3_style_dataset_synthetic(tmp_path: Path) -> None:
    src = tmp_path / "src.jsonl"
    rows = []
    for i in range(60):
        rows.append(
            {
                "left": f"例文{i}では大事な",
                "right": "がある",
                "reading": "こと",
                "candidates": ["こと", "事", "琴"],
                "label": 0,
                "teacher_scores": [-1.0, -1.2, -5.0],
            }
        )
        rows.append(
            {
                "left": f"川{i}にかかる",
                "right": "を渡る",
                "reading": "はし",
                "candidates": ["橋", "箸", "端"],
                "label": 0,
                "teacher_scores": [-1.0, -4.0, -3.5],
            }
        )
    src.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    out_train = tmp_path / "train.jsonl"
    out_val = tmp_path / "val.jsonl"
    stats = generate_stage3_style_dataset(
        input_paths=[src],
        output_train_path=out_train,
        output_val_path=out_val,
        benchmark_paths=[],
        max_per_rule_train=100,
        rare_tier_upsample_floor=0,
        replay_target=20,
        val_hash_pct=20,
        seed=7,
    )
    assert stats["train_style_rows"] > 0
    assert stats["train_replay_rows"] == 20
    assert stats["val_rows"] > 0

    train_recs = [json.loads(line) for line in out_train.read_text(encoding="utf-8").splitlines()]
    val_recs = [json.loads(line) for line in out_val.read_text(encoding="utf-8").splitlines()]
    train_keys = {(r["left"], r["right"]) for r in train_recs}
    val_keys = {(r["left"], r["right"]) for r in val_recs}
    assert train_keys.isdisjoint(val_keys)


def test_pytorch_and_cpp_style_prefix_parity() -> None:
    model_dir = Path("artifacts/hf_models/v4_xsmall")
    gguf_path = Path("artifacts/gguf/v4_xsmall-f16.gguf")
    cli_bin = Path("cpp/build/ime_reranker_cli")
    if not (model_dir.is_dir() and gguf_path.is_file() and cli_bin.is_file()):
        pytest.skip("v4_xsmall HF/GGUF or C++ CLI not built locally.")

    pt = PyTorchFimScorer.from_pretrained(model_dir, device="cpu", mode="prose", alpha=0.7)
    cpp = ExternalCLIScorer([str(cli_bin), "--model", str(gguf_path), "--threads", "4"], alpha=0.7)

    cases = [
        ("今日は", "天気ですね", "いい", ["いい", "良い", "胃"], "kana"),
        ("今日は", "天気ですね", "いい", ["いい", "良い", "胃"], "formal"),
        ("", "よろしくお願いします", "ほんじつは", ["本日は", "本日葉"], "standard"),
        ("最新の", "技術を使う", "えーあい", ["AI", "愛"], "[分野:IT]"),
        ("川にかかる", "を渡る", "はし", ["橋", "箸", "端"], ""),
    ]
    with cpp:
        for left, right, reading, cands, style in cases:
            pt_scores = pt.score_candidates(left, right, reading, cands, style=style)
            cpp_scores = cpp.score_candidates(left, right, reading, cands, style=style)
            max_diff = max(abs(a - b) for a, b in zip(pt_scores, cpp_scores, strict=True))
            assert max_diff < 0.05, f"Parity mismatch for style={style!r}: {pt_scores} vs {cpp_scores}"
            assert max(range(len(cands)), key=lambda i: pt_scores[i]) == max(
                range(len(cands)), key=lambda i: cpp_scores[i]
            )
