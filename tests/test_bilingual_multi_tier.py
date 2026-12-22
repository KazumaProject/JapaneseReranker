"""Unit tests for bilingual mixed dataset decontamination, clean-runtime imports, and SLXB tokenization."""

from __future__ import annotations

import builtins
import importlib
import json
import sys
from pathlib import Path

import pytest

from python.data.generate_bilingual_mixed import StrictBenchmarkBlacklist
from python.train.train_lex_bigram import (
    _tokenize_line_with_ascii_spans,
    fnv1a_64_utf16,
    is_ascii_bilingual_surface,
)
from python.train.train_stage2 import Stage2Config


def test_strict_benchmark_blacklist_blocks_exact_and_10char_shingles(tmp_path: Path) -> None:
    bench = tmp_path / "ajimee_mock.jsonl"
    bench.write_text(
        json.dumps(
            {
                "id": "ajimee-1",
                "left": "男性青年誌で",
                "right": "",
                "reading": "かくことのりゆう",
                "expected": ["描くことの理由", "書くことの理由"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    bl = StrictBenchmarkBlacklist(shingle_len=10)
    bl.load_jsonl(bench)

    assert bl.is_contaminated("男性青年誌で描くことの理由を考察する")
    assert bl.is_contaminated("男性青年誌で書くことの理由について")
    assert not bl.is_contaminated("GitHubに新しいリポジトリを公開する")


def test_ascii_bilingual_tokenization_preserves_adjacent_japanese_particles() -> None:
    def fake_jp_seg(chunk: str, *_args):
        return [(ch, "助詞" if ch in "ではをの" else "名詞") for ch in chunk]

    import python.train.train_lex_bigram as tlb

    orig = tlb._segment_jp_chunk
    try:
        tlb._segment_jp_chunk = fake_jp_seg  # type: ignore[assignment]
        toks = _tokenize_line_with_ascii_spans("UTF-8で保存しNode.jsを動かす", None, None, None)
    finally:
        tlb._segment_jp_chunk = orig  # type: ignore[assignment]

    surfaces = [s for s, _ in toks]
    assert "UTF-8" in surfaces
    assert "Node.js" in surfaces
    assert is_ascii_bilingual_surface("UTF-8")
    assert is_ascii_bilingual_surface("Node.js")
    assert not is_ascii_bilingual_surface("of")
    assert not is_ascii_bilingual_surface("III")
    assert not is_ascii_bilingual_surface("Kubernetes")  # > 8 UTF-16 code units


def test_fnv1a_64_utf16_known_vectors() -> None:
    assert fnv1a_64_utf16("Google") != fnv1a_64_utf16("google")
    assert fnv1a_64_utf16("UTF-8") > 0


def test_clean_colab_import_without_sudachipy_or_scipy(monkeypatch: pytest.MonkeyPatch) -> None:
    real_import = builtins.__import__
    blocked = {"sudachipy", "fugashi", "scipy"}

    def guarded_import(name: str, *args, **kwargs):
        if name.split(".")[0] in blocked:
            raise ModuleNotFoundError(f"Simulated missing package: {name}")
        return real_import(name, *args, **kwargs)

    for mod in list(sys.modules):
        if mod.split(".")[0] in blocked or mod in (
            "python.data.generate_fim",
            "python.eval.scorer",
            "python.eval.eval_official_benchmarks",
            "python.train.run_bilingual_multi_tier",
        ):
            monkeypatch.delitem(sys.modules, mod, raising=False)

    monkeypatch.setattr(builtins, "__import__", guarded_import)

    m1 = importlib.import_module("python.data.generate_fim")
    m2 = importlib.import_module("python.eval.eval_official_benchmarks")
    m3 = importlib.import_module("python.train.run_bilingual_multi_tier")
    assert m1.format_fim_prefix("A", "B", "はし") == "<PRE>A<SUF>B<READ>はし<MID>"
    assert "ajimee_v2_all" in m2.EXPECTED_OFFICIAL_COUNTS
    assert set(m3.MOBILE_TIER_SPECS) == {"nano_29m", "balanced_35m", "pro_75m"}


def test_stage2_bilingual_configs_load_cleanly() -> None:
    repo = Path(__file__).resolve().parents[1]
    for fname, expected_mode in (
        ("train_bilingual_nano_29m.yaml", "fim"),
        ("train_bilingual_balanced_35m.yaml", "prose"),
        ("train_bilingual_pro_75m.yaml", "prose"),
    ):
        cfg = Stage2Config.from_yaml(
            repo / "configs" / fname,
            input_paths=[Path("dummy.jsonl")],
            tokenizer_dir=Path("tok"),
            output_dir=Path("out"),
        )
        assert cfg.mode == expected_mode
        assert cfg.dtype == "bf16"
