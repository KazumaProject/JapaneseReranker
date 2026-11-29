"""Tests for IME converters and reading normalization helpers."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from python.data.converters import (
    KotlinCLIConverter,
    MockIMEConverter,
    hiragana_to_katakana,
    is_kana_only,
    is_valid_hiragana_reading,
    load_nbest_cache,
    normalize_reading,
    save_nbest_cache,
)


def test_normalize_reading_katakana_to_hiragana_preserves_prolonged_mark() -> None:
    assert normalize_reading("ハシ") == "はし"
    assert normalize_reading("ラーメン") == "らーめん"
    assert normalize_reading("コンピューター") == "こんぴゅーたー"
    assert normalize_reading("ﾗｰﾒﾝ") == "らーめん"
    assert normalize_reading("ヴァイオリン") == "ゔぁいおりん"
    assert normalize_reading("はし") == "はし"
    assert normalize_reading("") == ""


def test_hiragana_katakana_helpers() -> None:
    assert hiragana_to_katakana("らーめん") == "ラーメン"
    assert is_valid_hiragana_reading("らーめん") is True
    assert is_valid_hiragana_reading("ラーメン") is False
    assert is_valid_hiragana_reading("橋") is False
    assert is_valid_hiragana_reading("") is False

    assert is_kana_only("ラーメン") is True
    assert is_kana_only("ひらがな") is True
    assert is_kana_only("ひらがなカタカナー") is True
    assert is_kana_only("橋") is False
    assert is_kana_only("Mac") is False


def test_mock_converter_lookup_and_normalization() -> None:
    converter = MockIMEConverter()
    assert converter.convert_nbest("はし") == ["箸", "橋", "端", "はし"]
    assert converter.convert_nbest("ハシ", n=2) == ["箸", "橋"]
    assert converter.convert_nbest("ラーメン") == ["ラーメン", "らーめん"]

    # Unlisted reading falls back to [hiragana, katakana]
    assert converter.convert_nbest("てすとわーど") == ["てすとわーど", "テストワード"]

    strict_mock = MockIMEConverter(
        dictionary={"はし": ["橋", "箸"]},
        include_defaults=False,
        fallback_to_kana=False,
    )
    assert strict_mock.convert_nbest("はし") == ["橋", "箸"]
    assert strict_mock.convert_nbest("みとうろく") == []


def test_kotlin_cli_converter_cache_roundtrip_and_object_format(tmp_path: Path) -> None:
    cache_path = tmp_path / "reading_to_nbest.jsonl"
    save_nbest_cache(
        {
            "ハシ": ["橋", "箸", "橋", "端"],
            "ラーメン": ["ラーメン", "らーめん"],
        },
        cache_path,
    )

    loaded = load_nbest_cache(cache_path)
    assert loaded["はし"] == ["橋", "箸", "端"]
    assert loaded["らーめん"] == ["ラーメン", "らーめん"]

    converter = KotlinCLIConverter.from_cache(cache_path)
    assert len(converter) == 2
    assert "ハシ" in converter
    assert converter.convert_nbest("ハシ", n=2) == ["橋", "箸"]
    assert converter.convert_nbest("そんざいしない") == []

    # Also verify dict-item candidate format (e.g., with Viterbi scores from kotlin-cli)
    scored_cache = tmp_path / "scored.jsonl"
    scored_cache.write_text(
        json.dumps(
            {
                "reading": "キカイ",
                "candidates": [
                    {"surface": "機械", "score": -1.2},
                    {"surface": "機会", "score": -1.5},
                ],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    scored_conv = KotlinCLIConverter.from_cache(scored_cache)
    assert scored_conv.convert_nbest("きかい") == ["機械", "機会"]


def test_kotlin_cli_converter_run_cli_batch(tmp_path: Path) -> None:
    stub_script = tmp_path / "stub_kotlin_cli.py"
    stub_script.write_text(
        """
import argparse, json
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--input", required=True)
parser.add_argument("--output", required=True)
parser.add_argument("--top-k", type=int, default=10)
args = parser.parse_args()

mapping = {"はし": ["橋", "箸", "端"], "きかい": ["機械", "機会"]}
with Path(args.input).open("r", encoding="utf-8") as fin, Path(args.output).open(
    "w", encoding="utf-8"
) as fout:
    for line in fin:
        r = line.strip()
        if r:
            cands = mapping.get(r, [r])[: args.top_k]
            fout.write(json.dumps({"reading": r, "candidates": cands}, ensure_ascii=False) + "\\n")
""",
        encoding="utf-8",
    )

    readings_file = tmp_path / "unique_readings.txt"
    readings_file.write_text("はし\nきかい\n", encoding="utf-8")
    out_cache = tmp_path / "reading_to_nbest.jsonl"

    converter = KotlinCLIConverter(cli_command=[sys.executable, str(stub_script)])
    converter.run_cli_batch(readings_file, out_cache, n=2)

    assert out_cache.is_file()
    assert converter.convert_nbest("はし") == ["橋", "箸"]
    assert converter.convert_nbest("きかい") == ["機械", "機会"]


def test_kotlin_cli_converter_run_cli_batch_errors(tmp_path: Path) -> None:
    readings_file = tmp_path / "unique_readings.txt"
    readings_file.write_text("はし\n", encoding="utf-8")

    no_cmd = KotlinCLIConverter()
    with pytest.raises(RuntimeError, match="cli_command is not configured"):
        no_cmd.run_cli_batch(readings_file, tmp_path / "out.jsonl")

    failing_cmd = KotlinCLIConverter(cli_command=[sys.executable, "-c", "import sys; sys.exit(2)"])
    with pytest.raises(RuntimeError, match="exit code 2"):
        failing_cmd.run_cli_batch(readings_file, tmp_path / "out.jsonl")
