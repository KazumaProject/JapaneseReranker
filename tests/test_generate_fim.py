"""Tests for Stage 1 FIM data generation and leak filtering."""

from __future__ import annotations

import json
from pathlib import Path

from python.data.converters.base import is_valid_hiragana_reading
from python.data.generate_fim import (
    CONTEXT_BOTH,
    CONTEXT_LEFT_ONLY,
    CONTEXT_NONE,
    GRANULARITY_KANA,
    GRANULARITY_MULTI,
    GRANULARITY_SINGLE,
    MAX_LEFT_CHARS,
    MAX_RIGHT_CHARS,
    FimGenerationConfig,
    LeakFilter,
    format_fim_sample,
    generate_fim_jsonl,
    generate_fim_samples,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"


def test_generate_fim_from_sample_corpus_and_schema(tmp_path: Path) -> None:
    out_jsonl = tmp_path / "stage1_fim.jsonl"
    config = FimGenerationConfig(samples_per_sentence=2, seed=123)
    stats = generate_fim_jsonl(SAMPLE_CORPUS, out_jsonl, config=config)

    assert out_jsonl.is_file()
    assert stats.generated_samples > 100
    assert stats.leaked_sentences == 0

    records = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == stats.generated_samples

    seen_granularities: set[str] = set()
    seen_contexts: set[str] = set()
    saw_prolonged_mark = False

    for rec in records:
        left = rec["left"]
        right = rec["right"]
        reading = rec["reading"]
        target = rec["target"]
        text = rec["text"]
        gran = rec["granularity"]
        ctx = rec["context_mode"]

        assert len(left) <= MAX_LEFT_CHARS
        assert len(right) <= MAX_RIGHT_CHARS
        assert is_valid_hiragana_reading(reading), f"Invalid hiragana reading: {reading!r}"
        assert target != ""
        assert text == format_fim_sample(left, right, reading, target)

        if "ー" in reading:
            saw_prolonged_mark = True
        if ctx == CONTEXT_LEFT_ONLY:
            assert right == ""
        elif ctx == CONTEXT_NONE:
            assert left == ""
            assert right == ""

        seen_granularities.add(gran)
        seen_contexts.add(ctx)

    assert seen_granularities == {GRANULARITY_SINGLE, GRANULARITY_MULTI, GRANULARITY_KANA}
    assert seen_contexts == {CONTEXT_BOTH, CONTEXT_LEFT_ONLY, CONTEXT_NONE}
    assert saw_prolonged_mark, "Expected at least one reading preserving prolonged mark 'ー'"


def test_context_character_limits_truncate_long_sentences() -> None:
    left_long = "あ" * 100
    right_long = "い" * 80
    sentence = f"{left_long}橋{right_long}"

    config = FimGenerationConfig(
        granularity_weights={GRANULARITY_SINGLE: 1.0, GRANULARITY_MULTI: 0.0, GRANULARITY_KANA: 0.0},
        context_weights={CONTEXT_BOTH: 1.0, CONTEXT_LEFT_ONLY: 0.0, CONTEXT_NONE: 0.0},
        samples_per_sentence=1,
        seed=7,
    )
    samples, _ = generate_fim_samples([sentence], config=config)
    assert len(samples) == 1
    sample = samples[0]
    assert sample.target == "橋"
    assert sample.reading == "はし"
    assert len(sample.left) == MAX_LEFT_CHARS
    assert len(sample.right) == MAX_RIGHT_CHARS
    assert sample.left == "あ" * MAX_LEFT_CHARS
    assert sample.right == "い" * MAX_RIGHT_CHARS


def test_granularity_and_context_drop_ratios_track_target_distribution() -> None:
    lines = [
        line.strip()
        for line in SAMPLE_CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Repeat corpus to reduce sampling variance.
    repeated = lines * 12
    config = FimGenerationConfig(samples_per_sentence=1, seed=2026)
    _, stats = generate_fim_samples(repeated, config=config)

    total = stats.generated_samples
    assert total >= 1000

    ctx_both = stats.context_mode_counts[CONTEXT_BOTH] / total
    ctx_left = stats.context_mode_counts[CONTEXT_LEFT_ONLY] / total
    ctx_none = stats.context_mode_counts[CONTEXT_NONE] / total
    assert abs(ctx_both - 0.40) < 0.05
    assert abs(ctx_left - 0.45) < 0.05
    assert abs(ctx_none - 0.15) < 0.05

    g_single = stats.granularity_counts[GRANULARITY_SINGLE] / total
    g_multi = stats.granularity_counts[GRANULARITY_MULTI] / total
    g_kana = stats.granularity_counts[GRANULARITY_KANA] / total
    # Every sentence has single & multi; kana_only appears in a subset of sentences so
    # empirical single > multi > kana holds and stays close to 50 / 35 / 15.
    assert g_single > g_multi > g_kana > 0.05


def test_leak_filter_15_char_boundary_and_file_loading(tmp_path: Path) -> None:
    bench_sentence = "昨日は橋を渡って学校へ行った。"  # 15 chars
    assert len(bench_sentence) == 15

    leak_filter = LeakFilter.from_texts([bench_sentence], min_match_chars=15)

    # Exact 15-char substring match -> leaked
    assert leak_filter.is_leaked("前置きです。昨日は橋を渡って学校へ行った。後置きです。") is True
    # Only 14-char substring overlap -> not leaked
    assert leak_filter.is_leaked("前置きです。昨日は橋を渡って学校へ行っ。別文です。") is False

    # Test loading from JSONL benchmark file (AJIMEE/Anthy style)
    bench_jsonl = tmp_path / "ajimee_bench.jsonl"
    bench_jsonl.write_text(
        json.dumps(
            {
                "left": "東京駅の近くで",
                "acceptable_answers": ["ラーメン"],
                "right": "を食べた。",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    jsonl_filter = LeakFilter.from_files([bench_jsonl], min_match_chars=15)
    assert jsonl_filter.is_leaked("東京駅の近くでラーメンを食べた。") is True
    assert jsonl_filter.is_leaked("明日は箸を使ってご飯を食べる。") is False

    # Verify leaked sentences are completely excluded from generated FIM data
    corpus_lines = [
        "東京駅の近くでラーメンを食べた。",
        "明日は箸を使ってご飯を食べる。",
    ]
    samples, stats = generate_fim_samples(corpus_lines, leak_filter=jsonl_filter)
    assert stats.total_sentences == 2
    assert stats.leaked_sentences == 1
    assert len(samples) == 1
    assert "ラーメン" not in samples[0].text


def test_generate_fim_cli_smoke(tmp_path: Path) -> None:
    bench_file = tmp_path / "bench.txt"
    bench_file.write_text("昨日は橋を渡って学校へ行った。\n", encoding="utf-8")
    out_file = tmp_path / "fim.jsonl"

    main(
        [
            "--input",
            str(SAMPLE_CORPUS),
            "--output",
            str(out_file),
            "--benchmark-files",
            str(bench_file),
            "--max-samples",
            "30",
            "--seed",
            "42",
        ]
    )

    lines = [line for line in out_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 30
    for line in lines:
        rec = json.loads(line)
        assert "昨日は橋を渡って学校へ行った。" not in f"{rec['left']}{rec['target']}{rec['right']}"
