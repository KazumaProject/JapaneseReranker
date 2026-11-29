"""Tests for Stage 2 N-best generation and unique-reading batch-cache pipeline."""

from __future__ import annotations

import json
from pathlib import Path

from python.data.converters import (
    KotlinCLIConverter,
    MockIMEConverter,
    is_kana_only,
    is_valid_hiragana_reading,
)
from python.data.generate_fim import (
    MAX_LEFT_CHARS,
    MAX_RIGHT_CHARS,
    FimGenerationConfig,
    generate_fim_jsonl,
)
from python.data.generate_nbest import (
    CATEGORY_AMBIGUOUS_CORRECT,
    CATEGORY_KANA_TARGET,
    CATEGORY_MISCONVERSION,
    NbestGenerationConfig,
    build_reading_cache,
    extract_unique_readings,
    generate_nbest_jsonl,
    generate_nbest_samples,
    main,
    run_nbest_pipeline,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"


def test_unique_reading_batch_cache_pipeline_end_to_end(tmp_path: Path) -> None:
    fim_jsonl = tmp_path / "stage1_fim.jsonl"
    generate_fim_jsonl(
        SAMPLE_CORPUS,
        fim_jsonl,
        config=FimGenerationConfig(samples_per_sentence=4, seed=42),
    )

    work_dir = tmp_path / "work"
    out_jsonl = tmp_path / "stage2_nbest.jsonl"
    converter = MockIMEConverter()
    config = NbestGenerationConfig(top_k=10, enforce_ratio=True, seed=42)

    readings_file, cache_file, stats = run_nbest_pipeline(
        fim_jsonl_path=fim_jsonl,
        work_dir=work_dir,
        output_path=out_jsonl,
        converter=converter,
        config=config,
    )

    assert readings_file.is_file()
    assert cache_file.is_file()
    assert out_jsonl.is_file()

    # Step 1 check: unique, sorted, hiragana-normalized readings
    readings = [
        line.strip()
        for line in readings_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(readings) > 0
    assert readings == sorted(set(readings))
    assert all(is_valid_hiragana_reading(r) for r in readings)

    # Step 2 check: reading_to_nbest.jsonl covers every unique reading
    cache_conv = KotlinCLIConverter.from_cache(cache_file)
    assert len(cache_conv) == len(readings)

    # Step 3 check: Stage 2 JSONL schema, label integrity, char limits, all 3 buckets populated
    assert stats.output_samples > 0
    assert stats.selected_counts[CATEGORY_MISCONVERSION] > 0
    assert stats.selected_counts[CATEGORY_AMBIGUOUS_CORRECT] > 0
    assert stats.selected_counts[CATEGORY_KANA_TARGET] > 0

    records = [
        json.loads(line)
        for line in out_jsonl.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(records) == stats.output_samples

    fim_by_key = {
        (r["left"], r["right"], r["reading"]): r["target"]
        for r in (
            json.loads(line)
            for line in fim_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    for rec in records:
        assert set(rec.keys()) == {"left", "right", "reading", "candidates", "label"}
        assert len(rec["left"]) <= MAX_LEFT_CHARS
        assert len(rec["right"]) <= MAX_RIGHT_CHARS
        assert is_valid_hiragana_reading(rec["reading"])
        assert 2 <= len(rec["candidates"]) <= 10
        assert 0 <= rec["label"] < len(rec["candidates"])

        # Label must point to the exact candidate list entry matching the ground-truth target
        expected_target = fim_by_key.get((rec["left"], rec["right"], rec["reading"]))
        if expected_target is not None:
            assert rec["candidates"][rec["label"]] == expected_target


def test_excludes_samples_when_target_missing_from_topk() -> None:
    converter = MockIMEConverter(
        dictionary={
            "はし": ["箸", "橋"],  # "端" is NOT in Top-K
            "たんいつ": ["単一"],  # only 1 candidate (< min_candidates=2)
        },
        include_defaults=False,
        fallback_to_kana=False,
    )
    fim_items = [
        {"left": "昨日は", "right": "を渡った", "reading": "はし", "target": "橋"},  # label=1 kept
        {"left": "道の", "right": "を歩く", "reading": "はし", "target": "端"},  # missing -> excluded
        {"left": "", "right": "", "reading": "たんいつ", "target": "単一"},  # 1 cand -> excluded
        {"left": "", "right": "", "reading": "みち", "target": "道"},  # no cands -> excluded
    ]

    samples, stats = generate_nbest_samples(
        fim_items,
        converter=converter,
        config=NbestGenerationConfig(top_k=10, enforce_ratio=False),
    )
    assert stats.total_input_samples == 4
    assert stats.excluded_missing_from_topk == 2
    assert stats.excluded_too_few_candidates == 1
    assert len(samples) == 1
    assert samples[0].candidates[samples[0].label] == "橋"
    assert samples[0].label == 1


def test_sampling_ratio_60_30_10_exact_allocation() -> None:
    converter = MockIMEConverter(
        dictionary={
            "はし": ["箸", "橋", "端", "はし"],
            "らーめん": ["ラーメン", "らーめん"],
        },
        include_defaults=False,
        fallback_to_kana=False,
    )
    fim_items = []
    # 30 misconversions (target="橋" is at index 1)
    for i in range(30):
        fim_items.append({"left": f"文{i}", "right": "を渡る", "reading": "はし", "target": "橋"})
    # 30 ambiguous_correct (target="箸" is at index 0, 4 candidates)
    for i in range(30):
        fim_items.append({"left": f"文{i}", "right": "を使う", "reading": "はし", "target": "箸"})
    # 30 kana_target (target="ラーメン" is kana-only)
    for i in range(30):
        fim_items.append(
            {"left": f"文{i}", "right": "を食べる", "reading": "らーめん", "target": "ラーメン"}
        )

    samples, stats = generate_nbest_samples(
        fim_items,
        converter=converter,
        config=NbestGenerationConfig(enforce_ratio=True, max_samples=20, seed=7),
    )
    assert len(samples) == 20
    assert stats.selected_counts[CATEGORY_MISCONVERSION] == 12  # 60%
    assert stats.selected_counts[CATEGORY_AMBIGUOUS_CORRECT] == 6  # 30%
    assert stats.selected_counts[CATEGORY_KANA_TARGET] == 2  # 10%

    mis_count = sum(
        1 for s in samples if not is_kana_only(s.candidates[s.label]) and s.label > 0
    )
    amb_count = sum(
        1 for s in samples if not is_kana_only(s.candidates[s.label]) and s.label == 0
    )
    kana_count = sum(1 for s in samples if is_kana_only(s.candidates[s.label]))
    assert (mis_count, amb_count, kana_count) == (12, 6, 2)


def test_step_by_step_and_cli_modes(tmp_path: Path) -> None:
    fim_jsonl = tmp_path / "fim.jsonl"
    generate_fim_jsonl(
        SAMPLE_CORPUS,
        fim_jsonl,
        config=FimGenerationConfig(samples_per_sentence=3, seed=99),
    )

    readings_path = tmp_path / "unique_readings.txt"
    cache_path = tmp_path / "reading_to_nbest.jsonl"
    out_step = tmp_path / "stage2_step.jsonl"
    out_cli = tmp_path / "stage2_cli.jsonl"

    # Manual 3-step API
    extract_unique_readings(fim_jsonl, readings_path)
    build_reading_cache(readings_path, cache_path, converter=MockIMEConverter(), top_k=10)
    stats = generate_nbest_jsonl(fim_jsonl, cache_path, out_step)
    assert stats.output_samples > 0
    assert out_step.is_file()

    # CLI pipeline smoke test
    main(
        [
            "--mode",
            "pipeline",
            "--fim-jsonl",
            str(fim_jsonl),
            "--work-dir",
            str(tmp_path / "cli_work"),
            "--output",
            str(out_cli),
            "--converter",
            "mock",
            "--seed",
            "99",
        ]
    )
    assert out_cli.is_file()
    cli_lines = [line for line in out_cli.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(cli_lines) > 0
