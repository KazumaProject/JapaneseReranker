"""Offline tests for AJIMEE-Bench and Anthy benchmark preparation and formatting."""

from __future__ import annotations

import json
from pathlib import Path

from python.data.generate_fim import LeakFilter
from python.eval.benchmark_ajimee import (
    SPLIT_NO_CONTEXT,
    SPLIT_WITH_CONTEXT,
    load_ajimee_examples,
)
from python.eval.benchmark_anthy import load_anthy_examples
from python.eval.prepare_benchmarks import (
    main as prepare_main,
)
from python.eval.prepare_benchmarks import (
    parse_ajimee_items,
    parse_anthy_corpus_text,
    parse_anthy_pipe_line,
    prepare_benchmarks,
)

SAMPLE_AJIMEE_RAW = [
    {
        "index": "7",
        "context_text": "男性青年誌で描くことが多いが、男性",
        "input": "セイネンシデカクコトノリユウトシテ",
        "expected_output": [
            "青年誌で描くことの理由として",
            "青年誌で書くことの理由として",
        ],
        "original_text": "男性青年誌で描くことが多いが、男性青年誌で描くことの理由として指摘がある。",
    },
    {
        "index": "15",
        "context_text": "",
        "input": "タトエバチョッコウザヒョウヘイメン",
        "expected_output": [
            "例えば直交座標平面",
            "たとえば直交座標平面",
        ],
        "original_text": "例えば直交座標平面上の任意の点の原点からの距離。",
    },
]

SAMPLE_ANTHY_TEXT = """#
# public domain test fixture
|あつい|おちゃを|のみながら|あつい|ほんを|よむ| |熱い|お茶を|飲みながら|厚い|本を|読む|
|あした|れいの|かいしゃの|ひとが|がっこうに|くるらしい| |明日|例の|会社の|人が|学校に|来るらしい|
ありがたいです |ありがたいです|
|あきの|よながに|だらだらと|こーどを|かく| |秋の|夜長に|だらだらと|コードを|書く|
"""


def test_parse_ajimee_items_normalizes_reading_and_preserves_acceptable_answers() -> None:
    items = parse_ajimee_items(SAMPLE_AJIMEE_RAW)
    assert len(items) == 2

    first, second = items
    assert first["id"] == "ajimee-7"
    assert first["left"] == "男性青年誌で描くことが多いが、男性"
    assert first["reading"] == "せいねんしでかくことのりゆうとして"
    assert first["acceptable_answers"] == [
        "青年誌で描くことの理由として",
        "青年誌で書くことの理由として",
    ]
    assert first["has_context"] is True
    assert "指摘がある" in first["sentence"]

    assert second["id"] == "ajimee-15"
    assert second["left"] == ""
    assert second["reading"] == "たとえばちょっこうざひょうへいめん"
    assert second["has_context"] is False


def test_parse_anthy_pipe_line_and_bidirectional_extraction() -> None:
    assert parse_anthy_pipe_line("# comment") is None
    assert parse_anthy_pipe_line("ありがたいです |ありがたいです|") is None

    parsed = parse_anthy_pipe_line(
        "|あつい|おちゃを|のみながら|あつい|ほんを|よむ| |熱い|お茶を|飲みながら|厚い|本を|読む|"
    )
    assert parsed is not None
    r_segs, s_segs = parsed
    assert len(r_segs) == len(s_segs) == 6

    # Default: 1 representative bidirectional segment per sentence
    items = parse_anthy_corpus_text(SAMPLE_ANTHY_TEXT, source_name="corpus2")
    assert len(items) == 3
    for rec in items:
        assert rec["left"] != ""
        assert rec["right"] != ""
        assert rec["target"] != rec["reading"]
        assert rec["sentence"].startswith(rec["left"])
        assert rec["target"] in rec["sentence"]

    # all_segments=True emits all converted bunsetsu spans
    all_items = parse_anthy_corpus_text(
        SAMPLE_ANTHY_TEXT,
        source_name="corpus2",
        all_segments=True,
    )
    assert len(all_items) > len(items)
    assert any(r["reading"] == "こーどを" and r["target"] == "コードを" for r in all_items)


def test_prepare_benchmarks_offline_compat_with_eval_and_leak_filter(tmp_path: Path) -> None:
    def mock_fetcher(url: str) -> str:
        if "evaluation_items.json" in url:
            return json.dumps(SAMPLE_AJIMEE_RAW, ensure_ascii=False)
        if "corpus.1.txt" in url:
            return SAMPLE_ANTHY_TEXT
        return "# empty\n"

    result = prepare_benchmarks(
        output_dir=tmp_path,
        anthy_corpora=(1, 2),
        fetcher=mock_fetcher,
    )
    assert result.ajimee_path == tmp_path / "ajimee.jsonl"
    assert result.anthy_path == tmp_path / "anthy.jsonl"
    assert result.ajimee_count == 2
    assert result.anthy_count == 3

    # Must load seamlessly with Phase 4 benchmark_ajimee.py & benchmark_anthy.py
    ajimee_examples = load_ajimee_examples(result.ajimee_path)
    assert len(ajimee_examples) == 2
    assert ajimee_examples[0].group == SPLIT_WITH_CONTEXT
    assert ajimee_examples[1].group == SPLIT_NO_CONTEXT

    anthy_examples = load_anthy_examples(result.anthy_path)
    assert len(anthy_examples) == 3
    assert all(ex.left and ex.right for ex in anthy_examples)

    # Must work directly with Phase 2 LeakFilter (--leak-files)
    leak_filter = LeakFilter.from_files([result.ajimee_path, result.anthy_path], min_match_chars=15)
    assert leak_filter.is_leaked("熱いお茶を飲みながら厚い本を読む") is True
    assert leak_filter.is_leaked("男性青年誌で描くことが多いが、男性青年誌で描くことの理由として") is True
    assert leak_filter.is_leaked("まったく関係のない新しい日本語のテスト文です。") is False


def test_prepare_benchmarks_manual_raw_file_mode_and_cli(tmp_path: Path) -> None:
    raw_ajimee = tmp_path / "raw_ajimee.json"
    raw_ajimee.write_text(json.dumps(SAMPLE_AJIMEE_RAW, ensure_ascii=False), encoding="utf-8")

    raw_anthy_tsv = tmp_path / "manual_anthy.tsv"
    raw_anthy_tsv.write_text(
        "# left\treading\ttarget\tright\n昨日は\tはし\t橋\tを渡った。\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_bench"
    prepare_main(
        [
            "--output-dir",
            str(out_dir),
            "--ajimee-raw-file",
            str(raw_ajimee),
            "--anthy-raw-file",
            str(raw_anthy_tsv),
        ]
    )

    assert (out_dir / "ajimee.jsonl").is_file()
    assert (out_dir / "anthy.jsonl").is_file()

    anthy_items = [
        json.loads(line)
        for line in (out_dir / "anthy.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(anthy_items) == 1
    assert anthy_items[0]["left"] == "昨日は"
    assert anthy_items[0]["reading"] == "はし"
    assert anthy_items[0]["target"] == "橋"
    assert anthy_items[0]["right"] == "を渡った。"
