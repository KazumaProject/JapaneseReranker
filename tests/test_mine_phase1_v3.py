"""Unit tests for Nazuna v3 Phase 1 leak-free benchmark exclusion & 150k hard-negative miner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from python.data.mine_phase1_sumire_v3 import (
    HardNegativeConfig,
    StrictBenchmarkExclusionFilter,
    _create_sudachi_tokenizer,
    _is_safe_morpheme_cut,
    detect_orthographic_variant,
    extract_phase1_prompts,
    is_hard_negative_record,
    morphemes_to_ime_reading_with_abbrevs,
    select_hard_negative_150k,
)


def test_strict_benchmark_exclusion_covers_suite_d_ajimee_anthy_and_short_benchmarks(tmp_path: Path) -> None:
    # Exact Suite D v1 JSONL schema (`left_context`, `raw_input`, `expected_surfaces`, `homophone_traps`).
    suite_d_jsonl = tmp_path / "suite_d_v1.jsonl"
    suite_d_jsonl.write_text(
        json.dumps(
            {
                "left_context": "今日は",
                "right_context": "",
                "raw_input": "ひようしたてかみをきりめ",
                "clean_prefix_reading": "びようしつでかみをきります",
                "target_reading": "びようしつでかみをきります",
                "expected_surfaces": ["美容室で髪を切ります"],
                "acceptable_surfaces": ["美容室で髪を切ります"],
                "homophone_traps": ["費用したて髪を切る"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # Exact `ajimee.jsonl` schema (`acceptable_answers`, `sentence`).
    ajimee_jsonl = tmp_path / "ajimee.jsonl"
    ajimee_jsonl.write_text(
        json.dumps(
            {
                "left": "庭の木に",
                "right": "ので驚いた。",
                "reading": "はちがすをつくった",
                "acceptable_answers": ["蜂が巣を作った"],
                "sentence": "庭の木に蜂が巣を作ったので驚いた。",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    # Short 6-char benchmark + katakana surface in Kotlin test file.
    clean_kt = tmp_path / "CleanSentenceRegressionTest.kt"
    clean_kt.write_text(
        'val a = Case("私は中野です", "わたしはなかのです")\n'
        'val b = Case("マスカラを買う", "ますからをかう")\n',
        encoding="utf-8",
    )

    flt = StrictBenchmarkExclusionFilter.from_paths([suite_d_jsonl, ajimee_jsonl, clean_kt])
    assert flt.stats()["exact_surfaces"] >= 5
    assert flt.stats()["exact_readings"] >= 4

    # Suite D schema caught via surface AND reading!
    assert flt.is_contaminated("美容室で髪を切ります")
    assert flt.is_contaminated("まったく別の文", reading="びようしつでかみをきります")
    # AJIMEE JSONL `acceptable_answers`/`sentence` caught!
    assert flt.is_contaminated("別の前置き、蜂が巣を作ったので驚いた、後置き")
    # Short 6-char benchmark caught even as a substring inside a 12-char sentence!
    assert flt.is_contaminated("実は私は中野ですよろしく")
    # Katakana-only / mixed `.kt` string caught!
    assert flt.is_contaminated("マスカラを買う")
    # Non-gold candidate leak caught by `is_record_contaminated`!
    assert flt.is_record_contaminated(
        {
            "left": "昨日は",
            "right": "",
            "reading": "なにかべつのよみ",
            "candidates": ["無関係な正解", "美容室で髪を切ります"],
            "label": 0,
        }
    )
    # Unrelated clean sentence passes cleanly.
    assert not flt.is_contaminated("明日の午後から会議室で資料を確認する予定です", reading="あしたのごごから")

    # Contextual 5-char fragment (`パソコンの`) must NOT become a global wildcard banning unrelated sentences!
    ctx_bench = tmp_path / "ctx_bench.jsonl"
    ctx_bench.write_text(
        json.dumps(
            {
                "left": "パソコンの",
                "right": "が壊れた",
                "reading": "ありがとう",
                "target": "画面",
                "sentence": "パソコンの画面が壊れた",
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    ctx_flt = StrictBenchmarkExclusionFilter.from_paths([ctx_bench])
    assert ctx_flt.is_contaminated("パソコンの画面が壊れた")
    assert not ctx_flt.is_contaminated("新しいパソコンの設定を完了しました。", reading="あたらしいぱそこんのせっていをかんりょうしました")
    assert not ctx_flt.is_contaminated("いつも感謝しています", reading="ほんとうにありがとうございます")

    # Non-empty file yielding 0 entries MUST raise ValueError (no silent schema bypass).
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"unknown_field": 123}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="ingested 0"):
        StrictBenchmarkExclusionFilter.from_paths([bad])

    # Missing benchmark path MUST raise FileNotFoundError (no silent leak hazard).
    with pytest.raises(FileNotFoundError):
        StrictBenchmarkExclusionFilter.from_paths([tmp_path / "nonexistent_bench.jsonl"])

    # Overlapping/subset benchmark files (e.g., v2_all + v2_test) must load cleanly without false-positive crash!
    subset = tmp_path / "ajimee_subset.jsonl"
    subset.write_text(ajimee_jsonl.read_text(encoding="utf-8"), encoding="utf-8")
    overlap_flt = StrictBenchmarkExclusionFilter.from_paths([ajimee_jsonl, subset])
    assert overlap_flt.is_contaminated("庭の木に蜂が巣を作ったので驚いた。")


def test_abbrev_reading_boundary_anchoring_and_sudachi_pos_preservation() -> None:
    from sudachipy import SplitMode

    sudachi = _create_sudachi_tokenizer()

    def rdg(text: str) -> str | None:
        return morphemes_to_ime_reading_with_abbrevs(list(sudachi.tokenize(text, SplitMode.C)))

    # Valid acronyms, letter+classifier, letter+digit, Japanese-ending + numeral, compound SplitMode.C, and SNS上.
    assert rdg("最新のAI技術") == "さいしんのえーあいぎじゅつ"
    assert rdg("V型エンジン") == "ぶいがたえんじん"
    assert rdg("V型8気筒") == "ぶいがたはっきとう"
    assert rdg("Tシャツ3枚") == "てぃーしゃつさんまい"
    assert rdg("AB型2人") == "えーびーがたふたり"
    assert rdg("T級潜水艦") == "てぃーきゅうせんすいかん"
    assert rdg("X線検査") == "えっくすせんけんさ"
    assert rdg("X線写真を撮影") == "えっくすせんしゃしんをさつえい"
    assert rdg("QRコードを読み取る") == "きゅーあーるこーどをよみとる"
    assert rdg("IPアドレスを確認") == "あいぴーあどれすをかくにん"
    assert rdg("USBメモリを接続") == "ゆーえすびーめもりをせつぞく"
    assert rdg("JR九州の特急") == "じぇーあーるきゅうしゅうのとっきゅう"
    assert rdg("F1レース") == "えふわんれーす"
    assert rdg("SNS上で話題") == "えすえぬえすじょうでわだい"

    # Unanchored substring traps MUST be rejected (return None), NEVER corrupted!
    for trap in ("18Kネックレス", "24Kゴールド", "15Gデータ", "ARAIヘルメット", "AMOK状態", "HTML5仕様"):
        assert rdg(trap) is None, f"Trap {trap!r} should be rejected, got {rdg(trap)!r}"

    # Verify _is_safe_morpheme_cut blocks numeral+counter, assimilating nouns, and multi-morpheme abbrevs.
    class _StubMorph:
        def __init__(self, surf: str, read: str = "") -> None:
            self._s = surf
            self._r = read

        def surface(self) -> str:
            return self._s

        def reading_form(self) -> str:
            return self._r

    for stub_seq, cut_idx in (
        ([_StubMorph("HTML"), _StubMorph("5")], 1),
        ([_StubMorph("5"), _StubMorph("G")], 1),
        ([_StubMorph("V"), _StubMorph("型")], 1),
        ([_StubMorph("AB"), _StubMorph("型")], 1),
        ([_StubMorph("T"), _StubMorph("シャツ")], 1),
        ([_StubMorph("Wi"), _StubMorph("-"), _StubMorph("Fi")], 1),
        ([_StubMorph("Wi"), _StubMorph("-"), _StubMorph("Fi")], 2),
        ([_StubMorph("1"), _StubMorph("日", "ニチ")], 1),
        ([_StubMorph("4"), _StubMorph("月", "ガツ")], 1),
        ([_StubMorph("4"), _StubMorph("時", "ジ")], 1),
        ([_StubMorph("8"), _StubMorph("歳", "サイ")], 1),
        ([_StubMorph("8"), _StubMorph("気筒", "キトウ")], 1),
        ([_StubMorph("3"), _StubMorph("枚", "マイ")], 1),
    ):
        assert _is_safe_morpheme_cut(stub_seq, cut_idx) is False

    # Clean boundary after a numeral before a particle (`ベスト4 | のチーム`) is permitted.
    for text, forbidden_pair in (
        ("来年の4月に東京へ行きます", ("4", "月")),
        ("明日の会議は4時に始まる予定です", ("4", "時")),
        ("彼は8歳になりました", ("8", "歳")),
        ("V型8気筒のエンジン", ("8", "気筒")),
        ("Tシャツ3枚を買った", ("3", "枚")),
    ):
        ms = list(sudachi.tokenize(text, SplitMode.C))
        for idx in range(1, len(ms)):
            if (ms[idx - 1].surface(), ms[idx].surface()) == forbidden_pair:
                assert _is_safe_morpheme_cut(ms, idx) is False
    ok_ms = list(sudachi.tokenize("ベスト4のチーム", SplitMode.C))
    cut_after_4 = next(i for i in range(1, len(ok_ms)) if ok_ms[i - 1].surface() == "4" and ok_ms[i].surface() == "の")
    assert _is_safe_morpheme_cut(ok_ms, cut_after_4) is True


def test_select_hard_negative_150k_viterbi_scores_dedup_and_sentence_group_split(tmp_path: Path) -> None:
    bench = tmp_path / "bench.jsonl"
    bench.write_text(
        json.dumps({"left": "秘密の", "reading": "てすとぶんしょう", "target": "テスト文章", "right": "です"}, ensure_ascii=False)
        + "\n",
        encoding="utf-8",
    )
    flt = StrictBenchmarkExclusionFilter.from_paths([bench])

    nbest = tmp_path / "sumire_nbest.jsonl"
    rows = [
        # Contaminated row (blocked).
        {
            "left": "秘密の",
            "right": "です",
            "reading": "てすとぶんしょう",
            "candidates": ["テスト文章", "テスト文小"],
            "viterbi_scores": [-5000, -5100],
            "label": 0,
            "bucket": "prose_left_ctx",
        },
        # Duplicate candidate surface + blank candidate: after dedup, margin is 8000-4000=4000 -> CLEAN!
        {
            "left": "重複テスト",
            "right": "",
            "reading": "かんじへんかん",
            "candidates": ["", "漢字変換", "漢字変換", "漢字返還"],
            "viterbi_scores": [-9999, -4000, -4050, -8000],
            "label": 1,
            "bucket": "prose_left_ctx",
        },
    ]
    # 16 Sumire negative-viterbi_scores hard records (label=0, tight margin 900 <= 1800) + 14 miss hard records.
    for i in range(16):
        rows.append(
            {
                "left": f"先ほど{i}",
                "right": "",
                "reading": f"しりょうさくせい{i}",
                "candidates": [f"資料作成{i}", f"飼料作成{i}"],
                "viterbi_scores": [-4000, -4900],  # score delta = 900 -> hard!
                "label": 0,
                "bucket": "prose_left_ctx",
            }
        )
    for i in range(14):
        rows.append(
            {
                "left": "",
                "right": f"を確認した{i}",
                "reading": f"へんかんてすと{i}",
                "candidates": [f"返還テスト{i}", f"変換テスト{i}"],
                "viterbi_scores": [-4000, -4800],
                "label": 1,
                "bucket": "spm_fim_zero_left",
            }
        )
    # Add two different splits of the SAME underlying sentence -> MUST stay in the same split (train OR val).
    rows.append(
        {
            "left": "明日の会議で",
            "right": "",
            "reading": "しりょうをかくにん",
            "candidates": ["資料を確認", "飼料を確認"],
            "viterbi_scores": [-3000, -7000],
            "label": 0,
            "bucket": "prose_left_ctx",
        }
    )
    rows.append(
        {
            "left": "",
            "right": "資料を確認",
            "reading": "あしたのかいぎで",
            "candidates": ["明日の会議で", "明日の懐疑で"],
            "viterbi_scores": [-3000, -7000],
            "label": 0,
            "bucket": "spm_fim_zero_left",
        }
    )
    for i in range(25):
        rows.append(
            {
                "left": f"今朝は{i}",
                "right": "",
                "reading": f"てんきがいい{i}",
                "candidates": [f"天気がいい{i}", f"転機がいい{i}"],
                "viterbi_scores": [-3000, -6500],
                "label": 0,
                "bucket": "prose_left_ctx",
            }
        )
    # Add a missing-gold record (label=-1) + an orthographic variant miss (`ください` vs `下さい`).
    rows.append(
        {
            "left": "最新の",
            "right": "を発表した",
            "reading": "たいりょうとどけ",
            "target": "退寮届",
            "candidates": ["大量届け", "大漁届け"],
            "viterbi_scores": [-4100, -4500],
            "label": -1,
            "bucket": "prose_left_ctx",
        }
    )
    rows.append(
        {
            "left": "ご記入",
            "right": "。",
            "reading": "ください",
            "target": "ください",
            "candidates": ["下さい", "ください"],
            "viterbi_scores": [-3200, -3500],
            "label": 1,
            "bucket": "prose_left_ctx",
        }
    )
    nbest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Negative viterbi_scores tight margin is detected as hard!
    assert is_hard_negative_record(rows[2]) is True
    assert is_hard_negative_record(rows[-3]) is False
    # Verify detect_orthographic_variant avoids semantic homophone false positives (`行った` vs `言った`).
    assert detect_orthographic_variant("読んでください", "読んで下さい") == ["ください/下さい"]
    assert detect_orthographic_variant("確認できなかった", "確認出来なかった") == ["できな/出来な"]
    assert detect_orthographic_variant("橋を渡る", "箸を渡る") == []
    assert detect_orthographic_variant("学校にいった", "学校に言った") == []
    assert detect_orthographic_variant("実行する", "実おこなする") == []

    # Verify truncated gold beyond max_candidates is NOT artificially injected in natural eval!
    from python.data.mine_phase1_sumire_v3 import _normalize_candidate_record
    trunc_rec = {
        "left": "",
        "right": "",
        "reading": "はし",
        "target": "端",
        "candidates": ["橋", "箸", "端"],
        "viterbi_costs": [1000, 1100, 1200],
        "label": 2,
    }
    norm_no_inj = _normalize_candidate_record(trunc_rec, max_candidates=2, allow_missing_gold=True)
    assert norm_no_inj is not None and norm_no_inj["label"] == -1 and norm_no_inj["gold_in_nbest"] is False
    # Out-of-range positive label is rejected cleanly.
    assert _normalize_candidate_record({**trunc_rec, "label": 99}, max_candidates=3, allow_missing_gold=True) is None

    out_dir = tmp_path / "mined"
    report = select_hard_negative_150k(
        [nbest],
        flt,
        out_dir,
        cfg=HardNegativeConfig(
            target_train_records=30,
            target_val_records=6,
            target_test_records=6,
            hard_ratio=0.65,
        ),
    )
    assert report["leaks_blocked"] == 1
    assert report["detected_leaks_in_configured_benchmarks"] == 0
    assert report["raw_pre_filter_metrics"]["raw_gold_missing_count"] == 1
    assert 0.0 < report["raw_pre_filter_metrics"]["raw_oracle_recall"] < 1.0
    assert report["train_audit"]["leak_count"] == 0
    assert report["val_audit"]["leak_count"] == 0
    assert report["test_audit"]["leak_count"] == 0
    assert report["train_val_sentence_overlap"] == 0
    assert report["train_test_sentence_overlap"] == 0
    assert report["val_test_sentence_overlap"] == 0
    assert report["cross_split_10gram_overlap"] == {"train_val": 0, "train_test": 0, "val_test": 0}
    assert report["val_summary"]["count"] == 6
    assert report["test_summary"]["count"] == 6
    assert report["train_summary"]["count"] == 30
    assert (out_dir / "phase1_sumire_test_2k.jsonl").is_file()
    assert (out_dir / "phase1_sample_audit.json").is_file()

    # Verify BOTH viterbi_costs and viterbi_scores are preserved, no blank/dup candidates exist,
    # and train records strictly have gold_in_nbest == True (label >= 0).
    train_rows = [json.loads(l) for l in (out_dir / "phase1_sumire_train_150k.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in train_rows:
        assert r["label"] >= 0 and r["gold_in_nbest"] is True
        assert "viterbi_costs" in r and "viterbi_scores" in r
        assert len(r["candidates"]) == len(set(r["candidates"]))
        assert all(c.strip() for c in r["candidates"])
        assert [round(-c, 4) for c in r["viterbi_costs"]] == [round(s, 4) for s in r["viterbi_scores"]]


def test_extract_phase1_prompts_smoke_with_abbrevs_and_leak_filter(tmp_path: Path) -> None:
    corpus = tmp_path / "corpus.txt"
    corpus.write_text(
        "\n".join(
            [
                "庭の木に蜂が巣を作ったので驚いた。",  # Contaminated!
                "最新のAIシステムが会社で確認されました。",
                "V型エンジンを搭載した車両が走ります。",
                "18Kネックレスを購入した。",  # Unanchored substring trap -> skipped!
                "明日の会議で資料を確認する予定です。",
                "昨晩は新しいパソコンの設定を完了しました。",
                "今年の夏休みに家族で北海道旅行へ行きました。",
                "駅前で友達と美味しいラーメンを食べて帰りました。",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    bench = tmp_path / "bench.txt"
    bench.write_text("庭の木に蜂が巣を作ったので驚いた。\n", encoding="utf-8")
    flt = StrictBenchmarkExclusionFilter.from_paths([bench])
    out = tmp_path / "prompts.jsonl"

    res = extract_phase1_prompts([corpus], flt, out, target_total=10, max_scan_lines=100, seed=42)
    assert res["contaminated_skipped"] >= 1
    assert res["total_extracted"] >= 2
    rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert not any("18K" in r["target"] for r in rows)
    audit = flt.audit_jsonl(out)
    assert audit["leak_count"] == 0
