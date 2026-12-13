"""Unit tests for Nazuna v3 Phase 1 leak-free benchmark exclusion & 150k hard-negative miner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from python.data.mine_phase1_sumire_v3 import (
    HardNegativeConfig,
    StrictBenchmarkExclusionFilter,
    _create_sudachi_tokenizer,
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
    nbest.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    # Negative viterbi_scores tight margin is detected as hard!
    assert is_hard_negative_record(rows[2]) is True
    assert is_hard_negative_record(rows[-1]) is False

    out_dir = tmp_path / "mined"
    report = select_hard_negative_150k(
        [nbest],
        flt,
        out_dir,
        cfg=HardNegativeConfig(target_train_records=36, target_val_records=6, hard_ratio=0.65),
    )
    assert report["leaks_blocked"] == 1
    assert report["train_audit"]["leak_count"] == 0
    assert report["val_audit"]["leak_count"] == 0
    assert report["train_val_sentence_overlap"] == 0
    assert report["val_summary"]["count"] == 6
    assert report["train_summary"]["count"] == 36

    # Verify BOTH viterbi_costs and viterbi_scores are preserved and no blank/dup candidates exist.
    train_rows = [json.loads(l) for l in (out_dir / "phase1_sumire_train_150k.jsonl").read_text(encoding="utf-8").splitlines()]
    for r in train_rows:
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
