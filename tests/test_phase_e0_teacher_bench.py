"""Unit tests for Phase E0 teacher comparison & throughput benchmark runner."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from python.eval import run_phase_e0_teacher_bench as e0


def _make_sample_rows(n: int = 12) -> list[dict]:
    rows = []
    for i in range(n):
        rows.append(
            {
                "doc_hash": f"doc_{i}",
                "bucket": "short" if i % 3 == 0 else ("medium" if i % 3 == 1 else "long"),
                "left": "今日は",
                "reading": "てんき" if i % 3 == 0 else ("きょうのてんきよほう" if i % 3 == 1 else "あしたのてんきよほうをかくにんする"),
                "right": "です。",
                "candidates": ["天気", "転機", "点鬼"],
                "viterbi_costs": [1000.0, 2000.0, 3000.0],
                "label": 0 if i < 8 else (1 if i < 10 else -1),
            }
        )
    return rows


def test_forbidden_dataset_guard(tmp_path: Path) -> None:
    for name in ("holdout_p0_2k_isolated.jsonl", "ajimee_v2_test.jsonl", "anthy_eval.jsonl"):
        p = tmp_path / name
        p.write_text("{}\n", encoding="utf-8")
        with pytest.raises(ValueError, match="FORBIDDEN"):
            e0.load_frozen_split(p)


def test_sha256_verification_strict(tmp_path: Path) -> None:
    p = tmp_path / "blind_dev_3k.jsonl"
    p.write_text('{"candidates":["a"],"viterbi_costs":[1.0],"label":0}\n', encoding="utf-8")
    rows, sha = e0.load_frozen_split(p)
    assert len(rows) == 1
    rows2, _ = e0.load_frozen_split(p, expected_sha256=sha)
    assert rows2 == rows
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        e0.load_frozen_split(p, expected_sha256="0" * 64)


def test_paired_comparison_counts_and_mcnemar() -> None:
    # A improves 10 over B, regresses 0 -> significant
    hits_a = [1] * 20 + [0] * 10
    hits_b = [1] * 10 + [0] * 20
    cmp = e0.paired_comparison(hits_a, hits_b, n_resamples=1000, seed=42)
    assert cmp["improved"] == 10
    assert cmp["regressed"] == 0
    assert cmp["net"] == 10
    assert cmp["delta_pt"] == pytest.approx(33.33, abs=0.01)
    assert cmp["mcnemar_p"] < 0.005
    assert cmp["significant_95"] is True


def test_analyze_gating_ensembles_and_strat_calib_only(tmp_path: Path) -> None:
    sc_rows = _make_sample_rows(12)
    bd_rows = _make_sample_rows(12)
    sc_p = tmp_path / "strat_calib_2k.jsonl"
    bd_p = tmp_path / "blind_dev_3k.jsonl"
    sc_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sc_rows) + "\n", encoding="utf-8")
    bd_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bd_rows) + "\n", encoding="utf-8")

    scores_dir = tmp_path / "scores"
    scores_dir.mkdir()

    def _write_teacher(tid: str, prefer_gold: bool) -> None:
        for split_name, rows in (("strat_calib_2k", sc_rows), ("blind_dev_3k", bd_rows)):
            out = scores_dir / f"{tid}_{split_name}_scores.jsonl"
            lines = []
            for idx, r in enumerate(rows):
                lbl = r["label"]
                scs = [-2.0, -3.0, -4.0]
                if prefer_gold and lbl >= 0:
                    scs = [-4.0, -4.0, -4.0]
                    scs[lbl] = -0.5
                lines.append(json.dumps({"row_idx": idx, "label": lbl, "raw_scores": scs}))
            out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        (scores_dir / f"{tid}_run_meta.json").write_text(
            json.dumps({"teacher_id": tid, "model_load_s": 1.2, "est_cu_this_teacher": 0.5, "gpu_info": {"gpu_name": "A100", "is_a100": True}}),
            encoding="utf-8",
        )

    # Case 1: Only 1 of 2 requested teachers done -> ensembles MUST NOT run
    _write_teacher("T0_qwen25_7b", prefer_gold=False)
    rep1 = e0.run_analyze(
        bd_p,
        sc_p,
        scores_dir,
        tmp_path / "rep1.json",
        ["T0_qwen25_7b", "T1_qwen25_14b"],
        include_ensembles=True,
    )
    assert rep1["completed_singles"] == ["T0_qwen25_7b"]
    assert rep1["uncompleted_singles"] == ["T1_qwen25_14b"]
    assert rep1["ensemble_results"] == {}
    assert "Viterbi_DictOnly" in rep1["single_teacher_results"]

    # Case 2: Both done -> ensembles run at 0.00 extra CU & Markdown report generated
    _write_teacher("T1_qwen25_14b", prefer_gold=True)
    rep2 = e0.run_analyze(
        bd_p,
        sc_p,
        scores_dir,
        tmp_path / "rep2.json",
        ["T0_qwen25_7b", "T1_qwen25_14b"],
        include_ensembles=True,
    )
    assert rep2["uncompleted_singles"] == []
    assert len(rep2["ensemble_results"]) == 2
    for edata in rep2["ensemble_results"].values():
        assert edata["extra_cu_cost"] == 0.0
    assert (tmp_path / "phase_e0_report.md").is_file()
    md = (tmp_path / "phase_e0_report.md").read_text(encoding="utf-8")
    assert "T0_qwen25_7b" in md and "T1_qwen25_14b" in md and "H-B3" in md


def test_budget_guard_stops_before_exceeding_15cu(tmp_path: Path) -> None:
    sc_rows = _make_sample_rows(6)
    bd_rows = _make_sample_rows(6)
    sc_p = tmp_path / "strat_calib_2k.jsonl"
    bd_p = tmp_path / "blind_dev_3k.jsonl"
    sc_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in sc_rows) + "\n", encoding="utf-8")
    bd_p.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in bd_rows) + "\n", encoding="utf-8")
    out_dir = tmp_path / "out"
    out_dir.mkdir()
    # Pilot estimates 10 CU for T0_llmjp_1_8b; spent so far is 6 CU -> 16 > 15 -> must stop before loading!
    (out_dir / "T0_llmjp_1_8b_pilot.json").write_text(
        json.dumps({"est_full_5000_cu_at_rate": 10.0, "best_k16_batch_size_seqs": 64}),
        encoding="utf-8",
    )
    e0.main(
        [
            "--stage",
            "score",
            "--blind-dev",
            str(bd_p),
            "--strat-calib",
            str(sc_p),
            "--blind-dev-sha256",
            "",
            "--strat-calib-sha256",
            "",
            "--output-dir",
            str(out_dir),
            "--teachers",
            "T0_llmjp_1_8b",
            "--device",
            "cpu",
            "--cu-budget-limit",
            "15.0",
            "--cu-spent-so-far",
            "6.0",
        ]
    )
    # Must NOT have created score files because budget guard stopped cleanly
    assert not (out_dir / "T0_llmjp_1_8b_blind_dev_3k_scores.jsonl").exists()
