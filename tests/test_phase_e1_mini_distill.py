"""Unit tests for Phase E1-mini 2-arm controlled selective-13B distillation (covering all 3 audit fixes)."""

from __future__ import annotations

import ast
import json
import math
import time
from pathlib import Path

import pytest

from python.eval import run_phase_e1_mini_distill as e1
from python.eval.run_phase_e0_teacher_bench import SCORING_CONDITIONS


def _dummy_row(i: int, split: str = "v1") -> dict:
    return {
        "doc_hash": f"dh_{i}",
        "split": split,
        "left": "今日は",
        "reading": "てんき",
        "right": "です",
        "candidates": ["天気", "転機", "点鬼", "天機", "添記", "転記"],
        "viterbi_costs": [1000.0, 1500.0, 2000.0, 2500.0, 3000.0, 3500.0],
        "label": 0,
        "expected": ["天気"],
    }


def test_zero_viterbi_leakage_into_teacher_targets() -> None:
    s1 = [[-1.0, -1.2, -5.0], [-1.0, -6.0, -7.0]]
    s2 = {0: [-2.0, -0.8, -4.0]}
    esc_mask = [True, False]

    arm_a, arm_b = e1.build_pure_teacher_targets(s1, s2, esc_mask)
    assert arm_b[1] == arm_a[1] == s1[1]
    assert arm_a[0] == s1[0]
    assert arm_b[0] == pytest.approx([-1.5, -1.0, -4.5])


def test_routing_mask_uses_fused_margin() -> None:
    rows = [
        {"candidates": ["a", "b"], "viterbi_costs": [1000.0, 2000.0]},
        {"candidates": ["a", "b"], "viterbi_costs": [1000.0, 5000.0]},
    ]
    s1 = [[-1.0, -0.5], [-1.0, -1.0]]
    mask = e1.compute_routing_mask(rows, s1, beta_route=0.95, tau_route=1.90)
    assert mask == [True, False]


def test_bug1_ajimee_v2_dev_test_splits_and_strict_count_guard() -> None:
    unused = [_dummy_row(i) for i in range(2000)]
    bd = [_dummy_row(i) for i in range(3000)]
    aj = (
        [_dummy_row(i, "v1") for i in range(200)]
        + [_dummy_row(i, "v2_dev") for i in range(298)]
        + [_dummy_row(i, "v2_test") for i in range(130)]
    )
    an_bi = [_dummy_row(i, "corpus1") for i in range(1747)]
    an_lo = [_dummy_row(i, "corpus1") for i in range(1747)]

    sets = e1.build_and_validate_benchmark_sets(unused, bd, aj, an_bi, an_lo, max_rows_smoke=0)
    assert len(sets["ajimee_v1"]) == 200
    assert len(sets["ajimee_v2_all"]) == 628
    assert len(sets["ajimee_v2_dev"]) == 298
    assert len(sets["ajimee_v2_test"]) == 130
    assert len(sets["anthy_bidir"]) == 1747
    assert len(sets["anthy_left"]) == 1747

    # Missing v2_test row MUST fail fast (never silently drop or pass!)
    with pytest.raises(ValueError, match="Strict benchmark count validation failed"):
        e1.build_and_validate_benchmark_sets(unused, bd, aj[:-1], an_bi, an_lo, max_rows_smoke=0)

    # Empty v2_dev MUST fail fast even in smoke mode
    aj_no_dev = [_dummy_row(i, "v1") for i in range(10)] + [_dummy_row(i, "v2_test") for i in range(10)]
    with pytest.raises(ValueError, match="EMPTY"):
        e1.build_and_validate_benchmark_sets(unused[:10], bd[:10], aj_no_dev, an_bi[:10], an_lo[:10], max_rows_smoke=6)


def test_bug2_stale_13b_resume_rejected_on_doc_label_cand_and_revision_mismatch(tmp_path: Path) -> None:
    rows = [_dummy_row(0), _dummy_row(1)]
    fp = e1.dataset_fingerprint(rows)
    good_meta = {
        "dataset_fingerprint": fp,
        "n_rows": 2,
        "teacher_repo": "llm-jp/llm-jp-3.1-13b",
        "teacher_revision": "rev_new",
        "scoring_conditions": SCORING_CONDITIONS,
        "routing_rule": {"beta_route": 0.95, "tau_route": 1.90},
    }
    jsonl_p = tmp_path / "t_13b.jsonl"
    meta_p = jsonl_p.with_suffix(".meta.json")

    # Case A: Missing sidecar metadata -> reject!
    jsonl_p.write_text(
        json.dumps({"row_idx": 0, "doc_hash": "dh_0", "cand_hash": e1.row_cand_hash(rows[0]), "label": 0, "raw_scores": [0.0] * 6}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="missing required fingerprint sidecar"):
        e1._verify_and_load_resumed_score_map(jsonl_p, meta_p, rows, {0}, good_meta)

    # Case B: Sidecar has old teacher_revision -> reject!
    bad_meta = dict(good_meta, teacher_revision="rev_OLD")
    meta_p.write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ValueError, match="teacher_revision"):
        e1._verify_and_load_resumed_score_map(jsonl_p, meta_p, rows, {0}, good_meta)

    # Case C: Sidecar matches, but row 0 has stale doc_hash (different document at same row_idx=0) -> reject!
    meta_p.write_text(json.dumps(good_meta), encoding="utf-8")
    jsonl_p.write_text(
        json.dumps({"row_idx": 0, "doc_hash": "DIFFERENT_DOC", "cand_hash": e1.row_cand_hash(rows[0]), "label": 0, "raw_scores": [0.0] * 6}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="doc_hash mismatch"):
        e1._verify_and_load_resumed_score_map(jsonl_p, meta_p, rows, {0}, good_meta)

    # Case D: Sidecar matches, but candidate order changed (different cand_hash) -> reject!
    jsonl_p.write_text(
        json.dumps({"row_idx": 0, "doc_hash": "dh_0", "cand_hash": "stale_cand_order", "label": 0, "raw_scores": [0.0] * 6}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="candidate-order hash mismatch"):
        e1._verify_and_load_resumed_score_map(jsonl_p, meta_p, rows, {0}, good_meta)

    # Case E: Exact match passes cleanly
    jsonl_p.write_text(
        json.dumps({"row_idx": 0, "doc_hash": "dh_0", "cand_hash": e1.row_cand_hash(rows[0]), "label": 0, "raw_scores": [-1.0] * 6}) + "\n",
        encoding="utf-8",
    )
    loaded = e1._verify_and_load_resumed_score_map(jsonl_p, meta_p, rows, {0}, good_meta)
    assert loaded == {0: [-1.0] * 6}


def test_bug2_stale_student_train_complete_marker_rejected(tmp_path: Path) -> None:
    run_dir = tmp_path / "run1"
    arm_dir = run_dir / "student_arm_a_1_8b_pure"
    arm_dir.mkdir(parents=True)
    tr_file = run_dir / "arm_a_train_distill.jsonl"
    tr_file.write_text(json.dumps(_dummy_row(0)) + "\n", encoding="utf-8")
    base_dir = tmp_path / "base"
    base_dir.mkdir()
    (base_dir / "model.safetensors").write_bytes(b"fake_base_weights")

    # Place a stale train_complete.json from an old run with wrong fingerprint
    (arm_dir / "train_complete.json").write_text(
        json.dumps({"train_fingerprint": "STALE_FP", "model_safetensors_sha256": "deadbeef"}),
        encoding="utf-8",
    )
    (arm_dir / "model.safetensors").write_bytes(b"old_student")

    args = type(
        "Args",
        (),
        {
            "device": "cpu",
            "output_dir": tmp_path,
            "run_id": "run1",
            "student_base": base_dir,
            "train_batch_size": 2,
            "grad_accum": 1,
            "max_lr": 2e-5,
            "warmup_steps": 1,
            "epochs": 1,
            "max_steps": 1,
            "save_every_steps": 0,
            "seed": 606,
            "cu_budget_limit": 0.0,
            "cu_per_hour": 12.5,
            "session_start_epoch": 0.0,
            "max_wall_seconds": 0.0,
            "budget_safety_margin_s": 0.0,
        },
    )()
    with pytest.raises(ValueError, match="Refusing stale student skip"):
        e1.stage_train_2arms(args)


def test_bug3_budget_clock_stops_and_saves_state(tmp_path: Path) -> None:
    # Already elapsed 3700s with 12 CU/hr limit -> >12 CU -> must raise BudgetStopException & write state
    clock = e1.BudgetClock(
        cu_budget_limit=12.0,
        cu_per_hour=12.5,
        session_start_epoch=time.time() - 3700.0,
        safety_margin_s=90.0,
    )
    with pytest.raises(e1.BudgetStopException):
        clock.check_or_raise("unit_test_mid_stage", tmp_path)
    state_p = tmp_path / "budget_stop_state.json"
    assert state_p.is_file()
    state = json.loads(state_p.read_text(encoding="utf-8"))
    assert state["status"] == "BUDGET_LIMIT_REACHED"


def test_multi_expected_ajimee_and_k5_scoring() -> None:
    rows = [
        {
            "candidates": ["誤1", "誤2", "誤3", "誤4", "誤5", "描く"],
            "viterbi_costs": [1000, 1100, 1200, 1300, 1400, 1500],
            "expected": ["描く"],
        }
    ]
    scores = [[-2.0, -2.0, -2.0, -2.0, -2.0, -0.5]]
    ev16 = e1.evaluate_multi_expected_split(rows, scores, beta=0.0, k_limit=16)
    ev5 = e1.evaluate_multi_expected_split(rows, scores, beta=0.0, k_limit=5)
    assert ev16["top1_hits"] == 1 and ev16["oracle_pct"] == 100.0
    assert ev5["top1_hits"] == 0 and ev5["oracle_pct"] == 0.0

@pytest.mark.parametrize(("key", "new_value"), [
    ("left", "明日の"),
    ("right", "だった"),
    ("reading", "てんきよほう"),
])
def test_teacher_cache_refuses_context_or_reading_change(tmp_path, key, new_value):
    original = _dummy_row(0)
    changed = dict(original, **{key: new_value})
    meta = {
        "dataset_fingerprint": e1.dataset_fingerprint([original]),
        "n_rows": 1,
        "teacher_repo": "teacher",
        "teacher_revision": "pinned",
        "scoring_conditions": SCORING_CONDITIONS,
        "routing_rule": {},
    }
    cache = tmp_path / "scores.jsonl"
    sidecar = cache.with_suffix(".meta.json")
    sidecar.write_text(json.dumps(meta), encoding="utf-8")
    cache.write_text(json.dumps({
        "row_idx": 0,
        "doc_hash": original["doc_hash"],
        "cand_hash": e1.row_cand_hash(original),
        "label": original["label"],
        "raw_scores": [0.0] * len(original["candidates"]),
    }) + "\n", encoding="utf-8")
    assert e1._verify_and_load_resumed_score_map(cache, sidecar, [original], {0}, meta)
    expected = dict(meta, dataset_fingerprint=e1.dataset_fingerprint([changed]))
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        e1._verify_and_load_resumed_score_map(cache, sidecar, [changed], {0}, expected)


def notebook_remaining_cu_fn():
    notebook = Path(__file__).resolve().parents[1] / "notebooks/PhaseE1_Mini_Selective13B_2Arm_Distill.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")
    tree = ast.parse(source)
    function = next(node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "remaining_run_cu")
    code = compile(ast.Module(body=[function], type_ignores=[]), str(notebook), "exec")
    scope = {"math": math}
    exec(code, scope)
    return scope["remaining_run_cu"], source


def test_notebook_resume_gives_runner_only_remaining_cu(tmp_path):
    remaining, source = notebook_remaining_cu_fn()
    assert remaining(limit=12, prior_actual=None, resuming=False) == 12
    assert "'--cu-budget-limit', str(remaining_cu)" in source
    left = remaining(limit=12, prior_actual=10.5, resuming=True, last_declared=7.0)
    assert left == 1.5
    clock = e1.BudgetClock(cu_budget_limit=left, cu_per_hour=12.5,
                           session_start_epoch=time.time() - 350, safety_margin_s=90)
    with pytest.raises(e1.BudgetStopException):
        clock.check_or_raise("resumed", tmp_path)


@pytest.mark.parametrize("spent", [None, -1, float("nan"), float("inf"), True, 6.99, 12, 13])
def test_notebook_resume_rejects_unverified_lower_or_exhausted_cu(spent):
    remaining, _ = notebook_remaining_cu_fn()
    with pytest.raises(ValueError):
        remaining(limit=12, prior_actual=spent, resuming=True, last_declared=7)


def test_sumire_prod_5slot_diversity_admits_homophone_past_rank5() -> None:
    from python.eval import sumire_prod_5slot as sp5

    # Candidates 0 & 1 share orthography skeleton ("よく..." vs "良く..."), and 2 & 3 share tense suffix
    cands = [
        "良く直します",     # idx 0 -> skel よく直§ (admitted Pass 1)
        "よく直しました",   # idx 1 -> skel よく直§ (DEFERRED Pass 1!)
        "良い友達です",     # idx 2 -> skel いい友達§ (admitted Pass 1)
        "いい友だちでした", # idx 3 -> skel いい友達§ (DEFERRED Pass 1!)
        "別の候補A",        # idx 4 -> admitted Pass 1
        "別の候補B",        # idx 5 -> admitted Pass 1
        "よく治します",     # idx 6 (rank #7!) -> distinct homophone, admitted into 5-slot Pass 1!
    ]
    pool = sp5.select_sumire_prod_5slot_indices(cands, max_pool_size=5)
    assert pool == [0, 2, 4, 5, 6]
    assert 6 in pool and 1 not in pool


def test_sumire_prod_5slot_promotion_guards_and_high_vit_penalty() -> None:
    from python.eval import sumire_prod_5slot as sp5

    assert sp5.has_effective_external_context("", "") is False
    assert sp5.has_effective_external_context("今日は。", "") is False
    assert sp5.has_effective_external_context("今日は", "") is True
    assert sp5.has_effective_external_context("", "です") is True

    # Zero-context clean gate requires finalScore >= inc + 1.25 AND rawLmDelta >= 1.80
    res_block = sp5.sumire_prod_fuse_and_rank(
        reading="なかの",
        left_context="",
        right_context="",
        candidates=["中野", "仲の"],
        viterbi_costs=[1000.0, 1100.0],
        lm_scores=[-5.0, -3.5],  # rawLmDelta=1.50 < 1.80 -> MUST be blocked!
    )
    assert res_block["top1_index"] == 0
    assert res_block["guard_blocked"] is True

    res_promote = sp5.sumire_prod_fuse_and_rank(
        reading="かぜぐすり",
        left_context="",
        right_context="",
        candidates=["風薬", "風邪薬"],
        viterbi_costs=[1000.0, 1200.0],
        lm_scores=[-5.0, -2.5],  # rawLmDelta=2.50 >= 1.80, finalDelta=2.42 >= 1.25 -> promotes!
    )
    assert res_promote["top1_index"] == 1
    assert res_promote["promoted"] is True

    # Standard long hiragana incumbent (>=4 chars, no right ctx) blocks kanji challenger unless margin>=3.5 & lm>=4.2
    res_hira_block = sp5.sumire_prod_fuse_and_rank(
        reading="おすすめ",
        left_context="東京の",
        right_context="",
        candidates=["おすすめ", "お勧め"],
        viterbi_costs=[1000.0, 1000.0],
        lm_scores=[-5.0, -2.0],  # +3.0 < 4.20 -> MUST stay hiragana!
    )
    assert res_hira_block["top1_index"] == 0
    assert res_hira_block["guard_blocked"] is True
