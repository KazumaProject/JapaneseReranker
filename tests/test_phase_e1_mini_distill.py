"""Unit tests for Phase E1-mini 2-arm controlled selective-13B distillation (covering all 3 audit fixes)."""

from __future__ import annotations

import argparse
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


def test_python_prod5_approximation_removed() -> None:
    root = Path(__file__).resolve().parents[1]
    assert not (root / "python/eval/sumire_prod_5slot.py").exists()


def test_score_android_prod5_inputs_batched_matches_pytorch_fim_scorer_fp32() -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from python.eval.scorer import PyTorchFimScorer

    class _MiniTok:
        pad_token_id = 0
        bos_token_id = 1
        unk_token_id = 2
        eos_token_id = 3

        def get_vocab(self) -> dict[str, int]:
            return {}

        def convert_tokens_to_ids(self, tok: str) -> int:
            return self.unk_token_id

        def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
            return [4 + (ord(ch) % 60) for ch in text]

    torch.manual_seed(42)
    cfg = LlamaConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
    )
    model = LlamaForCausalLM(cfg).eval()
    tok = _MiniTok()
    rows = [
        {
            "row_id": "ajimee:0",
            "model_input_left": "昨日は",
            "model_input_right": "を見ました",
            "model_input_raw_input": "えいが",
            "model_input_candidates": ["映画", "栄華", "永画"],
            "model_input_style": "standard",
        },
        {
            "row_id": "anthy:1",
            "model_input_left": "",
            "model_input_right": "",
            "model_input_raw_input": "さんしゅうかん",
            "model_input_candidates": ["3週間", "三週間", "五分"],
            "model_input_style": "standard",
        },
    ]
    batched, _ = e1.score_android_prod5_inputs_batched(
        model, tok, rows, device=torch.device("cpu"), max_batch_seqs=4
    )
    ref_scorer = PyTorchFimScorer(
        model=model, tokenizer=tok, device="cpu", alpha=0.0, seq_len=192, mode="prose", style="standard"
    )
    for row, b_scs in zip(rows, batched, strict=True):
        u_scs = ref_scorer.score_candidates(
            left=row["model_input_left"],
            right=row["model_input_right"],
            reading=row["model_input_raw_input"],
            candidates=row["model_input_candidates"],
            style=row["model_input_style"],
        )
        assert len(b_scs) == len(u_scs)
        for a, b in zip(b_scs, u_scs, strict=True):
            assert abs(a - b) < 1e-4, f"Mismatch {a} vs {b}"


def test_score_teachers_arm_a_only_skips_13b(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def _mk_row(i: int) -> dict:
        return {
            "left": "昨日",
            "reading": f"てすと{i}",
            "right": "",
            "candidates": ["テスト", "手スト"],
            "viterbi_costs": [1000.0, 1200.0],
            "label": 0,
            "target": "テスト",
            "doc_hash": f"h{i}",
        }

    train_p = tmp_path / "train.jsonl"
    val_p = tmp_path / "val.jsonl"
    train_p.write_text("\n".join(json.dumps(_mk_row(i), ensure_ascii=False) for i in range(4)) + "\n", encoding="utf-8")
    val_p.write_text("\n".join(json.dumps(_mk_row(100 + i), ensure_ascii=False) for i in range(4)) + "\n", encoding="utf-8")

    loaded_repos: list[str] = []

    def fake_load_teacher(repo: str, rev: str | None, device, local_files_only: bool = False):
        loaded_repos.append(repo)
        if "13b" in repo.lower():
            raise AssertionError(f"13B teacher must NOT be loaded in arm_a_only mode: {repo}")
        return object(), object(), 0.01

    def fake_score_chunked(model, tok, records, *, device, max_batch_seqs: int = 128, k_limit=None):
        return [[-1.0, -2.0] for _ in records], 0.01

    monkeypatch.setattr(e1, "load_teacher", fake_load_teacher)
    monkeypatch.setattr(e1, "score_records_chunked", fake_score_chunked)

    args = argparse.Namespace(
        stage="score_teachers",
        arms="arm_a_only",
        output_dir=tmp_path / "out",
        run_id="r_arm_a_only",
        train_pool=train_p,
        unused_val=val_p,
        teacher_1_8b_override="mock/1.8b",
        teacher_13b_override="mock/13b",
        device="cpu",
        bs_1_8b=8,
        bs_13b=4,
        max_rows_smoke=0,
        local_files_only=True,
        cu_budget_limit=6.0,
        cu_per_hour=12.5,
        session_start_epoch=0.0,
        max_wall_seconds=0.0,
        budget_safety_margin_s=90.0,
    )
    e1.stage_score_teachers(args)

    run_dir = tmp_path / "out" / "r_arm_a_only"
    assert (run_dir / "arm_a_train_distill.jsonl").is_file()
    assert not (run_dir / "arm_b_train_distill.jsonl").exists()
    assert not (run_dir / "t_13b_train_escalated_scores.jsonl").exists()
    assert loaded_repos and all("13b" not in r.lower() for r in loaded_repos)
    rep = json.loads((run_dir / "teacher_unused_val_report.json").read_text(encoding="utf-8"))
    assert rep["arm_mode"] == "arm_a_only"
    assert rep["timing"]["t_13b"] is None


def test_render_e1_mini_markdown_arm_a_only() -> None:
    rep = {
        "run_id": "test_single",
        "arm_mode": "arm_a_only",
        "benchmarks": {
            "ajimee_v2_all": {
                "models": {
                    "base_v6_xsmall": {
                        "pure": {"n": 628, "oracle_pct": 81.53, "top1_pct": 61.46},
                        "calib_fused": {"n": 628, "oracle_pct": 81.53, "top1_pct": 63.38},
                    },
                    "arm_a_1_8b_pure": {
                        "pure": {"n": 628, "oracle_pct": 81.53, "top1_pct": 62.10},
                        "calib_fused": {"n": 628, "oracle_pct": 81.53, "top1_pct": 64.01},
                    },
                },
                "comparisons": {
                    "arm_a_vs_base_pure": {"improved": 10, "regressed": 6, "delta_pt": 0.64, "mcnemar_p": 0.4545, "significant_95": False},
                    "arm_a_vs_base_calib_fused": {"improved": 12, "regressed": 8, "delta_pt": 0.63, "mcnemar_p": 0.5034, "significant_95": False},
                },
            }
        },
        "android_replay_exports": {
            "base_v6_xsmall": {"file": "android_replay_scores_base_v6_xsmall.jsonl", "rows": 9024, "sha256": "a" * 64, "scoring_s": 5.0},
            "arm_a_1_8b_pure": {"file": "android_replay_scores_arm_a_1_8b_pure.jsonl", "rows": 9024, "sha256": "b" * 64, "scoring_s": 5.0},
        },
        "student_calibrations_on_strat_calib": {
            "base_v6_xsmall": {"beta": 1.3, "temp_pure": 1.4, "temp_fused": 1.8},
            "arm_a_1_8b_pure": {"beta": 1.2, "temp_pure": 1.3, "temp_fused": 1.7},
        },
    }
    md = e1._render_e1_mini_markdown(rep)
    assert "arm_mode=arm_a_only" in md
    assert "Arm A (1.8B)" in md
    assert "Arm B" not in md
    assert "android_replay_scores_arm_a_1_8b_pure.jsonl" in md


def test_notebook_defaults_to_arm_a_only_and_isolates_arm_mode() -> None:
    nb_path = Path(__file__).resolve().parents[1] / "notebooks/PhaseE1_Mini_Selective13B_2Arm_Distill.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][1]["source"])
    ast.parse(src)
    assert "ARM_MODE = 'arm_a_only'" in src
    assert "arm_mode=ARM_MODE" in src
    assert "'--arms', ARM_MODE" in src
