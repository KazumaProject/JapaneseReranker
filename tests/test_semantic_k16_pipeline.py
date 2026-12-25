"""Unit tests for Nazuna Semantic-K16 data/distill/training pipeline & Colab notebooks."""

from __future__ import annotations

import ast
import json
import math
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import PreTrainedTokenizerFast

from python.train.distill_hf_shards import combine_ensemble_scores
from python.train.prose import build_prose_candidate_ids, build_prose_prefix_ids
from python.train.train_stage1_lm import Stage1LMConfig, train_stage1_lm
from python.train.train_stage2 import Stage2Config, train_stage2

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_tiny_tokenizer(tmp_path: Path) -> Path:
    vocab = [
        ("<unk>", 0.0),
        ("<s>", 0.0),
        ("</s>", 0.0),
        ("<pad>", 0.0),
        ("▁", -1.0),
        ("先", -2.0),
        ("生", -2.0),
        ("先生", -0.5),
        ("この", -2.0),
        ("生き残る", -2.0),
        ("変", -2.0),
        ("換", -2.0),
        ("返", -2.0),
        ("還", -2.0),
        ("変換", -1.0),
        ("返還", -1.0),
        ("ライブ", -1.0),
        ("を", -1.0),
        ("する", -1.0),
        ("。", -1.0),
        ("[表記:標準]", -1.0),
    ]
    tok = Tokenizer(models.Unigram(vocab, unk_id=0))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    fast = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<s>",
        eos_token="</s>",
        pad_token="<pad>",
    )
    tok_dir = tmp_path / "tok"
    tok_dir.mkdir(parents=True, exist_ok=True)
    fast.save_pretrained(str(tok_dir))
    return tok_dir


def test_prose_right_context_separate_tokenization_prevents_boundary_merge(tmp_path: Path) -> None:
    tok_dir = _make_tiny_tokenizer(tmp_path)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    # Even though "先生" has higher Unigram score than "先"+"生", separate tokenization must NOT merge them.
    ids = build_prose_candidate_ids(tok, "この先", "生", has_left=True)
    sen_id = tok.convert_tokens_to_ids("先")
    sei_id = tok.convert_tokens_to_ids("生")
    sensei_id = tok.convert_tokens_to_ids("先生")
    assert sensei_id not in ids
    assert sen_id in ids and sei_id in ids

    pref, has_left = build_prose_prefix_ids(tok, "")
    assert not has_left
    assert pref == [tok.bos_token_id]


def test_combine_ensemble_scores_temperature_and_weights() -> None:
    s1 = [0.0, -2.0, -4.0]
    s2 = [-2.0, 0.0, -4.0]
    out = combine_ensemble_scores([s1, s2], weights=[0.5, 0.5], temps=[1.0, 1.0])
    assert len(out) == 3
    assert out[0] == pytest.approx(out[1], abs=1e-6)
    assert out[0] > out[2]
    assert all(math.isfinite(x) for x in out)


def test_parquet_stage1_5_and_stage2_k16_e2e_with_gradients(tmp_path: Path) -> None:
    tok_dir = _make_tiny_tokenizer(tmp_path)
    model_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 21,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 192,
        "tie_word_embeddings": True,
    }
    cfg_path = tmp_path / "tiny_model.json"
    cfg_path.write_text(json.dumps(model_cfg), encoding="utf-8")

    # Write Stage 1.5 Parquet shard
    s15_dir = tmp_path / "stage1_5_semantic"
    s15_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"text": "ライブ変換をする。ライブ変換をする。", "source": "wordnet"}] * 16),
        s15_dir / "shard_000.parquet",
    )

    s15_out = tmp_path / "s15_out"
    res15 = train_stage1_lm(
        Stage1LMConfig(
            input_paths=(s15_dir,),
            tokenizer_dir=tok_dir,
            output_dir=s15_out,
            model_config_path=cfg_path,
            seq_len=32,
            batch_size=2,
            max_steps=3,
            max_lr=1e-3,
            embed_lr_scale=0.2,
            device="cpu",
            seed=42,
        )
    )
    assert res15.global_step == 3
    assert math.isfinite(res15.final_loss)

    # Write Stage 2 K=16 Parquet train & val shards (using 16 candidates per row)
    s2_dir = tmp_path / "stage2_k16_distill"
    s2_dir.mkdir()
    cands = ["ライブ変換", "ライブ返還"] + [f"変換" for _ in range(14)]
    cands = [f"ライブ変換" if i == 0 else ("ライブ返還" if i == 1 else f"変換{i}") for i in range(16)]
    row = {
        "left": "",
        "right": "をする。",
        "reading": "らいぶへんかん",
        "candidates": cands,
        "viterbi_costs": [1000.0 + i * 100.0 for i in range(16)],
        "teacher_scores": [-0.5 if i == 0 else -3.0 - 0.1 * i for i in range(16)],
        "label": 0,
        "style": "[表記:標準]",
        "is_noisy": False,
        "style_alt_indices": [],
    }
    pq.write_table(pa.Table.from_pylist([row] * 8), s2_dir / "shard_000.parquet")

    val_dir = tmp_path / "stage2_k16_val"
    val_dir.mkdir()
    pq.write_table(pa.Table.from_pylist([row] * 4), val_dir / "val_general_k16.parquet")

    s2_out = tmp_path / "s2_out"
    res2 = train_stage2(
        Stage2Config(
            input_paths=(s2_dir,),
            val_input_paths=(val_dir / "val_general_k16.parquet",),
            tokenizer_dir=tok_dir,
            output_dir=s2_out,
            model_path_or_config=s15_out,
            mode="prose",
            seq_len=64,
            max_candidates=16,
            length_penalty_alpha=0.0,
            use_viterbi_fusion=True,
            use_context_adaptive_fusion=True,
            fusion_cost_weight=0.40,
            fusion_cost_weight_with_context=0.30,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.05,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3,
            eval_every_steps=2,
            device="cpu",
            seed=42,
        )
    )
    assert res2.global_step == 3
    assert all(math.isfinite(x) for x in res2.listwise_loss_history)


@pytest.mark.parametrize(
    "nb_rel",
    [
        "notebooks/run_colab_semantic_distill_hf.ipynb",
        "notebooks/run_colab_train_semantic_k16.ipynb",
    ],
)
def test_colab_notebooks_ast_and_safety_invariants(nb_rel: str) -> None:
    nb_path = REPO_ROOT / nb_rel
    assert nb_path.is_file(), f"Missing notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    code_cells = ["".join(c.get("source", [])) for c in nb.get("cells", []) if c.get("cell_type") == "code"]
    assert code_cells, f"No code cells in {nb_rel}"
    full_code = "\n\n".join(code_cells)
    for idx, src in enumerate(code_cells):
        # Strip IPython magics before ast.parse
        cleaned = "\n".join(
            line if not line.lstrip().startswith(("!", "%")) else "pass"
            for line in src.splitlines()
        )
        ast.parse(cleaned, filename=f"{nb_rel}:cell{idx}")
    assert "subprocess.Popen" in full_code, f"{nb_rel} must stream subprocess output via Popen"
    assert "unassign" in full_code, f"{nb_rel} must call runtime.unassign() in finally"
    assert "finally:" in full_code, f"{nb_rel} must guard unassign() with try/finally"
    assert "SecretNotFoundError" in full_code, f"{nb_rel} must catch Colab SecretNotFoundError"
    if "distill" in nb_rel:
        assert "TIER1_TEACHER_REVISIONS" in full_code and "TIER2_TEACHER_REVISIONS" in full_code
        assert "--teacher-revisions" in full_code and "--tier2-teacher-revisions" in full_code
        assert "--cu-ledger-backup-path" in full_code
        assert "TOTAL_DISTILL_CU_BUDGET = 1200.0" in full_code
    else:
        assert "--distill-cu-ledger-backup" in full_code
        assert "TRAIN_CU_BUDGET = 0.0" in full_code


def test_run_semantic_k16_train_imports_and_configs() -> None:
    from python.train.run_semantic_k16_train import TIER_SPECS, parse_args
    from python.train.train_stage2 import Stage2Config

    for tier, spec in TIER_SPECS.items():
        args = parse_args(["--tier", tier, "--output-dir", "/tmp/out"])
        assert args.tier == tier
        cfg = Stage2Config.from_yaml(
            REPO_ROOT / spec["stage2_config"],
            input_paths=("/tmp/s2",),
            tokenizer_dir="/tmp/tok",
            output_dir="/tmp/out",
        )
        assert cfg.max_candidates == 16
        assert cfg.mode == "prose"


def test_chunked_stage1_kd_loss_matches_unchunked_exact() -> None:
    from python.train.train_stage1_lm import compute_stage1_kd_loss

    torch.manual_seed(7)
    s_logits = torch.randn(4, 12, 32, requires_grad=True)
    t_logits = torch.randn(4, 12, 32)
    labels = torch.randint(0, 32, (4, 12))
    labels[:, 0] = -100
    labels[0, 8:] = -100

    tot_full, ce_full, kd_full = compute_stage1_kd_loss(
        s_logits, t_logits, labels, kd_alpha=0.25, kd_temp=1.5, chunk_tokens=100000
    )
    tot_chunk, ce_chunk, kd_chunk = compute_stage1_kd_loss(
        s_logits, t_logits, labels, kd_alpha=0.25, kd_temp=1.5, chunk_tokens=7
    )
    assert torch.allclose(tot_full, tot_chunk, atol=1e-5)
    assert torch.allclose(ce_full, ce_chunk, atol=1e-5)
    assert torch.allclose(kd_full, kd_chunk, atol=1e-5)


def test_lcp_prefix_shared_scoring_matches_full_forward_exact(tmp_path: Path) -> None:
    from python.train.modeling import load_or_init_model
    from python.train.precompute_teacher import (
        score_candidates_lcp_prefix_shared,
        score_candidates_with_teacher_model,
    )

    tok_dir = _make_tiny_tokenizer(tmp_path)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 21,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 192,
        "tie_word_embeddings": True,
    }
    cfg_path = tmp_path / "lcp_model.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    torch.manual_seed(123)
    model = load_or_init_model(cfg_path, tokenizer=tok).eval()

    records = [
        # Long shared prefix (hits KV-cached LCP path)
        {
            "left": "この先生はこのライブをする。このライブをする。",
            "right": "をする。",
            "candidates": ["ライブ変換", "ライブ返還", "変換"],
        },
        # Short / empty prefix (hits fallback path)
        {
            "left": "",
            "right": "",
            "candidates": ["変換", "返還"],
        },
        # 1-token edge case (tests V4-M1 non-negative clamp)
        {
            "left": "",
            "right": "",
            "candidates": ["を", "。"],
        },
    ]
    ref_scores = score_candidates_with_teacher_model(
        model, tok, records, device=torch.device("cpu"), dtype=torch.float32, max_seq_len=64
    )
    lcp_scores = score_candidates_lcp_prefix_shared(
        model,
        tok,
        records,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_seq_len=64,
        min_shared_prefix=3,
    )
    assert len(ref_scores) == len(lcp_scores) == len(records)
    for r_ref, r_lcp in zip(ref_scores, lcp_scores, strict=True):
        assert len(r_ref) == len(r_lcp)
        for a, b in zip(r_ref, r_lcp, strict=True):
            assert abs(a - b) < 5e-3, f"LCP parity mismatch: ref={a}, lcp={b}"


def test_pretokenized_memmap_stage1_5_and_arrow_ipc_stage2_decoupled_ref_eval(tmp_path: Path) -> None:
    tok_dir = _make_tiny_tokenizer(tmp_path)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    model_cfg = {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": 21,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 192,
        "tie_word_embeddings": True,
    }
    cfg_path = tmp_path / "tiny_v4.json"
    cfg_path.write_text(json.dumps(model_cfg), encoding="utf-8")

    # Pre-tokenized uint16 Stage 1.5 Parquet shard (V4-C2)
    pretok_dir = tmp_path / "stage1_5_tokens_xsmall"
    pretok_dir.mkdir()
    body = tok.encode("ライブ変換をする。ライブ変換をする。", add_special_tokens=False)
    seq = [tok.bos_token_id, *body, tok.eos_token_id]
    pq.write_table(
        pa.table({"ids": pa.array([seq] * 16, type=pa.list_(pa.uint16()))}),
        pretok_dir / "shard_000.parquet",
    )

    eval_steps_seen: list[int] = []
    s15_out = tmp_path / "s15_out"
    res15 = train_stage1_lm(
        Stage1LMConfig(
            input_paths=(pretok_dir,),
            tokenizer_dir=tok_dir,
            output_dir=s15_out,
            model_config_path=cfg_path,
            seq_len=32,
            batch_size=2,
            max_steps=4,
            save_every_steps=2,
            eval_every_steps=2,
            eval_fn=lambda _m, st: eval_steps_seen.append(st),
            memmap_cache_dir=tmp_path / "mm_cache",
            max_lr=1e-3,
            device="cpu",
            seed=42,
            single_doc_mode=True,
        )
    )
    assert res15.global_step == 4
    assert eval_steps_seen == [2, 4]
    assert (tmp_path / "mm_cache" / "tokens.uint16.bin").is_file()

    # Stage 2 Arrow IPC mmap + decoupled ref_model vs eval_baseline_model + style masking (V4-C3, V4-H1)
    s2_dir = tmp_path / "stage2_k16_distill"
    s2_dir.mkdir()
    cands = ["ライブ変換", "ライブ返還"] + [f"変換{i}" for i in range(2, 16)]
    row_normal = {
        "left": "この",
        "right": "をする。",
        "reading": "らいぶへんかん",
        "candidates": cands,
        "viterbi_costs": [1000.0 + i * 100.0 for i in range(16)],
        "teacher_scores": [-0.5 if i == 0 else -3.0 - 0.1 * i for i in range(16)],
        "teacher_tier_weight": 0.75,
        "label": 0,
        "style": "[表記:標準]",
        "is_noisy": False,
        "style_alt_indices": [],
    }
    row_style = dict(row_normal, teacher_scores=None, style_alt_indices=[1], teacher_tier_weight=0.0)
    pq.write_table(pa.Table.from_pylist([row_normal, row_style] * 6), s2_dir / "shard_000.parquet")

    val_dir = tmp_path / "stage2_k16_val"
    val_dir.mkdir()
    pq.write_table(pa.Table.from_pylist([row_normal] * 4), val_dir / "val_general_k16.parquet")

    s2_out = tmp_path / "s2_out"
    res2 = train_stage2(
        Stage2Config(
            input_paths=(s2_dir,),
            val_input_paths=(val_dir / "val_general_k16.parquet",),
            tokenizer_dir=tok_dir,
            output_dir=s2_out,
            model_path_or_config=s15_out,
            ref_model_path=s15_out,
            eval_baseline_model_path=s15_out / "checkpoint-2",
            arrow_ipc_cache_dir=tmp_path / "arrow_ipc_cache",
            mode="prose",
            seq_len=64,
            max_candidates=16,
            length_penalty_alpha=0.0,
            use_viterbi_fusion=True,
            use_context_adaptive_fusion=True,
            fusion_cost_weight=0.40,
            fusion_cost_weight_with_context=0.30,
            teacher_kd_lambda=0.55,
            ref_kl_lambda=0.04,
            style_margin=1.8,
            hard_neg_margin=0.75,
            hard_neg_margin_lambda=0.20,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_steps=3,
            eval_every_steps=2,
            device="cpu",
            seed=42,
        )
    )
    assert res2.global_step == 3
    assert (tmp_path / "arrow_ipc_cache" / "stage2_records.arrow").is_file()
    assert all(math.isfinite(x) for x in res2.listwise_loss_history)


def test_global_4_teacher_cu_budget_cannot_exceed_ceiling_across_restarts(tmp_path: Path) -> None:
    from python.train.distill_hf_shards import GlobalDistillCUBudgetTracker

    ledger = tmp_path / "cu_ledger.json"
    plan = [
        (1, "t1_qwen14b", 1_766_647),
        (1, "t1_llmjp13b", 1_766_647),
        (2, "t2_qwen7b", 1_428_576),
        (2, "t2_llmjp3b", 1_428_576),
    ]
    tracker = GlobalDistillCUBudgetTracker(
        total_budget_cu=1200.0,
        cu_per_hour=13.0,
        teacher_plan=plan,
        ledger_path=ledger,
    )
    # 1) Unmeasured 0/138 shards (reproduces 1e2c2b1 A100 40GB failure: spent=2.81 CU) MUST NOT abort on speculation!
    tracker.record_overhead(778.0)  # ~2.81 CU
    pre_summary = tracker.check_budget()
    assert pre_summary["spent_total_cu"] == pytest.approx(2.81, abs=0.05)

    # 2) Slow temporary rate (projected > 1200 CU, actual spent ~36 CU << 1200 CU) logs telemetry ONLY, NEVER aborts!
    mid_summary = tracker.record_shard_and_check(slug="t1_qwen14b", rows_scored=100, elapsed_sec=10000.0)
    assert mid_summary["spent_total_cu"] < 50.0
    assert mid_summary["projected_total_all_teachers_cu"] > 1200.0

    # 3) Ledger persists actual spent CU across Colab restarts and HARD-ABORTS when ACTUAL spent > limit!
    assert ledger.is_file()
    tracker_restarted = GlobalDistillCUBudgetTracker(
        total_budget_cu=35.0,
        cu_per_hour=13.0,
        teacher_plan=[(1, "t1_qwen14b", 0), (1, "t1_llmjp13b", 0), (2, "t2_qwen7b", 0), (2, "t2_llmjp3b", 0)],
        ledger_path=ledger,
    )
    assert tracker_restarted.total_spent_cu() > 35.0
    with pytest.raises(RuntimeError, match="GLOBAL distillation CU budget exceeded"):
        tracker_restarted.check_budget()

    # 4) Global 2,000 CU project ceiling still hard-aborts even when phase cap total_budget_cu=0 (disabled)!
    tracker_proj = GlobalDistillCUBudgetTracker(
        total_budget_cu=0.0,
        cu_per_hour=13.0,
        teacher_plan=[(1, "t1_qwen14b", 0)],
        ledger_path=ledger,
        project_total_ceiling_cu=35.0,
    )
    with pytest.raises(RuntimeError, match="GLOBAL 2,000 CU project ceiling exceeded"):
        tracker_proj.check_budget()


def test_score_and_distill_shards_reject_stale_sha_and_candidate_reorder(tmp_path: Path) -> None:
    from python.train.distill_hf_shards import (
        DEFAULT_TEACHER_REVISIONS,
        SCORER_VERSION,
        _write_score_shard,
        build_distilled_output_schema,
        combine_ensemble_scores,
        compute_distill_recipe_sha256,
        row_input_fingerprint,
        row_record_fingerprint,
        validate_and_read_score_shard,
        validate_distilled_shard,
    )

    rev_q14 = DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-14B"]
    rows = [
        {
            "style": "",
            "left": "赤い",
            "right": "を食べる",
            "reading": "りんご",
            "candidates": ["林檎", "りんご"],
            "label": 0,
            "viterbi_costs": [1000.0, 1500.0],
            "pillar": "general_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
        },
        {
            "style": "",
            "left": "青い",
            "right": "を見る",
            "reading": "そら",
            "candidates": ["空", "宙"],
            "label": 0,
            "viterbi_costs": [800.0, 1400.0],
            "pillar": "general_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
        },
    ]
    fps = {i: row_input_fingerprint(r) for i, r in enumerate(rows)}
    rfps = {i: row_record_fingerprint(r) for i, r in enumerate(rows)}
    sc_path = tmp_path / "shard_000.parquet"
    _write_score_shard(
        sc_path,
        {0: [-1.0, -2.0], 1: [-0.5, -3.0]},
        fps,
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
        teacher_model_revision=rev_q14,
        tier_id=1,
        max_seq_len=192,
        expected_row_count=2,
    )

    # 1) Exact match passes
    ok_map, err = validate_and_read_score_shard(
        sc_path,
        rows=rows,
        expected_target_idxs=[0, 1],
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
        teacher_model_revision=rev_q14,
        tier_id=1,
        max_seq_len=192,
    )
    assert err is None and ok_map is not None and len(ok_map) == 2

    # 2) Changed raw shard SHA is rejected
    bad_map, err = validate_and_read_score_shard(
        sc_path,
        rows=rows,
        expected_target_idxs=[0, 1],
        raw_shard_sha256="bbb222",
        teacher_model_id="Qwen/Qwen2.5-14B",
        teacher_model_revision=rev_q14,
        tier_id=1,
        max_seq_len=192,
    )
    assert bad_map is None and err is not None and "raw_sha_mismatch" in err

    # 2b) Changed teacher_model_revision is rejected
    bad_rev, err_rev = validate_and_read_score_shard(
        sc_path,
        rows=rows,
        expected_target_idxs=[0, 1],
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
        teacher_model_revision="0" * 40,
        tier_id=1,
        max_seq_len=192,
    )
    assert bad_rev is None and err_rev is not None and "revision_mismatch" in err_rev

    # 3) Swapped candidate order (same SHA forced) is rejected by row_fp!
    rows_swapped = [dict(rows[0], candidates=["りんご", "林檎"]), rows[1]]
    bad_map2, err2 = validate_and_read_score_shard(
        sc_path,
        rows=rows_swapped,
        expected_target_idxs=[0, 1],
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
        teacher_model_revision=rev_q14,
        tier_id=1,
        max_seq_len=192,
    )
    assert bad_map2 is None and err2 is not None and "row_fingerprint_mismatch" in err2

    # 4) Distilled shard validation rejects mismatched SHA, recipe, or tampered candidates
    recipe = compute_distill_recipe_sha256(
        teacher_models=["Qwen/Qwen2.5-14B"],
        teacher_revisions=[rev_q14],
        teacher_weights=[1.0],
        teacher_temps=[1.5],
        tier2_teacher_models=[],
        tier2_teacher_revisions=[],
        tier2_teacher_weights=[],
        tier2_teacher_temps=[],
        b3_consensus_margin=0.5,
        max_seq_len=192,
    )
    raw_tbl = pa.Table.from_pylist(rows)
    out_schema = build_distilled_output_schema(raw_tbl.schema)
    pm0 = [[-1.0, -2.0]]
    pm1 = [[-0.5, -3.0]]
    d_rows = [
        dict(
            rows[0],
            raw_row_idx=0,
            row_fp=fps[0],
            row_record_fp=rfps[0],
            exclude_from_train=False,
            teacher_scores=combine_ensemble_scores(pm0, [1.0], [1.5]),
            teacher_scores_per_model=pm0,
        ),
        dict(
            rows[1],
            raw_row_idx=1,
            row_fp=fps[1],
            row_record_fp=rfps[1],
            exclude_from_train=False,
            teacher_scores=combine_ensemble_scores(pm1, [1.0], [1.5]),
            teacher_scores_per_model=pm1,
        ),
    ]
    meta = {
        b"raw_shard_sha256": b"aaa111",
        b"distill_recipe_sha256": recipe.encode("utf-8"),
        b"scorer_version": SCORER_VERSION.encode("utf-8"),
        b"expected_raw_rows": b"2",
        b"kept_rows": b"2",
        b"b3_excluded_rows": b"0",
    }
    tbl = pa.Table.from_pylist(d_rows, schema=out_schema).replace_schema_metadata(meta)
    d_path = tmp_path / "distill_000.parquet"
    pq.write_table(tbl, d_path)
    assert validate_distilled_shard(
        d_path,
        raw_rows=rows,
        raw_shard_sha256="aaa111",
        distill_recipe_sha256=recipe,
        teacher_weights=[1.0],
        teacher_temps=[1.5],
    )[0]
    assert not validate_distilled_shard(d_path, raw_rows=rows, raw_shard_sha256="ccc333", distill_recipe_sha256=recipe)[0]
    assert not validate_distilled_shard(d_path, raw_rows=rows_swapped, raw_shard_sha256="aaa111", distill_recipe_sha256=recipe)[0]

    # 5) Tampered candidate order with unchanged row_fp inside distilled file MUST be rejected!
    d_rows_tampered = [dict(d_rows[0], candidates=["りんご", "林檎"]), d_rows[1]]
    tbl_t = pa.Table.from_pylist(d_rows_tampered, schema=out_schema).replace_schema_metadata(meta)
    d_tampered = tmp_path / "distill_tampered.parquet"
    pq.write_table(tbl_t, d_tampered)
    ok_t, reason_t, _ = validate_distilled_shard(d_tampered, raw_rows=rows, raw_shard_sha256="aaa111", distill_recipe_sha256=recipe)
    assert not ok_t and reason_t is not None and "row_input_fingerprint_mismatch" in reason_t

    # 6) Explicit output schema handles all-Tier-3 (null teacher_scores) and empty shards without pa.null() crash
    tier3_tbl = pa.Table.from_pylist(
        [
            dict(
                rows[0],
                distill_tier=3,
                raw_row_idx=0,
                row_fp=fps[0],
                row_record_fp=rfps[0],
                exclude_from_train=False,
                teacher_scores=None,
                teacher_scores_per_model=None,
            )
        ],
        schema=out_schema,
    )
    empty_tbl = pa.Table.from_pylist([], schema=out_schema)
    assert tier3_tbl.schema == empty_tbl.schema
    assert pa.types.is_list(tier3_tbl.schema.field("teacher_scores").type)


def test_training_preflight_requires_100pct_shards_and_matching_raw_sha(tmp_path: Path) -> None:
    from python.train.distill_hf_shards import DEFAULT_TEACHER_REVISIONS, SCORER_VERSION, file_sha256
    from python.train.run_semantic_k16_train import verify_distilled_dataset_completeness

    d_dir = tmp_path / "stage2_k16_distill"
    d_dir.mkdir()
    dist_shas = {}
    for name, sha in (("shard_000.parquet", "sha0"), ("shard_001.parquet", "sha1")):
        tbl = pa.table(
            {
                "raw_row_idx": pa.array([0], type=pa.int32()),
                "row_fp": pa.array([123], type=pa.int64()),
                "row_record_fp": pa.array([456], type=pa.int64()),
                "exclude_from_train": pa.array([False], type=pa.bool_()),
                "teacher_scores": pa.array([[-1.0, -2.0]], type=pa.list_(pa.float64())),
                "teacher_scores_per_model": pa.array([[[-1.0, -2.0]]], type=pa.list_(pa.list_(pa.float64()))),
            }
        ).replace_schema_metadata(
            {
                b"raw_shard_sha256": sha.encode("utf-8"),
                b"distill_recipe_sha256": b"rec123",
                b"scorer_version": SCORER_VERSION.encode("utf-8"),
                b"expected_raw_rows": b"1",
                b"kept_rows": b"1",
                b"b3_excluded_rows": b"0",
            }
        )
        fp = d_dir / name
        pq.write_table(tbl, fp)
        dist_shas[name] = file_sha256(fp)

    # 1) Missing 1 shard (2 of 3 present) -> MUST FAIL
    with pytest.raises(RuntimeError, match="Incomplete or mismatched"):
        verify_distilled_dataset_completeness(
            s2_distill_dir=d_dir,
            expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet", "shard_002.parquet"},
            expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "sha1", "shard_002.parquet": "sha2"},
        )

    # 2) Missing DISTILL_MANIFEST.json -> MUST FAIL
    with pytest.raises(FileNotFoundError, match="DISTILL_MANIFEST.json"):
        verify_distilled_dataset_completeness(
            s2_distill_dir=d_dir,
            expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
            expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "sha1"},
        )

    # 3) Manifest with complete=True + pinned teacher_revisions + matching raw, recipe & distilled SHAs -> PASSES
    manifest = {
        "scorer_version": SCORER_VERSION,
        "distill_recipe_sha256": "rec123",
        "teacher_revisions": {
            "Qwen/Qwen2.5-14B": DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-14B"],
            "llm-jp/llm-jp-3-13b": DEFAULT_TEACHER_REVISIONS["llm-jp/llm-jp-3-13b"],
        },
        "tier2_teacher_revisions": {
            "Qwen/Qwen2.5-7B": DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-7B"],
            "llm-jp/llm-jp-3-3.7b": DEFAULT_TEACHER_REVISIONS["llm-jp/llm-jp-3-3.7b"],
        },
        "complete": True,
        "total_raw_shards": 2,
        "verified_distilled_shards": 2,
        "shards": {
            "shard_000.parquet": {"raw_shard_sha256": "sha0", "distilled_shard_sha256": dist_shas["shard_000.parquet"], "raw_rows": 1},
            "shard_001.parquet": {"raw_shard_sha256": "sha1", "distilled_shard_sha256": dist_shas["shard_001.parquet"], "raw_rows": 1},
        },
    }
    (d_dir / "DISTILL_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    verify_distilled_dataset_completeness(
        s2_distill_dir=d_dir,
        expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
        expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "sha1"},
    )

    # 3b) Unpinned teacher revision in manifest -> MUST FAIL
    bad_man = dict(manifest, teacher_revisions={"Qwen/Qwen2.5-14B": "main"})
    (d_dir / "DISTILL_MANIFEST.json").write_text(json.dumps(bad_man), encoding="utf-8")
    with pytest.raises(RuntimeError, match="unpinned"):
        verify_distilled_dataset_completeness(
            s2_distill_dir=d_dir,
            expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
            expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "sha1"},
        )
    (d_dir / "DISTILL_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")

    # 4) Stale raw SHA mismatch -> MUST FAIL
    with pytest.raises(RuntimeError, match="stale raw data"):
        verify_distilled_dataset_completeness(
            s2_distill_dir=d_dir,
            expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
            expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "NEW_SHA1"},
        )

    # 5) Missing expected_raw_shas entry -> MUST FAIL (never silently skip SHA check!)
    with pytest.raises(RuntimeError, match="without raw SHA-256"):
        verify_distilled_dataset_completeness(
            s2_distill_dir=d_dir,
            expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
            expected_raw_shas={"shard_000.parquet": "sha0"},
        )


def test_strict_stage1_5_wise_ft_and_release_gates(tmp_path: Path) -> None:
    from python.eval.release_gate import (
        check_pixel_device_gate,
        evaluate_release_decision,
        evaluate_stage1_5_gate,
        evaluate_wise_ft_candidate_eligibility,
        extract_replay_candidate_cost,
    )
    from python.train.run_semantic_k16_train import TrainingCUBudgetTracker

    # 0) Replay candidate cost parser matches real ajimee_v2.jsonl nested schema
    assert extract_replay_candidate_cost({"hypothesis": {"viterbi_cost": 4321.5}, "dict_cost": 999.0}, 2) == 4321.5
    assert extract_replay_candidate_cost({"dict_cost": 1234.0}, 2) == 1234.0

    # 1) Stage 1.5 gate rejects K=16 or K=5 pure/fused regression below Base V6
    bad_s15 = evaluate_stage1_5_gate(
        k16_metrics={"base_fused_top1": 0.80, "fused_top1": 0.79, "fused_delta": -0.01, "base_pure_top1": 0.70, "pure_top1": 0.71, "pure_delta": 0.01, "slices": {}},
        k5_metrics={"base_fused_top1": 0.85, "fused_top1": 0.85, "fused_delta": 0.0, "base_pure_top1": 0.75, "pure_top1": 0.75, "pure_delta": 0.0},
    )
    assert not bad_s15["passed"] and bad_s15["failures"]

    bad_s15_k5_pure = evaluate_stage1_5_gate(
        k16_metrics={"base_fused_top1": 0.80, "fused_top1": 0.81, "fused_delta": 0.01, "base_pure_top1": 0.70, "pure_top1": 0.71, "pure_delta": 0.01, "slices": {}},
        k5_metrics={"base_fused_top1": 0.85, "fused_top1": 0.85, "fused_delta": 0.0, "base_pure_top1": 0.75, "pure_top1": 0.73, "pure_delta": -0.02},
    )
    assert not bad_s15_k5_pure["passed"]

    good_s15 = evaluate_stage1_5_gate(
        k16_metrics={
            "n": 100,
            "base_fused_top1": 0.80,
            "fused_top1": 0.81,
            "fused_delta": 0.01,
            "base_pure_top1": 0.70,
            "pure_top1": 0.72,
            "pure_delta": 0.02,
            "fused_wins": 3,
            "fused_losses": 2,
            "fused_net": 1,
            "fused_mcnemar_p": 0.5,
            "pure_wins": 4,
            "pure_losses": 2,
            "pure_net": 2,
            "pure_mcnemar_p": 0.34375,
            "slices": {"s1": {"n": 100, "w": 3, "l": 2, "net": 1, "fused": 0.81, "pure": 0.72}},
        },
        k5_metrics={
            "n": 100,
            "base_fused_top1": 0.85,
            "fused_top1": 0.86,
            "fused_delta": 0.01,
            "base_pure_top1": 0.75,
            "pure_top1": 0.76,
            "pure_delta": 0.01,
            "fused_wins": 2,
            "fused_losses": 1,
            "fused_net": 1,
            "fused_mcnemar_p": 0.5,
            "pure_wins": 2,
            "pure_losses": 1,
            "pure_net": 1,
            "pure_mcnemar_p": 0.5,
            "slices": {"s1": {"n": 100, "w": 2, "l": 1, "net": 1, "fused": 0.86, "pure": 0.76}},
        },
    )
    assert good_s15["passed"]

    # 2) WiSE-FT eligibility rejects K=5 regression or K=5 slice regression AND requires McNemar significance
    ok_w, reasons_w = evaluate_wise_ft_candidate_eligibility(
        k16_metrics={
            "n": 1000,
            "all_slices_w_ge_l": True,
            "fused_net": 25,
            "fused_wins": 35,
            "fused_losses": 10,
            "fused_delta": 0.025,
            "pure_net": 30,
            "pure_wins": 40,
            "pure_losses": 10,
            "pure_delta": 0.030,
        },
        k5_metrics={"all_slices_w_ge_l": False, "regressing_slices": ["s1"], "fused_net": 5, "pure_net": 5},
    )
    assert not ok_w and any("k5_slice_regression" in r for r in reasons_w)

    # 3) Pixel gate rejects NaN, bool, missing expected_gguf_path, and over-budget latency
    gguf_file = tmp_path / "nazuna-xsmall-q4_k_m.gguf"
    gguf_file.write_bytes(b"fake-gguf-content")
    import hashlib
    gguf_sha = hashlib.sha256(b"fake-gguf-content").hexdigest()

    assert not check_pixel_device_gate(None, tier="xsmall", expected_gguf_path=gguf_file)["passed"]
    pix_json = tmp_path / "pixel.json"
    pix_json.write_text(
        json.dumps({
            "device_model": "Pixel 9 Pro",
            "k5_p50_ms": 12.0,
            "k5_p95_ms": 22.0,
            "k16_p50_ms": 40.0,
            "k16_p95_ms": 68.0,
            "peak_rss_mb": 72.0,
            "gguf_sha256": gguf_sha,
        }),
        encoding="utf-8",
    )
    assert check_pixel_device_gate(pix_json, tier="xsmall", expected_gguf_path=gguf_file)["passed"]
    assert not check_pixel_device_gate(pix_json, tier="xsmall", expected_gguf_path=None)["passed"]

    # NaN / bool bypass attempts MUST FAIL
    pix_nan = tmp_path / "pixel_nan.json"
    pix_nan.write_text(
        '{"device_model":"Pixel 9","k5_p50_ms":10,"k5_p95_ms":NaN,"k16_p50_ms":20,"k16_p95_ms":30,"peak_rss_mb":50,"gguf_sha256":"' + gguf_sha + '"}',
        encoding="utf-8",
    )
    assert not check_pixel_device_gate(pix_nan, tier="xsmall", expected_gguf_path=gguf_file)["passed"]

    pix_bool = tmp_path / "pixel_bool.json"
    pix_bool.write_text(
        json.dumps({"device_model": "Pixel 9", "k5_p50_ms": True, "k5_p95_ms": True, "k16_p50_ms": 20, "k16_p95_ms": 30, "peak_rss_mb": 50, "gguf_sha256": gguf_sha}),
        encoding="utf-8",
    )
    assert not check_pixel_device_gate(pix_bool, tier="xsmall", expected_gguf_path=gguf_file)["passed"]

    # 4) Release decision requires valid schema + GGUF + Official + Holdout + Pixel for production
    from python.eval.release_gate import (
        evaluate_holdout_gate,
        evaluate_official_split_reports,
        exact_mcnemar_one_sided_p,
    )

    def _mk_paired(n: int, bf: float, fw: int, fl: int, bp: float, pw: int, pl: int) -> dict:
        fn, pn = fw - fl, pw - pl
        ft, pt = round(bf + fn / n, 5), round(bp + pn / n, 5)
        return {
            "n": n,
            "base_fused_top1": bf,
            "base_pure_top1": bp,
            "fused_top1": ft,
            "pure_top1": pt,
            "fused_delta": round(ft - bf, 5),
            "pure_delta": round(pt - bp, 5),
            "fused_wins": fw,
            "fused_losses": fl,
            "fused_net": fn,
            "fused_mcnemar_p": round(exact_mcnemar_one_sided_p(fw, fl), 6),
            "pure_wins": pw,
            "pure_losses": pl,
            "pure_net": pn,
            "pure_mcnemar_p": round(exact_mcnemar_one_sided_p(pw, pl), 6),
            "all_slices_w_ge_l": fn >= 0,
            "regressing_slices": [],
            "slices": {"s1": {"n": n, "w": fw, "l": fl, "net": fn, "fused": ft, "pure": pt}},
        }

    valid_holdout = evaluate_holdout_gate(
        k16_metrics=_mk_paired(1000, 0.80, 35, 10, 0.70, 40, 10),
        k5_metrics=_mk_paired(1000, 0.85, 15, 3, 0.75, 12, 3),
    )
    assert valid_holdout["passed"]
    valid_off_splits = {
        "ajimee_v1": {"k16": _mk_paired(200, 0.80, 5, 2, 0.70, 5, 2), "k5": _mk_paired(200, 0.85, 4, 2, 0.75, 4, 2)},
        "ajimee_v2_all": {"k16": _mk_paired(628, 0.80, 20, 4, 0.70, 20, 4), "k5": _mk_paired(628, 0.85, 10, 3, 0.75, 8, 3)},
        "ajimee_v2_dev": {"k16": _mk_paired(298, 0.80, 8, 2, 0.70, 8, 2), "k5": _mk_paired(298, 0.85, 5, 2, 0.75, 4, 2)},
        "ajimee_v2_test": {"k16": _mk_paired(130, 0.80, 5, 1, 0.70, 5, 1), "k5": _mk_paired(130, 0.85, 3, 1, 0.75, 3, 1)},
        "anthy_bidir": {"k16": _mk_paired(1747, 0.80, 40, 10, 0.70, 40, 10), "k5": _mk_paired(1747, 0.85, 20, 5, 0.75, 15, 5)},
        "anthy_left": {"k16": _mk_paired(1747, 0.78, 30, 10, 0.68, 30, 10), "k5": _mk_paired(1747, 0.83, 15, 5, 0.73, 12, 5)},
    }
    valid_official = evaluate_official_split_reports(
        valid_off_splits,
        pooled_k16=_mk_paired(2375, 0.80, 60, 14, 0.70, 60, 14),
        pooled_k5=_mk_paired(2375, 0.85, 30, 8, 0.75, 23, 8),
    )
    assert valid_official["passed"]

    gguf_meta_ok = {"passed": False, "accuracy_verified": False, "status": "METADATA_OK_PENDING_CLI_ACCURACY"}
    gguf_full_ok = {"passed": True, "accuracy_verified": True, "status": "PASSED", "failures": []}
    dec_staging = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate=valid_holdout,
        official_gate=valid_official,
        gguf_gate=gguf_meta_ok,
        pixel_gate={"passed": False, "status": "PENDING_PIXEL_BENCHMARK"},
    )
    assert dec_staging["staging_upload_allowed"]
    assert not dec_staging["production_release_allowed"]

    dec_prod = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate=valid_holdout,
        official_gate=valid_official,
        gguf_gate=gguf_full_ok,
        pixel_gate={"passed": True, "status": "PASSED", "failures": []},
    )
    assert dec_prod["staging_upload_allowed"] and dec_prod["production_release_allowed"]

    # Round #11 HIGH #3: Minimal stub holdout/official dicts or regressing holdout with forged passed=True MUST FAIL!
    dec_stub_hold = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate={"passed": True},
        official_gate=valid_official,
        gguf_gate=gguf_full_ok,
        pixel_gate={"passed": True, "status": "PASSED", "failures": []},
    )
    assert not dec_stub_hold["staging_upload_allowed"] and "holdout_gate_failed" in dec_stub_hold["production_blockers"]

    dec_stub_off = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate=valid_holdout,
        official_gate={"passed": True, "status": "PASSED"},
        gguf_gate=gguf_full_ok,
        pixel_gate={"passed": True, "status": "PASSED", "failures": []},
    )
    assert not dec_stub_off["staging_upload_allowed"] and any("official_benchmark_gate" in b for b in dec_stub_off["production_blockers"])

    forged_bad_hold = dict(valid_holdout, k16=_mk_paired(1000, 0.80, 2, 10, 0.70, 2, 10), passed=True, failures=[])
    dec_forged_hold = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate=forged_bad_hold,
        official_gate=valid_official,
        gguf_gate=gguf_full_ok,
        pixel_gate={"passed": True, "status": "PASSED", "failures": []},
    )
    assert not dec_forged_hold["staging_upload_allowed"] and "holdout_gate_failed" in dec_forged_hold["production_blockers"]

    # 5) TrainingCUBudgetTracker enforces ACTUAL spent tier & global 2000 CU ceiling (no speculative projection aborts!)
    bad_ledger = tmp_path / "corrupt_ledger.json"
    bad_ledger.write_text("{truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted training CU ledger"):
        TrainingCUBudgetTracker(bad_ledger, budget_cu=400.0)

    tr_ledger = tmp_path / "train_ledger.json"
    tr = TrainingCUBudgetTracker(tr_ledger, budget_cu=400.0, cu_per_hour=15.0, external_project_spent_cu=1700.0, project_total_ceiling_cu=2000.0)
    cb = tr.make_step_cb("stage2", start_step=0)
    # 100 steps took 36000s = 150 CU actual spent -> actual global = 1850 CU <= 2000 CU (does NOT abort on projection!)
    cb(100, 1000, 36000.0)
    # Next 100 steps took 40000s = +166.7 CU -> actual global = 2016.7 CU > 2000 CU -> MUST HARD-ABORT!
    with pytest.raises(RuntimeError, match="GLOBAL 2,000 CU project ceiling exceeded"):
        cb(200, 1000, 40000.0)

    # 6) evaluate_gguf_gate exercises real verify_gguf_file import & kwargs (fails cleanly on invalid GGUF bytes, never ImportError)
    from python.eval.release_gate import evaluate_gguf_gate
    from python.train.run_semantic_k16_train import _read_external_project_cu

    bad_gguf_dir = tmp_path / "gguf_bad"
    bad_gguf_dir.mkdir()
    (bad_gguf_dir / "nazuna-xsmall-q8_0.gguf").write_bytes(b"not-a-valid-gguf")
    (bad_gguf_dir / "nazuna-xsmall-q4_k_m.gguf").write_bytes(b"not-a-valid-gguf")
    tok_dir = _make_tiny_tokenizer(tmp_path)
    g_rep = evaluate_gguf_gate(gguf_dir=bad_gguf_dir, tier="xsmall", hf_model_dir=tok_dir)
    assert not g_rep["passed"]
    assert any("verify_gguf_file failed" in f or "without 'gguf' package" in f for f in g_rep["failures"])

    # 7) _read_external_project_cu fails fast on corrupted local distillation CU ledger
    fake_ds = tmp_path / "fake_ds"
    (fake_ds / "stage2_k16_scores").mkdir(parents=True)
    (fake_ds / "stage2_k16_scores" / "cu_ledger.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted local distillation CU ledger"):
        _read_external_project_cu(
            tier="xsmall",
            output_dir=tmp_path / "out_ext",
            hf_dataset_repo=None,
            local_dataset_dir=fake_ds,
            work_dir=tmp_path / "work_ext",
        )


def test_v43_validate_distilled_shard_rejects_all_three_tamper_attacks(tmp_path: Path) -> None:
    """Explicitly reproduces ALL 3 external-reviewer tamper attacks against validate_distilled_shard
    plus Stage 2 exclude_from_train filtering."""
    from python.train.distill_hf_shards import (
        DEFAULT_TEACHER_REVISIONS,
        SCORER_VERSION,
        build_distilled_output_schema,
        combine_ensemble_scores,
        compute_distill_recipe_sha256,
        row_input_fingerprint,
        row_record_fingerprint,
        validate_distilled_shard,
    )
    from python.train.train_stage2 import Stage2ArrowMmapDataset, load_stage2_records

    t1_revs = [DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-14B"], DEFAULT_TEACHER_REVISIONS["llm-jp/llm-jp-3-13b"]]
    t2_revs = [DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-7B"], DEFAULT_TEACHER_REVISIONS["llm-jp/llm-jp-3-3.7b"]]
    recipe = compute_distill_recipe_sha256(
        teacher_models=["Qwen/Qwen2.5-14B", "llm-jp/llm-jp-3-13b"],
        teacher_revisions=t1_revs,
        teacher_weights=[0.5, 0.5],
        teacher_temps=[1.5, 1.5],
        tier2_teacher_models=["Qwen/Qwen2.5-7B", "llm-jp/llm-jp-3-3.7b"],
        tier2_teacher_revisions=t2_revs,
        tier2_teacher_weights=[0.5, 0.5],
        tier2_teacher_temps=[1.6, 1.6],
        b3_consensus_margin=0.5,
        max_seq_len=192,
    )

    raw_rows = [
        # Row 0: Normal Tier-1 (kept)
        {
            "style": "",
            "left": "赤い",
            "right": "を食べる",
            "reading": "りんご",
            "candidates": ["林檎", "りんご"],
            "label": 0,
            "viterbi_costs": [1000.0, 1500.0],
            "pillar": "general_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
            "source": "corpus_a",
        },
        # Row 1: B3 Tier-1 passing dual consensus (kept)
        {
            "style": "",
            "left": "",
            "right": "",
            "reading": "きしゃ",
            "candidates": ["汽車", "記者"],
            "label": 1,
            "viterbi_costs": [900.0, 1200.0],
            "pillar": "zero_ctx_short_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
            "source": "corpus_b",
        },
        # Row 2: B3 Tier-1 failing dual consensus (exclude_from_train=True, teacher_scores=None)
        {
            "style": "",
            "left": "",
            "right": "",
            "reading": "はし",
            "candidates": ["橋", "箸"],
            "label": 1,
            "viterbi_costs": [850.0, 1100.0],
            "pillar": "zero_ctx_short_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
            "source": "corpus_b",
        },
        # Row 3: Tier-2 (kept)
        {
            "style": "",
            "left": "青い",
            "right": "を見る",
            "reading": "そら",
            "candidates": ["空", "宙"],
            "label": 0,
            "viterbi_costs": [700.0, 1300.0],
            "pillar": "general_k16",
            "distill_tier": 2,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 0.75,
            "source": "corpus_c",
        },
        # Row 4: Tier-3 style row (kept, null scores)
        {
            "style": "[表記:かな]",
            "left": "よろしく",
            "right": "",
            "reading": "おねがいします",
            "candidates": ["お願いします", "おねがいします"],
            "label": 1,
            "viterbi_costs": [600.0, 900.0],
            "pillar": "style_k16",
            "distill_tier": 3,
            "is_noisy": False,
            "style_alt_indices": [0],
            "teacher_tier_weight": 0.0,
            "source": "corpus_style",
        },
    ]

    out_schema = build_distilled_output_schema(pa.Table.from_pylist(raw_rows).schema)
    pm0 = [[-0.5, -2.5], [-0.4, -2.0]]
    pm1 = [[-2.0, -0.5], [-2.5, -0.4]]  # Both teachers rank label=1 #1 with margin >= 1.5 >= 0.5 -> KEPT
    pm2 = [[-0.5, -2.0], [-0.4, -2.2]]  # Both teachers disagree with label=1 -> EXCLUDED B3
    pm3 = [[-0.3, -2.1], [-0.2, -1.9]]

    valid_rows = [
        dict(
            raw_rows[0],
            raw_row_idx=0,
            row_fp=row_input_fingerprint(raw_rows[0]),
            row_record_fp=row_record_fingerprint(raw_rows[0]),
            exclude_from_train=False,
            teacher_scores=combine_ensemble_scores(pm0, [0.5, 0.5], [1.5, 1.5]),
            teacher_scores_per_model=pm0,
        ),
        dict(
            raw_rows[1],
            raw_row_idx=1,
            row_fp=row_input_fingerprint(raw_rows[1]),
            row_record_fp=row_record_fingerprint(raw_rows[1]),
            exclude_from_train=False,
            teacher_scores=combine_ensemble_scores(pm1, [0.5, 0.5], [1.5, 1.5]),
            teacher_scores_per_model=pm1,
        ),
        dict(
            raw_rows[2],
            raw_row_idx=2,
            row_fp=row_input_fingerprint(raw_rows[2]),
            row_record_fp=row_record_fingerprint(raw_rows[2]),
            exclude_from_train=True,
            teacher_scores=None,
            teacher_scores_per_model=pm2,
        ),
        dict(
            raw_rows[3],
            raw_row_idx=3,
            row_fp=row_input_fingerprint(raw_rows[3]),
            row_record_fp=row_record_fingerprint(raw_rows[3]),
            exclude_from_train=False,
            teacher_scores=combine_ensemble_scores(pm3, [0.5, 0.5], [1.6, 1.6]),
            teacher_scores_per_model=pm3,
        ),
        dict(
            raw_rows[4],
            raw_row_idx=4,
            row_fp=row_input_fingerprint(raw_rows[4]),
            row_record_fp=row_record_fingerprint(raw_rows[4]),
            exclude_from_train=False,
            teacher_scores=None,
            teacher_scores_per_model=None,
        ),
    ]
    base_meta = {
        b"raw_shard_sha256": b"raw_sha_ok",
        b"distill_recipe_sha256": recipe.encode("utf-8"),
        b"scorer_version": SCORER_VERSION.encode("utf-8"),
        b"expected_raw_rows": b"5",
        b"kept_rows": b"4",
        b"b3_excluded_rows": b"1",
    }

    def _write_case(name: str, rows_case: list[dict], meta_override: dict | None = None) -> Path:
        p = tmp_path / f"{name}.parquet"
        m = dict(base_meta)
        if meta_override:
            m.update(meta_override)
        pq.write_table(pa.Table.from_pylist(rows_case, schema=out_schema).replace_schema_metadata(m), p)
        return p

    def _validate(p: Path):
        return validate_distilled_shard(
            p,
            raw_rows=raw_rows,
            raw_shard_sha256="raw_sha_ok",
            distill_recipe_sha256=recipe,
            teacher_weights=[0.5, 0.5],
            teacher_temps=[1.5, 1.5],
            tier2_teacher_weights=[0.5, 0.5],
            tier2_teacher_temps=[1.6, 1.6],
            b3_consensus_margin=0.5,
        )

    # Baseline valid shard passes
    p_valid = _write_case("valid", valid_rows)
    ok_v, err_v, kept_v = _validate(p_valid)
    assert ok_v and err_v is None and kept_v == 4

    # ATTACK 1a: Duplicate row 0 twice and drop row 3 (keeping original raw_row_idx)
    dup_a = [valid_rows[0], valid_rows[1], valid_rows[2], dict(valid_rows[0]), valid_rows[4]]
    ok_1a, err_1a, _ = _validate(_write_case("attack_1a", dup_a))
    assert not ok_1a and err_1a is not None

    # ATTACK 1b: Duplicate row 0 twice and drop row 3, ALSO forging raw_row_idx=3
    dup_b = [valid_rows[0], valid_rows[1], valid_rows[2], dict(valid_rows[0], raw_row_idx=3), valid_rows[4]]
    ok_1b, err_1b, _ = _validate(_write_case("attack_1b", dup_b))
    assert not ok_1b and err_1b is not None and "row_input_fingerprint_mismatch_at_3" in err_1b

    # ATTACK 2a: Physically delete a kept row (row 0) even if attacker updates kept_rows metadata!
    del_a = [valid_rows[1], valid_rows[2], valid_rows[3], valid_rows[4]]
    ok_2a, err_2a, _ = _validate(_write_case("attack_2a", del_a, {b"kept_rows": b"3"}))
    assert not ok_2a and err_2a is not None and "bijection_row_count_mismatch" in err_2a

    # ATTACK 2b: Keep row count at 5, but flip exclude_from_train=True on row 1 (a B3 row that MUST be kept!)
    del_b = list(valid_rows)
    del_b[1] = dict(valid_rows[1], exclude_from_train=True, teacher_scores=None)
    ok_2b, err_2b, _ = _validate(_write_case("attack_2b", del_b, {b"kept_rows": b"3", b"b3_excluded_rows": b"2"}))
    assert not ok_2b and err_2b is not None and "exclude_from_train_mismatch_at_1" in err_2b

    # ATTACK 3a: Tamper label & viterbi_costs on row 0 without updating row_record_fp
    tamp_a = list(valid_rows)
    tamp_a[0] = dict(valid_rows[0], label=1, viterbi_costs=[9999.0, 100.0])
    ok_3a, err_3a, _ = _validate(_write_case("attack_3a", tamp_a))
    assert not ok_3a and err_3a is not None and "row_record_fingerprint_mismatch_at_0" in err_3a

    # ATTACK 3b: Tamper label & viterbi_costs on row 0 AND forge row_record_fp to match tampered row!
    tamp_b = list(valid_rows)
    tampered_row0 = dict(valid_rows[0], label=1, viterbi_costs=[9999.0, 100.0])
    tampered_row0["row_record_fp"] = row_record_fingerprint(tampered_row0)
    tamp_b[0] = tampered_row0
    ok_3b, err_3b, _ = _validate(_write_case("attack_3b", tamp_b))
    assert not ok_3b and err_3b is not None and "row_record_fingerprint_mismatch_at_0" in err_3b

    # ATTACK 4: Tamper ensemble teacher_scores away from combine_ensemble_scores(teacher_scores_per_model)
    tamp_ens = list(valid_rows)
    tamp_ens[0] = dict(valid_rows[0], teacher_scores=[-9.0, -0.1])
    ok_4, err_4, _ = _validate(_write_case("attack_4", tamp_ens))
    assert not ok_4 and err_4 is not None and "tier1_ensemble_score_mismatch_at_0" in err_4

    # ATTACK 5: Tamper an extra raw metadata column ("source") not in the core input tuple
    tamp_extra = list(valid_rows)
    tamp_extra[0] = dict(valid_rows[0], source="forged_corpus")
    ok_5, err_5, _ = _validate(_write_case("attack_5", tamp_extra))
    assert not ok_5 and err_5 is not None and "raw_field_mismatch_source_at_0" in err_5

    # ATTACK 6 (Round #7): Inject an extra unverified "costs" column not present in raw_rows -> MUST FAIL!
    inj_rows = [dict(r, costs=[999.0, 1.0]) for r in valid_rows]
    inj_schema = out_schema.append(pa.field("costs", pa.list_(pa.float64())))
    p_inj = tmp_path / "attack_6_inject_costs.parquet"
    pq.write_table(pa.Table.from_pylist(inj_rows, schema=inj_schema).replace_schema_metadata(base_meta), p_inj)
    ok_6, err_6, _ = _validate(p_inj)
    assert not ok_6 and err_6 is not None and "column_set_mismatch" in err_6

    # Stage 2 loaders MUST skip row 2 (exclude_from_train=True) and keep the other 4 rows!
    loaded_recs = load_stage2_records([p_valid])
    assert len(loaded_recs) == 4
    assert all(r["reading"] != "はし" for r in loaded_recs)

    tok_dir = _make_tiny_tokenizer(tmp_path)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))
    ipc_dir = tmp_path / "ipc_filter_test"
    ds_arrow = Stage2ArrowMmapDataset(
        [p_valid], ipc_dir, tok, mode="prose", seq_len=64, max_candidates=16
    )
    assert len(ds_arrow) == 4
    sig_v47 = (ipc_dir / "ARROW_IPC_READY").read_text(encoding="utf-8").strip()
    assert sig_v47.startswith("v4_7_sha256:max_k=16:")


def test_v43_teacher_switch_gc_releases_previous_model_before_next_loads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Global Rule 6 memory-leak regression test: WeakReference proves teacher #1 is 100% GC'd
    BEFORE teacher #2 starts loading (preventing 54GB > 40GB GPU OOM on teacher switch)."""
    import weakref

    import python.train.distill_hf_shards as dmod

    raw_dir = tmp_path / "fake_hf" / "stage2_k16_raw"
    raw_dir.mkdir(parents=True)
    raw_rows = [
        {
            "style": "",
            "left": "赤い",
            "right": "を食べる",
            "reading": "りんご",
            "candidates": ["林檎", "りんご"],
            "label": 0,
            "viterbi_costs": [1000.0, 1500.0],
            "pillar": "general_k16",
            "distill_tier": 1,
            "is_noisy": False,
            "style_alt_indices": [],
            "teacher_tier_weight": 1.0,
        }
    ]
    raw_shard = raw_dir / "shard_000.parquet"
    pq.write_table(pa.Table.from_pylist(raw_rows), raw_shard)

    class _FakeHfApi:
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return ["stage2_k16_raw/shard_000.parquet"]

    def _fake_download(repo_id: str, filename: str, repo_type: str = "dataset", local_dir: str = "") -> str:
        assert filename == "stage2_k16_raw/shard_000.parquet"
        return str(raw_shard)

    class _DummyTeacher(torch.nn.Module):
        def __init__(self, tag: str) -> None:
            super().__init__()
            self.tag = tag
            self.weight = torch.nn.Parameter(torch.zeros(4, 4))

    weak_refs: list[tuple[str, weakref.ref]] = []
    release_calls: list[str] = []
    orig_release = dmod._release_accelerator_memory

    def _tracked_release(device: torch.device) -> None:
        release_calls.append(device.type)
        orig_release(device)

    def _fake_load_teacher(model_id: str, device: torch.device, dtype: torch.dtype, *, revision: str):
        # CRITICAL ASSERTION: EVERY previously loaded teacher MUST ALREADY be garbage-collected!
        for prev_tag, wref in weak_refs:
            assert wref() is None, (
                f"GPU OOM reference leak! Previous teacher {prev_tag!r} is STILL alive "
                f"when loading next teacher {model_id!r}."
            )
        mdl = _DummyTeacher(model_id)
        weak_refs.append((model_id, weakref.ref(mdl)))
        return mdl, object()

    def _fake_score(model, tokenizer, records, **kwargs):
        return [[-0.5, -1.5] for _ in records]

    monkeypatch.setattr(dmod, "HfApi", _FakeHfApi)
    monkeypatch.setattr(dmod, "hf_hub_download", _fake_download)
    monkeypatch.setattr(dmod, "_load_teacher", _fake_load_teacher)
    monkeypatch.setattr(dmod, "score_candidates_lcp_prefix_shared", _fake_score)
    monkeypatch.setattr(dmod, "_release_accelerator_memory", _tracked_release)

    t1_dir = tmp_path / "t1_local"
    t2_dir = tmp_path / "t2_local"
    t1_dir.mkdir()
    t2_dir.mkdir()

    backup_ledger = tmp_path / "drive_backup" / "cu_ledger.json"
    done = dmod.run_hf_shard_distillation(
        hf_repo="dummy/repo",
        work_dir=tmp_path / "work",
        teacher_models=[str(t1_dir), str(t2_dir)],
        teacher_weights=[0.5, 0.5],
        teacher_temps=[1.5, 1.5],
        tier2_teacher_models=[],
        tier2_teacher_weights=[],
        tier2_teacher_temps=[],
        device_name="cpu",
        dry_run_no_upload=True,
        cu_budget_guard=900.0,
        cu_ledger_backup_path=backup_ledger,
        evict_teacher_cache=False,
        heartbeat_sec=0.0,
    )
    assert done == ["stage2_k16_distill/shard_000.parquet"]
    assert len(weak_refs) == 2
    assert all(wref() is None for _, wref in weak_refs), "All teachers must be GC'd after pass finishes!"
    assert len(release_calls) >= 2
    assert backup_ledger.is_file()


def test_v43_pinned_revisions_gpu_sku_cu_clamping_and_drive_backup_merge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from python.train.distill_hf_shards import DEFAULT_TEACHER_REVISIONS, resolve_teacher_revision
    from python.train.run_semantic_k16_train import _read_external_project_cu
    from python.utils.colab_cu import resolve_cu_per_hour

    # 1) Pinned revision checks
    assert resolve_teacher_revision("Qwen/Qwen2.5-14B") == DEFAULT_TEACHER_REVISIONS["Qwen/Qwen2.5-14B"]
    with pytest.raises(ValueError, match="40-char lowercase hex"):
        resolve_teacher_revision("org/some-unpinned-teacher")
    with pytest.raises(ValueError, match="40-char lowercase hex"):
        resolve_teacher_revision("Qwen/Qwen2.5-14B", "main")

    # 2) GPU SKU CU/h auto-detection & upward clamping on faster GPUs (H100 cannot be under-billed at 15 CU/h!)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA H100 80GB HBM3", total_memory=80 * (1024**3)),
    )
    rate_h100, lbl_h100 = resolve_cu_per_hour(torch.device("cuda:0"), explicit_cu_per_hour=15.0)
    assert rate_h100 == 26.0 and "clamped_up_from=15.0" in lbl_h100

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA A100-SXM4-40GB", total_memory=40 * (1024**3)),
    )
    rate_a40, _ = resolve_cu_per_hour(torch.device("cuda:0"), explicit_cu_per_hour=None)
    assert rate_a40 == 13.0

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA A100-SXM4-80GB", total_memory=80 * (1024**3)),
    )
    rate_a80, _ = resolve_cu_per_hour(torch.device("cuda:0"), explicit_cu_per_hour=None)
    assert rate_a80 == 15.5

    # Round #7: L40S must NOT match L4 (5.5 CU/h); must use conservative 20.0 CU/h!
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda idx: SimpleNamespace(name="NVIDIA L40S", total_memory=48 * (1024**3)),
    )
    rate_l40s, _ = resolve_cu_per_hour(torch.device("cuda:0"), explicit_cu_per_hour=None)
    assert rate_l40s == 20.0

    # Round #7: SKU switch A100 40GB (13.0 CU/h) -> H100 (26.0 CU/h) preserves rows_per_cu (no 2x false abort!)
    from python.train.distill_hf_shards import GlobalDistillCUBudgetTracker
    from python.train.run_semantic_k16_train import TrainingCUBudgetTracker

    sku_ledger = tmp_path / "sku_switch_ledger.json"
    t_a40 = GlobalDistillCUBudgetTracker(
        total_budget_cu=900.0,
        cu_per_hour=13.0,
        teacher_plan=[(1, "t1_qwen", 1_000_000)],
        ledger_path=sku_ledger,
    )
    # 10 rows/s on A100 40GB = 36,000 rows/h / 13 CU/h = 2,769 rows/CU -> 1M rows ~= 361 CU < 900 CU
    t_a40.record_progress_and_check(slug="t1_qwen", rows_scored=1000, elapsed_sec=100.0)
    # Resume on H100 (26.0 CU/h): old rows/s * 26 CU/h would falsely project 722->double, but rows_per_cu stays ~361 CU!
    t_h100 = GlobalDistillCUBudgetTracker(
        total_budget_cu=500.0,
        cu_per_hour=26.0,
        teacher_plan=[(1, "t1_qwen", 999_000)],
        ledger_path=sku_ledger,
    )
    summary_h100 = t_h100.check_budget(active_slug="t1_qwen")
    assert summary_h100["projected_total_all_teachers_cu"] < 400.0

    # Round #7 + v4.8: Startup/warmup overhead & slow projection do NOT false-abort; actual spend > limit DOES abort!
    tr_startup = TrainingCUBudgetTracker(tmp_path / "startup_tr.json", budget_cu=380.0, cu_per_hour=15.5)
    cb_s = tr_startup.make_step_cb("stage1_5", start_step=0)
    cb_s(0, 31392, 120.0, is_overhead=True)
    cb_s(1, 31392, 70.0, is_overhead=True)
    cb_s(15, 31392, 60.0)
    assert tr_startup.total_spent_cu() > 0.0  # Overhead IS billed to actual spent CU!
    cb_s(65, 31392, 25.0)
    # Momentary slowdown (5,000s = 21.5 CU actual, projected > 380 CU) logs warning ONLY, does NOT false-abort!
    cb_s(120, 31392, 5000.0)
    # Actual spend exceeding 380 CU hard limit -> MUST abort!
    with pytest.raises(RuntimeError, match="Training CU budget exceeded"):
        cb_s(200, 31392, 90000.0)

    # 3) _read_external_project_cu takes max(HF/local ledger, Google Drive 60s heartbeat backup ledger)
    fake_ds = tmp_path / "ds"
    (fake_ds / "stage2_k16_scores").mkdir(parents=True)
    (fake_ds / "stage2_k16_scores" / "cu_ledger.json").write_text(json.dumps({"spent_cu_total": 320.5}), encoding="utf-8")
    backup = tmp_path / "drive_backup_ledger.json"
    backup.write_text(json.dumps({"spent_cu_total": 345.25}), encoding="utf-8")
    ext = _read_external_project_cu(
        tier="xsmall",
        output_dir=tmp_path / "out",
        hf_dataset_repo=None,
        local_dataset_dir=fake_ds,
        work_dir=tmp_path / "work",
        distill_cu_ledger_backup=backup,
    )
    assert ext == pytest.approx(345.25)


def test_v43_exact_mcnemar_and_statistical_official_holdout_gates() -> None:
    """Verifies exact one-sided McNemar test REJECTS +1 random flips and PASSES significant gains."""
    from python.eval.release_gate import (
        evaluate_holdout_gate,
        evaluate_official_split_reports,
        exact_mcnemar_one_sided_p,
    )

    # 1) Exact McNemar math
    assert exact_mcnemar_one_sided_p(0, 0) == 1.0
    assert exact_mcnemar_one_sided_p(1, 0) == pytest.approx(0.5)
    assert exact_mcnemar_one_sided_p(10, 9) == pytest.approx(0.5)  # +1 net flip is p=0.5!
    assert exact_mcnemar_one_sided_p(5, 0) == pytest.approx(1.0 / 32.0)
    assert exact_mcnemar_one_sided_p(15, 4) < 0.01
    # Large n > 1000 uses log-gamma branch cleanly without overflow
    p_large = exact_mcnemar_one_sided_p(650, 550)
    assert math.isfinite(p_large) and p_large < 0.005

    def _mk_rep(n: int, fw: int, fl: int, pw: int, pl: int) -> dict:
        return {
            "n": n,
            "fused_wins": fw,
            "fused_losses": fl,
            "fused_net": fw - fl,
            "fused_delta": (fw - fl) / n,
            "fused_mcnemar_p": exact_mcnemar_one_sided_p(fw, fl),
            "pure_wins": pw,
            "pure_losses": pl,
            "pure_net": pw - pl,
            "pure_delta": (pw - pl) / n,
            "pure_mcnemar_p": exact_mcnemar_one_sided_p(pw, pl),
            "all_slices_w_ge_l": True,
            "regressing_slices": [],
        }

    # 2) Reviewer's exact attack: +1 net win on every major official set -> MUST FAIL!
    noise_splits = {
        "ajimee_v1": {"k16": _mk_rep(200, 3, 2, 3, 2), "k5": _mk_rep(200, 2, 1, 2, 1)},
        "ajimee_v2_all": {"k16": _mk_rep(628, 10, 9, 10, 9), "k5": _mk_rep(628, 6, 5, 6, 5)},
        "ajimee_v2_dev": {"k16": _mk_rep(298, 5, 4, 5, 4), "k5": _mk_rep(298, 3, 2, 3, 2)},
        "ajimee_v2_test": {"k16": _mk_rep(130, 2, 1, 2, 1), "k5": _mk_rep(130, 1, 0, 1, 0)},
        "anthy_bidir": {"k16": _mk_rep(1747, 25, 24, 25, 24), "k5": _mk_rep(1747, 15, 14, 15, 14)},
        "anthy_left": {"k16": _mk_rep(1747, 20, 19, 20, 19), "k5": _mk_rep(1747, 10, 9, 10, 9)},
    }
    res_noise = evaluate_official_split_reports(
        noise_splits,
        pooled_k16=_mk_rep(2375, 35, 33, 35, 33),
        pooled_k5=_mk_rep(2375, 21, 19, 21, 19),
    )
    assert not res_noise["passed"]
    assert any("NOT statistically significant" in f for f in res_noise["failures"])
    assert any("fused gain too small" in f for f in res_noise["failures"])

    # 3) Statistically significant genuine improvement across AJIMEE + Anthy (K=16 & K=5) -> PASSES!
    sig_splits = {
        "ajimee_v1": {"k16": _mk_rep(200, 6, 1, 7, 1), "k5": _mk_rep(200, 4, 1, 4, 2)},
        "ajimee_v2_all": {"k16": _mk_rep(628, 14, 3, 18, 4), "k5": _mk_rep(628, 9, 4, 10, 5)},
        "ajimee_v2_dev": {"k16": _mk_rep(298, 7, 1, 9, 2), "k5": _mk_rep(298, 5, 2, 5, 2)},
        "ajimee_v2_test": {"k16": _mk_rep(130, 4, 1, 5, 1), "k5": _mk_rep(130, 2, 1, 3, 1)},
        "anthy_bidir": {"k16": _mk_rep(1747, 34, 14, 42, 16), "k5": _mk_rep(1747, 22, 10, 24, 12)},
        "anthy_left": {"k16": _mk_rep(1747, 28, 14, 35, 16), "k5": _mk_rep(1747, 18, 10, 20, 12)},
    }
    res_sig = evaluate_official_split_reports(
        sig_splits,
        pooled_k16=_mk_rep(2375, 48, 17, 60, 20),
        pooled_k5=_mk_rep(2375, 31, 14, 34, 17),
    )
    assert res_sig["passed"], f"Expected significant official improvement to pass, got: {res_sig['failures']}"

    # 4) Independent Holdout (N=6,231) rejects +1 noise flip and passes statistically significant gain
    hold_noise = evaluate_holdout_gate(
        k16_metrics=_mk_rep(6231, 50, 49, 50, 49),
        k5_metrics=_mk_rep(6231, 30, 29, 30, 29),
    )
    assert not hold_noise["passed"]
    assert any("mcnemar_p" in f for f in hold_noise["failures"])

    hold_sig = evaluate_holdout_gate(
        k16_metrics=_mk_rep(6231, 120, 60, 140, 65),
        k5_metrics=_mk_rep(6231, 70, 45, 65, 50),
    )
    assert hold_sig["passed"], f"Expected significant holdout gain to pass, got: {hold_sig['failures']}"


def test_v44_stage1_5_missing_gate_blocks_stage2_and_blocks_production_release(tmp_path: Path) -> None:
    """Directly reproduces external reviewer's Stage 1.5/3 gate bypass, empty-metrics, and
    same-path checkpoint weight replacement attacks (b785cd3 & f83c597)."""
    from python.eval.release_gate import (
        _load_validated_stage1_5_gate_json,
        _load_validated_wise_ft_report_json,
        compute_checkpoint_fingerprint,
        evaluate_release_decision,
        evaluate_stage1_5_gate,
        exact_mcnemar_one_sided_p,
    )
    from python.train.run_semantic_k16_train import verify_stage1_5_resume_gate, verify_stage3_resume_gate

    def _valid_paired_block(n: int = 100, base_f: float = 0.80, fw: int = 4, fl: int = 2, base_p: float = 0.70, pw: int = 5, pl: int = 2) -> dict:
        fn = fw - fl
        pn = pw - pl
        f_top = round(base_f + fn / n, 5)
        p_top = round(base_p + pn / n, 5)
        return {
            "n": n,
            "base_fused_top1": base_f,
            "base_pure_top1": base_p,
            "fused_top1": f_top,
            "pure_top1": p_top,
            "fused_delta": round(f_top - base_f, 5),
            "pure_delta": round(p_top - base_p, 5),
            "fused_wins": fw,
            "fused_losses": fl,
            "fused_net": fn,
            "fused_mcnemar_p": round(exact_mcnemar_one_sided_p(fw, fl), 6),
            "pure_wins": pw,
            "pure_losses": pl,
            "pure_net": pn,
            "pure_mcnemar_p": round(exact_mcnemar_one_sided_p(pw, pl), 6),
            "all_slices_w_ge_l": fn >= 0,
            "regressing_slices": [],
            "slices": {
                "val_general_k16": {
                    "n": n,
                    "w": fw,
                    "l": fl,
                    "net": fn,
                    "fused": f_top,
                    "pure": p_top,
                }
            },
        }

    base_dir = tmp_path / "base_v6"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"base-v6-weights")
    base_fp = compute_checkpoint_fingerprint(base_dir)

    s15_out = tmp_path / "stage1_5_ckpt"
    s15_out.mkdir()
    (s15_out / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (s15_out / "model.safetensors").write_bytes(b"original-evaluated-s15-weights")
    (s15_out / "STAGE1_5_DONE").write_text("ok\n", encoding="utf-8")
    (s15_out / "SELECTED_CKPT").write_text(str(s15_out) + "\n", encoding="utf-8")
    s15_fp = compute_checkpoint_fingerprint(s15_out)

    def _make_s15_gate_payload(**overrides) -> dict:
        k16 = overrides.pop("k16", _valid_paired_block())
        k5 = overrides.pop("k5", _valid_paired_block(base_f=0.85, fw=3, fl=2, base_p=0.75, pw=3, pl=2))
        rep = evaluate_stage1_5_gate(k16_metrics=k16, k5_metrics=k5)
        rep.update(
            {
                "evaluated_checkpoint": str(s15_out),
                "evaluated_checkpoint_sha256": s15_fp["checkpoint_sha256"],
                "evaluated_checkpoint_files": s15_fp["files"],
                "base_model_sha256": base_fp["checkpoint_sha256"],
            }
        )
        rep.update(overrides)
        return rep

    # 1a) STAGE1_5_DONE present WITHOUT stage1_5_gate.json -> MUST FAIL BEFORE STAGE 2!
    with pytest.raises(RuntimeError, match="MISSING"):
        verify_stage1_5_resume_gate(s15_out)

    # 1b) Corrupted stage1_5_gate.json -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupted"):
        verify_stage1_5_resume_gate(s15_out)

    # 1c) REPRO f83c597 ATTACK #2: Empty k16={} / k5={} with passed=True and real SHA -> MUST FAIL!
    empty_metrics_gate = _make_s15_gate_payload()
    empty_metrics_gate["k16"] = {}
    empty_metrics_gate["k5"] = {}
    empty_metrics_gate["passed"] = True
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(empty_metrics_gate), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing or empty metrics dict"):
        verify_stage1_5_resume_gate(s15_out)
    assert not evaluate_stage1_5_gate(k16_metrics={}, k5_metrics={})["passed"]

    # 1d) Forged passed=True on regressing k16 metrics OR tampered threshold (-0.1) -> MUST FAIL!
    forged_reg = _make_s15_gate_payload(k16=_valid_paired_block(fw=1, fl=5))
    forged_reg["passed"] = True
    forged_reg["failures"] = []
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(forged_reg), encoding="utf-8")
    with pytest.raises(RuntimeError, match="contradicts recomputed"):
        verify_stage1_5_resume_gate(s15_out)

    tampered_thresh = _make_s15_gate_payload()
    tampered_thresh["thresholds"]["min_fused_delta"] = -0.10
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(tampered_thresh), encoding="utf-8")
    with pytest.raises(RuntimeError, match="invalid min_fused_delta"):
        verify_stage1_5_resume_gate(s15_out)

    # 1e) Valid full report + matching SHA-256 -> PASSES!
    valid_s15_payload = _make_s15_gate_payload()
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(valid_s15_payload), encoding="utf-8")
    rep_ok, init_dir = verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
    assert rep_ok["passed"] is True and init_dir == s15_out

    # 1f) REPRO f83c597 ATTACK #1: Replace Stage 1.5 weights at the EXACT SAME path -> MUST FAIL!
    (s15_out / "model.safetensors").write_bytes(b"REPLACED-UNAUTHORIZED-MODEL-WEIGHTS")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)

    # Restore weights, then inject an extra weight shard at the same path -> MUST FAIL!
    (s15_out / "model.safetensors").write_bytes(b"original-evaluated-s15-weights")
    extra_shard = s15_out / "model-00002-of-00002.safetensors"
    extra_shard.write_bytes(b"injected-extra-shard")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
    extra_shard.unlink()

    # Replace Base V6 weights after Stage 1.5 gate -> MUST FAIL!
    (base_dir / "model.safetensors").write_bytes(b"different-base-weights")
    with pytest.raises(RuntimeError, match="base_model_sha256"):
        verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
    (base_dir / "model.safetensors").write_bytes(b"base-v6-weights")

    # Path outside s15_out -> MUST FAIL!
    outside_dir = tmp_path / "outside_ckpt"
    outside_dir.mkdir()
    (outside_dir / "config.json").write_text("{}", encoding="utf-8")
    (outside_dir / "model.safetensors").write_bytes(b"weights")
    out_fp = compute_checkpoint_fingerprint(outside_dir)
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps(
            _make_s15_gate_payload(
                evaluated_checkpoint=str(outside_dir),
                evaluated_checkpoint_sha256=out_fp["checkpoint_sha256"],
                evaluated_checkpoint_files=out_fp["files"],
            )
        ),
        encoding="utf-8",
    )
    (s15_out / "SELECTED_CKPT").write_text(str(outside_dir) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="points outside"):
        verify_stage1_5_resume_gate(s15_out)

    # Restore valid stage1_5_gate.json & SELECTED_CKPT for subsequent Round #11 checks
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(valid_s15_payload), encoding="utf-8")
    (s15_out / "SELECTED_CKPT").write_text(str(s15_out) + "\n", encoding="utf-8")

    # 1f-bis) Round #11 HIGH #1: Modifying tokenizer/vocab/adapter/custom-code files MUST break SHA-256 fingerprint!
    for aux_name, aux_orig, aux_tampered in (
        ("vocab.json", b'{"a":0}', b'{"a":1}'),
        ("merges.txt", b"a b\n", b"c d\n"),
        ("spiece.model", b"sp-orig", b"sp-tampered"),
        ("chat_template.jinja", b"{{ text }}", b"{{ tampered }}"),
        ("adapter_model.safetensors", b"adapter-v1", b"adapter-v2"),
        ("modeling_custom.py", b"x = 1\n", b"x = 2\n"),
    ):
        aux_p = s15_out / aux_name
        aux_p.write_bytes(aux_orig)
        aux_fp = compute_checkpoint_fingerprint(s15_out)
        assert aux_name in aux_fp["files"], f"{aux_name} missing from checkpoint fingerprint!"
        (s15_out / "stage1_5_gate.json").write_text(
            json.dumps(
                _make_s15_gate_payload(
                    evaluated_checkpoint_sha256=aux_fp["checkpoint_sha256"],
                    evaluated_checkpoint_files=aux_fp["files"],
                )
            ),
            encoding="utf-8",
        )
        verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
        aux_p.write_bytes(aux_tampered)
        with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
            verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
        aux_p.unlink()
    # Restore pristine s15_out fingerprint
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(valid_s15_payload), encoding="utf-8")

    # 1f-ter) Round #11 MEDIUM #4: Hiding slice losses (sum(slice.w/l) != pooled fused_wins/losses) MUST FAIL!
    hidden_loss_k16 = _valid_paired_block(n=100, fw=10, fl=5)
    hidden_loss_k16["slices"] = {
        "slice_a": {"n": 50, "w": 6, "l": 1, "net": 5, "fused": 0.85, "pure": 0.75},
        "slice_b": {"n": 50, "w": 4, "l": 1, "net": 3, "fused": 0.85, "pure": 0.75},  # sum(l)=2 != fl=5!
    }
    bad_slice_gate = _make_s15_gate_payload(k16=hidden_loss_k16)
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(bad_slice_gate), encoding="utf-8")
    with pytest.raises(RuntimeError, match="sum\\(slice\\.l\\)"):
        verify_stage1_5_resume_gate(s15_out, expected_base_model_dir=base_dir)
    (s15_out / "stage1_5_gate.json").write_text(json.dumps(valid_s15_payload), encoding="utf-8")

    # 1g) Stage 3 resume SHA-256 weight binding, metric recomputation & same-path replacement attack!
    ft_dir = tmp_path / "stage2_best"
    ft_dir.mkdir()
    (ft_dir / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (ft_dir / "model.safetensors").write_bytes(b"stage2-ft-weights")
    ft_fp = compute_checkpoint_fingerprint(ft_dir)

    s3_dir = tmp_path / "wise_ft_merged"
    s3_dir.mkdir()
    (s3_dir / "STAGE3_DONE").write_text("ok\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MISSING"):
        verify_stage3_resume_gate(s3_dir)

    (s3_dir / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (s3_dir / "model.safetensors").write_bytes(b"original-merged-weights")
    s3_fp = compute_checkpoint_fingerprint(s3_dir)

    s3_k16 = _valid_paired_block(n=1000, base_f=0.80, fw=35, fl=10, base_p=0.70, pw=40, pl=10)
    s3_k5 = _valid_paired_block(n=1000, base_f=0.85, fw=15, fl=3, base_p=0.75, pw=12, pl=3)
    valid_s3_report = {
        "gate_passed": True,
        "eligible_count": 2,
        "base_fused_top1": s3_k16["base_fused_top1"],
        "base_pure_top1": s3_k16["base_pure_top1"],
        "base_k5_fused_top1": s3_k5["base_fused_top1"],
        "base_k5_pure_top1": s3_k5["base_pure_top1"],
        "selected": {
            "eligible": True,
            "all_slices_w_ge_l": True,
            "k5_all_slices_w_ge_l": True,
            "fused_top1": s3_k16["fused_top1"],
            "pure_top1": s3_k16["pure_top1"],
            "k5_fused_top1": s3_k5["fused_top1"],
            "k5_pure_top1": s3_k5["pure_top1"],
            "fused_net": s3_k16["fused_net"],
            "pure_net": s3_k16["pure_net"],
            "k5_fused_net": s3_k5["fused_net"],
            "k5_pure_net": s3_k5["pure_net"],
            "k16": s3_k16,
            "k5": s3_k5,
        },
        "merged_checkpoint_sha256": s3_fp["checkpoint_sha256"],
        "merged_checkpoint_files": s3_fp["files"],
        "ft_source_checkpoint_sha256": ft_fp["checkpoint_sha256"],
        "base_model_sha256": base_fp["checkpoint_sha256"],
        "stage1_5_anchor_sha256": s15_fp["checkpoint_sha256"],
    }
    (s3_dir / "wise_ft_sweep_report.json").write_text(json.dumps(valid_s3_report), encoding="utf-8")
    w_rep, w_ok = verify_stage3_resume_gate(
        s3_dir,
        expected_ft_model_dir=ft_dir,
        expected_base_model_dir=base_dir,
        expected_stage1_5_model_dir=s15_out,
    )
    assert w_ok is True and w_rep["eligible_count"] == 2
    w_loader_pass, w_loader_none = _load_validated_wise_ft_report_json(
        s3_dir / "wise_ft_sweep_report.json",
        expected_cand_dir=s3_dir,
        expected_base_dir=base_dir,
        expected_s15_sha256=s15_fp["checkpoint_sha256"],
    )
    assert w_loader_pass is True and w_loader_none is None

    # Cross-run Stage 1.5 SHA mismatch in standalone release_gate loader -> MUST FAIL!
    w_xrun_ok, w_xrun_err = _load_validated_wise_ft_report_json(
        s3_dir / "wise_ft_sweep_report.json",
        expected_cand_dir=s3_dir,
        expected_base_dir=base_dir,
        expected_s15_sha256="f" * 64,
    )
    assert not w_xrun_ok and w_xrun_err is not None and "stage1_5_anchor_sha256_mismatch" in w_xrun_err

    # Round #11 HIGH #2: Forged insignificant WiSE-FT (+1 net, fails McNemar/delta) with gate_passed=True -> MUST FAIL!
    weak_k16 = _valid_paired_block(n=1000, base_f=0.80, fw=2, fl=1, base_p=0.70, pw=2, pl=1)
    forged_s3 = json.loads(json.dumps(valid_s3_report))
    forged_s3["selected"]["k16"] = weak_k16
    forged_s3["selected"]["fused_top1"] = weak_k16["fused_top1"]
    forged_s3["selected"]["pure_top1"] = weak_k16["pure_top1"]
    forged_s3["selected"]["fused_net"] = 1
    forged_s3["selected"]["pure_net"] = 1
    (s3_dir / "wise_ft_sweep_report.json").write_text(json.dumps(forged_s3), encoding="utf-8")
    with pytest.raises(RuntimeError, match="contradicts recomputed"):
        verify_stage3_resume_gate(s3_dir, expected_ft_model_dir=ft_dir, expected_base_model_dir=base_dir)
    w_forged_ok, w_forged_err = _load_validated_wise_ft_report_json(
        s3_dir / "wise_ft_sweep_report.json", expected_cand_dir=s3_dir, expected_base_dir=base_dir
    )
    assert not w_forged_ok and w_forged_err is not None and "invalid_or_failed_wise_ft" in w_forged_err
    (s3_dir / "wise_ft_sweep_report.json").write_text(json.dumps(valid_s3_report), encoding="utf-8")

    # Replace merged weights at EXACT SAME path -> Stage 3 resume & standalone release_gate loader MUST FAIL!
    (s3_dir / "model.safetensors").write_bytes(b"SWAPPED-MERGED-WEIGHTS")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_stage3_resume_gate(s3_dir, expected_ft_model_dir=ft_dir, expected_base_model_dir=base_dir)
    w_loader_ok, w_loader_err = _load_validated_wise_ft_report_json(
        s3_dir / "wise_ft_sweep_report.json", expected_cand_dir=s3_dir, expected_base_dir=base_dir
    )
    assert not w_loader_ok and w_loader_err is not None and "cand_model_sha256_mismatch" in w_loader_err

    # Restore merged weights, replace Stage 1.5 anchor weights -> Stage 3 resume MUST FAIL!
    (s3_dir / "model.safetensors").write_bytes(b"original-merged-weights")
    (s15_out / "model.safetensors").write_bytes(b"SWAPPED-S15-ANCHOR-WEIGHTS")
    with pytest.raises(RuntimeError, match="stage1_5_anchor_sha256"):
        verify_stage3_resume_gate(
            s3_dir,
            expected_ft_model_dir=ft_dir,
            expected_base_model_dir=base_dir,
            expected_stage1_5_model_dir=s15_out,
        )
    # Round #11 MEDIUM #5: Standalone _load_validated_stage1_5_gate_json catches on-disk weight swap AND forged manifest!
    s15_disk_res, s15_disk_err = _load_validated_stage1_5_gate_json(s15_out / "stage1_5_gate.json")
    assert s15_disk_err is not None and "checkpoint_sha256_mismatch" in s15_disk_err and s15_disk_res["passed"] is False
    (s15_out / "model.safetensors").write_bytes(b"original-evaluated-s15-weights")

    forged_manifest_fp = tmp_path / "forged_manifest_s15.json"
    forged_manifest_payload = _make_s15_gate_payload(
        evaluated_checkpoint_sha256="0" * 64,
        evaluated_checkpoint_files={"fake": 1},
    )
    forged_manifest_fp.write_text(json.dumps(forged_manifest_payload), encoding="utf-8")
    s15_fm, err_fm = _load_validated_stage1_5_gate_json(forged_manifest_fp)
    assert err_fm is not None and "invalid_checkpoint_manifest" in err_fm and s15_fm["passed"] is False

    # Replace Stage 2 source weights -> MUST FAIL!
    (ft_dir / "model.safetensors").write_bytes(b"SWAPPED-STAGE2-WEIGHTS")
    with pytest.raises(RuntimeError, match="ft_source_checkpoint_sha256"):
        verify_stage3_resume_gate(s3_dir, expected_ft_model_dir=ft_dir, expected_base_model_dir=base_dir)

    # 2) evaluate_release_decision MUST BLOCK when stage1_5_gate is None, empty k16/k5, or contradictory!
    from python.eval.release_gate import evaluate_holdout_gate, evaluate_official_split_reports

    v_hold = evaluate_holdout_gate(k16_metrics=s3_k16, k5_metrics=s3_k5)
    v_off_splits = {
        "ajimee_v1": {"k16": _valid_paired_block(200, 0.80, 5, 2, 0.70, 5, 2), "k5": _valid_paired_block(200, 0.85, 4, 2, 0.75, 4, 2)},
        "ajimee_v2_all": {"k16": _valid_paired_block(628, 0.80, 20, 4, 0.70, 20, 4), "k5": _valid_paired_block(628, 0.85, 10, 3, 0.75, 8, 3)},
        "ajimee_v2_dev": {"k16": _valid_paired_block(298, 0.80, 8, 2, 0.70, 8, 2), "k5": _valid_paired_block(298, 0.85, 5, 2, 0.75, 4, 2)},
        "ajimee_v2_test": {"k16": _valid_paired_block(130, 0.80, 5, 1, 0.70, 5, 1), "k5": _valid_paired_block(130, 0.85, 3, 1, 0.75, 3, 1)},
        "anthy_bidir": {"k16": _valid_paired_block(1747, 0.80, 40, 10, 0.70, 40, 10), "k5": _valid_paired_block(1747, 0.85, 20, 5, 0.75, 15, 5)},
        "anthy_left": {"k16": _valid_paired_block(1747, 0.78, 30, 10, 0.68, 30, 10), "k5": _valid_paired_block(1747, 0.83, 15, 5, 0.73, 12, 5)},
    }
    v_off = evaluate_official_split_reports(
        v_off_splits,
        pooled_k16=_valid_paired_block(2375, 0.80, 60, 14, 0.70, 60, 14),
        pooled_k5=_valid_paired_block(2375, 0.85, 30, 8, 0.75, 23, 8),
    )
    for bad_s15, exp_blocker in (
        (None, "stage1_5_gate_missing"),
        ({"passed": True}, "stage1_5_gate_failed"),
        ({"passed": True, "failures": [], "k16": {}, "k5": {}}, "stage1_5_gate_failed"),
        ({"passed": "yes"}, "stage1_5_gate_failed"),
        (dict(valid_s15_payload, failures=["some_failure"]), "stage1_5_gate_failed"),
    ):
        dec_bad = evaluate_release_decision(
            stage1_5_gate=bad_s15,
            wise_ft_gate_passed=True,
            holdout_gate=v_hold,
            official_gate=v_off,
            gguf_gate={"passed": True, "accuracy_verified": True, "status": "PASSED", "failures": []},
            pixel_gate={"passed": True, "status": "PASSED", "failures": []},
        )
        assert not dec_bad["staging_upload_allowed"]
        assert not dec_bad["production_release_allowed"]
        assert exp_blocker in dec_bad["production_blockers"]

    # 2b) Standalone release_gate JSON loaders handle corrupt JSON & empty k16/k5 cleanly without crashing
    corrupt_fp = tmp_path / "corrupt_gate.json"
    corrupt_fp.write_text("{bad json", encoding="utf-8")
    s15_c, err_s15_c = _load_validated_stage1_5_gate_json(corrupt_fp)
    assert err_s15_c == "corrupt_json" and s15_c is not None and s15_c["passed"] is False
    w_c, err_w_c = _load_validated_wise_ft_report_json(corrupt_fp)
    assert w_c is False and err_w_c is not None and "corrupt_json" in err_w_c

    empty_fp = tmp_path / "empty_s15_gate.json"
    empty_fp.write_text(json.dumps(empty_metrics_gate), encoding="utf-8")
    s15_e, err_s15_e = _load_validated_stage1_5_gate_json(empty_fp)
    assert err_s15_e == "invalid_metrics_or_failed" and s15_e is not None and s15_e["passed"] is False


def test_v44_wall_clock_cu_watchdog_interrupts_blocking_load_stage3_and_subprocess(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Proves continuous WallClockCUWatchdog enforces 2,000 CU hard ceiling DURING blocking
    Stage 3/4 evals, third-party `except Exception:` retry loops, subprocesses, and teacher loads."""
    import sys
    import time

    import python.train.distill_hf_shards as dmod
    from python.train.run_semantic_k16_train import TrainingCUBudgetTracker, _run_stream_cmd
    from python.utils.colab_cu import CUBudgetExceededError, WallClockCUWatchdog

    # 1) Blocking Stage 3 call wrapped in third-party `except Exception` retry loop MUST abort in <1.5s!
    ledger_s3 = tmp_path / "train_watchdog_s3.json"
    tr = TrainingCUBudgetTracker(
        ledger_s3,
        budget_cu=380.0,
        cu_per_hour=3600.0,  # 1.0 CU per second for fast deterministic test
        external_project_spent_cu=1999.90,
        project_total_ceiling_cu=2000.0,
    )
    wd = WallClockCUWatchdog(
        on_tick=lambda ph, dt: tr.charge_wall_clock(ph, dt, shutdown_reserve_cu=0.0),
        initial_phase="stage3_wise_ft",
        interval_sec=0.05,
    )
    swallowed_by_third_party = False
    t0 = time.monotonic()
    with pytest.raises(CUBudgetExceededError, match="GLOBAL 2,000 CU watchdog"):
        with wd:
            with wd.phase("stage3_wise_ft"):
                try:
                    time.sleep(5.0)
                except Exception:
                    swallowed_by_third_party = True
    elapsed = time.monotonic() - t0
    assert elapsed < 1.5, f"Watchdog failed to interrupt blocking Stage 3 call promptly: {elapsed:.2f}s"
    assert not swallowed_by_third_party, "CUBudgetAbortSignal must NOT be swallowable by `except Exception`!"
    saved = json.loads(ledger_s3.read_text(encoding="utf-8"))
    assert "stage3_wise_ft" in saved["spent_by_stage"] and saved["spent_by_stage"]["stage3_wise_ft"] > 0.0

    # 2) Child subprocess (e.g. llama.cpp cmake / export_nazuna.sh) MUST be killed immediately on breach!
    ledger_sub = tmp_path / "train_watchdog_sub.json"
    tr_sub = TrainingCUBudgetTracker(
        ledger_sub,
        budget_cu=0.10,
        cu_per_hour=3600.0,
        external_project_spent_cu=0.0,
        project_total_ceiling_cu=2000.0,
    )
    wd_sub = WallClockCUWatchdog(
        on_tick=lambda ph, dt: tr_sub.charge_wall_clock(ph, dt, shutdown_reserve_cu=0.0),
        initial_phase="stage4_gguf_export",
        interval_sec=0.05,
    )
    t_sub = time.monotonic()
    with pytest.raises(CUBudgetExceededError):
        with wd_sub:
            _run_stream_cmd([sys.executable, "-c", "import time; time.sleep(10.0)"], watchdog=wd_sub)
    assert (time.monotonic() - t_sub) < 1.5, "Watchdog failed to kill long-running child subprocess promptly!"

    # 3) Distillation teacher model load (_load_teacher) MUST be interrupted mid-load & backup Drive ledger saved!
    raw_dir = tmp_path / "fake_hf_wd" / "stage2_k16_raw"
    raw_dir.mkdir(parents=True)
    raw_shard = raw_dir / "shard_000.parquet"
    pq.write_table(
        pa.Table.from_pylist(
            [
                {
                    "style": "",
                    "left": "赤い",
                    "right": "を食べる",
                    "reading": "りんご",
                    "candidates": ["林檎", "りんご"],
                    "label": 0,
                    "viterbi_costs": [1000.0, 1500.0],
                    "pillar": "general_k16",
                    "distill_tier": 1,
                    "is_noisy": False,
                    "style_alt_indices": [],
                    "teacher_tier_weight": 1.0,
                }
            ]
        ),
        raw_shard,
    )

    class _FakeApiWd:
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return ["stage2_k16_raw/shard_000.parquet"]

    scored_called = False

    def _hanging_load_teacher(model_id: str, device: torch.device, dtype: torch.dtype, *, revision: str):
        time.sleep(5.0)
        return object(), object()

    def _unexpected_score(*args, **kwargs):
        nonlocal scored_called
        scored_called = True
        return [[-0.5, -1.5]]

    monkeypatch.setattr(dmod, "HfApi", _FakeApiWd)
    monkeypatch.setattr(dmod, "hf_hub_download", lambda **kwargs: str(raw_shard))
    monkeypatch.setattr(dmod, "_load_teacher", _hanging_load_teacher)
    monkeypatch.setattr(dmod, "score_candidates_lcp_prefix_shared", _unexpected_score)

    t1_dir = tmp_path / "t1_wd_dir"
    t1_dir.mkdir()
    drive_backup = tmp_path / "drive_wd_backup.json"
    t_dist = time.monotonic()
    with pytest.raises(CUBudgetExceededError, match="watchdog tripped in teacher_load"):
        dmod.run_hf_shard_distillation(
            hf_repo="dummy/repo",
            work_dir=tmp_path / "wd_distill_work",
            teacher_models=[str(t1_dir)],
            teacher_weights=[1.0],
            teacher_temps=[1.5],
            tier2_teacher_models=[],
            tier2_teacher_weights=[],
            tier2_teacher_temps=[],
            device_name="cpu",
            dry_run_no_upload=True,
            cu_budget_guard=0.10,
            cu_per_hour=3600.0,
            cu_ledger_backup_path=drive_backup,
            evict_teacher_cache=False,
            watchdog_interval_sec=0.05,
        )
    assert (time.monotonic() - t_dist) < 1.5, "Watchdog failed to interrupt hanging _load_teacher promptly!"
    assert not scored_called
    assert drive_backup.is_file()
    b_data = json.loads(drive_backup.read_text(encoding="utf-8"))
    assert "teacher_load" in b_data["spent_cu_by_slug"] and b_data["spent_cu_by_slug"]["teacher_load"] > 0.0

    # 4) Zero double-counting when watchdog is attached to make_step_cb
    ledger_nodup = tmp_path / "train_nodup.json"
    tr_nodup = TrainingCUBudgetTracker(ledger_nodup, budget_cu=100.0, cu_per_hour=3600.0)
    wd_nodup = WallClockCUWatchdog(
        on_tick=lambda ph, dt: tr_nodup.charge_wall_clock(ph, dt, shutdown_reserve_cu=0.0),
        initial_phase="stage2",
        interval_sec=0.05,
        enable_signal_interrupt=False,
    )
    cb = tr_nodup.make_step_cb("stage2", start_step=0, watchdog=wd_nodup)
    t_nd = time.monotonic()
    with wd_nodup:
        time.sleep(0.15)
        cb(10, 1000, 0.15)
        time.sleep(0.15)
        cb(20, 1000, 0.15)
    real_wall_cu = time.monotonic() - t_nd  # since 3600 CU/h == 1.0 CU/s
    # Must match actual wall time (~0.30 CU), NEVER double-counted (~0.60 CU)!
    assert abs(tr_nodup.total_spent_cu() - real_wall_cu) < 0.08

    # 5) Round #9 CRITICAL #1 regression: final-tick breach & enable_signal_interrupt=False breach
    #    MUST NEVER be silently swallowed by WallClockCUWatchdog.__exit__!
    ledger_exit = tmp_path / "train_exit_breach.json"
    tr_exit = TrainingCUBudgetTracker(ledger_exit, budget_cu=0.05, cu_per_hour=3600.0)
    wd_exit = WallClockCUWatchdog(
        on_tick=lambda ph, dt: tr_exit.charge_wall_clock(ph, dt, shutdown_reserve_cu=0.0),
        initial_phase="stage4_holdout",
        interval_sec=60.0,  # Won't fire background tick during 100ms sleep; final stop() tick catches breach!
        enable_signal_interrupt=False,
    )
    with pytest.raises(CUBudgetExceededError, match="stage4_holdout"):
        with wd_exit:
            time.sleep(0.10)

    # 6) Round #9 HIGH #3 regression: watchdog stays alive after first breach & keeps updating ledger / re-signaling
    ticks_after_breach = 0
    def _counting_breach_tick(_ph: str, _dt: float) -> str:
        nonlocal ticks_after_breach
        ticks_after_breach += 1
        return "synthetic_breach"

    wd_persist = WallClockCUWatchdog(
        on_tick=_counting_breach_tick,
        initial_phase="stage3_wise_ft",
        interval_sec=0.03,
        enable_signal_interrupt=False,
    )
    with pytest.raises(CUBudgetExceededError, match="synthetic_breach"):
        with wd_persist:
            time.sleep(0.15)
    assert ticks_after_breach >= 3, f"Watchdog exited after first breach instead of continuing ticks ({ticks_after_breach})"


def test_v46_stage2_lineage_blocks_stale_checkpoints_after_stage1_5_retrain(tmp_path: Path) -> None:
    """Reproduces the b864f0f external-review bug and proves ALL stale-resume & lineage holes are closed:
    1. Old Stage 2 checkpoint-* (including one already at final step) left after Stage 1.5 re-train
       can NEVER be selected as resume_from_checkpoint (both proactive purge AND fail-closed lineage block).
    2. Mock checkpoint-* files without checkpoint_lineage.json / training_state.pt are rejected by BOTH
       verify_and_resolve_stage_resume AND _find_latest_checkpoint.
    3. Spoofed stage2_lineage.json + checkpoint_lineage.json without matching training_state.pt extra_state.lineage
       OR with swapped checkpoint weights at the same path MUST FAIL.
    4. Stale STAGE2_DONE (from old Stage 1.5) OR tampered stage2_ckpt/best weights MUST FAIL verify_stage2_done_gate.
    5. Direct train_stage2(..., resume_from_checkpoint=old_ckpt, lineage_metadata=new_lineage) MUST FAIL before loading.
    6. Legitimate SAME-lineage resume (e.g. step 1 -> 2, including cross-GPU A100->L4 same effective_batch_size) SUCCEEDS.
    """
    from python.train.run_semantic_k16_train import (
        _find_latest_checkpoint,
        _invalidate_stage_output_dir,
        build_stage1_5_lineage,
        build_stage2_lineage,
        verify_and_resolve_stage_resume,
        verify_stage2_done_gate,
    )
    from python.train.train_stage1_lm import Stage1LMConfig, train_stage1_lm
    from python.train.train_stage2 import Stage2Config, train_stage2
    from python.utils.checkpoint_integrity import (
        CHECKPOINT_LINEAGE_FILENAME,
        atomic_write_json,
        compute_checkpoint_fingerprint,
    )

    tok_dir = _make_tiny_tokenizer(tmp_path)
    tiny_overrides = {
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 2,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
    }
    s15_data_dir = tmp_path / "s15_data"
    s15_data_dir.mkdir()
    pq.write_table(
        pa.Table.from_pylist([{"text": "ライブ変換をする。ライブ変換をする。"} for _ in range(12)]),
        s15_data_dir / "shard_000.parquet",
    )
    s2_data_dir = tmp_path / "s2_data"
    s2_data_dir.mkdir()
    s2_row = {
        "style": "",
        "left": "この",
        "right": "をする。",
        "reading": "らいぶへんかん",
        "candidates": ["ライブ変換", "ライブ返還"],
        "label": 0,
        "viterbi_costs": [1000.0, 1500.0],
        "teacher_scores": [-0.5, -1.5],
        "teacher_tier_weight": 1.0,
        "is_noisy": False,
        "style_alt_indices": [],
    }
    pq.write_table(pa.Table.from_pylist([s2_row] * 8), s2_data_dir / "shard_000.parquet")
    s2_val_path = tmp_path / "val_general.parquet"
    pq.write_table(pa.Table.from_pylist([s2_row] * 4), s2_val_path)

    # Create Base V6 + two distinct Stage 1.5 models (Run 1 vs re-trained Run 2)
    base_dir = tmp_path / "base_v6"
    s15_run1 = tmp_path / "stage1_5_run1"
    s15_run2 = tmp_path / "stage1_5_run2"
    train_stage1_lm(
        Stage1LMConfig(
            input_paths=(s15_data_dir,),
            tokenizer_dir=tok_dir,
            output_dir=base_dir,
            seq_len=32,
            batch_size=2,
            max_steps=1,
            model_overrides=tiny_overrides,
            device="cpu",
            seed=1,
        )
    )
    s15_lin_1 = build_stage1_5_lineage(
        tier="xsmall",
        base_model_dir=base_dir,
        s15_dir=s15_data_dir,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-4,
        kd_alpha=0.25,
        embed_lr_scale=0.2,
        seed=11,
    )
    assert verify_and_resolve_stage_resume(s15_run1, stage="stage1_5", expected_lineage=s15_lin_1, total_steps=2) is None
    train_stage1_lm(
        Stage1LMConfig(
            input_paths=(s15_data_dir,),
            tokenizer_dir=tok_dir,
            output_dir=s15_run1,
            model_config_path=base_dir,
            seq_len=32,
            batch_size=2,
            max_steps=1,
            save_every_steps=1,
            device="cpu",
            seed=11,
            lineage_metadata=s15_lin_1,
        )
    )
    # Run 2: different seed -> genuinely distinct Stage 1.5 weights!
    s15_lin_2 = build_stage1_5_lineage(
        tier="xsmall",
        base_model_dir=base_dir,
        s15_dir=s15_data_dir,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-4,
        kd_alpha=0.25,
        embed_lr_scale=0.2,
        seed=22,
    )
    assert verify_and_resolve_stage_resume(s15_run2, stage="stage1_5", expected_lineage=s15_lin_2, total_steps=2) is None
    train_stage1_lm(
        Stage1LMConfig(
            input_paths=(s15_data_dir,),
            tokenizer_dir=tok_dir,
            output_dir=s15_run2,
            model_config_path=base_dir,
            seq_len=32,
            batch_size=2,
            max_steps=2,
            save_every_steps=1,
            device="cpu",
            seed=22,
            lineage_metadata=s15_lin_2,
        )
    )
    assert (
        compute_checkpoint_fingerprint(s15_run1)["checkpoint_sha256"]
        != compute_checkpoint_fingerprint(s15_run2)["checkpoint_sha256"]
    )
    gate1 = s15_run1 / "stage1_5_gate.json"
    gate2 = s15_run2 / "stage1_5_gate.json"
    gate1.write_text('{"run": 1}\n', encoding="utf-8")
    gate2.write_text('{"run": 2}\n', encoding="utf-8")

    # Stage 2 Run 1 (from s15_run1) reaches final step=2 and writes checkpoint-2 + stage2_done_manifest.json
    s2_out = tmp_path / "stage2_ckpt"
    s2_lin_run1 = build_stage2_lineage(
        tier="xsmall",
        stage2_init=s15_run1,
        base_model_dir=base_dir,
        stage1_5_gate_path=gate1,
        s2_dir=s2_data_dir,
        mode="prose",
        seq_len=64,
        max_candidates=4,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-5,
        teacher_kd_lambda=0.5,
        ref_kl_lambda=0.04,
        seed=42,
    )
    assert verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run1, total_steps=2) is None
    s2_res1 = train_stage2(
        Stage2Config(
            input_paths=(s2_data_dir,),
            val_input_paths=(s2_val_path,),
            eval_every_steps=1,
            tokenizer_dir=tok_dir,
            output_dir=s2_out,
            model_path_or_config=s15_run1,
            ref_model_path=s15_run1,
            mode="prose",
            seq_len=64,
            max_candidates=4,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=1e-5,
            max_steps=2,
            save_every_steps=1,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.04,
            device="cpu",
            seed=42,
            lineage_metadata=s2_lin_run1,
        )
    )
    assert s2_res1.global_step == 2
    assert (s2_out / "checkpoint-2" / CHECKPOINT_LINEAGE_FILENAME).is_file()
    assert (s2_out / "best" / CHECKPOINT_LINEAGE_FILENAME).is_file()

    # 1) Legitimate SAME-lineage resume (including A100->L4 same effective_batch_size 1*2 == 2*1) SUCCEEDS!
    s2_lin_run1_same_eff_bs = build_stage2_lineage(
        tier="xsmall",
        stage2_init=s15_run1,
        base_model_dir=base_dir,
        stage1_5_gate_path=gate1,
        s2_dir=s2_data_dir,
        mode="prose",
        seq_len=64,
        max_candidates=4,
        batch_size=1,
        grad_accum=2,
        max_lr=1e-5,
        teacher_kd_lambda=0.5,
        ref_kl_lambda=0.04,
        seed=42,
    )
    resumed_ok = verify_and_resolve_stage_resume(
        s2_out, stage="stage2", expected_lineage=s2_lin_run1_same_eff_bs, total_steps=3
    )
    assert resumed_ok == s2_out / "checkpoint-2"

    # Rejects resuming when checkpoint global_step (2) > new total_steps (1)!
    with pytest.raises(RuntimeError, match="exceeds planned total_steps"):
        verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run1, total_steps=1)

    # 2) REPRO b864f0f EXTERNAL REVIEW BUG: Stage 1.5 is re-trained (s15_run2), while OLD s2_out/checkpoint-2
    #    (already at final step=2!) remains on disk -> MUST FAIL CLOSED, NEVER select old checkpoint-2!
    s2_lin_run2 = build_stage2_lineage(
        tier="xsmall",
        stage2_init=s15_run2,
        base_model_dir=base_dir,
        stage1_5_gate_path=gate2,
        s2_dir=s2_data_dir,
        mode="prose",
        seq_len=64,
        max_candidates=4,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-5,
        teacher_kd_lambda=0.5,
        ref_kl_lambda=0.04,
        seed=42,
    )
    with pytest.raises(RuntimeError, match="init_model_sha256"):
        verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run2, total_steps=2)

    # Direct train_stage2 with mismatched lineage_metadata MUST ALSO FAIL before loading weights!
    with pytest.raises(RuntimeError, match="init_model_sha256"):
        train_stage2(
            Stage2Config(
                input_paths=(s2_data_dir,),
                tokenizer_dir=tok_dir,
                output_dir=s2_out,
                model_path_or_config=s15_run2,
                ref_model_path=s15_run2,
                resume_from_checkpoint=s2_out / "checkpoint-2",
                mode="prose",
                seq_len=64,
                max_candidates=4,
                batch_size=2,
                gradient_accumulation_steps=1,
                max_lr=1e-5,
                max_steps=2,
                save_every_steps=1,
                teacher_kd_lambda=0.5,
                ref_kl_lambda=0.04,
                device="cpu",
                seed=42,
                lineage_metadata=s2_lin_run2,
            )
        )

    # 3) Even if someone spoofs stage2_lineage.json + checkpoint-2/checkpoint_lineage.json to Run 2's SHA,
    #    training_state.pt extra_state.lineage STILL catches the mismatch!
    orig_s2_lin_text = (s2_out / "stage2_lineage.json").read_text(encoding="utf-8")
    orig_ckpt2_lin_text = (s2_out / "checkpoint-2" / CHECKPOINT_LINEAGE_FILENAME).read_text(encoding="utf-8")
    orig_ckpt1_lin_text = (s2_out / "checkpoint-1" / CHECKPOINT_LINEAGE_FILENAME).read_text(encoding="utf-8")
    orig_root_lin_text = (s2_out / CHECKPOINT_LINEAGE_FILENAME).read_text(encoding="utf-8")
    orig_best_lin_text = (s2_out / "best" / CHECKPOINT_LINEAGE_FILENAME).read_text(encoding="utf-8")
    orig_best_bm_text = (s2_out / "best" / "best_metric.json").read_text(encoding="utf-8")
    try:
        atomic_write_json(s2_out / "stage2_lineage.json", s2_lin_run2)
        for lp in (
            s2_out / CHECKPOINT_LINEAGE_FILENAME,
            s2_out / "best" / CHECKPOINT_LINEAGE_FILENAME,
            s2_out / "best" / "best_metric.json",
            s2_out / "checkpoint-1" / CHECKPOINT_LINEAGE_FILENAME,
            s2_out / "checkpoint-2" / CHECKPOINT_LINEAGE_FILENAME,
        ):
            d = json.loads(lp.read_text(encoding="utf-8"))
            d["lineage"] = s2_lin_run2
            atomic_write_json(lp, d)
        with pytest.raises(RuntimeError, match="training_state.pt extra_state.lineage mismatch"):
            verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run2, total_steps=3)
    finally:
        (s2_out / "stage2_lineage.json").write_text(orig_s2_lin_text, encoding="utf-8")
        (s2_out / "checkpoint-2" / CHECKPOINT_LINEAGE_FILENAME).write_text(orig_ckpt2_lin_text, encoding="utf-8")
        (s2_out / "checkpoint-1" / CHECKPOINT_LINEAGE_FILENAME).write_text(orig_ckpt1_lin_text, encoding="utf-8")
        (s2_out / CHECKPOINT_LINEAGE_FILENAME).write_text(orig_root_lin_text, encoding="utf-8")
        (s2_out / "best" / CHECKPOINT_LINEAGE_FILENAME).write_text(orig_best_lin_text, encoding="utf-8")
        (s2_out / "best" / "best_metric.json").write_text(orig_best_bm_text, encoding="utf-8")

    # 4) Same-path weight swap inside checkpoint-2 OR best/ -> MUST FAIL SHA-256 check!
    ckpt2_weights = s2_out / "checkpoint-2" / "model.safetensors"
    orig_w = ckpt2_weights.read_bytes()
    ckpt2_weights.write_bytes(b"TAMPERED-CKPT2-WEIGHTS")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run1, total_steps=3)
    ckpt2_weights.write_bytes(orig_w)

    best_weights = s2_out / "best" / "model.safetensors"
    orig_bw = best_weights.read_bytes()
    best_weights.write_bytes(b"TAMPERED-BEST-WEIGHTS")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run1, total_steps=3)
    best_weights.write_bytes(orig_bw)

    # 5) Mock/simulated checkpoint-9999 directory (without checkpoint_lineage.json) MUST BE REJECTED!
    mock_s2 = tmp_path / "mock_stage2"
    mock_ckpt = mock_s2 / "checkpoint-9999"
    mock_ckpt.mkdir(parents=True)
    (mock_ckpt / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (mock_ckpt / "model.safetensors").write_bytes(b"fake-final-step-model")
    assert _find_latest_checkpoint(mock_s2) is None
    with pytest.raises(RuntimeError, match="WITHOUT stage2_lineage.json"):
        verify_and_resolve_stage_resume(mock_s2, stage="stage2", expected_lineage=s2_lin_run2, total_steps=100)

    # 6) verify_stage2_done_gate blocks missing manifest, stale Stage 1.5 lineage, and tampered best/ weights!
    (s2_out / "STAGE2_DONE").write_text("ok\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MISSING"):
        verify_stage2_done_gate(s2_out, expected_lineage=s2_lin_run1)

    best_fp = compute_checkpoint_fingerprint(s2_out / "best")
    s2_fp = compute_checkpoint_fingerprint(s2_out)
    atomic_write_json(
        s2_out / "stage2_done_manifest.json",
        {
            "schema_version": "v4_6",
            "lineage": s2_lin_run1,
            "global_step": 2,
            "best_checkpoint": str(s2_out / "best"),
            "best_checkpoint_sha256": best_fp["checkpoint_sha256"],
            "best_checkpoint_files": best_fp["files"],
            "final_checkpoint_sha256": s2_fp["checkpoint_sha256"],
            "final_checkpoint_files": s2_fp["files"],
        },
    )
    assert verify_stage2_done_gate(s2_out, expected_lineage=s2_lin_run1) == s2_out / "best"
    with pytest.raises(RuntimeError, match="init_model_sha256"):
        verify_stage2_done_gate(s2_out, expected_lineage=s2_lin_run2)
    best_weights.write_bytes(b"TAMPERED-BEST-AFTER-DONE")
    with pytest.raises(RuntimeError, match="checkpoint_sha256_mismatch"):
        verify_stage2_done_gate(s2_out, expected_lineage=s2_lin_run1)
    best_weights.write_bytes(orig_bw)

    # 7) Proactive downstream invalidation purges ALL old checkpoint-*, STAGE2_DONE, and lets Run 2 train fresh!
    _invalidate_stage_output_dir(s2_out, reason="Stage 1.5 re-trained")
    assert not s2_out.exists()
    assert verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run2, total_steps=2) is None
    s2_res2 = train_stage2(
        Stage2Config(
            input_paths=(s2_data_dir,),
            tokenizer_dir=tok_dir,
            output_dir=s2_out,
            model_path_or_config=s15_run2,
            ref_model_path=s15_run2,
            mode="prose",
            seq_len=64,
            max_candidates=4,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=1e-5,
            max_steps=2,
            save_every_steps=1,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.04,
            device="cpu",
            seed=42,
            lineage_metadata=s2_lin_run2,
        )
    )
    assert s2_res2.global_step == 2
    assert len(s2_res2.loss_history) == 2  # Genuinely trained 2 fresh steps from s15_run2!

    # 8) Round #13 regression tests (H1, H2, H3, M4, M5):
    from python.utils.checkpoint_integrity import (
        atomic_publish_final_files,
        atomic_replace_dir,
        parse_canonical_checkpoint_step,
        recover_and_cleanup_atomic_temp_dirs,
        verify_checkpoint_lineage,
    )

    # H1: Leftover `.final.tmp` from interrupted final save is cleaned without harming resume!
    interrupted_final = s2_out / ".final.tmp"
    interrupted_final.mkdir()
    (interrupted_final / "model.safetensors").write_bytes(b"half-written-fuse-blob")
    assert verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run2, total_steps=3) == s2_out / "checkpoint-2"
    assert not interrupted_final.exists()

    # H2a: Mid-swap crash (`.best.old` exists while `best/` is absent) rolls back cleanly instead of deleting `best/`!
    swap_root = tmp_path / "swap_recovery"
    swap_root.mkdir()
    old_best = swap_root / ".best.old"
    old_best.mkdir()
    (old_best / "sentinel.txt").write_text("preserved-best\n", encoding="utf-8")
    partial_tmp = swap_root / ".best.tmp"
    partial_tmp.mkdir()
    (partial_tmp / "partial.txt").write_text("incomplete\n", encoding="utf-8")
    recover_and_cleanup_atomic_temp_dirs(swap_root)
    assert (swap_root / "best" / "sentinel.txt").read_text(encoding="utf-8") == "preserved-best\n"
    assert not old_best.exists() and not partial_tmp.exists()

    # H2b: Broken symlink at target_dir or backup does NOT crash atomic_replace_dir!
    broken_target = swap_root / "broken_target"
    broken_target.symlink_to(swap_root / "does_not_exist_target")
    new_tmp = swap_root / ".broken_target.tmp"
    new_tmp.mkdir()
    (new_tmp / "ok.txt").write_text("replaced\n", encoding="utf-8")
    atomic_replace_dir(new_tmp, broken_target)
    assert broken_target.is_dir() and not broken_target.is_symlink()
    assert (broken_target / "ok.txt").read_text(encoding="utf-8") == "replaced\n"

    # H3: Non-canonical checkpoint names (`checkpoint-01`, `checkpoint-010`, Unicode `checkpoint-٢`, `checkpoint-0`) MUST FAIL!
    assert parse_canonical_checkpoint_step("checkpoint-10") == 10
    for bad_name in ("checkpoint-0", "checkpoint-01", "checkpoint-010", "checkpoint-٢", "checkpoint-abc"):
        assert parse_canonical_checkpoint_step(bad_name) is None
    bad_zero_pad = s2_out / "checkpoint-02"
    bad_zero_pad.mkdir()
    with pytest.raises(RuntimeError, match="non-canonical checkpoint directory name"):
        verify_and_resolve_stage_resume(s2_out, stage="stage2", expected_lineage=s2_lin_run2, total_steps=3)
    bad_zero_pad.rmdir()

    # M4: Stage 2 best/best_metric.json reconciles superior on-disk score so resume never overwrites better best/
    #     AND non-numeric best_metric.json is rejected cleanly by verify_and_resolve_stage_resume!
    s2_bm_test = tmp_path / "stage2_bm_reconcile"
    assert verify_and_resolve_stage_resume(s2_bm_test, stage="stage2", expected_lineage=s2_lin_run2, total_steps=3) is None
    train_stage2(
        Stage2Config(
            input_paths=(s2_data_dir,),
            val_input_paths=(s2_val_path,),
            eval_every_steps=1,
            tokenizer_dir=tok_dir,
            output_dir=s2_bm_test,
            model_path_or_config=s15_run2,
            ref_model_path=s15_run2,
            mode="prose",
            seq_len=64,
            max_candidates=4,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=1e-5,
            max_steps=1,
            save_every_steps=1,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.04,
            device="cpu",
            seed=42,
            lineage_metadata=s2_lin_run2,
        )
    )
    bm_path = s2_bm_test / "best" / "best_metric.json"
    assert bm_path.is_file()
    bm_orig = json.loads(bm_path.read_text(encoding="utf-8"))
    assert 0.0 <= float(bm_orig["val_fused_top1"]) <= 1.0
    # Simulate superior on-disk best/ (score=1.0) vs lower training_state best_score -> resume MUST NOT overwrite best/!
    best_sentinel = s2_bm_test / "best" / "superior_best_sentinel.txt"
    best_sentinel.write_text("keep-me\n", encoding="utf-8")
    atomic_write_json(bm_path, {"step": 1, "val_fused_top1": 1.0, "lineage": s2_lin_run2})
    train_stage2(
        Stage2Config(
            input_paths=(s2_data_dir,),
            val_input_paths=(s2_val_path,),
            eval_every_steps=1,
            tokenizer_dir=tok_dir,
            output_dir=s2_bm_test,
            model_path_or_config=s15_run2,
            ref_model_path=s15_run2,
            resume_from_checkpoint=s2_bm_test / "checkpoint-1",
            mode="prose",
            seq_len=64,
            max_candidates=4,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=1e-5,
            max_steps=2,
            save_every_steps=1,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.04,
            device="cpu",
            seed=42,
            lineage_metadata=s2_lin_run2,
        )
    )
    assert best_sentinel.is_file(), "Resume overwrote superior on-disk best/ checkpoint!"
    # Non-numeric best_metric.json MUST be rejected cleanly
    atomic_write_json(bm_path, {"step": 1, "val_fused_top1": "not-a-number", "lineage": s2_lin_run2})
    with pytest.raises(RuntimeError, match="invalid .* val_fused_top1"):
        verify_and_resolve_stage_resume(s2_bm_test, stage="stage2", expected_lineage=s2_lin_run2, total_steps=3)

    # M5: Failed verify_checkpoint_lineage AFTER loading training_state.pt MUST NOT retain optimizer tensors in traceback!
    lin2_path = s2_out / "checkpoint-2" / CHECKPOINT_LINEAGE_FILENAME
    orig_lin2 = lin2_path.read_text(encoding="utf-8")
    try:
        spoofed = json.loads(orig_lin2)
        spoofed["lineage"] = s2_lin_run1  # passes JSON lineage check, forces torch.load(training_state.pt) -> fails there!
        atomic_write_json(lin2_path, spoofed)
        try:
            verify_checkpoint_lineage(
                s2_out / "checkpoint-2",
                expected_lineage=s2_lin_run1,
                expected_step=2,
                require_training_state=True,
            )
            raise AssertionError("Expected training_state.pt lineage mismatch RuntimeError")
        except RuntimeError as exc:
            assert "training_state.pt extra_state.lineage mismatch" in str(exc)
            tb = exc.__traceback__
            while tb is not None:
                for lname, lval in tb.tb_frame.f_locals.items():
                    assert not isinstance(lval, torch.Tensor), f"Leaked tensor in traceback local {lname}"
                    if isinstance(lval, dict) and "optimizer_state_dict" in lval:
                        raise AssertionError(f"Leaked full training_state dict in traceback local {lname}")
                tb = tb.tb_next
    finally:
        lin2_path.write_text(orig_lin2, encoding="utf-8")


def test_v47_content_sha256_dataset_binding_blocks_same_size_swaps_and_stale_completed_stage1_5(
    tmp_path: Path,
) -> None:
    """Reproduces BOTH ee13e90 external-review findings and proves content-SHA-256 binding across
    Stage 1.5 (in-progress + completed STAGE1_5_DONE), Stage 2, Stage 3, and memmap/Arrow caches:
    1. Replacing Stage 1.5 training data with DIFFERENT bytes of the EXACT SAME byte size & mtime
       MUST change `_compute_stage1_5_dataset_fingerprint`, block Stage 1.5 mid-run resume,
       block completed `STAGE1_5_DONE` resume (`verify_stage1_5_resume_gate`), AND rebuild
       `PreTokenizedMemmapDataset` cache.
    2. Replacing Dev Val with same-size different bytes MUST block completed Stage 1.5 resume
       AND Stage 3 `verify_stage3_resume_gate` AND standalone `_load_validated_wise_ft_report_json`.
    3. Replacing Stage 2 data with same-size different bytes & preserved mtime MUST change
       `_compute_stage2_dataset_fingerprint`, fail manifest verification when DISTILL_MANIFEST exists,
       block Stage 2 resume/reuse, AND rebuild `Stage2ArrowMmapDataset` cache.
    """
    import os

    from python.eval.release_gate import (
        _load_validated_stage1_5_gate_json,
        _load_validated_wise_ft_report_json,
        compute_checkpoint_fingerprint,
        evaluate_stage1_5_gate,
        exact_mcnemar_one_sided_p,
    )
    from python.train.run_semantic_k16_train import (
        _compute_stage1_5_dataset_fingerprint,
        _compute_stage2_dataset_fingerprint,
        _compute_val_dataset_fingerprint,
        build_stage1_5_lineage,
        verify_and_resolve_stage_resume,
        verify_stage1_5_resume_gate,
        verify_stage3_resume_gate,
    )
    from python.train.train_stage1_lm import PreTokenizedMemmapDataset
    from python.train.train_stage2 import Stage2ArrowMmapDataset
    from python.utils.checkpoint_integrity import atomic_write_json, _sha256_file

    # 1) Same-size & same-mtime Stage 1.5 file replacement MUST change content SHA-256!
    s15_dir = tmp_path / "s15_corpus"
    s15_dir.mkdir()
    shard_p = s15_dir / "shard_000.txt"
    payload_a = b"AAAAAAAAAA\n" * 16
    payload_b = b"BBBBBBBBBB\n" * 16
    assert len(payload_a) == len(payload_b)
    shard_p.write_bytes(payload_a)
    st_orig = shard_p.stat()
    fp_a = _compute_stage1_5_dataset_fingerprint(s15_dir)

    shard_p.write_bytes(payload_b)
    os.utime(shard_p, ns=(st_orig.st_atime_ns, st_orig.st_mtime_ns))
    assert shard_p.stat().st_size == st_orig.st_size
    assert shard_p.stat().st_mtime_ns == st_orig.st_mtime_ns
    fp_b = _compute_stage1_5_dataset_fingerprint(s15_dir)
    assert fp_a != fp_b, "Same-size Stage 1.5 replacement produced identical dataset_fingerprint!"

    # Restore payload_a for completed Stage 1.5 gate & resume tests
    shard_p.write_bytes(payload_a)

    # 2) PreTokenizedMemmapDataset cache MUST rebuild on same-size, same-mtime parquet swap!
    pretok_dir = tmp_path / "s15_pretok"
    pretok_dir.mkdir()
    pretok_p = pretok_dir / "shard_000.parquet"
    tbl_p1 = pa.Table.from_pylist([{"ids": [1, 10, 11, 12, 2]}, {"ids": [1, 13, 14, 15, 2]}])
    tbl_p2 = pa.Table.from_pylist([{"ids": [1, 20, 21, 22, 2]}, {"ids": [1, 23, 24, 25, 2]}])
    pq.write_table(tbl_p1, pretok_p, compression="none")
    b1 = pretok_p.read_bytes()
    st_pt = pretok_p.stat()
    mm_dir = tmp_path / "mm_cache"
    ds1 = PreTokenizedMemmapDataset([pretok_p], mm_dir, pad_id=0, seq_len=16)
    assert ds1[0] == [1, 10, 11, 12, 2]

    pq.write_table(tbl_p2, pretok_p, compression="none")
    b2 = pretok_p.read_bytes()
    assert len(b1) == len(b2), "Expected identical uncompressed parquet byte sizes"
    os.utime(pretok_p, ns=(st_pt.st_atime_ns, st_pt.st_mtime_ns))
    ds2 = PreTokenizedMemmapDataset([pretok_p], mm_dir, pad_id=0, seq_len=16)
    assert ds2[0] == [1, 20, 21, 22, 2], "PreTokenizedMemmapDataset reused stale memmap cache after same-size swap!"

    # 3) Stage 1.5 mid-run resume AND completed STAGE1_5_DONE resume MUST block same-size Stage 1.5 & Dev Val swaps!
    val_dir = tmp_path / "val_dir"
    val_dir.mkdir()
    val_p = val_dir / "val_general.parquet"
    val_bytes_a = b"VAL_CONTENT_AAAA" * 8
    val_bytes_b = b"VAL_CONTENT_BBBB" * 8
    assert len(val_bytes_a) == len(val_bytes_b)
    val_p.write_bytes(val_bytes_a)
    val_fp_a = _compute_val_dataset_fingerprint([val_p])

    base_dir = tmp_path / "base_v6"
    base_dir.mkdir()
    (base_dir / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (base_dir / "model.safetensors").write_bytes(b"base-weights-v47")
    base_fp = compute_checkpoint_fingerprint(base_dir)

    s15_out = tmp_path / "stage1_5_ckpt"
    s15_lin_a = build_stage1_5_lineage(
        tier="xsmall",
        base_model_dir=base_dir,
        s15_dir=s15_dir,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-4,
        kd_alpha=0.25,
        embed_lr_scale=0.2,
        seed=42,
        val_files=[val_p],
    )
    assert verify_and_resolve_stage_resume(s15_out, stage="stage1_5", expected_lineage=s15_lin_a, total_steps=5) is None
    # Replace Stage 1.5 data with same-size bytes -> in-progress Stage 1.5 resume MUST FAIL!
    shard_p.write_bytes(payload_b)
    s15_lin_b = build_stage1_5_lineage(
        tier="xsmall",
        base_model_dir=base_dir,
        s15_dir=s15_dir,
        seq_len=32,
        batch_size=2,
        grad_accum=1,
        max_lr=1e-4,
        kd_alpha=0.25,
        embed_lr_scale=0.2,
        seed=42,
        val_files=[val_p],
    )
    with pytest.raises(RuntimeError, match="dataset_fingerprint"):
        verify_and_resolve_stage_resume(s15_out, stage="stage1_5", expected_lineage=s15_lin_b, total_steps=5)
    shard_p.write_bytes(payload_a)

    # Now mark Stage 1.5 completed (STAGE1_5_DONE + valid stage1_5_gate.json)
    (s15_out / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (s15_out / "model.safetensors").write_bytes(b"s15-trained-weights")
    (s15_out / "STAGE1_5_DONE").write_text("ok\n", encoding="utf-8")
    (s15_out / "SELECTED_CKPT").write_text(str(s15_out) + "\n", encoding="utf-8")
    s15_fp = compute_checkpoint_fingerprint(s15_out)

    def _mk_paired(n: int = 1000, bf: float = 0.80, fw: int = 35, fl: int = 10, bp: float = 0.70, pw: int = 40, pl: int = 10) -> dict:
        fn, pn = fw - fl, pw - pl
        ft, pt = round(bf + fn / n, 5), round(bp + pn / n, 5)
        return {
            "n": n,
            "base_fused_top1": bf,
            "base_pure_top1": bp,
            "fused_top1": ft,
            "pure_top1": pt,
            "fused_delta": round(ft - bf, 5),
            "pure_delta": round(pt - bp, 5),
            "fused_wins": fw,
            "fused_losses": fl,
            "fused_net": fn,
            "fused_mcnemar_p": round(exact_mcnemar_one_sided_p(fw, fl), 6),
            "pure_wins": pw,
            "pure_losses": pl,
            "pure_net": pn,
            "pure_mcnemar_p": round(exact_mcnemar_one_sided_p(pw, pl), 6),
            "all_slices_w_ge_l": fn >= 0,
            "regressing_slices": [],
            "slices": {"s1": {"n": n, "w": fw, "l": fl, "net": fn, "fused": ft, "pure": pt}},
        }

    k16_m = _mk_paired()
    k5_m = _mk_paired(bf=0.85, fw=15, fl=3, bp=0.75, pw=12, pl=3)
    gate_rep = evaluate_stage1_5_gate(k16_metrics=k16_m, k5_metrics=k5_m)
    gate_rep.update(
        {
            "evaluated_checkpoint": str(s15_out),
            "evaluated_checkpoint_sha256": s15_fp["checkpoint_sha256"],
            "evaluated_checkpoint_files": s15_fp["files"],
            "base_model_sha256": base_fp["checkpoint_sha256"],
            "stage1_5_dataset_sha256": fp_a,
            "val_dataset_sha256": val_fp_a,
        }
    )
    atomic_write_json(s15_out / "stage1_5_gate.json", gate_rep)

    # Matching data -> PASSES!
    verify_stage1_5_resume_gate(
        s15_out,
        expected_base_model_dir=base_dir,
        expected_s15_data_dir=s15_dir,
        expected_val_files=[val_p],
    )

    # REPRO ee13e90 ATTACK #2a: Replace Stage 1.5 training data with same-size bytes AFTER STAGE1_5_DONE -> MUST FAIL!
    shard_p.write_bytes(payload_b)
    with pytest.raises(RuntimeError, match="stage1_5_dataset_sha256"):
        verify_stage1_5_resume_gate(
            s15_out,
            expected_base_model_dir=base_dir,
            expected_s15_data_dir=s15_dir,
            expected_val_files=[val_p],
        )
    # Standalone loader also catches stage1_5_dataset_sha256 mismatch
    _, err_ds = _load_validated_stage1_5_gate_json(
        s15_out / "stage1_5_gate.json", expected_s15_dataset_sha256=fp_b
    )
    assert err_ds == "stage1_5_dataset_sha256_mismatch"
    shard_p.write_bytes(payload_a)

    # Missing stage1_5_dataset_sha256 in legacy stage1_5_gate.json -> MUST FAIL when expected_s15_data_dir is passed!
    legacy_gate = dict(gate_rep)
    legacy_gate.pop("stage1_5_dataset_sha256")
    atomic_write_json(s15_out / "stage1_5_gate.json", legacy_gate)
    with pytest.raises(RuntimeError, match="missing valid stage1_5_dataset_sha256"):
        verify_stage1_5_resume_gate(
            s15_out, expected_base_model_dir=base_dir, expected_s15_data_dir=s15_dir
        )
    atomic_write_json(s15_out / "stage1_5_gate.json", gate_rep)

    # REPRO ee13e90 ATTACK #2b: Replace Dev Val with same-size bytes AFTER STAGE1_5_DONE -> MUST FAIL!
    val_p.write_bytes(val_bytes_b)
    with pytest.raises(RuntimeError, match="val_dataset_sha256"):
        verify_stage1_5_resume_gate(
            s15_out,
            expected_base_model_dir=base_dir,
            expected_s15_data_dir=s15_dir,
            expected_val_files=[val_p],
        )
    val_p.write_bytes(val_bytes_a)

    # 4) Stage 3 WiSE-FT resume & standalone loader catch Dev Val replacement!
    s3_dir = tmp_path / "wise_ft_v47"
    s3_dir.mkdir()
    (s3_dir / "config.json").write_text('{"hidden_size": 32}', encoding="utf-8")
    (s3_dir / "model.safetensors").write_bytes(b"merged-v47")
    s3_fp = compute_checkpoint_fingerprint(s3_dir)
    s3_rep = {
        "gate_passed": True,
        "eligible_count": 1,
        "base_fused_top1": k16_m["base_fused_top1"],
        "base_pure_top1": k16_m["base_pure_top1"],
        "base_k5_fused_top1": k5_m["base_fused_top1"],
        "base_k5_pure_top1": k5_m["base_pure_top1"],
        "selected": {
            "eligible": True,
            "all_slices_w_ge_l": True,
            "k5_all_slices_w_ge_l": True,
            "fused_top1": k16_m["fused_top1"],
            "pure_top1": k16_m["pure_top1"],
            "k5_fused_top1": k5_m["fused_top1"],
            "k5_pure_top1": k5_m["pure_top1"],
            "fused_net": k16_m["fused_net"],
            "pure_net": k16_m["pure_net"],
            "k5_fused_net": k5_m["fused_net"],
            "k5_pure_net": k5_m["pure_net"],
            "k16": k16_m,
            "k5": k5_m,
        },
        "merged_checkpoint_sha256": s3_fp["checkpoint_sha256"],
        "merged_checkpoint_files": s3_fp["files"],
        "base_model_sha256": base_fp["checkpoint_sha256"],
        "stage1_5_anchor_sha256": s15_fp["checkpoint_sha256"],
        "val_dataset_sha256": val_fp_a,
    }
    atomic_write_json(s3_dir / "wise_ft_sweep_report.json", s3_rep)
    verify_stage3_resume_gate(s3_dir, expected_val_files=[val_p])
    val_p.write_bytes(val_bytes_b)
    with pytest.raises(RuntimeError, match="val_dataset_sha256"):
        verify_stage3_resume_gate(s3_dir, expected_val_files=[val_p])
    w_ok, w_err = _load_validated_wise_ft_report_json(
        s3_dir / "wise_ft_sweep_report.json",
        expected_cand_dir=s3_dir,
        expected_val_dataset_sha256=_compute_val_dataset_fingerprint([val_p]),
    )
    assert not w_ok and w_err is not None and "val_dataset_sha256_mismatch" in w_err

    # 5) Stage 2 same-size + same-mtime shard swap MUST change fingerprint, fail manifest check, and rebuild Arrow IPC!
    tok_dir = _make_tiny_tokenizer(tmp_path)
    from python.tokenizer.train_tokenizer import load_tokenizer
    tok = load_tokenizer(tok_dir)

    s2_dir = tmp_path / "s2_swap_dir"
    s2_dir.mkdir()
    s2_pq = s2_dir / "shard_000.parquet"
    row_a = {
        "style": "",
        "left": "この",
        "right": "をする。",
        "reading": "らいぶへんかん",
        "candidates": ["ライブ変換", "ライブ返還"],
        "label": 0,
        "viterbi_costs": [1000.0, 1500.0],
        "teacher_scores": [-0.5, -1.5],
        "teacher_tier_weight": 1.0,
        "is_noisy": False,
        "style_alt_indices": [],
    }
    row_b = dict(row_a, label=1, viterbi_costs=[1500.0, 1000.0])
    pq.write_table(pa.Table.from_pylist([row_a] * 4), s2_pq, compression="none")
    s2_bytes_a = s2_pq.read_bytes()
    st_s2 = s2_pq.stat()
    s2_fp_a = _compute_stage2_dataset_fingerprint(s2_dir)
    sha_s2_a = _sha256_file(s2_pq)

    ipc_dir = tmp_path / "s2_ipc_v47"
    ds_s2_a = Stage2ArrowMmapDataset([s2_pq], ipc_dir, tok, mode="prose", seq_len=64, max_candidates=4)
    assert ds_s2_a[0]["label"] == 0

    pq.write_table(pa.Table.from_pylist([row_b] * 4), s2_pq, compression="none")
    s2_bytes_b = s2_pq.read_bytes()
    assert len(s2_bytes_a) == len(s2_bytes_b)
    os.utime(s2_pq, ns=(st_s2.st_atime_ns, st_s2.st_mtime_ns))
    s2_fp_b = _compute_stage2_dataset_fingerprint(s2_dir)
    assert s2_fp_a != s2_fp_b, "Same-size Stage 2 swap produced identical fingerprint!"
    ds_s2_b = Stage2ArrowMmapDataset([s2_pq], ipc_dir, tok, mode="prose", seq_len=64, max_candidates=4)
    assert ds_s2_b[0]["label"] == 1, "Stage2ArrowMmapDataset reused stale Arrow cache after same-size+same-mtime swap!"

    # With DISTILL_MANIFEST.json pointing to sha_s2_a while shard_000 has row_b -> MUST FAIL!
    atomic_write_json(
        s2_dir / "DISTILL_MANIFEST.json",
        {
            "scorer_version": "lcp_v4_3",
            "distill_recipe_sha256": "a" * 64,
            "shards": {
                "shard_000.parquet": {
                    "distilled_shard_sha256": sha_s2_a,
                    "raw_shard_sha256": "b" * 64,
                }
            },
        },
    )
    with pytest.raises(RuntimeError, match="does not match DISTILL_MANIFEST.json"):
        _compute_stage2_dataset_fingerprint(s2_dir)

    # 6) Round #15 regression tests (H1, M2, M3, M4):
    # M3: Stray .jsonl file mixed into manifested parquet dir MUST FAIL!
    sha_s2_b = _sha256_file(s2_pq)
    atomic_write_json(
        s2_dir / "DISTILL_MANIFEST.json",
        {
            "scorer_version": "lcp_v4_3",
            "distill_recipe_sha256": "a" * 64,
            "shards": {
                "shard_000.parquet": {
                    "distilled_shard_sha256": sha_s2_b,
                    "raw_shard_sha256": "b" * 64,
                }
            },
        },
    )
    _compute_stage2_dataset_fingerprint(s2_dir)  # clean single-pass match
    stray_jsonl = s2_dir / "stray.jsonl"
    stray_jsonl.write_text('{"x": 1}\n', encoding="utf-8")
    with pytest.raises(RuntimeError, match="Stray non-parquet"):
        _compute_stage2_dataset_fingerprint(s2_dir)
    stray_jsonl.unlink()

    # M2: Sequence-ordered fingerprints & memmap cache MUST detect file-order swaps!
    pretok_b = pretok_dir / "shard_001.parquet"
    pq.write_table(tbl_p1, pretok_b, compression="none")
    mm_ord_dir = tmp_path / "mm_order_cache"
    ds_ord_ab = PreTokenizedMemmapDataset([pretok_p, pretok_b], mm_ord_dir, pad_id=0, seq_len=16)
    assert ds_ord_ab[0] == [1, 20, 21, 22, 2]
    ds_ord_ba = PreTokenizedMemmapDataset([pretok_b, pretok_p], mm_ord_dir, pad_id=0, seq_len=16)
    assert ds_ord_ba[0] == [1, 10, 11, 12, 2], "PreTokenizedMemmapDataset ignored shard order swap!"
    assert _compute_val_dataset_fingerprint([pretok_p, pretok_b]) != _compute_val_dataset_fingerprint([pretok_b, pretok_p])

    # H1: Corrupt MEMMAP_READY / ARROW_IPC_READY bytes trigger clean rebuild instead of crashing!
    (mm_ord_dir / "MEMMAP_READY").write_bytes(b"\xff\xfe\x00corrupt")
    ds_ord_rec = PreTokenizedMemmapDataset([pretok_b, pretok_p], mm_ord_dir, pad_id=0, seq_len=16)
    assert ds_ord_rec[0] == [1, 10, 11, 12, 2]
    (ipc_dir / "ARROW_IPC_READY").write_bytes(b"\xff\xfe\x00corrupt")
    ds_s2_rec = Stage2ArrowMmapDataset([s2_pq], ipc_dir, tok, mode="prose", seq_len=64, max_candidates=4)
    assert ds_s2_rec[0]["label"] == 1

    # M4: Standalone release_gate loaders with require_dataset_sha256=True reject stripped dataset SHAs!
    stripped_s15_fp = tmp_path / "stripped_s15_gate.json"
    stripped_s15 = dict(gate_rep)
    stripped_s15.pop("val_dataset_sha256", None)
    atomic_write_json(stripped_s15_fp, stripped_s15)
    _, err_req_s15 = _load_validated_stage1_5_gate_json(stripped_s15_fp, require_dataset_sha256=True)
    assert err_req_s15 == "missing_val_dataset_sha256"

    stripped_s3_fp = tmp_path / "stripped_s3_rep.json"
    stripped_s3 = dict(s3_rep)
    stripped_s3.pop("val_dataset_sha256", None)
    atomic_write_json(stripped_s3_fp, stripped_s3)
    ok_req_s3, err_req_s3 = _load_validated_wise_ft_report_json(
        stripped_s3_fp, expected_cand_dir=s3_dir, require_dataset_sha256=True
    )
    assert not ok_req_s3 and err_req_s3 == "missing_val_dataset_sha256"


def test_v48_2level_lcp_parity_oom_recovery_vram_budget_and_concurrent_preflight(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verifies v4.8 distillation optimizations:
    1. 2-level LCP prefix-shared scoring + individual suffix length-sorting + batched fast tokenization +
       chunked lm_head matches full-forward score_candidates_with_teacher_model to < 1e-4 on BOTH
       LlamaForCausalLM and Qwen2ForCausalLM even with max_suffix_batch=2 (proving pref_pkv immutability!).
    2. Automatic CUDA OOM backoff recovers cleanly on suffix-chunk OOM and prefix-chunk OOM with identical
       scores and zero KV-cache leaks.
    3. Dynamic VRAM budget accurately accounts for llm-jp-3-13b MHA (800 KB/tok) vs Qwen2.5-14B GQA (192 KB/tok).
    4. Multi-shard concurrent raw download + single-column distill_tier preflight completes cleanly without
       decoding full rows when no cached score shards exist.
    """
    from types import SimpleNamespace
    import weakref
    from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

    import python.train.distill_hf_shards as dmod
    import python.train.precompute_teacher as pmod

    tok_dir = _make_tiny_tokenizer(tmp_path)
    tok = PreTrainedTokenizerFast.from_pretrained(str(tok_dir))

    # Mix of: same plen with wildly different intra-record & cross-record suffix lengths,
    # different plen, empty left fallback, single-candidate fallback, and long-left trim!
    records = [
        {
            "left": "この先生はこのライブをする。このライブをする。",
            "right": "をする。",
            "candidates": ["ライブ変換", "ライブ返還", "変換", "この先生はライブ変換をする。", "。"],
        },
        {
            "left": "この先生はこのライブをする。このライブをする。",
            "right": "",
            "candidates": ["変換", "ライブ返還をする。変換", "返還"],
        },
        {
            "left": "この先生はこのライブをする。",
            "right": "をする。",
            "candidates": ["ライブ変換", "返還", "生き残る"],
        },
        {
            "left": "",
            "right": "をする。",
            "candidates": ["ライブ変換", "変換", "。"],
        },
        {
            "left": "",
            "right": "",
            "candidates": ["を"],
        },
    ]

    for cls, cfg in (
        (
            LlamaForCausalLM,
            LlamaConfig(
                vocab_size=21,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=192,
                tie_word_embeddings=True,
            ),
        ),
        (
            Qwen2ForCausalLM,
            Qwen2Config(
                vocab_size=21,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=192,
                tie_word_embeddings=True,
            ),
        ),
    ):
        torch.manual_seed(99)
        model = cls(cfg).eval()
        ref_scores = pmod.score_candidates_with_teacher_model(
            model, tok, records, device=torch.device("cpu"), dtype=torch.float32, max_seq_len=64
        )
        # Force multiple suffix sub-chunks per shared pref_pkv (max_suffix_batch=2) to prove pref_pkv isn't mutated!
        lcp_scores = pmod.score_candidates_lcp_prefix_shared(
            model,
            tok,
            records,
            device=torch.device("cpu"),
            dtype=torch.float32,
            max_seq_len=64,
            min_shared_prefix=3,
            max_suffix_batch=2,
        )
        assert len(ref_scores) == len(lcp_scores) == len(records)
        for r_ref, r_lcp in zip(ref_scores, lcp_scores, strict=True):
            assert len(r_ref) == len(r_lcp)
            for a, b in zip(r_ref, r_lcp, strict=True):
                assert abs(a - b) < 1e-4, f"{cls.__name__} 2-level LCP parity mismatch: ref={a} vs lcp={b}"

    # 2) Simulated CUDA OOM recovery on suffix sub-chunk + WeakRef check that DynamicCache isn't leaked!
    torch.manual_seed(11)
    oom_model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=21,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=192,
            tie_word_embeddings=True,
        )
    ).eval()
    expected_oom = pmod.score_candidates_with_teacher_model(
        oom_model, tok, records, device=torch.device("cpu"), dtype=torch.float32, max_seq_len=64
    )
    orig_suf_runner = pmod._run_lcp_suffix_chunk
    orig_pref_runner = pmod._run_lcp_prefix_chunk
    pkv_refs: list[weakref.ref] = []
    oom_injected = {"suf": 0, "pref": 0}

    def _tracked_pref(base_model, pref_ids_cpu, **kwargs):
        if int(pref_ids_cpu.shape[0]) > 1 and oom_injected["pref"] == 0:
            oom_injected["pref"] += 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
        pkv = orig_pref_runner(base_model, pref_ids_cpu, **kwargs)
        pkv_refs.append(weakref.ref(pkv))
        return pkv

    def _flaky_suf(base_model, lm_head, pref_pkv, suf_ids_cpu, suf_active_cpu, rec_map_list, **kwargs):
        if int(suf_ids_cpu.shape[0]) > 2 and oom_injected["suf"] == 0:
            oom_injected["suf"] += 1
            raise RuntimeError("CUDA out of memory. Tried to allocate 4.00 GiB")
        return orig_suf_runner(base_model, lm_head, pref_pkv, suf_ids_cpu, suf_active_cpu, rec_map_list, **kwargs)

    monkeypatch.setattr(pmod, "_run_lcp_prefix_chunk", _tracked_pref)
    monkeypatch.setattr(pmod, "_run_lcp_suffix_chunk", _flaky_suf)
    recovered = pmod.score_candidates_lcp_prefix_shared(
        oom_model,
        tok,
        records,
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_seq_len=64,
        min_shared_prefix=3,
        max_suffix_batch=16,
    )
    assert oom_injected["pref"] == 1 and oom_injected["suf"] == 1
    for r_ref, r_rec in zip(expected_oom, recovered, strict=True):
        for a, b in zip(r_ref, r_rec, strict=True):
            assert abs(a - b) < 1e-4
    import gc as _gc
    _gc.collect()
    assert pkv_refs and all(ref() is None for ref in pkv_refs), "DynamicCache pref_pkv leaked after LCP scoring!"

    # 3) Dynamic KV-cache byte calculation & sliding-window guard (Round #17 HIGH #1)
    qwen14_fake = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=48,
            num_attention_heads=40,
            num_key_value_heads=8,
            hidden_size=5120,
            use_sliding_window=False,
            sliding_window=131072,
        )
    )
    llmjp13_fake = SimpleNamespace(
        config=SimpleNamespace(
            num_hidden_layers=40,
            num_attention_heads=40,
            num_key_value_heads=40,
            hidden_size=5120,
        )
    )
    assert pmod._estimate_kv_bytes_per_token(qwen14_fake, torch.bfloat16) == 192 * 1024
    assert pmod._estimate_kv_bytes_per_token(llmjp13_fake, torch.bfloat16) == 800 * 1024
    assert not pmod._has_active_sliding_window(qwen14_fake)
    assert not pmod._has_active_sliding_window(llmjp13_fake)

    torch.manual_seed(77)
    sw_model = Qwen2ForCausalLM(
        Qwen2Config(
            vocab_size=21,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=192,
            tie_word_embeddings=True,
            use_sliding_window=True,
            sliding_window=8,
            max_window_layers=0,
        )
    ).eval()
    assert pmod._has_active_sliding_window(sw_model)
    sw_ref = pmod.score_candidates_with_teacher_model(
        sw_model, tok, records, device=torch.device("cpu"), dtype=torch.float32, max_seq_len=64
    )
    sw_lcp = pmod.score_candidates_lcp_prefix_shared(
        sw_model, tok, records, device=torch.device("cpu"), dtype=torch.float32, max_seq_len=64, min_shared_prefix=3
    )
    for r_ref, r_sw in zip(sw_ref, sw_lcp, strict=True):
        for a, b in zip(r_ref, r_sw, strict=True):
            assert abs(a - b) < 1e-4, f"Sliding-window fallback mismatch: ref={a} vs lcp={b}"

    # 4) Concurrent multi-shard raw download + single-column distill_tier preflight
    raw_dir = tmp_path / "multi_raw" / "stage2_k16_raw"
    raw_dir.mkdir(parents=True)
    shard_paths: dict[str, Path] = {}
    for s_idx in range(3):
        name = f"shard_{s_idx:03d}.parquet"
        fp = raw_dir / name
        pq.write_table(
            pa.Table.from_pylist(
                [
                    {
                        "style": "",
                        "left": "赤い",
                        "right": "を食べる",
                        "reading": "りんご",
                        "candidates": ["林檎", "りんご"],
                        "label": 0,
                        "viterbi_costs": [1000.0, 1500.0],
                        "pillar": "general_k16",
                        "distill_tier": 1 if s_idx < 2 else 2,
                        "is_noisy": False,
                        "style_alt_indices": [],
                        "teacher_tier_weight": 1.0,
                    }
                ]
            ),
            fp,
        )
        shard_paths[f"stage2_k16_raw/{name}"] = fp

    class _MultiFakeApi:
        def list_repo_files(self, repo_id: str, repo_type: str = "dataset") -> list[str]:
            return sorted(shard_paths.keys())

    monkeypatch.setattr(dmod, "HfApi", _MultiFakeApi)
    monkeypatch.setattr(dmod, "hf_hub_download", lambda **kwargs: str(shard_paths[kwargs["filename"]]))
    monkeypatch.setattr(dmod, "_load_teacher", lambda *args, **kwargs: (object(), object()))
    monkeypatch.setattr(dmod, "score_candidates_lcp_prefix_shared", lambda m, t, recs, **kw: [[-0.5, -1.5] for _ in recs])

    t1_d = tmp_path / "t1_multi"
    t2_d = tmp_path / "t2_multi"
    t1_d.mkdir()
    t2_d.mkdir()
    done_multi = dmod.run_hf_shard_distillation(
        hf_repo="dummy/multi",
        work_dir=tmp_path / "multi_work",
        teacher_models=[str(t1_d)],
        teacher_weights=[1.0],
        teacher_temps=[1.5],
        tier2_teacher_models=[str(t2_d)],
        tier2_teacher_weights=[1.0],
        tier2_teacher_temps=[1.6],
        device_name="cpu",
        dry_run_no_upload=True,
        cu_budget_guard=1200.0,
        evict_teacher_cache=False,
        heartbeat_sec=0.0,
    )
    assert len(done_multi) == 3








