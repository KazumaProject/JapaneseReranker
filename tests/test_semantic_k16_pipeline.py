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
        (1, "t1_qwen14b", 10000),
        (1, "t1_llmjp13b", 10000),
        (2, "t2_qwen7b", 10000),
        (2, "t2_llmjp3b", 10000),
    ]
    tracker = GlobalDistillCUBudgetTracker(
        total_budget_cu=950.0,
        cu_per_hour=15.0,
        teacher_plan=plan,
        ledger_path=ledger,
    )
    # Slow measured rate on teacher #1: 100 rows in 200s = 0.5 rows/s
    # Single teacher would project ~83 CU, but ALL 4 teachers together project > 950 CU -> MUST ABORT!
    with pytest.raises(RuntimeError, match="GLOBAL distillation CU budget guard tripped"):
        tracker.record_shard_and_check(slug="t1_qwen14b", rows_scored=100, elapsed_sec=10000.0)

    # Ledger must persist actual spent CU across Colab restarts!
    assert ledger.is_file()
    tracker_restarted = GlobalDistillCUBudgetTracker(
        total_budget_cu=40.0,
        cu_per_hour=15.0,
        teacher_plan=[(1, "t1_qwen14b", 0), (1, "t1_llmjp13b", 0), (2, "t2_qwen7b", 0), (2, "t2_llmjp3b", 0)],
        ledger_path=ledger,
    )
    assert tracker_restarted.total_spent_cu() > 40.0
    with pytest.raises(RuntimeError, match="GLOBAL distillation CU budget exceeded"):
        tracker_restarted.check_budget()


def test_score_and_distill_shards_reject_stale_sha_and_candidate_reorder(tmp_path: Path) -> None:
    from python.train.distill_hf_shards import (
        SCORER_VERSION,
        _write_score_shard,
        compute_distill_recipe_sha256,
        row_input_fingerprint,
        validate_and_read_score_shard,
        validate_distilled_shard,
    )

    rows = [
        {"style": "", "left": "赤い", "right": "を食べる", "reading": "りんご", "candidates": ["林檎", "りんご"], "distill_tier": 1},
        {"style": "", "left": "青い", "right": "を見る", "reading": "そら", "candidates": ["空", "宙"], "distill_tier": 1},
    ]
    fps = {i: row_input_fingerprint(r) for i, r in enumerate(rows)}
    sc_path = tmp_path / "shard_000.parquet"
    _write_score_shard(
        sc_path,
        {0: [-1.0, -2.0], 1: [-0.5, -3.0]},
        fps,
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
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
        tier_id=1,
        max_seq_len=192,
    )
    assert bad_map is None and err is not None and "raw_sha_mismatch" in err

    # 3) Swapped candidate order (same SHA forced) is rejected by row_fp!
    rows_swapped = [dict(rows[0], candidates=["りんご", "林檎"]), rows[1]]
    bad_map2, err2 = validate_and_read_score_shard(
        sc_path,
        rows=rows_swapped,
        expected_target_idxs=[0, 1],
        raw_shard_sha256="aaa111",
        teacher_model_id="Qwen/Qwen2.5-14B",
        tier_id=1,
        max_seq_len=192,
    )
    assert bad_map2 is None and err2 is not None and "row_fingerprint_mismatch" in err2

    # 4) Distilled shard validation rejects mismatched SHA or recipe
    recipe = compute_distill_recipe_sha256(
        teacher_models=["Qwen/Qwen2.5-14B"],
        teacher_weights=[1.0],
        teacher_temps=[1.5],
        tier2_teacher_models=[],
        tier2_teacher_weights=[],
        tier2_teacher_temps=[],
        b3_consensus_margin=0.5,
        max_seq_len=192,
    )
    d_rows = [dict(r, row_fp=fps[i], teacher_scores=[-1.0, -2.0]) for i, r in enumerate(rows)]
    tbl = pa.Table.from_pylist(d_rows).replace_schema_metadata(
        {
            b"raw_shard_sha256": b"aaa111",
            b"distill_recipe_sha256": recipe.encode("utf-8"),
            b"scorer_version": SCORER_VERSION.encode("utf-8"),
            b"expected_raw_rows": b"2",
            b"kept_rows": b"2",
        }
    )
    d_path = tmp_path / "distill_000.parquet"
    pq.write_table(tbl, d_path)
    assert validate_distilled_shard(d_path, raw_rows=rows, raw_shard_sha256="aaa111", distill_recipe_sha256=recipe)[0]
    assert not validate_distilled_shard(d_path, raw_rows=rows, raw_shard_sha256="ccc333", distill_recipe_sha256=recipe)[0]
    assert not validate_distilled_shard(d_path, raw_rows=rows_swapped, raw_shard_sha256="aaa111", distill_recipe_sha256=recipe)[0]

    # 5) Tampered candidate order with unchanged row_fp inside distilled file MUST be rejected!
    d_rows_tampered = [dict(d_rows[0], candidates=["りんご", "林檎"]), d_rows[1]]
    tbl_t = pa.Table.from_pylist(d_rows_tampered).replace_schema_metadata(tbl.schema.metadata)
    d_tampered = tmp_path / "distill_tampered.parquet"
    pq.write_table(tbl_t, d_tampered)
    ok_t, reason_t, _ = validate_distilled_shard(d_tampered, raw_rows=rows, raw_shard_sha256="aaa111", distill_recipe_sha256=recipe)
    assert not ok_t and reason_t is not None and "recomputed_row_fp_mismatch" in reason_t

    # 6) Explicit output schema handles all-Tier-3 (null teacher_scores) and empty shards without pa.null() crash
    from python.train.distill_hf_shards import build_distilled_output_schema

    raw_tbl = pa.Table.from_pylist(rows)
    out_schema = build_distilled_output_schema(raw_tbl.schema)
    tier3_tbl = pa.Table.from_pylist(
        [dict(rows[0], distill_tier=3, row_fp=fps[0], teacher_scores=None, teacher_scores_per_model=None)],
        schema=out_schema,
    )
    empty_tbl = pa.Table.from_pylist([], schema=out_schema)
    assert tier3_tbl.schema == empty_tbl.schema
    assert pa.types.is_list(tier3_tbl.schema.field("teacher_scores").type)


def test_training_preflight_requires_100pct_shards_and_matching_raw_sha(tmp_path: Path) -> None:
    from python.train.distill_hf_shards import SCORER_VERSION, file_sha256
    from python.train.run_semantic_k16_train import verify_distilled_dataset_completeness

    d_dir = tmp_path / "stage2_k16_distill"
    d_dir.mkdir()
    dist_shas = {}
    for name, sha in (("shard_000.parquet", "sha0"), ("shard_001.parquet", "sha1")):
        tbl = pa.table({"x": [1]}).replace_schema_metadata(
            {
                b"raw_shard_sha256": sha.encode("utf-8"),
                b"distill_recipe_sha256": b"rec123",
                b"scorer_version": SCORER_VERSION.encode("utf-8"),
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

    # 3) Manifest with complete=True + matching raw, recipe & distilled SHAs -> PASSES
    manifest = {
        "scorer_version": SCORER_VERSION,
        "distill_recipe_sha256": "rec123",
        "complete": True,
        "total_raw_shards": 2,
        "verified_distilled_shards": 2,
        "shards": {
            "shard_000.parquet": {"raw_shard_sha256": "sha0", "distilled_shard_sha256": dist_shas["shard_000.parquet"]},
            "shard_001.parquet": {"raw_shard_sha256": "sha1", "distilled_shard_sha256": dist_shas["shard_001.parquet"]},
        },
    }
    (d_dir / "DISTILL_MANIFEST.json").write_text(json.dumps(manifest), encoding="utf-8")
    verify_distilled_dataset_completeness(
        s2_distill_dir=d_dir,
        expected_raw_shard_names={"shard_000.parquet", "shard_001.parquet"},
        expected_raw_shas={"shard_000.parquet": "sha0", "shard_001.parquet": "sha1"},
    )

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
        k16_metrics={"base_fused_top1": 0.80, "fused_top1": 0.81, "fused_delta": 0.01, "base_pure_top1": 0.70, "pure_top1": 0.72, "pure_delta": 0.02, "slices": {"s1": {"n": 100, "net": 2}}},
        k5_metrics={"base_fused_top1": 0.85, "fused_top1": 0.86, "fused_delta": 0.01, "base_pure_top1": 0.75, "pure_top1": 0.76, "pure_delta": 0.01},
    )
    assert good_s15["passed"]

    # 2) WiSE-FT eligibility rejects K=5 regression or K=5 slice regression
    ok_w, reasons_w = evaluate_wise_ft_candidate_eligibility(
        k16_metrics={"all_slices_w_ge_l": True, "fused_net": 10, "pure_net": 15},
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

    # 4) Release decision requires GGUF + Official + Holdout + Pixel for production
    gguf_meta_ok = {"passed": False, "status": "METADATA_OK_PENDING_CLI_ACCURACY"}
    gguf_full_ok = {"passed": True, "status": "PASSED"}
    dec_staging = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate={"passed": True},
        official_gate={"passed": True, "status": "PASSED"},
        gguf_gate=gguf_meta_ok,
        pixel_gate={"passed": False, "status": "PENDING_PIXEL_BENCHMARK"},
    )
    assert dec_staging["staging_upload_allowed"]
    assert not dec_staging["production_release_allowed"]

    dec_prod = evaluate_release_decision(
        stage1_5_gate=good_s15,
        wise_ft_gate_passed=True,
        holdout_gate={"passed": True},
        official_gate={"passed": True, "status": "PASSED"},
        gguf_gate=gguf_full_ok,
        pixel_gate={"passed": True, "status": "PASSED"},
    )
    assert dec_prod["staging_upload_allowed"] and dec_prod["production_release_allowed"]

    # 5) TrainingCUBudgetTracker enforces in-stage projected remaining CU + global 2000 CU ceiling + corrupted ledger fail
    bad_ledger = tmp_path / "corrupt_ledger.json"
    bad_ledger.write_text("{truncated", encoding="utf-8")
    with pytest.raises(ValueError, match="Corrupted training CU ledger"):
        TrainingCUBudgetTracker(bad_ledger, budget_cu=400.0)

    tr_ledger = tmp_path / "train_ledger.json"
    tr = TrainingCUBudgetTracker(tr_ledger, budget_cu=400.0, cu_per_hour=15.0, external_project_spent_cu=1700.0, project_total_ceiling_cu=2000.0)
    cb = tr.make_step_cb("stage2", start_step=0)
    # 100 steps took 36000s (150 CU), remaining 900 steps project 1350 CU -> trips tier & global 2000 CU ceiling!
    with pytest.raises(RuntimeError, match="CU budget"):
        cb(100, 1000, 36000.0)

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

