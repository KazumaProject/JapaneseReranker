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
        assert "TOTAL_DISTILL_CU_BUDGET = 900.0" in full_code
    else:
        assert "--distill-cu-ledger-backup" in full_code
        assert "380.0" in full_code and "570.0" in full_code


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
        k16_metrics={"base_fused_top1": 0.80, "fused_top1": 0.81, "fused_delta": 0.01, "base_pure_top1": 0.70, "pure_top1": 0.72, "pure_delta": 0.02, "slices": {"s1": {"n": 100, "net": 2}}},
        k5_metrics={"base_fused_top1": 0.85, "fused_top1": 0.86, "fused_delta": 0.01, "base_pure_top1": 0.75, "pure_top1": 0.76, "pure_delta": 0.01},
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
    sig_v43 = (ipc_dir / "ARROW_IPC_READY").read_text(encoding="utf-8").strip()
    assert sig_v43.startswith("v4_3_excl:max_k=16|")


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

    # Round #7: Startup/warmup overhead (is_overhead=True) & <50 steps do NOT cause false projection blowup!
    tr_startup = TrainingCUBudgetTracker(tmp_path / "startup_tr.json", budget_cu=380.0, cu_per_hour=15.5)
    cb_s = tr_startup.make_step_cb("stage1_5", start_step=0)
    # 120s setup + 70s first-step CUDA compile + 60s on steps 2..15: would have blown up to >3,000 CU before!
    cb_s(0, 31392, 120.0, is_overhead=True)
    cb_s(1, 31392, 70.0, is_overhead=True)
    cb_s(15, 31392, 60.0)
    assert tr_startup.total_spent_cu() > 0.0  # Overhead IS billed to actual spent CU!
    # Steady-state steps 16..65 taking 25s total (0.5s/step -> 31,327 * 0.5s = 4.35h = 67.4 CU < 380 CU) -> passes!
    cb_s(65, 31392, 25.0)
    # Slow steady-state stall at step 120 (55 steps took 5,000s -> projects > 380 CU) -> MUST trip!
    with pytest.raises(RuntimeError, match="Training CU budget guard tripped"):
        cb_s(120, 31392, 5000.0)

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
    """Directly reproduces external reviewer's Stage 1.5 gate bypass findings on b785cd3:
    1) STAGE1_5_DONE without stage1_5_gate.json MUST block Stage 2 resume.
    2) evaluate_release_decision(stage1_5_gate=None, ...) MUST block BOTH staging & production release
       even when every other gate passes.
    """
    from python.eval.release_gate import evaluate_release_decision
    from python.train.run_semantic_k16_train import verify_stage1_5_resume_gate

    s15_out = tmp_path / "stage1_5_ckpt"
    s15_out.mkdir()
    (s15_out / "STAGE1_5_DONE").write_text("ok\n", encoding="utf-8")

    # 1a) STAGE1_5_DONE present WITHOUT stage1_5_gate.json -> MUST FAIL BEFORE STAGE 2!
    with pytest.raises(RuntimeError, match="MISSING"):
        verify_stage1_5_resume_gate(s15_out)

    # 1b) Corrupted stage1_5_gate.json -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text("{corrupt", encoding="utf-8")
    with pytest.raises(RuntimeError, match="corrupted"):
        verify_stage1_5_resume_gate(s15_out)

    # 1c) Missing k16/k5 payload -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text(json.dumps({"passed": True}), encoding="utf-8")
    with pytest.raises(RuntimeError, match="missing required k16/k5"):
        verify_stage1_5_resume_gate(s15_out)

    # 1d) Valid structure but passed=False (or non-bool truthy "true") -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps({"passed": "true", "k16": {}, "k5": {}, "evaluated_checkpoint": str(s15_out)}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="has passed="):
        verify_stage1_5_resume_gate(s15_out)

    # 1e) Valid passed=True but SELECTED_CKPT missing -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps({"passed": True, "k16": {}, "k5": {}, "evaluated_checkpoint": str(s15_out)}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="SELECTED_CKPT"):
        verify_stage1_5_resume_gate(s15_out)

    # 1f) SELECTED_CKPT mismatches evaluated_checkpoint -> MUST FAIL!
    other_ckpt = s15_out / "best"
    other_ckpt.mkdir()
    (other_ckpt / "config.json").write_text("{}", encoding="utf-8")
    (other_ckpt / "model.safetensors").write_bytes(b"weights")
    (s15_out / "SELECTED_CKPT").write_text(str(other_ckpt) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="evaluated_checkpoint"):
        verify_stage1_5_resume_gate(s15_out)

    # 1g) Missing evaluated_checkpoint or blank SELECTED_CKPT or path outside s15_out -> MUST FAIL!
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps({"passed": True, "failures": [], "k16": {}, "k5": {}}),
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="evaluated_checkpoint"):
        verify_stage1_5_resume_gate(s15_out)

    outside_dir = tmp_path / "outside_ckpt"
    outside_dir.mkdir()
    (outside_dir / "config.json").write_text("{}", encoding="utf-8")
    (outside_dir / "model.safetensors").write_bytes(b"weights")
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps({"passed": True, "failures": [], "k16": {}, "k5": {}, "evaluated_checkpoint": str(outside_dir)}),
        encoding="utf-8",
    )
    (s15_out / "SELECTED_CKPT").write_text(str(outside_dir) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="points outside"):
        verify_stage1_5_resume_gate(s15_out)

    # 1h) Matching SELECTED_CKPT + config.json + model.safetensors + passed=True + empty failures -> PASSES!
    (s15_out / "stage1_5_gate.json").write_text(
        json.dumps({"passed": True, "failures": [], "k16": {}, "k5": {}, "evaluated_checkpoint": str(s15_out)}),
        encoding="utf-8",
    )
    (s15_out / "config.json").write_text("{}", encoding="utf-8")
    (s15_out / "model.safetensors").write_bytes(b"weights")
    (s15_out / "SELECTED_CKPT").write_text(str(s15_out) + "\n", encoding="utf-8")
    rep, init_dir = verify_stage1_5_resume_gate(s15_out)
    assert rep["passed"] is True and init_dir == s15_out

    # 1i) Stage 3 resume fail-closed verification (missing weights / tampered report / valid report)
    from python.train.run_semantic_k16_train import verify_stage3_resume_gate

    s3_dir = tmp_path / "wise_ft_merged"
    s3_dir.mkdir()
    (s3_dir / "STAGE3_DONE").write_text("ok\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="MISSING"):
        verify_stage3_resume_gate(s3_dir)
    (s3_dir / "wise_ft_sweep_report.json").write_text(json.dumps({"gate_passed": True}), encoding="utf-8")
    (s3_dir / "config.json").write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="incomplete"):
        verify_stage3_resume_gate(s3_dir)
    (s3_dir / "model.safetensors").write_bytes(b"weights")
    with pytest.raises(RuntimeError, match="strict integrity check"):
        verify_stage3_resume_gate(s3_dir)
    (s3_dir / "wise_ft_sweep_report.json").write_text(
        json.dumps({"gate_passed": True, "eligible_count": 2, "selected": {"eligible": True}}),
        encoding="utf-8",
    )
    w_rep, w_ok = verify_stage3_resume_gate(s3_dir)
    assert w_ok is True and w_rep["eligible_count"] == 2

    # 2) evaluate_release_decision with stage1_5_gate=None MUST BLOCK BOTH staging & production
    #    even when wise_ft, holdout, official, gguf, and pixel ALL pass!
    dec_missing_s15 = evaluate_release_decision(
        stage1_5_gate=None,
        wise_ft_gate_passed=True,
        holdout_gate={"passed": True},
        official_gate={"passed": True, "status": "PASSED"},
        gguf_gate={"passed": True, "status": "PASSED"},
        pixel_gate={"passed": True, "status": "PASSED"},
    )
    assert not dec_missing_s15["staging_upload_allowed"]
    assert not dec_missing_s15["production_release_allowed"]
    assert "stage1_5_gate_missing" in dec_missing_s15["staging_blockers"]
    assert "stage1_5_gate_missing" in dec_missing_s15["production_blockers"]

    # 2b) Non-bool truthy passed="yes" OR contradictory passed=True with non-empty failures must fail closed
    for bad_s15 in ({"passed": "yes"}, {"passed": True, "failures": ["some_failure"]}):
        dec_bad = evaluate_release_decision(
            stage1_5_gate=bad_s15,
            wise_ft_gate_passed=True,
            holdout_gate={"passed": True},
            official_gate={"passed": True, "status": "PASSED"},
            gguf_gate={"passed": True, "status": "PASSED"},
            pixel_gate={"passed": True, "status": "PASSED"},
        )
        assert not dec_bad["production_release_allowed"]
        assert "stage1_5_gate_failed" in dec_bad["production_blockers"]

    # 2c) Standalone release_gate JSON loaders handle corrupt JSON cleanly without crashing
    from python.eval.release_gate import _load_validated_stage1_5_gate_json, _load_validated_wise_ft_report_json

    corrupt_fp = tmp_path / "corrupt_gate.json"
    corrupt_fp.write_text("{bad json", encoding="utf-8")
    s15_c, err_s15_c = _load_validated_stage1_5_gate_json(corrupt_fp)
    assert err_s15_c == "corrupt_json" and s15_c is not None and s15_c["passed"] is False
    w_c, err_w_c = _load_validated_wise_ft_report_json(corrupt_fp)
    assert w_c is False and err_w_c is not None and "corrupt_json" in err_w_c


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



