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
