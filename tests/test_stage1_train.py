"""Tests for model_35m config, <MID> masking collator, and Stage 1 LM -> FIM training."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, LlamaConfig

from python.data.generate_fim import FimGenerationConfig, generate_fim_jsonl
from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    TokenizerConfig,
    load_tokenizer,
    train_and_save_tokenizer,
)
from python.train.modeling import (
    DEFAULT_MODEL_CONFIG_PATH,
    build_model_from_config,
    count_parameters,
)
from python.train.train_stage1_fim import (
    IGNORE_INDEX,
    FimDataCollator,
    FimDataset,
    Stage1FimConfig,
    train_stage1_fim,
)
from python.train.train_stage1_lm import (
    PackedCausalLMDataset,
    Stage1LMConfig,
    train_stage1_lm,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"

TINY_MODEL_OVERRIDES = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
}


@pytest.fixture(scope="module")
def stage1_assets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base_dir = tmp_path_factory.mktemp("stage1_assets")
    tok_dir = base_dir / "tokenizer"
    tok_cfg = replace(
        TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH),
        vocab_size=1000,
        hard_vocab_limit=False,
    )
    train_and_save_tokenizer(SAMPLE_CORPUS, tok_dir, config=tok_cfg)

    fim_jsonl = base_dir / "stage1_fim.jsonl"
    generate_fim_jsonl(
        SAMPLE_CORPUS,
        fim_jsonl,
        config=FimGenerationConfig(samples_per_sentence=2, seed=42),
    )
    return {"tokenizer_dir": tok_dir, "fim_jsonl": fim_jsonl}


def test_model_35m_config_spec_and_tokenizer_sync(stage1_assets: dict[str, Path]) -> None:
    raw = json.loads(DEFAULT_MODEL_CONFIG_PATH.read_text(encoding="utf-8"))
    assert raw["architectures"] == ["LlamaForCausalLM"]
    assert raw["num_hidden_layers"] == 6
    assert raw["hidden_size"] == 512
    assert raw["num_attention_heads"] == 8
    assert raw["num_key_value_heads"] == 2
    assert raw["intermediate_size"] == 1376
    assert raw["vocab_size"] == 12000
    assert raw["max_position_embeddings"] == 512

    # Verify full 35M config loads cleanly with transformers LlamaConfig
    full_cfg = LlamaConfig.from_json_file(str(DEFAULT_MODEL_CONFIG_PATH))
    assert full_cfg.num_hidden_layers == 6
    assert full_cfg.num_key_value_heads == 2

    # Verify build_model_from_config syncs vocab_size & special IDs with actual tokenizer
    tokenizer = load_tokenizer(stage1_assets["tokenizer_dir"])
    model = build_model_from_config(
        DEFAULT_MODEL_CONFIG_PATH,
        tokenizer=tokenizer,
        overrides=TINY_MODEL_OVERRIDES,
    )
    assert model.config.vocab_size == len(tokenizer)
    assert model.config.bos_token_id == tokenizer.bos_token_id
    assert model.config.eos_token_id == tokenizer.eos_token_id
    assert model.config.pad_token_id == tokenizer.pad_token_id
    assert model.get_input_embeddings().num_embeddings == len(tokenizer)
    assert count_parameters(model) > 0


def test_fim_collator_masks_mid_and_prefix_with_minus_100(
    stage1_assets: dict[str, Path],
) -> None:
    tokenizer = load_tokenizer(stage1_assets["tokenizer_dir"])
    mid_id = tokenizer.convert_tokens_to_ids("<MID>")
    end_id = tokenizer.convert_tokens_to_ids("<END>")

    records = [
        {"left": "昨日", "right": "へ行った", "reading": "はし", "target": "橋"},
        {"left": "東京駅の近くで", "right": "を食べた。", "reading": "らーめん", "target": "ラーメン"},
    ]
    dataset = FimDataset(records=records, tokenizer=tokenizer, seq_len=192)
    collator = FimDataCollator(tokenizer=tokenizer, seq_len=192)
    batch = collator([dataset[0], dataset[1]])

    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]

    assert input_ids.shape == attention_mask.shape == labels.shape
    assert input_ids.shape[0] == 2

    for i, rec in enumerate(records):
        valid_len = int(attention_mask[i].sum().item())
        seq_ids = input_ids[i, :valid_len].tolist()
        seq_labels = labels[i, :valid_len].tolist()

        mid_idx = seq_ids.index(mid_id)

        # Every token up to and including <MID> must be masked with -100.
        assert all(lbl == IGNORE_INDEX for lbl in seq_labels[: mid_idx + 1])

        # Every token after <MID> (i.e. {target}<END>) must be unmasked and match input_ids.
        unmasked_labels = seq_labels[mid_idx + 1 :]
        assert len(unmasked_labels) >= 2
        assert unmasked_labels == seq_ids[mid_idx + 1 :]
        assert unmasked_labels[-1] == end_id
        assert tokenizer.decode(unmasked_labels, skip_special_tokens=False) == f"{rec['target']}<END>"

        # Every padded position must be -100 with attention_mask == 0.
        if valid_len < input_ids.shape[1]:
            pad_labels = labels[i, valid_len:].tolist()
            pad_mask = attention_mask[i, valid_len:].tolist()
            assert all(lbl == IGNORE_INDEX for lbl in pad_labels)
            assert all(m == 0 for m in pad_mask)

    # Verify LlamaForCausalLM loss matches manual CE strictly on shifted {target}<END> tokens.
    model = build_model_from_config(
        DEFAULT_MODEL_CONFIG_PATH,
        tokenizer=tokenizer,
        overrides=TINY_MODEL_OVERRIDES,
    )
    model.eval()
    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
        shift_logits = outputs.logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()
        manual_loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=IGNORE_INDEX,
        )
    assert torch.allclose(outputs.loss, manual_loss, atol=1e-5)


def test_fim_dataset_preserves_mid_and_target_when_truncating(
    stage1_assets: dict[str, Path],
) -> None:
    tokenizer = load_tokenizer(stage1_assets["tokenizer_dir"])
    mid_id = tokenizer.convert_tokens_to_ids("<MID>")
    long_rec = {
        "left": "昨日は橋を渡って学校へ行った。" * 8,
        "right": "明日は箸を使ってご飯を食べる。",
        "reading": "はし",
        "target": "橋",
    }
    dataset = FimDataset(records=[long_rec], tokenizer=tokenizer, seq_len=48)
    ids = dataset[0]["input_ids"]
    assert len(ids) <= 48
    assert mid_id in ids
    mid_idx = ids.index(mid_id)
    assert tokenizer.decode(ids[mid_idx + 1 :], skip_special_tokens=False) == "橋<END>"


def test_packed_causal_lm_dataset_blocks(stage1_assets: dict[str, Path]) -> None:
    tokenizer = load_tokenizer(stage1_assets["tokenizer_dir"])
    lines = [
        line.strip()
        for line in SAMPLE_CORPUS.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    ds = PackedCausalLMDataset(texts=lines, tokenizer=tokenizer, seq_len=64)
    assert len(ds) >= 5
    item = ds[0]
    assert item["input_ids"].shape == (64,)
    assert item["attention_mask"].shape == (64,)
    assert item["labels"].shape == (64,)


def test_stage1_lm_and_fim_10_steps_loss_decreases_and_hf_reload(
    stage1_assets: dict[str, Path],
    tmp_path: Path,
) -> None:
    lm_out = tmp_path / "stage1_lm"
    lm_result = train_stage1_lm(
        Stage1LMConfig(
            input_paths=(SAMPLE_CORPUS,),
            tokenizer_dir=stage1_assets["tokenizer_dir"],
            output_dir=lm_out,
            model_config_path=DEFAULT_MODEL_CONFIG_PATH,
            seq_len=64,
            batch_size=4,
            gradient_accumulation_steps=1,
            max_lr=5e-3,
            warmup_steps=2,
            max_steps=10,
            seed=42,
            model_overrides=TINY_MODEL_OVERRIDES,
        )
    )

    assert lm_result.global_step == 10
    assert len(lm_result.loss_history) == 10
    assert lm_result.final_loss < lm_result.initial_loss
    assert (lm_out / "config.json").is_file()
    assert (lm_out / "tokenizer.json").is_file()
    assert (lm_out / "tokenizer.model").is_file()

    # Reload Step 1-A checkpoint with standard HuggingFace Auto* APIs
    reloaded_lm = AutoModelForCausalLM.from_pretrained(str(lm_out))
    reloaded_tok = AutoTokenizer.from_pretrained(str(lm_out))
    assert reloaded_lm.config.vocab_size == len(reloaded_tok)

    # Run Step 1-B FIM continual pretraining initialized from Step 1-A checkpoint
    fim_out = tmp_path / "stage1_fim"
    fim_result = train_stage1_fim(
        Stage1FimConfig(
            input_paths=(stage1_assets["fim_jsonl"],),
            tokenizer_dir=stage1_assets["tokenizer_dir"],
            output_dir=fim_out,
            model_path_or_config=lm_out,
            seq_len=128,
            batch_size=8,
            gradient_accumulation_steps=1,
            max_lr=5e-3,
            warmup_steps=2,
            max_steps=10,
            seed=42,
        )
    )

    assert fim_result.global_step == 10
    assert len(fim_result.loss_history) == 10
    assert fim_result.final_loss < fim_result.initial_loss
    assert (fim_out / "config.json").is_file()
    assert (fim_out / "tokenizer.model").is_file()

    # Reload Step 1-B checkpoint and verify forward pass on DoD FIM prompt
    reloaded_fim = AutoModelForCausalLM.from_pretrained(str(fim_out))
    reloaded_fim_tok = AutoTokenizer.from_pretrained(str(fim_out))
    reloaded_fim.eval()
    sample = "<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END>"
    encoded = reloaded_fim_tok(sample, return_tensors="pt")
    with torch.no_grad():
        logits = reloaded_fim(**encoded).logits
    assert logits.shape == (1, encoded["input_ids"].shape[1], len(reloaded_fim_tok))
    assert torch.isfinite(logits).all()


def test_stage1_checkpoint_resume(
    stage1_assets: dict[str, Path],
    tmp_path: Path,
) -> None:
    run_dir = tmp_path / "resume_run"
    first = train_stage1_fim(
        Stage1FimConfig(
            input_paths=(stage1_assets["fim_jsonl"],),
            tokenizer_dir=stage1_assets["tokenizer_dir"],
            output_dir=run_dir,
            model_path_or_config=DEFAULT_MODEL_CONFIG_PATH,
            seq_len=128,
            batch_size=8,
            max_lr=3e-3,
            warmup_steps=2,
            max_steps=5,
            save_every_steps=5,
            seed=42,
            model_overrides=TINY_MODEL_OVERRIDES,
        )
    )
    ckpt_5 = run_dir / "checkpoint-5"
    assert first.global_step == 5
    assert ckpt_5.is_dir()

    resumed_dir = tmp_path / "resumed_out"
    second = train_stage1_fim(
        Stage1FimConfig(
            input_paths=(stage1_assets["fim_jsonl"],),
            tokenizer_dir=stage1_assets["tokenizer_dir"],
            output_dir=resumed_dir,
            model_path_or_config=DEFAULT_MODEL_CONFIG_PATH,
            seq_len=128,
            batch_size=8,
            max_lr=3e-3,
            warmup_steps=2,
            max_steps=10,
            resume_from_checkpoint=ckpt_5,
            seed=42,
        )
    )
    assert second.global_step == 10
    assert len(second.loss_history) == 10
    assert second.final_loss < second.initial_loss
