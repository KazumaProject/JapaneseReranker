import json
from pathlib import Path

import pytest
import torch
from tokenizers import Tokenizer, models
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from python.train.modeling import create_optimizer
from python.train.train_stage2 import (
    Stage2Config,
    compute_stage2_loss,
    teacher_weights,
    train_stage2,
)


def tiny():
    torch.manual_seed(606)
    return LlamaForCausalLM(
        LlamaConfig(
            vocab_size=6,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            tie_word_embeddings=True,
        )
    )


def test_embedding_group_and_freeze():
    model = tiny()
    param = model.lm_head.weight
    optimizer = create_optimizer(model, lr=1e-3, embed_lr_scale=0.1)
    groups = [g for g in optimizer.param_groups for p in g["params"] if p is param]
    assert len(groups) == 1
    assert groups[0]["lr"] == pytest.approx(1e-4)
    assert groups[0]["weight_decay"] == 0
    frozen = create_optimizer(model, lr=1e-3, freeze_embeddings=True)
    assert not model.model.embed_tokens.weight.requires_grad
    assert all(p is not param for g in frozen.param_groups for p in g["params"])


def test_teacher_mask_and_entropy():
    p = torch.tensor([[0.1, 0.9, 0.0], [0.5, 0.5, 0.0], [1.0, 0.0, 0.0]])
    w = teacher_weights(
        p,
        torch.tensor([0, 0, 0]),
        torch.tensor([[True, True, False]] * 3),
        stop_on_mismatch=True,
        threshold=0.2,
        entropy_weighting=True,
    )
    assert w.tolist() == pytest.approx([0, 0.5, 1])
    args = (
        torch.zeros(2, 2, 4),
        torch.tensor([[0, 1], [0, 2]]),
        torch.ones(2, 1),
        torch.tensor([0, 0]),
        torch.tensor([0, 1]),
        torch.tensor([0]),
    )
    kwargs = {
        "teacher_scores": torch.tensor([[-10.0, 0.0]]),
        "teacher_mask": torch.tensor([True]),
        "teacher_kd_lambda": 1,
    }
    assert compute_stage2_loss(*args, **kwargs)[0] == compute_stage2_loss(*args)[0]
    assert (
        compute_stage2_loss(*args, **kwargs, stop_teacher_on_confident_mismatch=False)[0]
        > compute_stage2_loss(*args)[0]
    )


@pytest.mark.parametrize(
    "tier,lr,warmup,kd", [("xsmall", 1.5e-5, 200, 0.5), ("small", 8e-6, 250, 0.55)]
)
def test_recipe(tier, lr, warmup, kd):
    cfg = Stage2Config.from_yaml(
        Path(f"configs/train_v7_{tier}.yaml"), input_paths=[], tokenizer_dir=".", output_dir="."
    )
    assert (cfg.max_lr, cfg.warmup_steps, cfg.teacher_kd_lambda) == (lr, warmup, kd)
    assert cfg.stop_teacher_on_confident_mismatch and cfg.teacher_entropy_weighting


def test_validation_saves_first_best_and_stops(tmp_path):
    tok = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(
            models.WordLevel(
                {"<unk>": 0, "<s>": 1, "</s>": 2, "a": 3, "b": 4, "<pad>": 5}, unk_token="<unk>"
            )
        ),
        bos_token="<s>",
        unk_token="<unk>",
        pad_token="<pad>",
        eos_token="</s>",
    )
    model_dir = tmp_path / "init"
    tiny().save_pretrained(model_dir)
    tok.save_pretrained(model_dir)
    train, val = tmp_path / "train.jsonl", tmp_path / "val.jsonl"
    row = {
        "left": "",
        "right": "",
        "style": "",
        "reading": "a",
        "label": 0,
        "candidates": ["a", "b"],
        "viterbi_scores": [0, -2000],
        "teacher_scores": [-100, 0],
    }
    train.write_text(json.dumps(row) + "\n")
    val.write_text(json.dumps(row) + "\n" + json.dumps(dict(row, left="a", label=-1)) + "\n")
    fusion = tmp_path / "fusion.yaml"
    fusion.write_text("w_viterbi_empty: 100.0\n")
    out = tmp_path / "out"
    cfg = Stage2Config(
        input_paths=(train,),
        tokenizer_dir=model_dir,
        model_path_or_config=model_dir,
        output_dir=out,
        mode="prose",
        batch_size=1,
        gradient_accumulation_steps=1,
        max_steps=8,
        device="cpu",
        val_input_paths=(val,),
        eval_every_steps=1,
        early_stop_patience=2,
        fusion_config_path=fusion,
        teacher_kd_lambda=1,
    )
    result = train_stage2(cfg)
    assert result.global_step == 3 and result.best_step == 1
    assert (out / "best/model.safetensors").exists()
    assert result.validation_history[-1] == {
        "step": 3,
        "val_harm": 0,
        "val_fused_top1": 0.5,
        "val_empty_top1": 1,
    }


def test_resume_pre_v7_optimizer(tmp_path):
    from python.train.modeling import (
        TRAINING_STATE_FILENAME,
        build_cosine_scheduler,
        load_training_state,
    )

    model = tiny()
    old = torch.optim.AdamW(
        [
            {"params": [p for p in model.parameters() if p.ndim >= 2]},
            {"params": [p for p in model.parameters() if p.ndim < 2]},
        ],
        lr=0.001,
    )
    old_sched = build_cosine_scheduler(old, warmup_steps=0, total_steps=5)
    model.lm_head.weight.sum().backward()
    old.step()
    old_sched.step()
    torch.save(
        {"optimizer_state_dict": old.state_dict(), "scheduler_state_dict": old_sched.state_dict()},
        tmp_path / TRAINING_STATE_FILENAME,
    )
    optimizer = create_optimizer(model, lr=0.001, embed_lr_scale=0.1)
    scheduler = build_cosine_scheduler(optimizer, warmup_steps=0, total_steps=5)
    load_training_state(tmp_path, optimizer=optimizer, scheduler=scheduler)
    assert model.lm_head.weight in optimizer.state
    assert scheduler.base_lrs[-1] == pytest.approx(0.0001)
    assert len(scheduler.get_last_lr()) == 3
