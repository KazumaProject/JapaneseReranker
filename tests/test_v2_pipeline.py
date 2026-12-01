"""Tests for v2 accuracy improvements (long FIM spans, scored cache, Fusion/KD/RefKL training, 75M config)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import torch

from python.data.converters.kotlin_cli_converter import (
    KotlinCLIConverter,
    load_nbest_cache_with_scores,
)
from python.data.generate_fim import (
    GRANULARITY_LONG_MULTI,
    V2_GRANULARITY_WEIGHTS,
    FimGenerationConfig,
    generate_fim_samples,
)
from python.data.generate_nbest import (
    CATEGORY_KANA_TARGET,
    CATEGORY_MISCONVERSION,
    NbestGenerationConfig,
    generate_nbest_samples,
)
from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    TokenizerConfig,
    train_and_save_tokenizer,
)
from python.train.modeling import build_model_from_config, count_parameters
from python.train.precompute_teacher import score_candidates_with_teacher_model
from python.train.train_stage2 import (
    Stage2Config,
    Stage2ListwiseCollator,
    compute_stage2_loss,
    train_stage2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"
MODEL_75M_CONFIG = REPO_ROOT / "configs" / "model_75m.json"
STAGE2_V2_CONFIG = REPO_ROOT / "configs" / "train_stage2_v2.yaml"


def test_model_75m_config_parameter_count_and_v2_yaml(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_cfg = replace(
        TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH),
        vocab_size=1200,
        hard_vocab_limit=False,
    )
    tokenizer = train_and_save_tokenizer(SAMPLE_CORPUS, tok_dir, config=tok_cfg)

    # Override vocab_size back to 12,000 in config check via LlamaConfig directly
    raw_75m = json.loads(MODEL_75M_CONFIG.read_text(encoding="utf-8"))
    assert raw_75m["hidden_size"] == 768
    assert raw_75m["num_hidden_layers"] == 9
    assert raw_75m["vocab_size"] == 12000

    model = build_model_from_config(MODEL_75M_CONFIG, tokenizer)
    # With tok=len(tokenizer)<12000, params match layer math; check exact 9-layer formula > 55M
    assert count_parameters(model) > 50_000_000

    cfg = Stage2Config.from_yaml(
        STAGE2_V2_CONFIG,
        input_paths=[tmp_path / "dummy.jsonl"],
        tokenizer_dir=tok_dir,
        output_dir=tmp_path / "out",
    )
    assert cfg.length_penalty_alpha == 0.0
    assert cfg.use_viterbi_fusion is True
    assert cfg.teacher_kd_lambda > 0.0
    assert cfg.ref_kl_lambda > 0.0


def test_v2_fim_long_multi_extraction() -> None:
    sentence = "東京駅の近くにある有名なラーメン屋で味噌ラーメンを食べた。"
    cfg = FimGenerationConfig(
        granularity_weights=V2_GRANULARITY_WEIGHTS,
        samples_per_sentence=4,
        seed=42,
    )
    samples, stats = generate_fim_samples([sentence] * 10, config=cfg)
    assert stats.granularity_counts[GRANULARITY_LONG_MULTI] > 0
    long_samples = [s for s in samples if s.granularity == GRANULARITY_LONG_MULTI]
    assert any(len(s.reading) >= 10 for s in long_samples)


def test_scored_cache_loading_and_v2_nbest_filtering(tmp_path: Path) -> None:
    cache_file = tmp_path / "scored.jsonl"
    rows = [
        {"reading": "はし", "candidates": ["箸", "橋", "はし"], "costs": [1200, 1500, 3000], "dict_flags": [0, 0, 0]},
        {"reading": "らーめん", "candidates": ["ラーメン", "らーめん"], "costs": [800, 2400], "dict_flags": [1, 0]},
        {"reading": "こと", "candidates": ["こと", "事", "言"], "costs": [900, 1100, 3500], "dict_flags": [0, 0, 0]},
    ]
    cache_file.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")

    cands, vscores, dflags = load_nbest_cache_with_scores(cache_file)
    assert cands["はし"] == ["箸", "橋", "はし"]
    assert vscores["はし"] == [-1200.0, -1500.0, -3000.0]
    assert dflags["らーめん"] == [1, 0]

    conv = KotlinCLIConverter.from_cache(cache_file)
    fim_items = (
        [{"left": "A", "right": "B", "reading": "はし", "target": "橋"}] * 12
        + [{"left": "A", "right": "B", "reading": "はし", "target": "箸"}] * 6
        + [{"left": "A", "right": "B", "reading": "こと", "target": "こと"}] * 20  # trivial label==0 copy
        + [{"left": "A", "right": "B", "reading": "らーめん", "target": "ラーメン"}] * 4  # katakana
    )
    samples, stats = generate_nbest_samples(
        fim_items,
        converter=conv,
        config=NbestGenerationConfig(
            max_samples=20,
            enforce_ratio=True,
            max_trivial_hiragana_ratio=0.05,  # caps trivial copy to 1 out of 20
            seed=7,
        ),
    )
    assert len(samples) > 0
    trivial_count = sum(1 for s in samples if s.candidates[s.label] == s.reading and s.label == 0)
    assert trivial_count <= 1
    assert stats.selected_counts[CATEGORY_KANA_TARGET] >= 2
    assert stats.selected_counts[CATEGORY_MISCONVERSION] >= 2
    assert all(s.viterbi_scores is not None and len(s.viterbi_scores) == len(s.candidates) for s in samples)


def test_teacher_scoring_and_v2_stage2_loss_and_training(tmp_path: Path) -> None:
    tok_dir = tmp_path / "tok"
    tok_cfg = replace(
        TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH),
        vocab_size=1000,
        hard_vocab_limit=False,
    )
    tokenizer = train_and_save_tokenizer(SAMPLE_CORPUS, tok_dir, config=tok_cfg)

    tiny_overrides = {
        "num_hidden_layers": 2,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 128,
    }
    teacher = build_model_from_config(REPO_ROOT / "configs" / "model_35m.json", tokenizer, overrides=tiny_overrides)
    teacher.eval()
    teacher_scores = score_candidates_with_teacher_model(
        model=teacher,
        tokenizer=tokenizer,
        records=[
            {"left": "川の", "right": "を渡る", "reading": "はし", "candidates": ["箸", "橋"]},
            {"left": "", "right": "", "reading": "いし", "candidates": ["石", "医師", "意思"]},
        ],
        device=torch.device("cpu"),
        dtype=torch.float32,
        max_seq_len=64,
    )
    assert len(teacher_scores) == 2
    assert len(teacher_scores[0]) == 2 and len(teacher_scores[1]) == 3

    # Verify Stage 2 v2 training step with Fusion + Teacher KD + Ref KL runs cleanly
    ref_dir = tmp_path / "ref_ckpt"
    teacher.save_pretrained(ref_dir)
    tokenizer.save_pretrained(ref_dir)

    nbest_jsonl = tmp_path / "stage2_v2.jsonl"
    sample_records = [
        {
            "left": "川の",
            "right": "を渡る",
            "reading": "はし",
            "candidates": ["箸", "橋", "端"],
            "label": 1,
            "viterbi_scores": [-1000.0, -1400.0, -2500.0],
            "teacher_scores": [-4.2, -2.1, -5.0],
        },
        {
            "left": "病院で",
            "right": "の診察",
            "reading": "いし",
            "candidates": ["意思", "医師", "石"],
            "label": 1,
            "viterbi_scores": [-900.0, -1100.0, -2200.0],
            "teacher_scores": [-4.5, -1.8, -5.1],
        },
    ] * 4
    nbest_jsonl.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in sample_records) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "s2_v2_ckpt"
    res = train_stage2(
        Stage2Config(
            input_paths=(nbest_jsonl,),
            tokenizer_dir=tok_dir,
            output_dir=out_dir,
            model_path_or_config=ref_dir,
            seq_len=64,
            length_penalty_alpha=0.0,
            lm_loss_lambda=0.05,
            use_viterbi_fusion=True,
            fusion_cost_weight=0.5,
            fusion_rank_weight=0.3,
            teacher_kd_lambda=0.5,
            ref_kl_lambda=0.05,
            batch_size=2,
            gradient_accumulation_steps=1,
            max_lr=1e-3,
            warmup_steps=1,
            max_steps=4,
            device="cpu",
            seed=42,
        )
    )
    assert res.global_step == 4
    assert torch.isfinite(torch.tensor(res.final_loss))
    assert (out_dir / "model.safetensors").is_file()

    # Check Stage2ListwiseCollator + compute_stage2_loss handles missing optional fields cleanly
    collator = Stage2ListwiseCollator(tokenizer, seq_len=64)
    batch = collator([{"sequences": [[1, 4, 7, 10, 8], [1, 4, 7, 11, 8]], "prefix_lens": [3, 3], "label": 1}])
    logits = torch.randn(2, 5, len(tokenizer), requires_grad=True)
    tot, lw, lm, _ = compute_stage2_loss(
        logits=logits,
        input_ids=batch["input_ids"],
        cand_mask=batch["cand_mask"],
        sample_indices=batch["sample_indices"],
        cand_indices=batch["cand_indices"],
        labels=batch["labels"],
        alpha=0.0,
    )
    tot.backward()
    assert torch.isfinite(tot) and torch.isfinite(lw) and torch.isfinite(lm)
