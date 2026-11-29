"""Tests for Stage 2 Listwise training, score fusion, AJIMEE-Bench, Anthy eval, and Colab notebook."""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest
import torch
from transformers import AutoModelForCausalLM

from python.data.converters import MockIMEConverter
from python.data.generate_fim import FimGenerationConfig, generate_fim_jsonl
from python.data.generate_nbest import NbestGenerationConfig, run_nbest_pipeline
from python.eval import (
    ExternalCLIScorer,
    PyTorchFimScorer,
    fuse_scores,
    rerank_candidates,
    zscore_normalize,
)
from python.eval.benchmark_ajimee import (
    SPLIT_NO_CONTEXT,
    SPLIT_OVERALL,
    SPLIT_WITH_CONTEXT,
    load_ajimee_examples,
    run_ajimee_benchmark,
)
from python.eval.benchmark_ajimee import (
    main as ajimee_main,
)
from python.eval.benchmark_anthy import (
    MODE_BIDIRECTIONAL,
    MODE_LEFT_ONLY,
    load_anthy_examples,
    run_anthy_benchmark,
)
from python.eval.benchmark_anthy import (
    main as anthy_main,
)
from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    TokenizerConfig,
    load_tokenizer,
    train_and_save_tokenizer,
)
from python.train.modeling import DEFAULT_MODEL_CONFIG_PATH, build_model_from_config
from python.train.train_stage1_fim import Stage1FimConfig, train_stage1_fim
from python.train.train_stage2 import (
    DEFAULT_STAGE2_CONFIG_PATH,
    PAD_SCORE_MASK,
    Stage2Config,
    Stage2ListwiseCollator,
    Stage2ListwiseDataset,
    compute_stage2_loss,
    train_stage2,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "run_colab_train.ipynb"

TINY_MODEL_OVERRIDES = {
    "num_hidden_layers": 2,
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
}


@pytest.fixture(scope="module")
def stage2_assets(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("stage2_assets")
    tok_dir = base / "tokenizer"
    tok_cfg = replace(
        TokenizerConfig.from_yaml(DEFAULT_CONFIG_PATH),
        vocab_size=1000,
        hard_vocab_limit=False,
    )
    train_and_save_tokenizer(SAMPLE_CORPUS, tok_dir, config=tok_cfg)

    fim_jsonl = base / "stage1_fim.jsonl"
    generate_fim_jsonl(
        SAMPLE_CORPUS,
        fim_jsonl,
        config=FimGenerationConfig(samples_per_sentence=4, seed=42),
    )

    nbest_jsonl = base / "stage2_nbest.jsonl"
    run_nbest_pipeline(
        fim_jsonl_path=fim_jsonl,
        work_dir=base / "nbest_work",
        output_path=nbest_jsonl,
        converter=MockIMEConverter(),
        config=NbestGenerationConfig(top_k=10, enforce_ratio=True, seed=42),
    )

    stage1_fim_dir = base / "stage1_fim_ckpt"
    train_stage1_fim(
        Stage1FimConfig(
            input_paths=(fim_jsonl,),
            tokenizer_dir=tok_dir,
            output_dir=stage1_fim_dir,
            model_path_or_config=DEFAULT_MODEL_CONFIG_PATH,
            seq_len=128,
            batch_size=8,
            max_lr=3e-3,
            warmup_steps=1,
            max_steps=4,
            seed=42,
            model_overrides=TINY_MODEL_OVERRIDES,
        )
    )

    stage2_dir = base / "stage2_ckpt"
    train_stage2(
        Stage2Config(
            input_paths=(nbest_jsonl,),
            tokenizer_dir=tok_dir,
            output_dir=stage2_dir,
            model_path_or_config=stage1_fim_dir,
            seq_len=128,
            batch_size=4,
            gradient_accumulation_steps=1,
            max_lr=5e-3,
            warmup_steps=2,
            max_steps=10,
            seed=42,
        )
    )

    return {
        "tokenizer_dir": tok_dir,
        "nbest_jsonl": nbest_jsonl,
        "stage1_fim_dir": stage1_fim_dir,
        "stage2_dir": stage2_dir,
    }


def test_stage2_yaml_config_matches_plan_spec(tmp_path: Path) -> None:
    cfg = Stage2Config.from_yaml(
        DEFAULT_STAGE2_CONFIG_PATH,
        input_paths=[tmp_path / "in.jsonl"],
        tokenizer_dir=tmp_path / "tok",
        output_dir=tmp_path / "out",
    )
    assert cfg.seq_len == 192
    assert cfg.length_penalty_alpha == pytest.approx(0.7)
    assert cfg.temperature_tau == pytest.approx(1.0)
    assert cfg.lm_loss_lambda == pytest.approx(0.1)


def test_stage2_variable_candidate_masking_and_loss_math(
    stage2_assets: dict[str, Path],
) -> None:
    tokenizer = load_tokenizer(stage2_assets["tokenizer_dir"])
    # Two samples with different candidate counts: K_0 = 2, K_1 = 4
    records = [
        {
            "left": "東京駅の近くで",
            "right": "を食べた。",
            "reading": "らーめん",
            "candidates": ["らーめん", "ラーメン"],
            "label": 1,
        },
        {
            "left": "昨日は",
            "right": "を渡って学校へ行った。",
            "reading": "はし",
            "candidates": ["箸", "橋", "端", "はし"],
            "label": 1,
        },
    ]
    dataset = Stage2ListwiseDataset(records=records, tokenizer=tokenizer, seq_len=128)
    collator = Stage2ListwiseCollator(tokenizer=tokenizer, seq_len=128)
    batch = collator([dataset[0], dataset[1]])

    assert batch["input_ids"].shape[0] == 6  # 2 + 4 flattened candidates
    assert batch["labels"].tolist() == [1, 1]

    model = build_model_from_config(
        DEFAULT_MODEL_CONFIG_PATH,
        tokenizer=tokenizer,
        overrides=TINY_MODEL_OVERRIDES,
    )
    model.eval()
    with torch.no_grad():
        logits = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
        ).logits
        total_loss, listwise_loss, lm_loss, score_matrix = compute_stage2_loss(
            logits=logits,
            input_ids=batch["input_ids"],
            cand_mask=batch["cand_mask"],
            sample_indices=batch["sample_indices"],
            cand_indices=batch["cand_indices"],
            labels=batch["labels"],
            alpha=0.7,
            tau=1.0,
            lm_lambda=0.1,
        )

    assert score_matrix.shape == (2, 4)
    # Padded slots for sample 0 (indices 2 and 3) must be masked with -1e9
    assert score_matrix[0, 2].item() == pytest.approx(PAD_SCORE_MASK)
    assert score_matrix[0, 3].item() == pytest.approx(PAD_SCORE_MASK)
    assert torch.isfinite(score_matrix[0, :2]).all()
    assert torch.isfinite(score_matrix[1, :4]).all()

    probs = torch.softmax(score_matrix, dim=-1)
    assert probs[0, 2].item() == pytest.approx(0.0, abs=1e-9)
    assert probs[0, 3].item() == pytest.approx(0.0, abs=1e-9)
    assert torch.allclose(total_loss, listwise_loss + 0.1 * lm_loss, atol=1e-6)


def test_stage2_training_loss_decreases_and_hf_reload(
    stage2_assets: dict[str, Path],
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "stage2_run"
    result = train_stage2(
        Stage2Config(
            input_paths=(stage2_assets["nbest_jsonl"],),
            tokenizer_dir=stage2_assets["tokenizer_dir"],
            output_dir=out_dir,
            model_path_or_config=stage2_assets["stage1_fim_dir"],
            seq_len=128,
            batch_size=16,
            gradient_accumulation_steps=1,
            max_lr=2e-3,
            warmup_steps=2,
            max_steps=15,
            seed=42,
        )
    )

    assert result.global_step == 15
    assert len(result.loss_history) == 15
    assert len(result.listwise_loss_history) == 15
    assert len(result.lm_loss_history) == 15
    assert result.final_loss < result.initial_loss
    assert (out_dir / "config.json").is_file()
    assert (out_dir / "tokenizer.model").is_file()

    reloaded = AutoModelForCausalLM.from_pretrained(str(out_dir))
    assert reloaded.config.vocab_size == len(load_tokenizer(out_dir))


def test_pytorch_scorer_kv_cache_matches_batched_full_and_score_fusion(
    stage2_assets: dict[str, Path],
) -> None:
    scorer = PyTorchFimScorer.from_pretrained(
        stage2_assets["stage2_dir"],
        alpha=0.7,
        seq_len=128,
    )
    left = "昨日は"
    right = "を渡って学校へ行った。"
    reading = "はし"
    candidates = ["箸", "橋", "端", "はし"]

    kv_scores = scorer.score_candidates(left, right, reading, candidates)
    prefix_ids, cand_id_lists = scorer._prepare_prefix_and_candidates(
        left, right, reading, candidates
    )
    with torch.inference_mode():
        full_scores = scorer._score_batched_full(prefix_ids, cand_id_lists)

    assert len(kv_scores) == len(candidates)
    for a, b in zip(kv_scores, full_scores, strict=True):
        assert a == pytest.approx(b, abs=1e-4)

    # Z-score normalization & linear fusion checks
    assert zscore_normalize([5.0, 5.0, 5.0]) == [0.0, 0.0, 0.0]
    assert zscore_normalize([3.14]) == [0.0]
    z = zscore_normalize([1.0, 2.0, 3.0])
    assert sum(z) == pytest.approx(0.0, abs=1e-7)

    fused = fuse_scores([1.0, 3.0], [10.0, 0.0], w1=0.7, w2=0.3)
    # Candidate 1 has higher neural (+1 * 0.7) and lower viterbi (-1 * 0.3) -> +0.4 > -0.4
    assert fused[1] > fused[0]
    ranked = rerank_candidates(["A", "B"], [1.0, 3.0], [10.0, 0.0], w1=0.7, w2=0.3)
    assert ranked[0][0] == "B"


def _write_stub_cli_scorer(path: Path) -> Path:
    """Create a deterministic JSONL CLI scorer stub mimicking Phase 6 C++ main_cli."""
    path.write_text(
        """
import json, sys

for raw in sys.stdin:
    line = raw.strip()
    if not line:
        continue
    req = json.loads(line)
    left = req.get("left", "")
    right = req.get("right", "")
    cands = req.get("candidates", [])
    scores = []
    for cand in cands:
        s = -2.0
        if "渡" in right and cand == "橋":
            s = -0.1
        elif "ご飯" in right and cand == "箸":
            s = -0.1
        elif "昨日" in left and cand == "橋":
            s = -0.2
        elif "工場" in left and cand == "機械":
            s = -0.2
        elif "ラーメン" == cand:
            s = -0.3
        scores.append(s)
    sys.stdout.write(json.dumps({"scores": scores, "latency_ms": 1.25}) + "\\n")
    sys.stdout.flush()
""",
        encoding="utf-8",
    )
    return path


def test_benchmark_ajimee_pytorch_and_external_cli(
    stage2_assets: dict[str, Path],
    tmp_path: Path,
) -> None:
    ajimee_file = tmp_path / "ajimee_dummy.jsonl"
    items = [
        {
            "id": "aj-1",
            "left": "昨日は",
            "reading": "はし",
            "acceptable_answers": ["橋", "はし"],
            "candidates": ["箸", "橋", "端", "はし"],
            "has_context": True,
        },
        {
            "id": "aj-2",
            "left": "工場の",
            "reading": "きかい",
            "acceptable_answers": ["機械"],
            "candidates": ["機械", "機会", "奇怪"],
            "has_context": True,
        },
        {
            "id": "aj-3",
            "left": "",
            "reading": "らーめん",
            "acceptable_answers": ["ラーメン"],
            "candidates": ["らーめん", "ラーメン"],
            "has_context": False,
        },
        {
            "id": "aj-4",
            "left": "",
            "reading": "かがく",
            "acceptable_answers": ["科学"],
            "candidates": ["科学", "化学", "価格"],
            "has_context": False,
        },
    ]
    ajimee_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )

    examples = load_ajimee_examples(ajimee_file)
    assert len(examples) == 4

    # 1. PyTorchFimScorer from Stage 2 checkpoint
    with PyTorchFimScorer.from_pretrained(stage2_assets["stage2_dir"]) as scorer:
        pt_report = run_ajimee_benchmark(examples, scorer=scorer)

    split_names = [m.group_name for m in pt_report.metrics]
    assert split_names == [SPLIT_WITH_CONTEXT, SPLIT_NO_CONTEXT, SPLIT_OVERALL]
    assert "| Baseline Acc@1 | Oracle Acc@K | Reranked Acc@1 |" in pt_report.markdown_table
    assert "MRR@5" in pt_report.markdown_table
    assert "Win / Loss / Tie" in pt_report.win_loss_log

    # 2. ExternalCLIScorer via CLI --scorer-cmd (verifies Phase 6 interface + Win logging)
    stub = _write_stub_cli_scorer(tmp_path / "stub_scorer.py")
    out_md = tmp_path / "ajimee.md"
    out_log = tmp_path / "ajimee.log"
    ajimee_main(
        [
            "--data",
            str(ajimee_file),
            "--scorer-cmd",
            f"{sys.executable} {stub}",
            "--output-markdown",
            str(out_md),
            "--output-log",
            str(out_log),
        ]
    )
    md_text = out_md.read_text(encoding="utf-8")
    log_text = out_log.read_text(encoding="utf-8")
    assert SPLIT_WITH_CONTEXT in md_text
    assert SPLIT_NO_CONTEXT in md_text
    assert SPLIT_OVERALL in md_text
    assert "[WIN]" in log_text


def test_benchmark_anthy_bidirectional_vs_left_only(
    stage2_assets: dict[str, Path],
    tmp_path: Path,
) -> None:
    anthy_file = tmp_path / "anthy_dummy.jsonl"
    items = [
        {
            "id": "an-1",
            "left": "私は",
            "right": "を渡って帰った。",
            "reading": "はし",
            "target": "橋",
            "candidates": ["箸", "橋", "端", "はし"],
        },
        {
            "id": "an-2",
            "left": "私は",
            "right": "でご飯を食べた。",
            "reading": "はし",
            "target": "箸",
            "candidates": ["橋", "箸", "端", "はし"],
        },
    ]
    anthy_file.write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )

    examples = load_anthy_examples(anthy_file)
    assert len(examples) == 2

    # 1. PyTorchFimScorer check
    with PyTorchFimScorer.from_pretrained(stage2_assets["stage2_dir"]) as scorer:
        pt_report = run_anthy_benchmark(examples, scorer=scorer)
    assert [m.group_name for m in pt_report.metrics] == [MODE_BIDIRECTIONAL, MODE_LEFT_ONLY]
    assert MODE_BIDIRECTIONAL in pt_report.markdown_table
    assert MODE_LEFT_ONLY in pt_report.markdown_table

    # 2. ExternalCLIScorer check via CLI: right context flips both examples to 100% accuracy!
    stub = _write_stub_cli_scorer(tmp_path / "stub_scorer_anthy.py")
    out_md = tmp_path / "anthy.md"
    out_log = tmp_path / "anthy.log"
    anthy_main(
        [
            "--data",
            str(anthy_file),
            "--scorer-cmd",
            f"{sys.executable} {stub}",
            "--output-markdown",
            str(out_md),
            "--output-log",
            str(out_log),
        ]
    )
    with ExternalCLIScorer([sys.executable, str(stub)]) as ext_scorer:
        cli_report = run_anthy_benchmark(examples, scorer=ext_scorer)
    bi_metrics, left_metrics = cli_report.metrics
    assert bi_metrics.reranked_acc1 == pytest.approx(1.0)
    assert bi_metrics.reranked_acc1 > left_metrics.reranked_acc1
    assert "[RIGHT_CTX_WIN]" in out_log.read_text(encoding="utf-8")
    assert MODE_BIDIRECTIONAL in out_md.read_text(encoding="utf-8")


def test_colab_launcher_notebook_is_valid_nbformat() -> None:
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb["cells"], list) and len(nb["cells"]) >= 5
    full_source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "train_stage1_lm" in full_source
    assert "train_stage1_fim" in full_source
    assert "train_stage2" in full_source
    assert "--resume-from-checkpoint" in full_source
