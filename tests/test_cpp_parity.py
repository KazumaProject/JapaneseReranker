"""Integration tests verifying C++ llama.cpp FimReranker parity with PyTorch and AJIMEE eval."""

from __future__ import annotations

import json
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from python.data.converters import MockIMEConverter
from python.data.generate_fim import FimGenerationConfig, generate_fim_jsonl
from python.data.generate_nbest import NbestGenerationConfig, run_nbest_pipeline
from python.eval import ExternalCLIScorer, PyTorchFimScorer, rerank_candidates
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
from python.export import export_hf_to_gguf, find_llama_cpp_paths
from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    TokenizerConfig,
    train_and_save_tokenizer,
)
from python.train.modeling import DEFAULT_MODEL_CONFIG_PATH
from python.train.train_stage1_fim import Stage1FimConfig, train_stage1_fim
from python.train.train_stage2 import Stage2Config, train_stage2

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"
CPP_BUILD_DIR = REPO_ROOT / "cpp" / "build"
CPP_CLI_BIN = CPP_BUILD_DIR / "ime_reranker_cli"
CPP_TEST_BIN = CPP_BUILD_DIR / "test_reranker"
CPP_BENCH_BIN = CPP_BUILD_DIR / "bench_reranker"

_LLAMA_PATHS = find_llama_cpp_paths()
_CPP_READY = _LLAMA_PATHS.is_ready and CPP_CLI_BIN.is_file() and CPP_TEST_BIN.is_file()

requires_cpp_engine = pytest.mark.skipif(
    not _CPP_READY,
    reason=(
        "C++ reranker binaries not built. Build with "
        "`cmake -S cpp -B cpp/build -G Ninja && cmake --build cpp/build`."
    ),
)

TINY_PARITY_OVERRIDES = {
    "num_hidden_layers": 2,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
}


@pytest.fixture(scope="module")
def parity_artifacts(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    base = tmp_path_factory.mktemp("cpp_parity")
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

    s1_dir = base / "stage1_fim"
    train_stage1_fim(
        Stage1FimConfig(
            input_paths=(fim_jsonl,),
            tokenizer_dir=tok_dir,
            output_dir=s1_dir,
            model_path_or_config=DEFAULT_MODEL_CONFIG_PATH,
            seq_len=128,
            batch_size=8,
            max_lr=3e-3,
            warmup_steps=1,
            max_steps=4,
            seed=42,
            model_overrides=TINY_PARITY_OVERRIDES,
        )
    )

    s2_dir = base / "stage2_model"
    train_stage2(
        Stage2Config(
            input_paths=(nbest_jsonl,),
            tokenizer_dir=tok_dir,
            output_dir=s2_dir,
            model_path_or_config=s1_dir,
            seq_len=128,
            batch_size=8,
            gradient_accumulation_steps=1,
            max_lr=2e-3,
            warmup_steps=1,
            max_steps=5,
            seed=42,
        )
    )

    export_res = export_hf_to_gguf(
        hf_model_dir=s2_dir,
        output_dir=base / "gguf",
        model_name="parity_model",
        outtype="f16",
        quant_types=("Q8_0", "Q4_K_M"),
        verify=True,
    )
    return {
        "hf_dir": s2_dir,
        "f16_gguf": export_res.base_gguf,
        "q8_gguf": export_res.quantized_ggufs["Q8_0"],
        "q4_gguf": export_res.quantized_ggufs["Q4_K_M"],
    }


@requires_cpp_engine
def test_cpp_native_test_reranker_binary(parity_artifacts: dict[str, Path]) -> None:
    for key in ("f16_gguf", "q8_gguf", "q4_gguf"):
        completed = subprocess.run(
            [str(CPP_TEST_BIN), str(parity_artifacts[key]), "4"],
            check=False,
            capture_output=True,
            text=True,
        )
        assert completed.returncode == 0, (
            f"test_reranker failed on {key}:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
        )
        assert "[PASS]" in completed.stdout


@requires_cpp_engine
def test_cpp_and_pytorch_scores_and_ranking_match(parity_artifacts: dict[str, Path]) -> None:
    test_queries = [
        ("昨日は", "を渡って学校へ行った。", "はし", ["箸", "橋", "端", "はし"]),
        ("明日は", "を使ってご飯を食べる。", "はし", ["箸", "橋", "端", "はし"]),
        ("東京駅の近くで", "を食べた。", "らーめん", ["ラーメン", "らーめん", "拉麺"]),
        ("工場の", "", "きかい", ["機械", "機会", "奇怪", "きかい"]),
        ("", "", "かがく", ["科学", "化学", "価格", "かがく"]),
    ]

    with (
        PyTorchFimScorer.from_pretrained(
            parity_artifacts["hf_dir"], device="cpu", alpha=0.7
        ) as py_scorer,
        ExternalCLIScorer(
            [str(CPP_CLI_BIN), "--model", str(parity_artifacts["f16_gguf"]), "--threads", "4"],
            alpha=0.7,
        ) as cpp_f16_scorer,
        ExternalCLIScorer(
            [str(CPP_CLI_BIN), "--model", str(parity_artifacts["q8_gguf"]), "--threads", "4"],
            alpha=0.7,
        ) as cpp_q8_scorer,
    ):
        for left, right, reading, candidates in test_queries:
            py_scores = py_scorer.score_candidates(left, right, reading, candidates)
            f16_scores = cpp_f16_scorer.score_candidates(left, right, reading, candidates)
            q8_scores = cpp_q8_scorer.score_candidates(left, right, reading, candidates)

            assert len(f16_scores) == len(py_scores)
            assert len(q8_scores) == len(py_scores)

            # Score numerical agreement (FP16 GGUF vs PyTorch FP32)
            for py_s, f16_s, q8_s in zip(py_scores, f16_scores, q8_scores, strict=True):
                assert abs(f16_s - py_s) < 2e-2, f"F16 score diff too large: cpp={f16_s} vs py={py_s}"
                assert abs(q8_s - py_s) < 5e-2, f"Q8_0 score diff too large: cpp={q8_s} vs py={py_s}"

            # Candidate ranking order must match between Python and C++ FP16 & Q8_0
            py_order = [c for c, _ in rerank_candidates(candidates, py_scores)]
            f16_order = [c for c, _ in rerank_candidates(candidates, f16_scores)]
            q8_order = [c for c, _ in rerank_candidates(candidates, q8_scores)]
            assert f16_order == py_order, f"F16 ranking mismatch: {f16_order} != {py_order}"
            assert q8_order == py_order, f"Q8_0 ranking mismatch: {q8_order} != {py_order}"


@requires_cpp_engine
def test_ajimee_benchmark_end_to_end_with_cpp_cli_gguf(
    parity_artifacts: dict[str, Path],
    tmp_path: Path,
) -> None:
    ajimee_file = tmp_path / "ajimee_cpp_test.jsonl"
    items = [
        {
            "id": "aj-cpp-1",
            "left": "昨日は",
            "reading": "はし",
            "acceptable_answers": ["橋", "はし"],
            "candidates": ["箸", "橋", "端", "はし"],
            "has_context": True,
        },
        {
            "id": "aj-cpp-2",
            "left": "工場の",
            "reading": "きかい",
            "acceptable_answers": ["機械"],
            "candidates": ["機械", "機会", "奇怪"],
            "has_context": True,
        },
        {
            "id": "aj-cpp-3",
            "left": "",
            "reading": "らーめん",
            "acceptable_answers": ["ラーメン"],
            "candidates": ["らーめん", "ラーメン"],
            "has_context": False,
        },
        {
            "id": "aj-cpp-4",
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

    out_md = tmp_path / "ajimee_cpp.md"
    out_log = tmp_path / "ajimee_cpp.log"
    scorer_cmd = f"{CPP_CLI_BIN} --model {parity_artifacts['q8_gguf']} --threads 4"

    ajimee_main(
        [
            "--data",
            str(ajimee_file),
            "--scorer-cmd",
            scorer_cmd,
            "--output-markdown",
            str(out_md),
            "--output-log",
            str(out_log),
        ]
    )

    md_text = out_md.read_text(encoding="utf-8")
    assert SPLIT_WITH_CONTEXT in md_text
    assert SPLIT_NO_CONTEXT in md_text
    assert SPLIT_OVERALL in md_text

    # Verify AJIMEE predictions match PyTorchFimScorer on the same examples.
    examples = load_ajimee_examples(ajimee_file)
    with (
        PyTorchFimScorer.from_pretrained(
            parity_artifacts["hf_dir"], device="cpu", alpha=0.7
        ) as py_scorer,
        ExternalCLIScorer(
            [str(CPP_CLI_BIN), "--model", str(parity_artifacts["f16_gguf"]), "--threads", "4"],
            alpha=0.7,
        ) as cpp_scorer,
    ):
        py_rep = run_ajimee_benchmark(examples, scorer=py_scorer)
        cpp_rep = run_ajimee_benchmark(examples, scorer=cpp_scorer)
        assert [o.reranked_pred for o in cpp_rep.outcomes] == [
            o.reranked_pred for o in py_rep.outcomes
        ]


@requires_cpp_engine
def test_cpp_cli_timeout_fallback(parity_artifacts: dict[str, Path]) -> None:
    req = json.dumps(
        {
            "left": "昨日は",
            "right": "を渡った。",
            "reading": "はし",
            "candidates": ["箸", "橋", "端"],
            "timeout_ms": 0.0001,
        },
        ensure_ascii=False,
    )
    completed = subprocess.run(
        [str(CPP_CLI_BIN), "--model", str(parity_artifacts["q8_gguf"]), "--threads", "4"],
        input=req + "\n",
        check=True,
        capture_output=True,
        text=True,
    )
    resp = json.loads(completed.stdout.strip())
    assert resp["timed_out"] is True
    assert resp["scores"] == [0.0, -1.0, -2.0]
    assert resp["elapsed_ms"] >= 0.0
