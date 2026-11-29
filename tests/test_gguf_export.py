"""Tests for GGUF export, quantization (FP16 / Q8_0 / Q4_K_M), and special-token parity."""

from __future__ import annotations

import os
import subprocess
from dataclasses import replace
from pathlib import Path

import pytest

from python.data.converters import MockIMEConverter
from python.data.generate_fim import FimGenerationConfig, generate_fim_jsonl
from python.data.generate_nbest import NbestGenerationConfig, run_nbest_pipeline
from python.export import (
    export_hf_to_gguf,
    find_llama_cpp_paths,
    verify_gguf_file,
)
from python.export.verify_gguf import main as verify_main
from python.tokenizer.train_tokenizer import (
    DEFAULT_CONFIG_PATH,
    FIM_SPECIAL_TOKENS,
    TokenizerConfig,
    load_tokenizer,
    train_and_save_tokenizer,
)
from python.train.modeling import DEFAULT_MODEL_CONFIG_PATH
from python.train.train_stage1_fim import Stage1FimConfig, train_stage1_fim
from python.train.train_stage2 import Stage2Config, train_stage2

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_CORPUS = REPO_ROOT / "tests" / "fixtures" / "sample_corpus.txt"
CONVERT_SCRIPT = REPO_ROOT / "python" / "export" / "convert_to_gguf.sh"
LLAMA_CPP_ENV = REPO_ROOT / "configs" / "llama_cpp.env"

TINY_EXPORT_OVERRIDES = {
    "num_hidden_layers": 2,
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "max_position_embeddings": 256,
}

_LLAMA_PATHS = find_llama_cpp_paths()
requires_llama_cpp = pytest.mark.skipif(
    not _LLAMA_PATHS.is_ready,
    reason=(
        "llama.cpp tools not built. Run ./python/export/setup_llama_cpp.sh "
        "or set LLAMA_CPP_DIR to enable GGUF export tests."
    ),
)


@pytest.fixture(scope="module")
def trained_stage2_checkpoint(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("gguf_stage2_ckpt")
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
            max_steps=3,
            seed=42,
            model_overrides=TINY_EXPORT_OVERRIDES,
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
            max_steps=3,
            seed=42,
        )
    )
    return s2_dir


def test_llama_cpp_pin_config_and_env_override(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env_text = LLAMA_CPP_ENV.read_text(encoding="utf-8")
    assert "LLAMA_CPP_COMMIT=" in env_text
    assert "LLAMA_CPP_TAG=" in env_text
    assert CONVERT_SCRIPT.is_file()

    monkeypatch.setenv("LLAMA_CPP_DIR", str(tmp_path))
    paths = find_llama_cpp_paths()
    assert paths.root_dir == tmp_path
    assert paths.convert_script == tmp_path / "convert_hf_to_gguf.py"
    assert paths.is_ready is False


@requires_llama_cpp
def test_convert_to_gguf_shell_script_end_to_end(
    trained_stage2_checkpoint: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "gguf_shell_out"
    env = os.environ.copy()
    env["LLAMA_CPP_DIR"] = str(_LLAMA_PATHS.root_dir)

    completed = subprocess.run(
        [
            "bash",
            str(CONVERT_SCRIPT),
            str(trained_stage2_checkpoint),
            str(out_dir),
            "ime_reranker_test",
            "f16",
        ],
        check=False,
        capture_output=True,
        text=True,
        env=env,
    )
    assert completed.returncode == 0, (
        f"convert_to_gguf.sh failed:\nSTDOUT:\n{completed.stdout}\nSTDERR:\n{completed.stderr}"
    )
    assert "=== GGUF Size Report ===" in completed.stdout

    fp16 = out_dir / "ime_reranker_test-f16.gguf"
    q8 = out_dir / "ime_reranker_test-q8_0.gguf"
    q4 = out_dir / "ime_reranker_test-q4_k_m.gguf"

    assert fp16.is_file()
    assert q8.is_file()
    assert q4.is_file()
    assert q4.stat().st_size < q8.stat().st_size < fp16.stat().st_size

    hf_tok = load_tokenizer(trained_stage2_checkpoint)
    tok_bin = _LLAMA_PATHS.tokenize_bin if _LLAMA_PATHS.can_tokenize else None

    for gguf_file in (fp16, q8, q4):
        report = verify_gguf_file(
            gguf_file,
            hf_tokenizer_dir=trained_stage2_checkpoint,
            llama_tokenize_bin=tok_bin,
        )
        assert report.architecture == "llama"
        assert report.vocab_size == len(hf_tok)
        assert report.add_space_prefix is False
        assert report.add_bos_token is False
        assert report.add_eos_token is False
        assert report.hf_parity_checked is True
        if tok_bin is not None:
            assert report.tokenize_parity_checked is True
        for special in FIM_SPECIAL_TOKENS:
            assert report.special_token_ids[special] == hf_tok.convert_tokens_to_ids(special)


@requires_llama_cpp
def test_export_hf_to_gguf_python_api_and_verify_cli(
    trained_stage2_checkpoint: Path,
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "gguf_py_out"
    result = export_hf_to_gguf(
        hf_model_dir=trained_stage2_checkpoint,
        output_dir=out_dir,
        model_name="ime_py",
        outtype="f16",
        quant_types=("Q8_0", "Q4_K_M"),
        verify=True,
    )

    assert result.base_gguf.is_file()
    assert result.quantized_ggufs["Q8_0"].is_file()
    assert result.quantized_ggufs["Q4_K_M"].is_file()
    assert set(result.reports.keys()) == {"F16", "Q8_0", "Q4_K_M"}

    # Verify CLI smoke test
    verify_main(
        [
            "--hf-dir",
            str(trained_stage2_checkpoint),
            "--gguf",
            str(result.quantized_ggufs["Q4_K_M"]),
            "--check-tokenize",
        ]
    )
