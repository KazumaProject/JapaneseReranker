import json
import os
import subprocess
from collections import Counter
from pathlib import Path

import pytest

from python.eval import validation
from python.export.build_imatrix_corpus import build_corpus
from python.export.verify_gguf import compare_gguf_scores
from python.train.style import BUILTIN_STYLE_PREFIXES


def test_corpus_strata_and_seed(tmp_path):
    path = tmp_path / "train.jsonl"
    rows = [
        {"left": left, "right": right, "candidates": ["候補"]}
        for left, right in [("左" * 100, ""), ("", ""), ("", "右" * 100)]
    ]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    original = build_corpus([path], tmp_path, count=60).read_text()
    assert build_corpus([path], tmp_path, count=60).read_text() == original
    prefixes, texts = zip(*(line.split(" ") for line in original.splitlines()), strict=True)
    assert Counter(prefixes) == dict.fromkeys(BUILTIN_STYLE_PREFIXES, 20)
    assert Counter(texts) == {"左" * 64 + "候補": 42, "候補": 9, "候補" + "右" * 24: 9}


@pytest.mark.parametrize("mixed,generate", [(True, True), (True, False), (False, False)])
def test_export_options(tmp_path, mixed, generate):
    build = tmp_path / "build/bin"
    build.mkdir(parents=True)
    exe = build / "llama-quantize"
    exe.write_text('#!/bin/bash\nprintf "%s\\n" "$@" >> "$LOG"\ntouch "${@: -2:1}"\n')
    exe.chmod(0o755)
    out = tmp_path / "out"
    out.mkdir()
    (out / "nazuna-xsmall-f16.gguf").touch()
    matrix = tmp_path / "my matrix"
    matrix.write_text("mock")
    corpus = tmp_path / "calib text"
    corpus.write_text("calibration")
    if generate:
        matrix = out / "nazuna-xsmall.imatrix"
        imatrix = build / "llama-imatrix"
        imatrix.write_text('#!/bin/bash\nprintf "%s\\n" "$@" > "$LOG.matrix"\necho mock > "$6"\n')
        imatrix.chmod(0o755)
    log = tmp_path / "args"
    env = dict(
        os.environ,
        LLAMA_CPP_DIR=str(tmp_path),
        LLAMA_CPP_BUILD_DIR=str(build.parent),
        PYTHON_BIN="/usr/bin/true",
        LOG=str(log),
        USE_MIXED_HEAD_Q8=str(int(mixed)),
        IMATRIX_FILE=str(matrix) if mixed and not generate else "",
        IMATRIX_CORPUS=str(corpus) if generate else "",
    )
    subprocess.run(["bash", "python/export/export_nazuna.sh", "hf", str(out)], check=True, env=env)
    if generate:
        assert (tmp_path / "args.matrix").read_text().splitlines() == [
            "-m",
            str(out / "nazuna-xsmall-f16.gguf"),
            "-f",
            str(corpus),
            "-o",
            str(matrix),
            "--chunks",
            "64",
            "-c",
            "192",
        ]
    options = log.read_text().splitlines()[3:-3]
    expected = [
        "--imatrix",
        str(matrix),
        "--output-tensor-type",
        "Q8_0",
        "--token-embedding-type",
        "Q8_0",
    ]
    assert options == (expected if mixed else [])


def test_comparison_uses_all_candidates(tmp_path, monkeypatch):
    from contextlib import nullcontext
    from unittest.mock import Mock

    val = tmp_path / "val.jsonl"
    val.write_text('{"label":0,"candidates":["a","b"]}\n{"label":0,"candidates":["c"]}\n')
    models = []
    for scores in ([[0, 1], [1]], [[2, 1], [0]]):
        model = Mock()
        model.score_candidates.side_effect = scores
        models.append(nullcontext(model))
    monkeypatch.setattr(validation, "gguf_scorer", lambda path: models.pop(0))
    result = compare_gguf_scores(Path("f16"), Path("q4"), val)
    assert result["top1_agreement"] == 0.5
    assert result["max_abs_error"] == 2 and result["mean_abs_error"] == 1
