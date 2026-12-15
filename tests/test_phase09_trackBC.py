"""Unit tests for Phase 0.9 Track C (NRV4-SNLM compression, width/FFN pruning, SVD, binary export, C++ parity)."""
from pathlib import Path
import json
import subprocess
import numpy as np
import pytest
import sentencepiece as spm
import torch

from python.nrv4.phase09_trackC_compress_sn import (
    CompressedSNLM,
    export_snlm_binary,
    quantize_q4_0_rows,
)


def test_q4_0_quantization_roundtrip():
    rng = np.random.default_rng(42)
    w = rng.normal(0.0, 0.5, size=(16, 128)).astype(np.float32)
    qs, sc = quantize_q4_0_rows(w)
    assert qs.shape == (16, 64)
    assert sc.shape == (16, 4)
    assert qs.dtype == np.uint8
    assert sc.dtype == np.float16
    # Unpack and verify low reconstruction error
    lo = (qs & 0x0F).astype(np.int32) - 8
    hi = (qs >> 4).astype(np.int32) - 8
    q = np.empty((16, 128), dtype=np.float32)
    q[:, 0::2] = lo
    q[:, 1::2] = hi
    rec = (q.reshape(16, 4, 32) * sc.astype(np.float32)[:, :, None]).reshape(16, 128)
    corr = float(np.corrcoef(w.ravel(), rec.ravel())[0, 1])
    assert corr > 0.99


def test_compressed_snlm_forward_and_export_cpp_parity(tmp_path: Path):
    tok_path = Path("artifacts_v4/phase06f/nrv4_sp16k_v4.model")
    if not tok_path.is_file():
        pytest.skip("16k SentencePiece model not present locally")
    sp = spm.SentencePieceProcessor(model_file=str(tok_path))
    V = sp.get_piece_size()

    torch.manual_seed(7)
    m = CompressedSNLM(
        vocab_size=V,
        hidden=128,
        n_layers=2,
        n_heads=2,
        n_kv_heads=2,
        ffn_dim=256,
        emb_rank=64,
        tie_embeddings=True,
        weight_share_pairs=False,
    ).eval()

    pref = [1, 12, 34]
    cids = [[56, 78, 90], [56, 78, 91], [56, 79]]
    suff = [100]
    with torch.no_grad():
        (s_sn, s_ex), mae = m.score_candidates_batch(pref, cids, suff, mode="both")
    assert s_sn.shape == (3,)
    assert s_ex.shape == (3,)
    assert torch.isfinite(s_sn).all() and torch.isfinite(s_ex).all()
    assert mae is not None and float(mae) >= 0.0

    snlm_path = tmp_path / "tiny.snlm"
    fsize = export_snlm_binary(m, sp, snlm_path, emb_q4=False)
    assert fsize > 64 and snlm_path.stat().st_size == fsize

    bench_bin = Path("cpp/nrv4/build_host/bench_snlm")
    if not bench_bin.is_file():
        pytest.skip("host bench_snlm not built")

    in_jsonl = tmp_path / "in.jsonl"
    out_jsonl = tmp_path / "out.jsonl"
    in_jsonl.write_text(json.dumps({"prefix_ids": pref, "cand_ids": cids, "suffix_ids": suff}) + "\n")
    res = subprocess.run(
        [str(bench_bin), "-m", str(snlm_path), "--jsonl", str(in_jsonl), "--iters", "1", "--warmup", "1", "--cold", "--dump-scores", str(out_jsonl)],
        capture_output=True, text=True, check=True,
    )
    rep = json.loads(res.stdout)
    assert rep["n_run"] == 1
    cpp_sc = json.loads(out_jsonl.read_text().strip())["scores"]
    py_sc = s_sn.tolist()
    max_diff = max(abs(a - b) for a, b in zip(py_sc, cpp_sc))
    assert max_diff < 1.5, f"Python vs C++ Q4_0 diff too large: py={py_sc} cpp={cpp_sc}"
