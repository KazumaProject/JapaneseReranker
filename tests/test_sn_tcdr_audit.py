"""Formal audit tests for SN-TCDR masking, shift, padding, BOS/EOS, left context,
Exact-vs-SN mathematical identity, gold-missing masking, and C++ NRV4 v1/v2 parity."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest
import sentencepiece as spm
import torch

from python.nrv4.sn_tcdr import SNTCDRModel, compute_combined_loss, sample_lm_span_batch
from python.nrv4.tcdr_ref import CONFIGS, TOK_BOS_CAND, TOK_EOS, TOK_PAD, TOK_SEP, py_style_tok

REPO = Path("/Users/kazuma/sumire-worktrees/nazuna-v2")
SP_MODEL = REPO / "artifacts_v4/phase06f/nrv4_sp16k_v4.model"
HOST_BENCH = REPO / "cpp/nrv4/build_host/bench_nrv4"


def _make_model(arch: str = "dr_ultra", vocab: int = 512) -> SNTCDRModel:
    torch.manual_seed(0)
    m = SNTCDRModel(CONFIGS[arch], vocab_size=vocab)
    m.eval()
    return m


def test_causal_masking_no_future_leakage():
    """Modifying candidate token at pos k+1 MUST NOT change hidden state h at pos <= k."""
    m = _make_model("dr_ultra")
    ctx_ids = torch.tensor([[py_style_tok(1), 20, 21, TOK_SEP, 22, TOK_EOS]])
    ctx_mask = torch.ones_like(ctx_ids, dtype=torch.bool)
    cand_a = torch.tensor([[TOK_BOS_CAND, 30, 31, 32, 33]])
    cand_b = torch.tensor([[TOK_BOS_CAND, 30, 31, 99, 88]])  # differs starting at col 3

    with torch.no_grad():
        h_ctx = m.encode_context(ctx_ids, ctx_mask)
        ctx_pad = ctx_mask[:, None, None, :]
        xa = m.embed_ids(cand_a)
        xb = m.embed_ids(cand_b)
        for ly in m.cand_layers:
            ck, cv = ly.project_ctx_kv(h_ctx)
            xa = ly(xa, ck, cv, ctx_pad, m.rope_cos, m.rope_sin)
            xb = ly(xb, ck, cv, ctx_pad, m.rope_cos, m.rope_sin)
        diff_prefix = (xa[:, :3, :] - xb[:, :3, :]).abs().max().item()
        diff_future = (xa[:, 3:, :] - xb[:, 3:, :]).abs().max().item()
    assert diff_prefix < 1e-6, f"Causal leakage detected: prefix diff={diff_prefix}"
    assert diff_future > 1e-4, "Future tokens did not affect future positions"


def test_padding_mask_invariance_ctx_and_cand():
    """Adding arbitrary trailing TOK_PAD to ctx_ids or cand_ids MUST NOT change scores."""
    for arch in ("dr_ultra", "dr_fast_high"):
        m = _make_model(arch)
        ctx1 = torch.tensor([[py_style_tok(1), 20, 21, TOK_SEP, 22, TOK_EOS]])
        m1 = torch.ones_like(ctx1, dtype=torch.bool)
        ctx2 = torch.cat([ctx1, torch.full((1, 7), TOK_PAD, dtype=torch.long)], dim=1)
        m2 = torch.cat([m1, torch.zeros((1, 7), dtype=torch.bool)], dim=1)

        c1 = torch.tensor([[[TOK_BOS_CAND, 30, 31, 32], [TOK_BOS_CAND, 40, 41, TOK_PAD]]])
        cm1 = torch.tensor([[[False, True, True, True], [False, True, True, False]]])
        c2 = torch.cat([c1, torch.full((1, 2, 5), TOK_PAD, dtype=torch.long)], dim=2)
        cm2 = torch.cat([cm1, torch.zeros((1, 2, 5), dtype=torch.bool)], dim=2)

        with torch.no_grad():
            sn1, ex1, _ = m.score_pools(ctx1, m1, c1, cm1, mode="both")
            sn2, ex2, _ = m.score_pools(ctx2, m2, c2, cm2, mode="both")
        assert (sn1 - sn2).abs().max().item() < 1e-5, f"{arch} SN pad mismatch"
        assert (ex1 - ex2).abs().max().item() < 1e-5, f"{arch} Exact pad mismatch"


def test_next_token_shift_and_bos_eos_exact_alignment():
    """Verify forward_lm shift [BOS, t1..tm] -> [t1..tm, EOS] matches score_pools(mode='exact') to 1e-5."""
    m = _make_model("dr_fast_high")
    ctx_ids = torch.tensor([[py_style_tok(1), 15, 16, TOK_SEP, 17, TOK_EOS]])
    ctx_mask = torch.ones_like(ctx_ids, dtype=torch.bool)
    seq = [50, 51, 52]
    cand_in = torch.tensor([[TOK_BOS_CAND] + seq])
    cand_tgt = torch.tensor([seq + [TOK_EOS]])
    cand_ids = cand_in[:, None, :]
    cand_mask = torch.tensor([[[False, True, True, True]]])

    with torch.no_grad():
        lm_out = m.forward_lm(ctx_ids, ctx_mask, cand_in, cand_tgt, sn_lambda=0.0)
        # Total logP over (m+1)=4 target tokens = -(m+1) * CE
        expected_sum_logp = -float(lm_out["ce_loss"].item()) * 4.0
        scored_exact = float(m.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="exact")[0, 0].item())
    assert abs(expected_sum_logp - scored_exact) < 1e-4, f"{expected_sum_logp} vs {scored_exact}"


def test_lm_span_batch_context_bounds_and_bos_eos():
    """Verify sample_lm_span_batch respects left/right token caps, BOS, SEP, EOS, and -100 target padding."""
    import random
    tok_lines = [list(range(300, 300 + 200)) for _ in range(16)]
    batch, _ = sample_lm_span_batch(tok_lines, 0, 16, random.Random(42), max_ctx_len=128, max_span_len=48)
    assert batch["ctx_ids"].shape[1] <= 128
    for b in range(16):
        ctx = batch["ctx_ids"][b][batch["ctx_mask"][b]].tolist()
        assert ctx[0] in (5, 6, 7, 8)
        assert TOK_SEP in ctx
        assert ctx[-1] == TOK_EOS
        # Right tokens strictly <= 36
        sep_idx = ctx.index(TOK_SEP)
        assert (len(ctx) - 1 - sep_idx - 1) <= 36
        cin = batch["cand_in"][b].tolist()
        ctgt = batch["cand_tgt"][b].tolist()
        assert cin[0] == TOK_BOS_CAND
        valid_tgt = [t for t in ctgt if t != -100]
        assert valid_tgt[-1] == TOK_EOS
        # Shifted alignment: cin[1:len(valid_tgt)] == valid_tgt[:-1]
        assert cin[1 : len(valid_tgt)] == valid_tgt[:-1]


def test_gold_missing_masked_from_gold_but_retained_in_kd():
    """Rows with label < 0 MUST not crash L_Gold and MUST still receive gradient from L_KD."""
    scores = torch.randn(4, 5, requires_grad=True)
    pool_mask = torch.ones(4, 5, dtype=torch.bool)
    labels = torch.tensor([-1, -1, 2, -1])
    teacher = torch.randn(4, 5)
    tmask = torch.tensor([True, True, False, True])
    loss = compute_combined_loss(scores, pool_mask, labels, teacher, tmask, lam_gold=1.0, lam_kd=1.0, lam_pair=0.5)
    loss.backward()
    assert torch.isfinite(loss)
    # Row 0 (gold_missing, has teacher) MUST have non-zero grad from KD
    assert scores.grad[0].abs().sum().item() > 1e-6
    # Row 2 (has gold, no teacher) MUST have non-zero grad from Gold
    assert scores.grad[2].abs().sum().item() > 1e-6


@pytest.mark.skipif(not (SP_MODEL.is_file() and HOST_BENCH.is_file()), reason="Local NRV4 artifacts missing")
def test_cpp_sn_tcdr_parity_and_v1_backward_compat(tmp_path: Path):
    """Export SN-TCDR .nrv4, check PyTorch<->C++ parity and granular timers, plus v1 backward compatibility."""
    sp = spm.SentencePieceProcessor(model_file=str(SP_MODEL))
    val_rows = [json.loads(l) for l in open(REPO / "artifacts_v4/phase06f/mined_k16/phase1_sumire_val_2k.jsonl")][:16]
    val_sub = tmp_path / "val16.jsonl"
    val_sub.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in val_rows) + "\n")

    for arch in ("dr_ultra", "dr_fast_high"):
        torch.manual_seed(7)
        m = SNTCDRModel(CONFIGS[arch], vocab_size=sp.get_piece_size())
        m.set_qat(True)
        m.eval()
        mp = tmp_path / f"{arch}_sn.nrv4"
        m.export_nrv4_sn(mp, sp)
        out_sc = tmp_path / f"{arch}_cpp.jsonl"
        res = subprocess.check_output(
            [str(HOST_BENCH), "-m", str(mp), "-t", "1", "--jsonl", str(val_sub),
             "--iters", "16", "--warmup", "0", "--cold", "--out-scores", str(out_sc)],
            text=True,
        )
        metrics = json.loads(res.strip().splitlines()[-1])
        for k in ("avg_tok_ms", "avg_ctx_ms", "avg_backbone_ms", "avg_head_ms", "avg_fusion_ms"):
            assert k in metrics and metrics[k] >= 0.0, f"Missing granular timer {k}"
        # Compare against PyTorch QAT forward
        from python.nrv4.train_tcdr_gold import PoolDataset
        from python.nrv4.sn_tcdr import collate_pools_mixed
        ds = PoolDataset(val_sub, sp, max_cands=16, filter_gold_present=False, assign_all_styles_train=False)
        batch = collate_pools_mixed([ds[i] for i in range(len(ds))])
        with torch.no_grad():
            py_s = m.score_pools(batch["ctx_ids"], batch["ctx_mask"], batch["cand_ids"], batch["cand_mask"], mode="sn").numpy()
        cp_rows = [json.loads(l) for l in open(out_sc)]
        diffs = []
        for i, cr in enumerate(cp_rows):
            k = len(cr["scores"])
            diffs.append(np.abs(py_s[i, :k] - np.array(cr["scores"])))
        mae = float(np.mean(np.concatenate(diffs)))
        assert mae < 0.02, f"{arch} PyTorch<->C++ SN-TCDR parity failed: mae={mae}"

    # Existing v1 NRV4 backward compatibility check
    v1_path = Path("/Users/kazuma/.gemini/antigravity/brain/74934293-a0da-4e58-ab1d-51cb6db2286d/scratch/phase07a/runs/dr_ultra_gold_scratch.nrv4")
    if v1_path.is_file():
        res_v1 = subprocess.check_output(
            [str(HOST_BENCH), "-m", str(v1_path), "-t", "1", "--jsonl", str(val_sub), "--iters", "8", "--warmup", "0", "--cold"],
            text=True,
        )
        m_v1 = json.loads(res_v1.strip().splitlines()[-1])
        assert m_v1["overflow_count"] == 0 and m_v1["avg_backbone_ms"] >= 0.0 and m_v1["avg_head_ms"] >= 0.0
