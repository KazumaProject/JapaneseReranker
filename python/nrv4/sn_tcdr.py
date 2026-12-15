#!/usr/bin/env python3
"""Nazuna v4 Phase 0.7b / 0.7c: Self-Normalized Bilinear TCDR (SN-TCDR).

Architecture (NRV4 v1 + flag 0x02):
  - Identical Context Encoder (`ctx_layers`) + Candidate Cross-Attention Decoder (`cand_layers`)
    as Phase 0.7a NRV4 (preserving ~1.8ms DR-Ultra / ~9.3ms DR-FastHigh Pixel 6 speed).
  - Self-Normalized Bilinear LM scoring head:
        u_j = h_j                         (if H == d_emb, e.g. DR-Ultra)
        u_j = W_out_proj(h_j)             (if H != d_emb, e.g. DR-FastHigh)
        Exact Softmax (training/audit):   logP_exact(y_j | h_j) = (u_j · E[y_j] + b[y_j]) - LSE_v(u_j · E[v] + b[v])
        SN-TCDR (inference, ZERO lm_head): s_sn(y_j | h_j)      = (u_j · E[y_j] + b[y_j]) - logZ_hat(h_j)
    where x = [TOK_BOS_CAND, t_1, ..., t_m] predicts y = [t_1, ..., t_m, TOK_EOS].

Upgrades (Phase 0.7b+0.7c Pilot 1 spec):
  - Pretraining logs exact consumed tokens, train CE loss, held-out prose Val LM loss & PPL,
    gradient norm, and learning rate.
  - Exact Softmax vs SN-TCDR evaluated on IDENTICAL weights after LM pretrain, Gold FT, AND KD FT,
    reporting logZ error (MAE, RMSE, P95, P99) + cumulative score error by candidate token length.
  - Automatic normalization head recalibration (`--recalib-logz-steps N`) freezing backbone weights
    if Exact<->SN Top-1 agreement < 99% or |fused_drop| > 0.3 pt (logging before & after).
  - Independent Calibration Set (`--calib-jsonl`) selects Fusion beta strictly outside Val 2k.
  - Supports mixed Gold + KD pools via per-row `teacher_mask` (`--extra-kd-jsonl` for Gold 148k + KD 10k).
  - Gold-missing (`label < 0`) policy explicitly recorded & enforced: masked out of L_Gold,
    retained in L_KD / L_Pairwise when teacher scores exist.
  - Full evaluation metrics: Pure Top-1, Calibrated Fused Top-1, Val-Best Fused Top-1 (diagnostic),
    Top-3, Top-5, MRR, Oracle@16, Mean Gold Rank, Paired Bootstrap 95% CI vs Sumire & Base_xsmall,
    char-length & token-length stratified accuracy, and full provenance (git commit, data SHA256, seed).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import struct
import subprocess
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from python.nrv4.tcdr_ref import (
    CONFIGS,
    NRV4_MAGIC,
    NRV4_VERSION,
    TOK_BOS_CAND,
    TOK_EOS,
    TOK_PAD,
    TOK_SEP,
    align64,
    build_vocab_section,
    py_style_tok,
    quantize_per_row_int8,
)
from python.nrv4.train_tcdr_gold import (
    CandidateBlock,
    ContextBlock,
    FakeQuantLinear,
    PoolDataset,
    RMSNorm,
    precompute_rope,
)

NRV4_FLAG_FLAT_TRIE = 0x01
NRV4_FLAG_SN_TCDR = 0x02
LOGZ_MLP_HIDDEN = 32
DEFAULT_BETAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0]


def sha256_file_short(p: Path | None) -> str | None:
    if p is None or not p.is_file():
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def get_git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short=12", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"


def collate_pools_mixed(batch: list[dict[str, Any]]) -> dict[str, Any]:
    """Pool collator supporting mixed batches (some rows with teacher_scores, some without)."""
    B = len(batch)
    max_t = max(len(x["ctx"]) for x in batch)
    max_k = max(len(x["c_ids"]) for x in batch)
    max_l = max(len(c) for x in batch for c in x["c_ids"])

    ctx_ids = torch.full((B, max_t), TOK_PAD, dtype=torch.long)
    ctx_mask = torch.zeros((B, max_t), dtype=torch.bool)
    cand_ids = torch.full((B, max_k, max_l), TOK_PAD, dtype=torch.long)
    cand_mask = torch.zeros((B, max_k, max_l), dtype=torch.bool)
    pool_mask = torch.zeros((B, max_k), dtype=torch.bool)
    labels = torch.full((B,), -1, dtype=torch.long)
    style_ids = torch.zeros((B,), dtype=torch.long)
    vits = torch.full((B, max_k), 1e9, dtype=torch.float32)
    teacher = torch.full((B, max_k), -1e9, dtype=torch.float32)
    teacher_mask = torch.zeros((B,), dtype=torch.bool)

    for b, x in enumerate(batch):
        t = len(x["ctx"])
        ctx_ids[b, :t] = torch.tensor(x["ctx"], dtype=torch.long)
        ctx_mask[b, :t] = True
        style_ids[b] = x["style_id"]
        labels[b] = x["label"]
        ts = x["teacher_scores"]
        if ts is not None and len(ts) == len(x["c_ids"]):
            teacher_mask[b] = True
        for k, seq in enumerate(x["c_ids"]):
            l = len(seq)
            cand_ids[b, k, :l] = torch.tensor(seq, dtype=torch.long)
            if l > 1:
                cand_mask[b, k, 1:l] = True
            pool_mask[b, k] = True
            vits[b, k] = x["vit"][k]
            if teacher_mask[b]:
                teacher[b, k] = ts[k]
        for k in range(len(x["c_ids"]), max_k):
            cand_ids[b, k, 0] = TOK_BOS_CAND

    return {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "cand_ids": cand_ids,
        "cand_mask": cand_mask,
        "pool_mask": pool_mask,
        "labels": labels,
        "style_ids": style_ids,
        "vits": vits,
        "teacher": teacher,
        "teacher_mask": teacher_mask,
        "has_ctx": [x["has_ctx"] for x in batch],
    }


class CombinedPoolDataset(Dataset):
    """Concatenates multiple PoolDatasets cleanly (e.g., Gold 148k + KD 10k)."""

    def __init__(self, datasets: list[PoolDataset]):
        self.datasets = datasets
        self.cum = []
        tot = 0
        for ds in datasets:
            tot += len(ds)
            self.cum.append(tot)

    def __len__(self) -> int:
        return self.cum[-1] if self.cum else 0

    def __getitem__(self, idx: int) -> dict[str, Any]:
        prev = 0
        for ds, c in zip(self.datasets, self.cum):
            if idx < c:
                return ds[idx - prev]
            prev = c
        raise IndexError(idx)


class SNTCDRModel(nn.Module):
    """Self-Normalized Bilinear TCDR — mathematically aligned with C++ NRV4 flag 0x02."""

    def __init__(
        self,
        cfg: dict[str, int],
        vocab_size: int = 16384,
        n_styles: int = 4,
        max_ctx_len: int = 128,
        max_cand_len: int = 96,
        rope_theta: float = 10000.0,
    ):
        super().__init__()
        self.cfg = dict(cfg)
        self.vocab_size = vocab_size
        self.n_styles = n_styles
        self.max_ctx_len = max_ctx_len
        self.max_cand_len = max_cand_len
        self.rope_theta = rope_theta

        D = cfg["d_emb"]
        H = cfg["hidden_size"]
        F_dim = cfg["ffn_dim"]
        nh = cfg["n_heads"]

        self.emb = nn.Embedding(vocab_size, D, padding_idx=TOK_PAD)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.emb.weight[TOK_PAD].zero_()
        self.emb_qat_enabled = False

        self.proj = FakeQuantLinear(D, H) if D != H else None
        self.ctx_layers = nn.ModuleList([ContextBlock(H, nh, F_dim) for _ in range(cfg["l_ctx"])])
        self.cand_layers = nn.ModuleList([CandidateBlock(H, nh, F_dim) for _ in range(cfg["l_cand"])])
        self.final_norm = RMSNorm(H)

        self.out_proj = FakeQuantLinear(H, D) if H != D else None
        self.vocab_bias = nn.Parameter(torch.zeros(vocab_size))

        self.logz_w1 = nn.Linear(H, LOGZ_MLP_HIDDEN, bias=True)
        self.logz_w2 = nn.Linear(LOGZ_MLP_HIDDEN, 1, bias=True)
        nn.init.normal_(self.logz_w1.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.logz_w1.bias)
        nn.init.normal_(self.logz_w2.weight, mean=0.0, std=0.02)
        nn.init.constant_(self.logz_w2.bias, math.log(float(vocab_size)))

        cos, sin = precompute_rope(max(max_ctx_len, max_cand_len) + 4, H // nh, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        n_res = max(1, 2 * (cfg["l_ctx"] + cfg["l_cand"]))
        res_std = 0.02 / math.sqrt(n_res)
        for ly in self.ctx_layers:
            nn.init.normal_(ly.wo.weight, mean=0.0, std=res_std)
            nn.init.normal_(ly.w_down.weight, mean=0.0, std=res_std)
        for ly in self.cand_layers:
            nn.init.normal_(ly.so.weight, mean=0.0, std=res_std)
            nn.init.normal_(ly.co.weight, mean=0.0, std=res_std)
            nn.init.normal_(ly.w_down.weight, mean=0.0, std=res_std)

    def set_qat(self, enabled: bool) -> None:
        self.emb_qat_enabled = enabled
        for m in self.modules():
            if isinstance(m, FakeQuantLinear):
                m.qat_enabled = enabled

    def get_emb_weight(self) -> torch.Tensor:
        w = self.emb.weight
        if not self.emb_qat_enabled:
            return w
        w_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        w_scale = w_max / 127.0
        w_q = (w / w_scale).round().clamp(-127.0, 127.0) * w_scale
        return w + (w_q - w).detach()

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        w = self.get_emb_weight()
        x = F.embedding(ids, w, padding_idx=TOK_PAD)
        if self.proj is not None:
            x = self.proj(x)
        return x

    def predict_logz(self, h: torch.Tensor) -> torch.Tensor:
        z = F.gelu(self.logz_w1(h.float()), approximate="none")
        return self.logz_w2(z).squeeze(-1)

    def encode_context(self, ctx_ids: torch.Tensor, ctx_mask: torch.Tensor) -> torch.Tensor:
        h_ctx = self.embed_ids(ctx_ids)
        for ly in self.ctx_layers:
            h_ctx = ly(h_ctx, ctx_mask, self.rope_cos, self.rope_sin)
        return h_ctx

    def forward_lm(
        self,
        ctx_ids: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_in: torch.Tensor,
        cand_tgt: torch.Tensor,
        sn_lambda: float = 0.10,
    ) -> dict[str, torch.Tensor]:
        h_ctx = self.encode_context(ctx_ids, ctx_mask)
        ctx_pad_exp = ctx_mask[:, None, None, :]
        cx = self.embed_ids(cand_in)
        for ly in self.cand_layers:
            ck, cv = ly.project_ctx_kv(h_ctx)
            cx = ly(cx, ck, cv, ctx_pad_exp, self.rope_cos, self.rope_sin)

        h = self.final_norm(cx)
        u = self.out_proj(h) if self.out_proj is not None else h
        emb_w = self.get_emb_weight()

        valid = cand_tgt != -100
        h_v = h[valid]
        u_v = u[valid].float()
        y_v = cand_tgt[valid]

        logits = F.linear(u_v, emb_w.float(), self.vocab_bias.float())
        ce_loss = F.cross_entropy(logits, y_v)

        exact_lse = torch.logsumexp(logits, dim=-1)
        pred_lse = self.predict_logz(h_v)
        sn_loss = F.mse_loss(pred_lse, exact_lse)
        sn_mae = (pred_lse - exact_lse).detach().abs().mean()

        return {
            "loss": ce_loss + sn_lambda * sn_loss,
            "ce_loss": ce_loss.detach(),
            "sn_loss": sn_loss.detach(),
            "sn_mae": sn_mae,
            "n_tokens": valid.sum().detach(),
        }

    def score_pools(
        self,
        ctx_ids: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        mode: str = "sn",
        return_logz_errors: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Score candidate pools [B, K, L].
        mode == 'sn':    ZERO lm_head! s_j = (u_j · E[y_j] + b[y_j]) - logZ_hat(h_j)
        mode == 'exact': Full 16,384-way softmax logP_exact(y_j | h_j)
        mode == 'both':  Returns (scores_sn, scores_exact, abs_logz_err_flat) in ONE backbone forward pass!
        """
        B, K, L = cand_ids.shape
        T_ctx = ctx_ids.shape[1]

        h_ctx = self.encode_context(ctx_ids, ctx_mask)
        cross_kv = []
        for ly in self.cand_layers:
            ck, cv = ly.project_ctx_kv(h_ctx)
            ck_e = ck[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, ck.shape[-1])
            cv_e = cv[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, cv.shape[-1])
            cross_kv.append((ck_e, cv_e))
        ctx_pad_exp = ctx_mask[:, None, None, None, :].expand(B, K, 1, 1, T_ctx).reshape(B * K, 1, 1, T_ctx)

        cx = self.embed_ids(cand_ids.reshape(B * K, L))
        for idx, ly in enumerate(self.cand_layers):
            ck_e, cv_e = cross_kv[idx]
            cx = ly(cx, ck_e, cv_e, ctx_pad_exp, self.rope_cos, self.rope_sin)

        h = self.final_norm(cx).view(B, K, L, -1)
        u = (self.out_proj(h) if self.out_proj is not None else h).float()
        emb_w = self.get_emb_weight().float()

        cand_lens = cand_mask.long().sum(dim=-1)
        pos_idx = torch.arange(L, device=cand_ids.device)[None, None, :]
        step_mask = (cand_lens[:, :, None] > 0) & (pos_idx <= cand_lens[:, :, None])

        y = torch.zeros_like(cand_ids)
        if L > 1:
            y[:, :, :-1] = cand_ids[:, :, 1:]
        eos_pos = cand_lens.clamp(max=L - 1)
        y.scatter_(2, eos_pos[:, :, None], TOK_EOS)
        y = y.masked_fill(~step_mask, TOK_PAD)

        target_emb = F.embedding(y, emb_w)
        num = (u * target_emb).sum(dim=-1) + self.vocab_bias.float()[y]

        if mode == "sn":
            logz = self.predict_logz(h)
            step_scores = num - logz
            return (step_scores * step_mask.float()).sum(dim=-1)

        # Compute exact LSE on active positions
        u_flat = u[step_mask]
        logits = F.linear(u_flat, emb_w, self.vocab_bias.float())
        exact_lse_flat = torch.logsumexp(logits, dim=-1)

        step_ex = torch.zeros_like(num)
        step_ex[step_mask] = num[step_mask] - exact_lse_flat
        scores_ex = (step_ex * step_mask.float()).sum(dim=-1)

        if mode == "exact":
            return scores_ex

        if mode == "both":
            logz_all = self.predict_logz(h)
            step_sn = num - logz_all
            scores_sn = (step_sn * step_mask.float()).sum(dim=-1)
            logz_err_flat = (logz_all[step_mask] - exact_lse_flat).abs()
            return scores_sn, scores_ex, logz_err_flat

        raise ValueError(f"Unknown scoring mode: {mode}")

    def export_nrv4_sn(self, out_path: Path, sp: spm.SentencePieceProcessor, score_scale: float = 1.0) -> int:
        """Export SN-TCDR weights to NRV4 v1 binary format (flags = FLAT_TRIE | SN_TCDR)."""
        def q_lin(lin: nn.Linear) -> tuple[np.ndarray, np.ndarray]:
            return quantize_per_row_int8(lin.weight.detach().cpu().float().numpy())

        def f32(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().float().numpy().astype(np.float32)

        vocab_blob = build_vocab_section(sp)
        header_size = 64
        vocab_offset = align64(header_size)
        weights_offset = align64(vocab_offset + len(vocab_blob))
        wbuf = bytearray()

        def append_q(arr_i8: np.ndarray, arr_s: np.ndarray):
            pad = align64(len(wbuf)) - len(wbuf)
            if pad:
                wbuf.extend(b"\x00" * pad)
            wbuf.extend(np.ascontiguousarray(arr_i8, dtype=np.int8).tobytes())
            pad2 = align64(len(wbuf)) - len(wbuf)
            if pad2:
                wbuf.extend(b"\x00" * pad2)
            wbuf.extend(np.ascontiguousarray(arr_s, dtype=np.float32).tobytes())

        def append_f32(arr: np.ndarray):
            pad = align64(len(wbuf)) - len(wbuf)
            if pad:
                wbuf.extend(b"\x00" * pad)
            wbuf.extend(np.ascontiguousarray(arr, dtype=np.float32).tobytes())

        emb_w, emb_s = quantize_per_row_int8(self.emb.weight.detach().cpu().float().numpy())
        append_q(emb_w, emb_s)
        if self.proj is not None:
            append_q(*q_lin(self.proj))

        for ly in self.ctx_layers:
            append_f32(f32(ly.norm1.weight))
            for nm in ("wq", "wk", "wv", "wo"):
                append_q(*q_lin(getattr(ly, nm)))
            append_f32(f32(ly.norm2.weight))
            append_q(*q_lin(ly.w_up))
            append_q(*q_lin(ly.w_down))

        for ly in self.cand_layers:
            append_f32(f32(ly.norm1.weight))
            for nm in ("sq", "sk", "sv", "so"):
                append_q(*q_lin(getattr(ly, nm)))
            append_f32(f32(ly.norm2.weight))
            for nm in ("cq", "ck", "cv", "co"):
                append_q(*q_lin(getattr(ly, nm)))
            append_f32(f32(ly.norm3.weight))
            append_q(*q_lin(ly.w_up))
            append_q(*q_lin(ly.w_down))

        append_f32(f32(self.final_norm.weight))

        if self.out_proj is not None:
            append_q(*q_lin(self.out_proj))
        append_f32(f32(self.vocab_bias))
        append_f32(f32(self.logz_w1.weight))
        append_f32(f32(self.logz_w1.bias))
        append_f32(f32(self.logz_w2.weight))
        append_f32(f32(self.logz_w2.bias))

        pad_end = align64(len(wbuf)) - len(wbuf)
        if pad_end:
            wbuf.extend(b"\x00" * pad_end)

        file_size = weights_offset + len(wbuf)
        flags = NRV4_FLAG_FLAT_TRIE | NRV4_FLAG_SN_TCDR
        header_zero_crc = struct.pack(
            "<IIIHHHHHHHHHHfffIIIII",
            NRV4_MAGIC,
            NRV4_VERSION,
            sp.get_piece_size(),
            self.cfg["d_emb"],
            self.cfg["hidden_size"],
            self.cfg["l_ctx"],
            self.cfg["l_cand"],
            self.cfg["n_heads"],
            self.cfg["ffn_dim"],
            self.n_styles,
            self.max_ctx_len,
            self.max_cand_len,
            flags,
            float(score_scale),
            float(self.rope_theta),
            1e-5,
            vocab_offset,
            weights_offset,
            file_size,
            0,
            0,
        )
        assert len(header_zero_crc) == 64

        full = bytearray(file_size)
        full[0:64] = header_zero_crc
        full[vocab_offset : vocab_offset + len(vocab_blob)] = vocab_blob
        full[weights_offset : weights_offset + len(wbuf)] = wbuf
        crc = zlib.crc32(full) & 0xFFFFFFFF
        struct.pack_into("<I", full, 56, crc)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(full)
        return file_size


def get_gpu_telemetry(device: torch.device) -> dict[str, float | None]:
    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 3)
        if device.type == "cuda"
        else None
    )
    gpu_util = None
    if device.type == "cuda":
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            ).strip()
            gpu_util = float(out.splitlines()[0])
        except Exception:
            gpu_util = None
    return {"peak_vram_gb": peak_vram_gb, "gpu_util_pct": gpu_util}


class FlatTokenCorpus:
    """Memory-efficient flat int32 + int64 offsets corpus (supports fast .npz caching)."""

    def __init__(self, tokens: np.ndarray, offsets: np.ndarray):
        self.tokens = tokens
        self.offsets = offsets
        self.n = len(offsets) - 1

    def __len__(self) -> int:
        return self.n

    def get_line(self, idx: int) -> list[int]:
        s = int(self.offsets[idx])
        e = int(self.offsets[idx + 1])
        return self.tokens[s:e].tolist()

    @classmethod
    def from_file_or_cache(
        cls, corpus_path: Path, sp: spm.SentencePieceProcessor, max_lines: int = 0, cache_path: Path | None = None
    ) -> "FlatTokenCorpus":
        if cache_path is not None and cache_path.is_file() and max_lines == 0:
            z = np.load(cache_path)
            return cls(z["tokens"], z["offsets"])
        toks_chunks: list[int] = []
        offs: list[int] = [0]
        with open(corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if len(s) < 6:
                    continue
                ids = sp.encode(s, out_type=int)
                if len(ids) >= 4:
                    toks_chunks.extend(ids)
                    offs.append(len(toks_chunks))
                    if max_lines > 0 and (len(offs) - 1) >= max_lines:
                        break
        tokens = np.asarray(toks_chunks, dtype=np.int32)
        offsets = np.asarray(offs, dtype=np.int64)
        if cache_path is not None and max_lines == 0:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache_path, tokens=tokens, offsets=offsets)
        return cls(tokens, offsets)


def load_clean_token_lines(corpus_path: Path, sp: spm.SentencePieceProcessor, max_lines: int = 0) -> list[list[int]]:
    toks_list: list[list[int]] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if len(s) < 6:
                continue
            ids = sp.encode(s, out_type=int)
            if len(ids) >= 4:
                toks_list.append(ids)
                if max_lines > 0 and len(toks_list) >= max_lines:
                    break
    return toks_list


def sample_lm_span_batch(
    tok_lines: list[list[int]] | FlatTokenCorpus,
    cursor: int,
    batch_size: int,
    rng: random.Random,
    max_ctx_len: int = 128,
    max_span_len: int = 48,
    perm: np.ndarray | None = None,
) -> tuple[dict[str, torch.Tensor], int]:
    ctxs, cins, ctgts = [], [], []
    n = len(tok_lines)
    is_flat = isinstance(tok_lines, FlatTokenCorpus)
    for _ in range(batch_size):
        raw_i = cursor % n
        idx = int(perm[raw_i]) if perm is not None else raw_i
        ids = tok_lines.get_line(idx) if is_flat else tok_lines[idx]
        cursor += 1
        L = len(ids)
        span_len = rng.randint(min(3, L), min(L, max_span_len))
        start = rng.randint(0, L - span_len)
        end = start + span_len

        left = ids[:start]
        target = ids[start:end]
        right = ids[end:]

        u = rng.random()
        if u < 0.25:
            left, right = [], []
        elif u < 0.65:
            right = []

        r_keep = min(len(right), 36)
        l_keep = min(len(left), (max_ctx_len - 3) - r_keep)
        l_tail = left[len(left) - l_keep :]
        r_head = right[:r_keep]

        st = 1 if rng.random() < 0.70 else rng.choice([0, 2, 3])
        ctx = [py_style_tok(st)] + l_tail + [TOK_SEP] + r_head + [TOK_EOS]
        cin = [TOK_BOS_CAND] + target
        ctgt = target + [TOK_EOS]

        ctxs.append(ctx)
        cins.append(cin)
        ctgts.append(ctgt)

    max_t = max(len(c) for c in ctxs)
    max_l = max(len(c) for c in cins)
    ctx_ids = torch.full((batch_size, max_t), TOK_PAD, dtype=torch.long)
    ctx_mask = torch.zeros((batch_size, max_t), dtype=torch.bool)
    cand_in = torch.full((batch_size, max_l), TOK_PAD, dtype=torch.long)
    cand_tgt = torch.full((batch_size, max_l), -100, dtype=torch.long)

    for b in range(batch_size):
        t = len(ctxs[b])
        ctx_ids[b, :t] = torch.tensor(ctxs[b], dtype=torch.long)
        ctx_mask[b, :t] = True
        l = len(cins[b])
        cand_in[b, :l] = torch.tensor(cins[b], dtype=torch.long)
        cand_tgt[b, :l] = torch.tensor(ctgts[b], dtype=torch.long)

    return {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "cand_in": cand_in,
        "cand_tgt": cand_tgt,
    }, cursor


@torch.no_grad()
def eval_lm_val_ppl(
    model: SNTCDRModel,
    val_tok_lines: list[list[int]],
    device: torch.device,
    batch_size: int = 128,
    n_batches: int = 16,
) -> dict[str, float]:
    """Compute held-out prose Validation LM Loss, Perplexity, and logZ MAE."""
    model.eval()
    rng = random.Random(12345)
    cur = 0
    ce_sum = 0.0
    mae_sum = 0.0
    tok_sum = 0
    for _ in range(n_batches):
        batch, cur = sample_lm_span_batch(val_tok_lines, cur, min(batch_size, len(val_tok_lines)), rng)
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_in = batch["cand_in"].to(device, non_blocking=True)
        cand_tgt = batch["cand_tgt"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_lm(ctx_ids, ctx_mask, cand_in, cand_tgt, sn_lambda=0.0)
        nt = int(out["n_tokens"].item())
        ce_sum += float(out["ce_loss"].item()) * nt
        mae_sum += float(out["sn_mae"].item()) * nt
        tok_sum += nt
    val_ce = ce_sum / max(1, tok_sum)
    model.train()
    return {
        "val_lm_loss": round(val_ce, 4),
        "val_ppl": round(math.exp(min(20.0, val_ce)), 2),
        "val_logz_mae": round(mae_sum / max(1, tok_sum), 4),
    }


def paired_bootstrap_ci(a: list[int], b: list[int], n_boot: int = 5000, seed: int = 42) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1) * 100.0
    return {
        "diff_pt": round(float(diff.mean() * 100.0), 2),
        "ci95_lo_pt": round(float(np.percentile(means, 2.5)), 2),
        "ci95_hi_pt": round(float(np.percentile(means, 97.5)), 2),
        "p_better": round(float(np.mean(means > 0.0)), 4),
    }


@torch.no_grad()
def calibrate_fusion_beta(
    model: SNTCDRModel,
    calib_loader: DataLoader | None,
    device: torch.device,
    mode: str = "sn",
    betas: list[float] = DEFAULT_BETAS,
) -> float:
    """Select Fusion beta STRICTLY on the independent Train-derived Calibration Set (never Val 2k!)."""
    if calib_loader is None:
        return 1.5
    model.eval()
    sc_all, vit_all, lbl_all = [], [], []
    for batch in calib_loader:
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_ids = batch["cand_ids"].to(device, non_blocking=True)
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
        pool_mask = batch["pool_mask"].to(device, non_blocking=True)
        pm = batch["pool_mask"].numpy()
        vits = batch["vits"].numpy()
        labels = batch["labels"].numpy()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            sc = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode=mode)
            sc = sc.float().masked_fill(~pool_mask, -1e9).cpu().numpy()
        for b in range(sc.shape[0]):
            k_real = int(pm[b].sum())
            sc_all.append(sc[b, :k_real])
            vit_all.append(vits[b, :k_real])
            lbl_all.append(int(labels[b]))

    best_beta = betas[0]
    best_hits = -1
    for beta in betas:
        hits = 0
        for s, v, y in zip(sc_all, vit_all, lbl_all):
            if y < 0 or y >= len(s):
                continue
            v_rel = (v - np.min(v)) / 1000.0
            if int(np.argmax(s - beta * v_rel)) == y:
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_beta = beta
    return float(best_beta)


@torch.no_grad()
def evaluate_sn_and_exact(
    model: SNTCDRModel,
    val_loader: DataLoader,
    val_raw_rows: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    run_exact: bool = True,
    calib_beta_sn: float | None = None,
    calib_beta_exact: float | None = None,
    base_xsmall_hits: list[int] | None = None,
    betas: list[float] = DEFAULT_BETAS,
) -> dict[str, Any]:
    """Evaluate SN-TCDR (and Exact Softmax on IDENTICAL weights) on Val 2k with full diagnostics."""
    model.eval()
    scores_sn: list[np.ndarray] = []
    scores_ex: list[np.ndarray] = []
    logz_errs: list[np.ndarray] = []
    vits_all: list[np.ndarray] = []
    labels_all: list[int] = []

    for batch in val_loader:
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_ids = batch["cand_ids"].to(device, non_blocking=True)
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
        pool_mask = batch["pool_mask"].to(device, non_blocking=True)
        pm = batch["pool_mask"].numpy()
        vits = batch["vits"].numpy()
        labels = batch["labels"].numpy()

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            if run_exact:
                s_sn, s_ex, lz_err = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="both")
                s_sn = s_sn.float().masked_fill(~pool_mask, -1e9).cpu().numpy()
                s_ex = s_ex.float().masked_fill(~pool_mask, -1e9).cpu().numpy()
                logz_errs.append(lz_err.float().cpu().numpy())
            else:
                s_sn = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="sn")
                s_sn = s_sn.float().masked_fill(~pool_mask, -1e9).cpu().numpy()
                s_ex = None

        for b in range(pm.shape[0]):
            k_real = int(pm[b].sum())
            scores_sn.append(s_sn[b, :k_real])
            if s_ex is not None:
                scores_ex.append(s_ex[b, :k_real])
            vits_all.append(vits[b, :k_real])
            labels_all.append(int(labels[b]))

    n_total = len(labels_all)
    n_oracle = sum(1 for y in labels_all if y >= 0)
    sumire_hits = [int(y == 0) for y in labels_all]

    def eval_at_beta(sc_list: list[np.ndarray], beta: float) -> dict[str, Any]:
        hits = top3 = top5 = 0
        mrr = rank_sum = 0.0
        per_item = []
        by_rlen = {k: [0, 0] for k in ("<=7", "8-15", "16-25", ">25")}
        by_tlen = {k: [0, 0] for k in ("<=4", "5-8", "9-12", ">12")}
        by_dom: dict[str, list[int]] = {}
        for r, s, v, y in zip(val_raw_rows, sc_list, vits_all, labels_all):
            if y < 0 or y >= len(s):
                per_item.append(0)
                continue
            v_rel = (v - np.min(v)) / 1000.0
            fused = s - beta * v_rel
            rank = 1 + int(np.sum(fused > fused[y]))
            ok = int(rank == 1)
            per_item.append(ok)
            hits += ok
            if rank <= 3:
                top3 += 1
            if rank <= 5:
                top5 += 1
            mrr += 1.0 / rank
            rank_sum += rank

            rl = len(r.get("reading", ""))
            rb = "<=7" if rl <= 7 else ("8-15" if rl <= 15 else ("16-25" if rl <= 25 else ">25"))
            by_rlen[rb][0] += ok
            by_rlen[rb][1] += 1

            tl = len(sp.encode(r["candidates"][y], out_type=int))
            tb = "<=4" if tl <= 4 else ("5-8" if tl <= 8 else ("9-12" if tl <= 12 else ">12"))
            by_tlen[tb][0] += ok
            by_tlen[tb][1] += 1

            dom = str(r.get("bucket") or "general")
            if dom not in by_dom:
                by_dom[dom] = [0, 0]
            by_dom[dom][0] += ok
            by_dom[dom][1] += 1

        res = {
            "beta": beta,
            "top1_all": round(100.0 * hits / max(1, n_total), 2),
            "top3_all": round(100.0 * top3 / max(1, n_total), 2),
            "top5_all": round(100.0 * top5 / max(1, n_total), 2),
            "top1_oracle": round(100.0 * hits / max(1, n_oracle), 2),
            "oracle_at_16": round(100.0 * n_oracle / max(1, n_total), 2),
            "mrr_all": round(mrr / max(1, n_total), 4),
            "mrr_oracle": round(mrr / max(1, n_oracle), 4),
            "mean_gold_rank": round(rank_sum / max(1, n_oracle), 3),
            "hits": hits,
            "by_reading_len_orac": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_rlen.items()},
            "by_tok_len_orac": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in by_tlen.items()},
            "by_domain_orac": {k: round(100.0 * v[0] / max(1, v[1]), 1) for k, v in sorted(by_dom.items())},
            "ci_vs_sumire": paired_bootstrap_ci(per_item, sumire_hits),
        }
        if base_xsmall_hits is not None:
            res["ci_vs_base_xsmall"] = paired_bootstrap_ci(per_item, base_xsmall_hits)
        return res

    def summarize(sc_list: list[np.ndarray], calib_beta: float | None) -> dict[str, Any]:
        by_beta = [eval_at_beta(sc_list, b) for b in betas]
        pure = by_beta[0]
        val_best = max(by_beta, key=lambda d: d["top1_all"])
        calib_fused = eval_at_beta(sc_list, calib_beta) if calib_beta is not None else val_best
        return {"pure": pure, "calib_fused": calib_fused, "best_fused": val_best}

    out: dict[str, Any] = {
        "n_total": n_total,
        "n_oracle": n_oracle,
        "oracle_at_16": round(100.0 * n_oracle / max(1, n_total), 2),
        "sumire_top1": round(100.0 * sum(sumire_hits) / max(1, n_total), 2),
        "sn": summarize(scores_sn, calib_beta_sn),
        "_sn_raw_scores": [s.tolist() for s in scores_sn],
        "_labels": labels_all,
    }
    if run_exact and scores_ex:
        out["exact"] = summarize(scores_ex, calib_beta_exact if calib_beta_exact is not None else calib_beta_sn)
        all_lz = np.concatenate(logz_errs)
        diffs = []
        agree_pure = agree_fused = 0
        cum_err_by_len: dict[str, list[float]] = {k: [] for k in ("<=4", "5-8", "9-12", ">12")}
        fb = out["sn"]["calib_fused"]["beta"]
        for r, s_sn, s_ex, v in zip(val_raw_rows, scores_sn, scores_ex, vits_all):
            d_abs = np.abs(s_sn - s_ex)
            diffs.append(d_abs)
            if int(np.argmax(s_sn)) == int(np.argmax(s_ex)):
                agree_pure += 1
            v_rel = (v - np.min(v)) / 1000.0
            if int(np.argmax(s_sn - fb * v_rel)) == int(np.argmax(s_ex - fb * v_rel)):
                agree_fused += 1
            for c_str, err_v in zip(r["candidates"][: len(s_sn)], d_abs.tolist()):
                tl = len(sp.encode(c_str, out_type=int))
                tb = "<=4" if tl <= 4 else ("5-8" if tl <= 8 else ("9-12" if tl <= 12 else ">12"))
                cum_err_by_len[tb].append(err_v)

        all_cum = np.concatenate(diffs)
        out["exact_vs_sn_parity"] = {
            "logz_mae": round(float(np.mean(all_lz)), 5),
            "logz_rmse": round(float(np.sqrt(np.mean(all_lz ** 2))), 5),
            "logz_p95": round(float(np.percentile(all_lz, 95)), 5),
            "logz_p99": round(float(np.percentile(all_lz, 99)), 5),
            "cum_score_mae_nats": round(float(np.mean(all_cum)), 5),
            "cum_score_err_by_tok_len": {
                k: round(float(np.mean(v)), 4) if v else 0.0 for k, v in cum_err_by_len.items()
            },
            "top1_agree_pure_pct": round(100.0 * agree_pure / max(1, n_total), 2),
            "top1_agree_fused_pct": round(100.0 * agree_fused / max(1, n_total), 2),
            "pure_drop_pt": round(out["sn"]["pure"]["top1_all"] - out["exact"]["pure"]["top1_all"], 2),
            "calib_fused_drop_pt": round(out["sn"]["calib_fused"]["top1_all"] - out["exact"]["calib_fused"]["top1_all"], 2),
            "best_fused_drop_pt": round(out["sn"]["best_fused"]["top1_all"] - out["exact"]["best_fused"]["top1_all"], 2),
        }
    return out


def recalibrate_logz_head(
    model: SNTCDRModel,
    train_loader: DataLoader,
    device: torch.device,
    steps: int = 120,
    lr: float = 3e-3,
) -> dict[str, float]:
    """Freeze entire backbone & recalibrate ONLY logz_w1/logz_w2 against exact logsumexp."""
    saved_req = {n: p.requires_grad for n, p in model.named_parameters()}
    for n, p in model.named_parameters():
        p.requires_grad = n.startswith("logz_")
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr)
    model.eval()  # Keep backbone deterministic (no dropout/BN, QAT unchanged)

    it = iter(train_loader)
    first_mae = last_mae = 0.0
    for s in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_ids = batch["cand_ids"].to(device, non_blocking=True)
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)

        B, K, L = cand_ids.shape
        T_ctx = ctx_ids.shape[1]
        with torch.no_grad():
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                h_ctx = model.encode_context(ctx_ids, ctx_mask)
                cx = model.embed_ids(cand_ids.reshape(B * K, L))
                ctx_pad_exp = ctx_mask[:, None, None, None, :].expand(B, K, 1, 1, T_ctx).reshape(B * K, 1, 1, T_ctx)
                for ly in model.cand_layers:
                    ck, cv = ly.project_ctx_kv(h_ctx)
                    ck_e = ck[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, ck.shape[-1])
                    cv_e = cv[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, cv.shape[-1])
                    cx = ly(cx, ck_e, cv_e, ctx_pad_exp, model.rope_cos, model.rope_sin)
                h = model.final_norm(cx).view(B, K, L, -1).float()
                u = (model.out_proj(h) if model.out_proj is not None else h).float()
                emb_w = model.get_emb_weight().float()
                cand_lens = cand_mask.long().sum(dim=-1)
                pos_idx = torch.arange(L, device=cand_ids.device)[None, None, :]
                step_mask = (cand_lens[:, :, None] > 0) & (pos_idx <= cand_lens[:, :, None])
                h_v = h[step_mask]
                u_v = u[step_mask]
                exact_lse = torch.logsumexp(F.linear(u_v, emb_w, model.vocab_bias.float()), dim=-1)

        opt.zero_grad(set_to_none=True)
        pred_lse = model.predict_logz(h_v)
        loss = F.mse_loss(pred_lse, exact_lse)
        loss.backward()
        opt.step()
        mae = float((pred_lse - exact_lse).detach().abs().mean().item())
        if s == 1:
            first_mae = mae
        last_mae = mae

    for n, p in model.named_parameters():
        p.requires_grad = saved_req[n]
    return {"recalib_steps": steps, "mae_start": round(first_mae, 5), "mae_end": round(last_mae, 5)}


def compute_combined_loss(
    scores: torch.Tensor,
    pool_mask: torch.Tensor,
    labels: torch.Tensor,
    teacher: torch.Tensor | None,
    teacher_mask: torch.Tensor | None,
    lam_gold: float,
    lam_kd: float,
    lam_pair: float,
    kl_temp: float = 2.0,
    clip_m: float = 15.0,
) -> torch.Tensor:
    """L = lam_gold * L_Gold + lam_kd * L_KD + lam_pair * L_Pairwise.
    Gold-missing rows (`labels < 0`) are strictly masked out of L_Gold while still contributing
    to L_KD and L_Pairwise whenever `teacher_mask[b]` is True.
    """
    masked_s = scores.masked_fill(~pool_mask, -1e9)
    loss = scores.sum() * 0.0

    valid_gold = labels >= 0
    if lam_gold > 0.0 and valid_gold.any():
        loss = loss + lam_gold * F.cross_entropy(masked_s[valid_gold], labels[valid_gold])

    if teacher is not None and teacher_mask is not None and teacher_mask.any() and (lam_kd > 0.0 or lam_pair > 0.0):
        ms = masked_s[teacher_mask]
        mt = teacher[teacher_mask].masked_fill(~pool_mask[teacher_mask], -1e9)
        pm_t = pool_mask[teacher_mask]
        if lam_kd > 0.0:
            p_t = F.softmax(mt / kl_temp, dim=-1)
            log_p_s = F.log_softmax(ms / kl_temp, dim=-1)
            loss_kl = -(p_t * log_p_s).sum(dim=-1).mean() * (kl_temp * kl_temp)
            loss = loss + lam_kd * loss_kl
        if lam_pair > 0.0:
            p_t1 = F.softmax(mt, dim=-1)
            s_sub = scores[teacher_mask]
            t_sub = teacher[teacher_mask]
            diff_s = s_sub[:, :, None] - s_sub[:, None, :]
            diff_t = (t_sub[:, :, None] - t_sub[:, None, :]).clamp(-clip_m, clip_m)
            pv = pm_t[:, :, None] & pm_t[:, None, :]
            tri = torch.triu(torch.ones_like(pv), diagonal=1)
            pm = pv & tri
            w_ij = (p_t1[:, :, None] + p_t1[:, None, :]) * pm.float()
            w_sum = w_ij.sum(dim=(1, 2)).clamp(min=1e-8)
            huber = F.huber_loss(diff_s, diff_t, reduction="none", delta=1.0)
            loss_pair = ((w_ij * huber).sum(dim=(1, 2)) / w_sum).mean()
            loss = loss + lam_pair * loss_pair
    return loss


def load_base_xsmall_hits(val_raw_rows: list[dict[str, Any]], bx_path: Path | None) -> list[int] | None:
    if bx_path is None or not bx_path.is_file():
        return None
    bx_rows = [json.loads(l) for l in open(bx_path, "r", encoding="utf-8") if l.strip()]
    hits = []
    for r, br in zip(val_raw_rows, bx_rows):
        y = int(r["label"])
        sc = np.asarray(br["scores"], dtype=np.float64)
        if y < 0 or y >= len(sc):
            hits.append(0)
            continue
        vit = np.asarray((r.get("viterbi_costs") or r.get("viterbi_scores"))[: len(sc)], dtype=np.float64)
        if np.sum(vit < 0) > len(vit) // 2:
            vit = -vit
        v_rel = (vit - np.min(vit)) / 1000.0
        # Base_xsmall best calibrated beta = 2.0 (67.95% on Val 2k)
        hits.append(int(int(np.argmax(sc - 2.0 * v_rel)) == y))
    return hits


def run_pretrain(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.arch}_sn_lm_{args.target_tokens // 1_000_000}M"

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    cfg = CONFIGS[args.arch]
    model = SNTCDRModel(cfg, vocab_size=sp.get_piece_size()).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[PRETRAIN] {run_name} params={n_params/1e6:.2f}M device={device} target_tokens={args.target_tokens:,}")

    if args.val_corpus is not None and args.val_corpus.is_file():
        tok_corpus = FlatTokenCorpus.from_file_or_cache(args.corpus, sp, max_lines=args.corpus_max_lines, cache_path=args.tok_cache)
        val_tok_lines = load_clean_token_lines(args.val_corpus, sp, max_lines=4000)
        corpus_total_unique_tokens = int(len(tok_corpus.tokens) + len(tok_corpus))
    else:
        all_lines = load_clean_token_lines(args.corpus, sp, max_lines=args.corpus_max_lines)
        val_slice = min(2000, max(200, len(all_lines) // 10))
        val_tok_lines = all_lines[-val_slice:]
        tok_corpus = all_lines[:-val_slice]
        corpus_total_unique_tokens = sum(len(x) + 1 for x in tok_corpus)

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    perm = np_rng.permutation(len(tok_corpus))
    print(f"Loaded {len(tok_corpus):,} train prose lines ({corpus_total_unique_tokens/1e6:.2f}M unique tok) + {len(val_tok_lines):,} held-out val lines")

    val_raw_rows = [json.loads(l) for l in open(args.val_jsonl, "r", encoding="utf-8") if l.strip()]
    val_ds = PoolDataset(args.val_jsonl, sp, max_cands=16, filter_gold_present=False, assign_all_styles_train=False)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_pools_mixed)
    calib_loader = None
    if args.calib_jsonl is not None and args.calib_jsonl.is_file():
        calib_ds = PoolDataset(args.calib_jsonl, sp, max_cands=16, filter_gold_present=True, assign_all_styles_train=False)
        calib_loader = DataLoader(calib_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_pools_mixed)
    bx_hits = load_base_xsmall_hits(val_raw_rows, args.base_xsmall_scores)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    est_toks_per_step = max(1, args.batch_size * 20)
    est_steps = max(10, args.target_tokens // est_toks_per_step)
    warmup = max(20, int(0.03 * est_steps))

    # Parse milestone checkpoint tokens (e.g. "10000000,50000000,100000000")
    milestones = sorted({
        int(x.strip()) for x in (args.checkpoint_tokens or "").split(",") if x.strip()
    } | {args.target_tokens})
    milestones = [m for m in milestones if 0 < m <= args.target_tokens]

    seen_tokens = 0
    step = 0
    cursor = 0
    corpus_passes = 0
    prior_elapsed = 0.0
    pretrain_history = []
    done_milestones: set[int] = set()

    resume_path = args.out_dir / f"{run_name}_resume.pt"
    if args.resume and resume_path.is_file():
        st = torch.load(resume_path, map_location=device, weights_only=False)
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["optimizer"])
        seen_tokens = int(st["seen_tokens"])
        step = int(st["step"])
        cursor = int(st["cursor"])
        corpus_passes = int(st.get("corpus_passes", 0))
        prior_elapsed = float(st.get("elapsed_s", 0.0))
        pretrain_history = list(st.get("pretrain_history", []))
        done_milestones = set(st.get("done_milestones", []))
        if "rng_state" in st:
            rng.setstate(st["rng_state"])
        if "perm" in st:
            perm = st["perm"]
        print(f"[RESUME] Resumed {run_name} from step={step}, seen_tokens={seen_tokens:,}, done_milestones={sorted(done_milestones)}")

    def save_milestone(m_tok: int, tag_name: str, total_elapsed: float) -> None:
        calib_beta_sn = calibrate_fusion_beta(model, calib_loader, device, mode="sn")
        calib_beta_ex = calibrate_fusion_beta(model, calib_loader, device, mode="exact")
        ev = evaluate_sn_and_exact(
            model, val_loader, val_raw_rows, sp, device,
            run_exact=True, calib_beta_sn=calib_beta_sn, calib_beta_exact=calib_beta_ex,
            base_xsmall_hits=bx_hits,
        )
        sn_raw = ev.pop("_sn_raw_scores")
        lbls = ev.pop("_labels")
        ckpt_path = args.out_dir / f"{tag_name}.pt"
        torch.save({"model": model.state_dict(), "cfg": dict(cfg), "seen_tokens": seen_tokens, "val": ev}, ckpt_path)
        nrv4_path = args.out_dir / f"{tag_name}.nrv4"
        nrv4_bytes = model.export_nrv4_sn(nrv4_path, sp)
        with open(args.out_dir / f"{tag_name}_val_bf16_scores.jsonl", "w", encoding="utf-8") as fs:
            for i, (sc, lb) in enumerate(zip(sn_raw, lbls)):
                fs.write(json.dumps({"idx": i, "label": lb, "scores": sc}) + "\n")
        telem = get_gpu_telemetry(device)
        rep = {
            "run_name": tag_name,
            "stage": "pretrain_exp_b",
            "arch": args.arch,
            "params": n_params,
            "milestone_target_tokens": m_tok,
            "seen_tokens": seen_tokens,
            "corpus_unique_tokens": corpus_total_unique_tokens,
            "unique_tokens_seen_est": min(seen_tokens, corpus_total_unique_tokens),
            "corpus_passes": corpus_passes,
            "effective_batch_size": args.batch_size,
            "nrv4_mib": round(nrv4_bytes / (1024 * 1024), 2),
            "gpu_telemetry": telem,
            "provenance": {
                "git_commit": get_git_commit(),
                "seed": args.seed,
                "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
                "config": dict(cfg),
                "args": {k: str(v) for k, v in vars(args).items()},
                "data_sha256": {
                    "corpus": sha256_file_short(args.corpus),
                    "val_corpus": sha256_file_short(args.val_corpus),
                    "val": sha256_file_short(args.val_jsonl),
                    "calib": sha256_file_short(args.calib_jsonl),
                    "tokenizer": sha256_file_short(args.tokenizer),
                },
            },
            "pretrain_history": pretrain_history,
            "val": ev,
            "total_sec": round(total_elapsed, 1),
        }
        (args.out_dir / f"{tag_name}_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
        p = ev["exact_vs_sn_parity"]
        print(
            f"MILESTONE {tag_name} ({seen_tokens/1e6:.2f}M tok, {total_elapsed:.1f}s) | "
            f"Exact: Pure={ev['exact']['pure']['top1_all']:.2f}% CalibFused={ev['exact']['calib_fused']['top1_all']:.2f}% | "
            f"SN: Pure={ev['sn']['pure']['top1_all']:.2f}% CalibFused={ev['sn']['calib_fused']['top1_all']:.2f}% (b={calib_beta_sn}, MRR_all={ev['sn']['pure']['mrr_all']:.4f}/orac={ev['sn']['pure']['mrr_oracle']:.4f}) | "
            f"Ex<->SN agree={p['top1_agree_pure_pct']:.2f}% logZ_MAE={p['logz_mae']:.4f} FusedDrop={p['calib_fused_drop_pt']:+.2f}pt",
            flush=True,
        )
        model.train()

    def save_resume(total_elapsed: float) -> None:
        tmp = args.out_dir / f"{run_name}_resume.pt.tmp"
        torch.save({
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
            "seen_tokens": seen_tokens,
            "step": step,
            "cursor": cursor,
            "corpus_passes": corpus_passes,
            "elapsed_s": total_elapsed,
            "pretrain_history": pretrain_history,
            "done_milestones": sorted(done_milestones),
            "rng_state": rng.getstate(),
            "perm": perm,
        }, tmp)
        tmp.replace(resume_path)

    t0 = time.time()
    ce_acc = sn_mae_acc = gn_acc = 0.0
    log_n = 0
    next_resume_tok = ((seen_tokens // 10_000_000) + 1) * 10_000_000

    model.train()
    while seen_tokens < args.target_tokens:
        step += 1
        if step <= warmup:
            lr_mult = float(step) / float(warmup)
        else:
            prog = min(1.0, float(seen_tokens) / float(max(1, args.target_tokens)))
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        cur_lr = args.lr * lr_mult
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        batch, cursor = sample_lm_span_batch(tok_corpus, cursor, args.batch_size, rng, perm=perm)
        if cursor >= len(tok_corpus):
            corpus_passes += 1
            perm = np_rng.permutation(len(tok_corpus))
            cursor = 0

        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_in = batch["cand_in"].to(device, non_blocking=True)
        cand_tgt = batch["cand_tgt"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = model.forward_lm(ctx_ids, ctx_mask, cand_in, cand_tgt, sn_lambda=args.sn_lambda)
        out["loss"].backward()
        gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        seen_tokens += int(out["n_tokens"].item())
        ce_acc += float(out["ce_loss"].item())
        sn_mae_acc += float(out["sn_mae"].item())
        gn_acc += gn
        log_n += 1

        total_elapsed = prior_elapsed + (time.time() - t0)
        if step % args.log_every == 0 or seen_tokens >= args.target_tokens:
            avg_ce = ce_acc / max(1, log_n)
            avg_mae = sn_mae_acc / max(1, log_n)
            avg_gn = gn_acc / max(1, log_n)
            val_lm = eval_lm_val_ppl(model, val_tok_lines, device, batch_size=args.batch_size, n_batches=8)
            tps = seen_tokens / max(0.1, total_elapsed)
            telem = get_gpu_telemetry(device)
            rec = {
                "step": step,
                "seen_tokens": seen_tokens,
                "elapsed_s": round(total_elapsed, 1),
                "tokens_per_sec": round(tps, 1),
                "effective_batch_size": args.batch_size,
                "lr": round(cur_lr, 7),
                "grad_norm": round(avg_gn, 4),
                "train_lm_loss": round(avg_ce, 4),
                "train_ppl": round(math.exp(min(20.0, avg_ce)), 2),
                "train_logz_mae": round(avg_mae, 4),
                **val_lm,
                **telem,
            }
            pretrain_history.append(rec)
            print(
                f"[{run_name}] step={step} tok={seen_tokens/1e6:.2f}M/{args.target_tokens/1e6:.2f}M "
                f"({total_elapsed:.1f}s, {tps/1e3:.1f}k/s, VRAM={telem['peak_vram_gb']}GB) | lr={cur_lr:.2e} gn={avg_gn:.2f} | "
                f"trCE={avg_ce:.3f}(PPL={rec['train_ppl']:.1f}) valCE={val_lm['val_lm_loss']:.3f}(PPL={val_lm['val_ppl']:.1f}) "
                f"| logZ_MAE={val_lm['val_logz_mae']:.4f}",
                flush=True,
            )
            ce_acc = sn_mae_acc = gn_acc = 0.0
            log_n = 0

        # Check milestones
        for m_tok in milestones:
            if seen_tokens >= m_tok and m_tok not in done_milestones:
                done_milestones.add(m_tok)
                tag = run_name if (m_tok == args.target_tokens and len(milestones) == 1) else f"{run_name}_{m_tok // 1_000_000}M"
                save_milestone(m_tok, tag, prior_elapsed + (time.time() - t0))
                save_resume(prior_elapsed + (time.time() - t0))

        if seen_tokens >= next_resume_tok:
            save_resume(prior_elapsed + (time.time() - t0))
            next_resume_tok = ((seen_tokens // 10_000_000) + 1) * 10_000_000

    # Ensure final target milestone saved if resumed at completion
    if args.target_tokens not in done_milestones:
        done_milestones.add(args.target_tokens)
        tag = run_name if len(milestones) == 1 else f"{run_name}_{args.target_tokens // 1_000_000}M"
        save_milestone(args.target_tokens, tag, prior_elapsed + (time.time() - t0))
    if resume_path.is_file():
        resume_path.unlink()


def run_finetune(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or f"{args.arch}_sn_ft"

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    cfg = CONFIGS[args.arch]
    model = SNTCDRModel(cfg, vocab_size=sp.get_piece_size()).to(device)
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("model", sd), strict=True)
        print(f"Loaded init checkpoint: {args.init_ckpt}")

    n_params = sum(p.numel() for p in model.parameters())
    only_gold = (args.lam_kd == 0.0 and args.lam_pair == 0.0)
    ds_list = [
        PoolDataset(
            args.train_jsonl, sp, max_cands=args.max_cands,
            filter_gold_present=only_gold, limit=args.train_limit, assign_all_styles_train=True,
        )
    ]
    if args.extra_kd_jsonl is not None and args.extra_kd_jsonl.is_file():
        ds_list.append(
            PoolDataset(
                args.extra_kd_jsonl, sp, max_cands=args.max_cands,
                filter_gold_present=False, limit=0, assign_all_styles_train=True,
            )
        )
    train_ds = CombinedPoolDataset(ds_list) if len(ds_list) > 1 else ds_list[0]

    val_raw_rows = [json.loads(l) for l in open(args.val_jsonl, "r", encoding="utf-8") if l.strip()]
    val_ds = PoolDataset(args.val_jsonl, sp, max_cands=args.max_cands, filter_gold_present=False, assign_all_styles_train=False)
    calib_loader = None
    if args.calib_jsonl is not None and args.calib_jsonl.is_file():
        calib_ds = PoolDataset(args.calib_jsonl, sp, max_cands=args.max_cands, filter_gold_present=True, assign_all_styles_train=False)
        calib_loader = DataLoader(calib_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_pools_mixed)
    bx_hits = load_base_xsmall_hits(val_raw_rows, args.base_xsmall_scores)

    print(
        f"[FINETUNE] {run_name} params={n_params/1e6:.2f}M train={len(train_ds):,} val={len(val_ds):,} "
        f"lam=(gold={args.lam_gold}, kd={args.lam_kd}, pair={args.lam_pair})"
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
                              pin_memory=(device.type == "cuda"), collate_fn=collate_pools_mixed)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2,
                            pin_memory=(device.type == "cuda"), collate_fn=collate_pools_mixed)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup = max(20, int(0.05 * total_steps))
    qat_start = int((1.0 - args.qat_last_frac) * total_steps) if args.qat_last_frac > 0 else total_steps + 1

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = float(s - warmup) / float(max(1, total_steps - warmup))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)
    best_score = -1.0
    best_ckpt = args.out_dir / f"{run_name}_best.pt"
    history = []
    t0 = time.time()
    step = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = ep_gn = 0.0
        ep_steps = 0
        for batch in train_loader:
            if step == qat_start:
                print(f"[Step {step}] Enabling INT8 QAT fake-quantization", flush=True)
                model.set_qat(True)
            ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
            ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
            cand_ids = batch["cand_ids"].to(device, non_blocking=True)
            cand_mask = batch["cand_mask"].to(device, non_blocking=True)
            pool_mask = batch["pool_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            teacher = batch["teacher"].to(device, non_blocking=True)
            teacher_mask = batch["teacher_mask"].to(device, non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                scores = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="sn")
                loss = compute_combined_loss(
                    scores.float(), pool_mask, labels, teacher, teacher_mask,
                    lam_gold=args.lam_gold, lam_kd=args.lam_kd, lam_pair=args.lam_pair,
                )
            loss.backward()
            gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
            opt.step()
            sched.step()
            ep_loss += float(loss.item())
            ep_gn += gn
            ep_steps += 1
            step += 1

        calib_beta = calibrate_fusion_beta(model, calib_loader, device, mode="sn")
        ev = evaluate_sn_and_exact(
            model, val_loader, val_raw_rows, sp, device,
            run_exact=False, calib_beta_sn=calib_beta, base_xsmall_hits=bx_hits,
        )
        ev.pop("_sn_raw_scores")
        ev.pop("_labels")
        elapsed = time.time() - t0
        p_t1 = ev["sn"]["pure"]["top1_all"]
        cf_t1 = ev["sn"]["calib_fused"]["top1_all"]
        print(
            f"[{run_name}] Ep {ep}/{args.epochs} ({elapsed:.1f}s) | loss={ep_loss/max(1,ep_steps):.4f} "
            f"gn={ep_gn/max(1,ep_steps):.2f} | SN Pure={p_t1:.2f}% (MRR={ev['sn']['pure']['mrr_oracle']:.4f}) | "
            f"CalibFused={cf_t1:.2f}% (b={calib_beta}, Top3={ev['sn']['calib_fused']['top3_all']:.2f}%, Top5={ev['sn']['calib_fused']['top5_all']:.2f}%)",
            flush=True,
        )
        history.append({"epoch": ep, "loss": round(ep_loss / max(1, ep_steps), 4), "grad_norm": round(ep_gn / max(1, ep_steps), 3), "val": ev})
        if cf_t1 > best_score:
            best_score = cf_t1
            torch.save({"model": model.state_dict(), "cfg": dict(cfg), "epoch": ep}, best_ckpt)

    # Load best checkpoint and run FULL Exact Softmax vs SN-TCDR parity audit!
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    calib_beta_sn = calibrate_fusion_beta(model, calib_loader, device, mode="sn")
    calib_beta_ex = calibrate_fusion_beta(model, calib_loader, device, mode="exact")
    ev_before = evaluate_sn_and_exact(
        model, val_loader, val_raw_rows, sp, device,
        run_exact=True, calib_beta_sn=calib_beta_sn, calib_beta_exact=calib_beta_ex,
        base_xsmall_hits=bx_hits,
    )
    sn_raw = ev_before.pop("_sn_raw_scores")
    lbls = ev_before.pop("_labels")
    parity_before = ev_before["exact_vs_sn_parity"]
    print(
        f"[{run_name}] Post-FT Exact<->SN: agree={parity_before['top1_agree_pure_pct']:.2f}% "
        f"logZ_MAE={parity_before['logz_mae']:.4f} P95={parity_before['logz_p95']:.4f} "
        f"CalibFusedDrop={parity_before['calib_fused_drop_pt']:+.2f}pt",
        flush=True,
    )

    recalib_info = None
    ev_final = ev_before
    # Optional/automatic normalization head recalibration if SN drifted from Exact Softmax
    needs_recalib = (
        args.recalib_logz_steps > 0
        and (parity_before["top1_agree_pure_pct"] < 99.0 or abs(parity_before["calib_fused_drop_pt"]) > 0.3)
    )
    if needs_recalib:
        print(f"[{run_name}] Recalibrating logZ head ({args.recalib_logz_steps} steps, backbone frozen)...", flush=True)
        recalib_info = recalibrate_logz_head(model, train_loader, device, steps=args.recalib_logz_steps)
        calib_beta_sn2 = calibrate_fusion_beta(model, calib_loader, device, mode="sn")
        ev_after = evaluate_sn_and_exact(
            model, val_loader, val_raw_rows, sp, device,
            run_exact=True, calib_beta_sn=calib_beta_sn2, calib_beta_exact=calib_beta_ex,
            base_xsmall_hits=bx_hits,
        )
        sn_raw2 = ev_after.pop("_sn_raw_scores")
        lbls2 = ev_after.pop("_labels")
        recalib_info["after_parity"] = ev_after["exact_vs_sn_parity"]
        recalib_info["after_sn_calib_fused"] = ev_after["sn"]["calib_fused"]["top1_all"]
        recalib_info["before_sn_calib_fused"] = ev_before["sn"]["calib_fused"]["top1_all"]
        print(
            f"[{run_name}] After logZ Recalib: agree={ev_after['exact_vs_sn_parity']['top1_agree_pure_pct']:.2f}% "
            f"logZ_MAE={ev_after['exact_vs_sn_parity']['logz_mae']:.4f} "
            f"CalibFused={ev_after['sn']['calib_fused']['top1_all']:.2f}% (was {ev_before['sn']['calib_fused']['top1_all']:.2f}%)",
            flush=True,
        )
        # Keep recalibrated head if it preserves or improves CalibFused (within 0.1pt) while improving Exact<->SN parity
        if ev_after["sn"]["calib_fused"]["top1_all"] >= ev_before["sn"]["calib_fused"]["top1_all"] - 0.1:
            ev_final = ev_after
            sn_raw = sn_raw2
            lbls = lbls2
            recalib_info["kept"] = True
            torch.save({"model": model.state_dict(), "cfg": dict(cfg), "val": ev_final}, best_ckpt)
        else:
            model.load_state_dict(best_state["model"])
            recalib_info["kept"] = False

    with open(args.out_dir / f"{run_name}_val_bf16_scores.jsonl", "w", encoding="utf-8") as fs:
        for i, (sc, lb) in enumerate(zip(sn_raw, lbls)):
            fs.write(json.dumps({"idx": i, "label": lb, "scores": sc}) + "\n")

    nrv4_path = args.out_dir / f"{run_name}.nrv4"
    nrv4_bytes = model.export_nrv4_sn(nrv4_path, sp)
    rep = {
        "run_name": run_name,
        "stage": "finetune",
        "arch": args.arch,
        "params": n_params,
        "nrv4_mib": round(nrv4_bytes / (1024 * 1024), 2),
        "gold_missing_policy": "masked_from_L_Gold; included_in_L_KD_and_L_Pairwise_when_teacher_present",
        "provenance": {
            "git_commit": get_git_commit(),
            "seed": args.seed,
            "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else str(device),
            "config": dict(cfg),
            "args": {k: str(v) for k, v in vars(args).items()},
            "data_sha256": {
                "train": sha256_file_short(args.train_jsonl),
                "extra_kd": sha256_file_short(args.extra_kd_jsonl),
                "val": sha256_file_short(args.val_jsonl),
                "calib": sha256_file_short(args.calib_jsonl),
                "tokenizer": sha256_file_short(args.tokenizer),
            },
        },
        "best_val": ev_final,
        "val_before_recalib": ev_before if recalib_info is not None else None,
        "logz_recalib": recalib_info,
        "history": history,
        "total_sec": round(time.time() - t0, 1),
    }
    (args.out_dir / f"{run_name}_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2) + "\n")
    print(
        f"DONE {run_name}: NRV4={rep['nrv4_mib']:.2f}MiB Pure={ev_final['sn']['pure']['top1_all']:.2f}% "
        f"CalibFused={ev_final['sn']['calib_fused']['top1_all']:.2f}% (b={ev_final['sn']['calib_fused']['beta']})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pretrain", "finetune"], required=True)
    ap.add_argument("--arch", choices=list(CONFIGS.keys()), required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--calib-jsonl", type=Path, default=None)
    ap.add_argument("--base-xsmall-scores", type=Path, default=None)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    # Pretrain args
    ap.add_argument("--corpus", type=Path, default=None)
    ap.add_argument("--val-corpus", type=Path, default=None)
    ap.add_argument("--tok-cache", type=Path, default=None)
    ap.add_argument("--corpus-max-lines", type=int, default=0)
    ap.add_argument("--target-tokens", type=int, default=10_000_000)
    ap.add_argument("--checkpoint-tokens", type=str, default="")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--sn-lambda", type=float, default=0.10)
    ap.add_argument("--log-every", type=int, default=200)
    # Finetune args
    ap.add_argument("--train-jsonl", type=Path, default=None)
    ap.add_argument("--extra-kd-jsonl", type=Path, default=None)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--max-cands", type=int, default=16)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--qat-last-frac", type=float, default=0.15)
    ap.add_argument("--lam-gold", type=float, default=1.0)
    ap.add_argument("--lam-kd", type=float, default=0.0)
    ap.add_argument("--lam-pair", type=float, default=0.0)
    ap.add_argument("--recalib-logz-steps", type=int, default=120)
    args = ap.parse_args()

    if args.stage == "pretrain":
        assert args.corpus is not None, "--corpus required for pretrain"
        run_pretrain(args)
    else:
        assert args.train_jsonl is not None, "--train-jsonl required for finetune"
        run_finetune(args)


if __name__ == "__main__":
    main()
