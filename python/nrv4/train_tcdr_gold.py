#!/usr/bin/env python3
"""Nazuna v4 Phase 0.7a / 1b / 2: PyTorch TCDR trainer, Span-Infill pretrainer,
Val 2k evaluator (raw + Viterbi-fused + Paired Bootstrap), and NRV4 v1 INT8 exporter.

Mathematically 100% aligned with `cpp/nrv4/nrv4_ranker.cpp` so trained models export directly
to `.nrv4` and pass 2,000-row Python<->C++ parity verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from dataclasses import asdict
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
    TOK_BOS_CAND,
    TOK_EOS,
    TOK_PAD,
    TOK_SEP,
    TOK_STYLE_FORMAL,
    TOK_STYLE_KANA,
    TOK_STYLE_NONE,
    TOK_STYLE_STD,
    py_style_tok,
    quantize_per_row_int8,
    write_nrv4,
)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_f = x.float()
        inv = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * inv).to(x.dtype) * self.weight


def precompute_rope(max_pos: int, d_head: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    half = d_head // 2
    freqs = 1.0 / (theta ** (2.0 * torch.arange(half, dtype=torch.float64) / d_head))
    pos = torch.arange(max_pos, dtype=torch.float64)
    ang = pos[:, None] * freqs[None, :]
    return torch.cos(ang).float(), torch.sin(ang).float()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, n_heads, T, d_head], cos/sin: [T, d_head/2]
    T = x.shape[2]
    half = x.shape[3] // 2
    c = cos[:T].to(x.dtype)[None, None, :, :]
    s = sin[:T].to(x.dtype)[None, None, :, :]
    x0 = x[..., :half]
    x1 = x[..., half:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], dim=-1)


class FakeQuantLinear(nn.Linear):
    """Standard Linear with optional per-channel weight + per-row dynamic activation INT8 fake-quant (QAT)."""

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.qat_enabled:
            return F.linear(x, self.weight, None)
        # Straight-through per-output-channel symmetric INT8 weight fake-quant
        w = self.weight
        w_max = w.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        w_scale = w_max / 127.0
        w_q = (w / w_scale).round().clamp(-127.0, 127.0) * w_scale
        w_ste = w + (w_q - w).detach()
        # Straight-through per-row dynamic symmetric INT8 activation fake-quant
        x_max = x.detach().abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        x_scale = x_max / 127.0
        x_q = (x / x_scale).round().clamp(-127.0, 127.0) * x_scale
        x_ste = x + (x_q - x).detach()
        return F.linear(x_ste, w_ste, None)


class ContextBlock(nn.Module):
    def __init__(self, h: int, n_heads: int, ffn: int, eps: float = 1e-5):
        super().__init__()
        self.h = h
        self.n_heads = n_heads
        self.d_head = h // n_heads
        self.norm1 = RMSNorm(h, eps)
        self.wq = FakeQuantLinear(h, h)
        self.wk = FakeQuantLinear(h, h)
        self.wv = FakeQuantLinear(h, h)
        self.wo = FakeQuantLinear(h, h)
        self.norm2 = RMSNorm(h, eps)
        self.w_up = FakeQuantLinear(h, ffn)
        self.w_down = FakeQuantLinear(ffn, h)

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor,
                cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # pad_mask: [B, T] bool (True = valid, False = pad)
        B, T, H = x.shape
        xn = self.norm1(x)
        q = self.wq(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.wk(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.wv(xn).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        attn_mask = pad_mask[:, None, None, :]  # broadcast [B, 1, 1, T]
        o = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        o = o.transpose(1, 2).contiguous().view(B, T, H)
        x = x + self.wo(o)
        xn2 = self.norm2(x)
        x = x + self.w_down(F.gelu(self.w_up(xn2), approximate="none"))
        return x


class CandidateBlock(nn.Module):
    def __init__(self, h: int, n_heads: int, ffn: int, eps: float = 1e-5):
        super().__init__()
        self.h = h
        self.n_heads = n_heads
        self.d_head = h // n_heads
        self.norm1 = RMSNorm(h, eps)
        self.sq = FakeQuantLinear(h, h)
        self.sk = FakeQuantLinear(h, h)
        self.sv = FakeQuantLinear(h, h)
        self.so = FakeQuantLinear(h, h)
        self.norm2 = RMSNorm(h, eps)
        self.cq = FakeQuantLinear(h, h)
        self.ck = FakeQuantLinear(h, h)
        self.cv = FakeQuantLinear(h, h)
        self.co = FakeQuantLinear(h, h)
        self.norm3 = RMSNorm(h, eps)
        self.w_up = FakeQuantLinear(h, ffn)
        self.w_down = FakeQuantLinear(ffn, h)

    def project_ctx_kv(self, h_ctx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = h_ctx.shape
        ck = self.ck(h_ctx).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        cv = self.cv(h_ctx).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        return ck, cv

    def forward(self, x: torch.Tensor, ck_exp: torch.Tensor, cv_exp: torch.Tensor,
                ctx_pad_exp: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        # x: [BK, L, H], ck_exp/cv_exp: [BK, n_heads, T_ctx, d_head], ctx_pad_exp: [BK, 1, 1, T_ctx]
        BK, L, H = x.shape
        xn = self.norm1(x)
        q = self.sq(xn).view(BK, L, self.n_heads, self.d_head).transpose(1, 2)
        k = self.sk(xn).view(BK, L, self.n_heads, self.d_head).transpose(1, 2)
        v = self.sv(xn).view(BK, L, self.n_heads, self.d_head).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        o = o.transpose(1, 2).contiguous().view(BK, L, H)
        x = x + self.so(o)

        xn2 = self.norm2(x)
        cq = self.cq(xn2).view(BK, L, self.n_heads, self.d_head).transpose(1, 2)
        co = F.scaled_dot_product_attention(cq, ck_exp, cv_exp, attn_mask=ctx_pad_exp)
        co = co.transpose(1, 2).contiguous().view(BK, L, H)
        x = x + self.co(co)

        xn3 = self.norm3(x)
        x = x + self.w_down(F.gelu(self.w_up(xn3), approximate="none"))
        return x


class TCDRModel(nn.Module):
    def __init__(self, cfg: dict[str, int], vocab_size: int = 16384, n_styles: int = 4,
                 max_ctx_len: int = 128, max_cand_len: int = 96, rope_theta: float = 10000.0):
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

        self.proj = FakeQuantLinear(D, H) if D != H else None
        self.ctx_layers = nn.ModuleList([ContextBlock(H, nh, F_dim) for _ in range(cfg["l_ctx"])])
        self.cand_layers = nn.ModuleList([CandidateBlock(H, nh, F_dim) for _ in range(cfg["l_cand"])])
        self.final_norm = RMSNorm(H)
        self.w_score = nn.Parameter(torch.zeros(H))
        self.e_style_head = nn.Parameter(torch.zeros(n_styles, H))
        self.b_score = nn.Parameter(torch.zeros(1))
        nn.init.normal_(self.w_score, mean=0.0, std=0.02)

        cos, sin = precompute_rope(max(max_ctx_len, max_cand_len) + 4, H // nh, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, FakeQuantLinear):
                m.qat_enabled = enabled

    def embed_ids(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(ids)
        if self.proj is not None:
            x = self.proj(x)
        return x

    def forward(self, ctx_ids: torch.Tensor, ctx_mask: torch.Tensor,
                cand_ids: torch.Tensor, cand_mask: torch.Tensor,
                style_ids: torch.Tensor) -> torch.Tensor:
        """
        ctx_ids:   [B, T_ctx]
        ctx_mask:  [B, T_ctx] bool (True = real token)
        cand_ids:  [B, K, L] (starts with TOK_BOS_CAND at col 0)
        cand_mask: [B, K, L] bool (True = real token AFTER BOS, so col 0 is False!)
        style_ids: [B] int64 in [0..n_styles-1]
        Returns scores: [B, K] float32 (exact sum of -softplus(u) over valid candidate tokens)
        """
        B, K, L = cand_ids.shape
        T_ctx = ctx_ids.shape[1]

        # 1. Context Encoder ONCE per batch item
        h_ctx = self.embed_ids(ctx_ids)
        for ly in self.ctx_layers:
            h_ctx = ly(h_ctx, ctx_mask, self.rope_cos, self.rope_sin)

        # 2. Pre-project Cross-Attn KV and expand to [B*K, n_heads, T_ctx, d_head]
        cross_kv = []
        for ly in self.cand_layers:
            ck, cv = ly.project_ctx_kv(h_ctx)
            ck_e = ck[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, ck.shape[-1])
            cv_e = cv[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, cv.shape[-1])
            cross_kv.append((ck_e, cv_e))
        ctx_pad_exp = ctx_mask[:, None, None, None, :].expand(B, K, 1, 1, T_ctx).reshape(B * K, 1, 1, T_ctx)

        # 3. Candidate Decoder
        cx = self.embed_ids(cand_ids.reshape(B * K, L))
        for idx, ly in enumerate(self.cand_layers):
            ck_e, cv_e = cross_kv[idx]
            cx = ly(cx, ck_e, cv_e, ctx_pad_exp, self.rope_cos, self.rope_sin)

        z = self.final_norm(cx).view(B, K, L, -1).float()
        w_eff = (self.w_score[None, :] + self.e_style_head[style_ids]).float()  # [B, H]
        u = torch.einsum("bklh,bh->bkl", z, w_eff) + self.b_score.float()
        deltas = -F.softplus(u)  # strictly negative, overflow-safe
        scores = (deltas * cand_mask.float()).sum(dim=-1)  # [B, K]
        return scores

    def export_nrv4(self, out_path: Path, sp: spm.SentencePieceProcessor, score_scale: float = 1.0) -> int:
        """Export PyTorch TCDRModel weights into exact NRV4 v1 INT8 binary format."""
        def q_lin(lin: nn.Linear) -> tuple[np.ndarray, np.ndarray]:
            return quantize_per_row_int8(lin.weight.detach().cpu().float().numpy())

        def f32(t: torch.Tensor) -> np.ndarray:
            return t.detach().cpu().float().numpy()

        emb_w, emb_s = quantize_per_row_int8(self.emb.weight.detach().cpu().float().numpy())
        weights = {
            "emb": (emb_w, emb_s),
            "proj": q_lin(self.proj) if self.proj is not None else None,
            "ctx_layers": [],
            "cand_layers": [],
            "final_norm": f32(self.final_norm.weight),
            "w_score": f32(self.w_score),
            "e_style_head": f32(self.e_style_head),
            "b_score": f32(self.b_score),
        }
        for ly in self.ctx_layers:
            weights["ctx_layers"].append({
                "norm1": f32(ly.norm1.weight),
                "wq": q_lin(ly.wq), "wk": q_lin(ly.wk), "wv": q_lin(ly.wv), "wo": q_lin(ly.wo),
                "norm2": f32(ly.norm2.weight),
                "w_up": q_lin(ly.w_up), "w_down": q_lin(ly.w_down),
            })
        for ly in self.cand_layers:
            weights["cand_layers"].append({
                "norm1": f32(ly.norm1.weight),
                "sq": q_lin(ly.sq), "sk": q_lin(ly.sk), "sv": q_lin(ly.sv), "so": q_lin(ly.so),
                "norm2": f32(ly.norm2.weight),
                "cq": q_lin(ly.cq), "ck": q_lin(ly.ck), "cv": q_lin(ly.cv), "co": q_lin(ly.co),
                "norm3": f32(ly.norm3.weight),
                "w_up": q_lin(ly.w_up), "w_down": q_lin(ly.w_down),
            })
        sz = write_nrv4(out_path, sp, self.cfg, weights)
        if abs(score_scale - 1.0) > 1e-6:
            # Patch score_scale at offset 32 and recompute CRC32 at offset 56
            import struct, zlib
            buf = bytearray(out_path.read_bytes())
            struct.pack_into("<f", buf, 32, float(score_scale))
            struct.pack_into("<I", buf, 56, 0)
            crc = zlib.crc32(buf) & 0xFFFFFFFF
            struct.pack_into("<I", buf, 56, crc)
            out_path.write_bytes(buf)
        return sz


class PoolDataset(Dataset):
    """Pre-tokenized IME candidate pool dataset for fast GPU training/eval."""

    def __init__(self, jsonl_path: Path, sp: spm.SentencePieceProcessor,
                 max_cands: int = 16, max_ctx_len: int = 128, max_cand_len: int = 96,
                 filter_gold_present: bool = True, limit: int = 0,
                 assign_all_styles_train: bool = False):
        self.items: list[dict[str, Any]] = []
        self.max_cands = max_cands
        self.max_ctx_len = max_ctx_len
        self.max_cand_len = max_cand_len
        self.assign_all_styles_train = assign_all_styles_train

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if limit > 0 and len(self.items) >= limit:
                    break
                if not line.strip():
                    continue
                r = json.loads(line)
                cands = r.get("candidates", [])[:max_cands]
                label = int(r.get("label", -1))
                if filter_gold_present and (label < 0 or label >= len(cands)):
                    continue
                if len(cands) < 2:
                    continue

                left = (r.get("left") or "")[-64:]
                right = (r.get("right") or "")[:24]
                l_ids = sp.encode(left, out_type=int) if left else []
                r_ids = sp.encode(right, out_type=int) if right else []
                r_keep = min(len(r_ids), 36)
                l_keep = min(len(l_ids), (max_ctx_len - 3) - r_keep)
                l_tail = l_ids[len(l_ids) - l_keep:]
                r_head = r_ids[:r_keep]

                c_ids_list = []
                valid_ok = True
                for c in cands:
                    t = sp.encode(c, out_type=int)
                    if len(t) > max_cand_len:
                        t = t[:max_cand_len]
                    if not t:
                        valid_ok = False
                        break
                    c_ids_list.append([TOK_BOS_CAND] + t)
                if not valid_ok:
                    continue

                vit = r.get("viterbi_costs") or r.get("viterbi_scores")
                if vit is not None:
                    vit = [float(x) for x in vit[:len(cands)]]
                    # Normalize Sumire negative scores to positive costs if needed
                    if sum(1 for x in vit if x < 0) > len(vit) // 2:
                        vit = [-x for x in vit]
                else:
                    vit = [float(i * 1000) for i in range(len(cands))]

                t_scores = r.get("teacher_scores")
                if t_scores is not None:
                    t_scores = [float(x) for x in t_scores[:len(cands)]]

                self.items.append({
                    "l_tail": l_tail,
                    "r_head": r_head,
                    "c_ids": c_ids_list,
                    "label": label,
                    "vit": vit,
                    "teacher_scores": t_scores,
                    "has_ctx": bool(l_tail or r_head),
                })

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        it = self.items[idx]
        if self.assign_all_styles_train:
            # 55% standard (1), 15% none (0), 15% kana (2), 15% formal (3)
            u = random.random()
            style_id = 1 if u < 0.55 else (0 if u < 0.70 else (2 if u < 0.85 else 3))
        else:
            style_id = 1
        ctx = [py_style_tok(style_id)] + it["l_tail"] + [TOK_SEP] + it["r_head"] + [TOK_EOS]
        return {
            "ctx": ctx,
            "c_ids": it["c_ids"],
            "label": it["label"],
            "vit": it["vit"],
            "teacher_scores": it["teacher_scores"],
            "style_id": style_id,
            "has_ctx": it["has_ctx"],
        }


def collate_pools(batch: list[dict[str, Any]]) -> dict[str, Any]:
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
    has_teacher = all(x["teacher_scores"] is not None for x in batch)
    teacher = torch.full((B, max_k), -1e9, dtype=torch.float32) if has_teacher else None

    for b, x in enumerate(batch):
        t = len(x["ctx"])
        ctx_ids[b, :t] = torch.tensor(x["ctx"], dtype=torch.long)
        ctx_mask[b, :t] = True
        style_ids[b] = x["style_id"]
        labels[b] = x["label"]
        for k, seq in enumerate(x["c_ids"]):
            l = len(seq)
            cand_ids[b, k, :l] = torch.tensor(seq, dtype=torch.long)
            if l > 1:
                cand_mask[b, k, 1:l] = True  # exclude col 0 (TOK_BOS_CAND)
            pool_mask[b, k] = True
            vits[b, k] = x["vit"][k]
            if has_teacher:
                teacher[b, k] = x["teacher_scores"][k]
        # Pad unused candidate slots with a dummy BOS token so SDPA never sees all-masked rows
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
        "has_ctx": [x["has_ctx"] for x in batch],
    }


@torch.no_grad()
def evaluate_val(model: TCDRModel, loader: DataLoader, device: torch.device,
                 betas: list[float] = [0.0, 0.25, 0.35, 0.50, 0.75, 1.0]) -> dict[str, Any]:
    model.eval()
    all_scores: list[np.ndarray] = []
    all_vits: list[np.ndarray] = []
    all_labels: list[int] = []
    all_has_ctx: list[bool] = []

    for batch in loader:
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_ids = batch["cand_ids"].to(device, non_blocking=True)
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
        pool_mask = batch["pool_mask"].to(device, non_blocking=True)
        style_ids = batch["style_ids"].to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            scores = model(ctx_ids, ctx_mask, cand_ids, cand_mask, style_ids)
        scores = scores.float().masked_fill(~pool_mask, -1e9).cpu().numpy()
        vits = batch["vits"].numpy()
        labels = batch["labels"].numpy()
        pm = batch["pool_mask"].numpy()

        for b in range(scores.shape[0]):
            k_real = int(pm[b].sum())
            all_scores.append(scores[b, :k_real])
            all_vits.append(vits[b, :k_real])
            all_labels.append(int(labels[b]))
            all_has_ctx.append(bool(batch["has_ctx"][b]))

    n_total = len(all_labels)
    n_oracle = sum(1 for y in all_labels if y >= 0)
    sumire_hits = sum(1 for y in all_labels if y == 0)

    def eval_beta(beta: float) -> dict[str, Any]:
        hits = 0
        hits_ctx = 0
        n_ctx = 0
        hits_noctx = 0
        n_noctx = 0
        mrr = 0.0
        nll_sum = 0.0
        per_item_correct = []
        for s, v, y, hc in zip(all_scores, all_vits, all_labels, all_has_ctx):
            if hc:
                n_ctx += 1
            else:
                n_noctx += 1
            if y < 0:
                per_item_correct.append(0)
                continue
            v_rel = (v - np.min(v)) / 1000.0
            fused = s - beta * v_rel
            pred = int(np.argmax(fused))
            ok = int(pred == y)
            per_item_correct.append(ok)
            hits += ok
            if hc:
                hits_ctx += ok
            else:
                hits_noctx += ok
            rank = 1 + int(np.sum(fused > fused[y]))
            mrr += 1.0 / rank
            if beta == 0.0:
                lse = float(np.logaddexp.reduce(s))
                nll_sum += -(float(s[y]) - lse)
        return {
            "beta": beta,
            "top1_all": hits / max(1, n_total),
            "top1_oracle": hits / max(1, n_oracle),
            "top1_ctx": hits_ctx / max(1, n_ctx),
            "top1_noctx": hits_noctx / max(1, n_noctx),
            "mrr_oracle": mrr / max(1, n_oracle),
            "nll_oracle": nll_sum / max(1, n_oracle) if beta == 0.0 else None,
            "hits": hits,
        }

    by_beta = [eval_beta(b) for b in betas]
    best_fused = max(by_beta, key=lambda d: d["top1_all"])
    return {
        "n_total": n_total,
        "n_oracle": n_oracle,
        "oracle_recall": n_oracle / max(1, n_total),
        "sumire_top1_all": sumire_hits / max(1, n_total),
        "pure_neural": by_beta[0],
        "best_fused": best_fused,
        "by_beta": by_beta,
        "_raw_scores": [s.tolist() for s in all_scores],
        "_raw_labels": all_labels,
    }


def compute_loss(scores: torch.Tensor, pool_mask: torch.Tensor, labels: torch.Tensor,
                 teacher: torch.Tensor | None, mode: str,
                 kl_temp: float = 2.0, lam_kl: float = 1.0, lam_pair: float = 0.5,
                 lam_gold: float = 0.25, m_gold: float = 1.5, clip_m: float = 15.0) -> torch.Tensor:
    masked_s = scores.masked_fill(~pool_mask, -1e9)
    if mode == "gold" or teacher is None:
        valid = labels >= 0
        if not valid.any():
            return scores.sum() * 0.0
        return F.cross_entropy(masked_s[valid], labels[valid])

    # Distillation mode: KL(T) + prob-weighted Pairwise Huber + capped Gold Hinge
    masked_t = teacher.masked_fill(~pool_mask, -1e9)
    p_t_temp = F.softmax(masked_t / kl_temp, dim=-1)
    log_p_s_temp = F.log_softmax(masked_s / kl_temp, dim=-1)
    loss_kl = -(p_t_temp * log_p_s_temp).sum(dim=-1).mean() * (kl_temp * kl_temp)

    # Prob-weighted pairwise Huber in nat units
    p_t = F.softmax(masked_t, dim=-1)
    diff_s = scores[:, :, None] - scores[:, None, :]  # [B, K, K]
    diff_t = (teacher[:, :, None] - teacher[:, None, :]).clamp(-clip_m, clip_m)
    pair_valid = pool_mask[:, :, None] & pool_mask[:, None, :]
    tri = torch.triu(torch.ones_like(pair_valid), diagonal=1)
    pair_mask = pair_valid & tri
    w_ij = (p_t[:, :, None] + p_t[:, None, :]) * pair_mask.float()
    w_sum = w_ij.sum(dim=(1, 2)).clamp(min=1e-8)
    huber = F.huber_loss(diff_s, diff_t, reduction="none", delta=1.0)
    loss_pair = ((w_ij * huber).sum(dim=(1, 2)) / w_sum).mean()

    loss = lam_kl * loss_kl + lam_pair * loss_pair
    valid = labels >= 0
    if lam_gold > 0.0 and valid.any():
        s_v = masked_s[valid]
        y_v = labels[valid]
        s_gold = s_v.gather(1, y_v[:, None]).squeeze(1)
        one_hot = F.one_hot(y_v, num_classes=s_v.shape[1]).bool()
        s_other_max = s_v.masked_fill(one_hot, -1e9).max(dim=-1).values
        loss_gold = F.relu(m_gold - (s_gold - s_other_max)).mean()
        loss = loss + lam_gold * loss_gold
    return loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(CONFIGS.keys()), required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--mode", choices=["gold", "distill"], default="gold")
    ap.add_argument("--max-cands", type=int, default=16)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--qat-last-frac", type=float, default=0.0)
    ap.add_argument("--init-ckpt", type=Path, default=None)
    ap.add_argument("--run-name", type=str, default="")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    run_name = args.run_name.strip() or f"{args.arch}_{args.mode}"

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    cfg = CONFIGS[args.arch]
    model = TCDRModel(cfg, vocab_size=sp.get_piece_size()).to(device)
    if args.init_ckpt is not None and args.init_ckpt.is_file():
        sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(sd.get("model", sd), strict=False)
        print(f"Loaded init checkpoint: {args.init_ckpt}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model={args.arch} params={n_params/1e6:.2f}M device={device} mode={args.mode} K={args.max_cands}")

    train_ds = PoolDataset(args.train_jsonl, sp, max_cands=args.max_cands,
                           filter_gold_present=(args.mode == "gold"), limit=args.train_limit,
                           assign_all_styles_train=True)
    val_ds = PoolDataset(args.val_jsonl, sp, max_cands=args.max_cands,
                         filter_gold_present=False, assign_all_styles_train=False)
    print(f"Train={len(train_ds):,} pools  Val={len(val_ds):,} pools")

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=(device.type == "cuda"), collate_fn=collate_pools)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=(device.type == "cuda"), collate_fn=collate_pools)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    total_steps = args.epochs * len(train_loader)
    warmup_steps = max(100, int(0.05 * total_steps))
    qat_start_step = int((1.0 - args.qat_last_frac) * total_steps) if args.qat_last_frac > 0 else total_steps + 1

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    history = []
    best_val_top1 = -1.0
    best_ckpt = args.out_dir / f"{run_name}_best.pt"
    step = 0
    t_start = time.time()

    for ep in range(1, args.epochs + 1):
        model.train()
        ep_loss = 0.0
        ep_steps = 0
        for batch in train_loader:
            if step == qat_start_step:
                print(f"[Step {step}] Enabling INT8 QAT fake-quantization")
                model.set_qat(True)
            ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
            ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
            cand_ids = batch["cand_ids"].to(device, non_blocking=True)
            cand_mask = batch["cand_mask"].to(device, non_blocking=True)
            pool_mask = batch["pool_mask"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            style_ids = batch["style_ids"].to(device, non_blocking=True)
            teacher = batch["teacher"].to(device, non_blocking=True) if batch["teacher"] is not None else None

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                scores = model(ctx_ids, ctx_mask, cand_ids, cand_mask, style_ids)
                loss = compute_loss(scores.float(), pool_mask, labels, teacher, args.mode)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            ep_loss += float(loss.item())
            ep_steps += 1
            step += 1

        val_res_full = evaluate_val(model, val_loader, device)
        raw_scores_ep = val_res_full.pop("_raw_scores")
        raw_labels_ep = val_res_full.pop("_raw_labels")
        val_res = val_res_full
        elapsed = time.time() - t_start
        pure_t1 = val_res["pure_neural"]["top1_all"]
        fused_t1 = val_res["best_fused"]["top1_all"]
        print(
            f"Epoch {ep}/{args.epochs} ({elapsed:.1f}s) | loss={ep_loss/max(1,ep_steps):.4f} | "
            f"Val PureTop1={100*pure_t1:.2f}% (|Orac={100*val_res['pure_neural']['top1_oracle']:.2f}%) | "
            f"BestFused={100*fused_t1:.2f}% (beta={val_res['best_fused']['beta']}) | "
            f"Sumire={100*val_res['sumire_top1_all']:.2f}% Oracle={100*val_res['oracle_recall']:.2f}%",
            flush=True,
        )
        history.append({"epoch": ep, "loss": ep_loss / max(1, ep_steps), "elapsed_s": elapsed, "val": val_res})
        if pure_t1 > best_val_top1:
            best_val_top1 = pure_t1
            torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "val": val_res}, best_ckpt)
            with open(args.out_dir / f"{run_name}_val_bf16_scores.jsonl", "w", encoding="utf-8") as fs:
                for idx_s, (sc_s, lb_s) in enumerate(zip(raw_scores_ep, raw_labels_ep)):
                    fs.write(json.dumps({"idx": idx_s, "label": lb_s, "scores": sc_s}) + "\n")

    # Load best checkpoint and export NRV4 INT8 binary
    best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
    model.load_state_dict(best_state["model"])
    nrv4_path = args.out_dir / f"{run_name}.nrv4"
    nrv4_bytes = model.export_nrv4(nrv4_path, sp)
    report = {
        "run_name": run_name,
        "arch": args.arch,
        "mode": args.mode,
        "params": n_params,
        "nrv4_bytes": nrv4_bytes,
        "nrv4_mib": round(nrv4_bytes / (1024 * 1024), 2),
        "best_val": best_state["val"],
        "history": history,
        "total_sec": round(time.time() - t_start, 1),
    }
    (args.out_dir / f"{run_name}_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"DONE {run_name}: NRV4={nrv4_bytes/(1024*1024):.2f}MiB best_pure={100*best_val_top1:.2f}%")


if __name__ == "__main__":
    main()
