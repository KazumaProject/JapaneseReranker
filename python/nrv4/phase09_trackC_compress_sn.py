#!/usr/bin/env python3
"""
Phase 0.9 Track C — Pretrained Llama Compression + Self-Normalized LM Head (NRV4-SNLM).

Compresses pretrained Nazuna Llama checkpoints (`v6_xsmall` 33M 6L / `v6_small` 85M 12L) into
ultra-compact, pure C++17 NEON/SDOT rerankers (8–18 MiB, ~2–6 ms on Pixel 6 CPU):
  1. Layer Pruning         : Drop least-important middle layers (cosine-similarity / importance ranking).
  2. Width (FFN) Pruning   : Activation-weighted SwiGLU channel pruning (`2048 -> 1024 / 1280`).
  3. Embedding SVD         : Low-rank factorization `E ≈ U_q @ V` (eliminates full V*H table bloat).
  4. Weight Sharing (opt.) : Adjacent-layer weight tying ablation (`--weight-share`).
  5. Self-Normalized Head  : Replace full 16k/32k-vocab softmax LM head with
                             `s_sn(y_t | h_t) = ((h_t @ V^T) · U[y_t]) - logZ_hat(h_t)`
                             where `logZ_hat(h_t)` is a tiny 2-layer MLP (`H -> 64 -> 1`),
                             cutting output-head MACs by >200x (ZERO full-vocab matvec at inference!).
  6. Recovery + Sumire KD  : Stage C1: Prose Causal LM KD + exact-vs-SN logZ MSE calibration;
                             Stage C2: Sumire candidate-pool Listwise KL + Gold CE + auxiliary LM loss.
  7. Mixed INT4/INT8 Export: Exports custom `NRV4-SNLM` (`SNLM` magic, Q4_0 linear layers + INT8 SVD
                             embeddings + F32 norms/SN-MLP + embedded SentencePiece vocab) for pure
                             C++17 NEON/SDOT inference with Prefix KV Cache + Candidate Trie!

Evaluation follows strict zero-leakage rules:
  - Fusion beta calibrated ONLY on `calib_2k_from_train.jsonl`
  - Early stopping ONLY on internal `Val 2k`
  - Final reporting on AJIMEE v1 (200), AJIMEE v2 (ALL 628 / dev 298 / test 130),
    Anthy Bidirectional (1,747), Anthy Left-Only (1,747), and Val 2k (2,000),
    comparing BOTH Exact Softmax AND SN-Head on identical weights (plus logZ MAE/RMSE)!
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import struct
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file as load_safetensors
from torch.utils.data import DataLoader, Dataset

SNLM_MAGIC = 0x4D4C4E53  # 'SNLM' little-endian
SNLM_VERSION = 1
SNLM_LOGZ_HIDDEN = 64
Q4_BLOCK_SIZE = 32


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def align64(n: int) -> int:
    return (n + 63) & ~63


def load_jsonl(p: Path, limit: int = 0) -> list[dict[str, Any]]:
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
            if limit > 0 and len(out) >= limit:
                break
    return out


def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if la == 0:
        return lb
    if lb == 0:
        return la
    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1))
        prev = curr
    return prev[lb]


# ---------------------------------------------------------------------------
# Pure-PyTorch Llama + Factorized Embedding + Self-Normalized Head (NRV4-SNLM)
# ---------------------------------------------------------------------------

class LlamaRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight


def precompute_rope_llama(max_len: int, head_dim: int, theta: float = 10000.0) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    t = torch.arange(max_len, dtype=torch.float32)
    angles = torch.outer(t, freqs)  # [T, head_dim/2]
    return torch.cos(angles), torch.sin(angles)


def apply_rope_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, pos_offset: int = 0) -> torch.Tensor:
    """HF Llama NeoX-style half-split RoPE: x shape [B, H, T, D]."""
    T = x.shape[2]
    D2 = x.shape[3] // 2
    c = cos[pos_offset : pos_offset + T][None, None, :, :].to(x.dtype)
    s = sin[pos_offset : pos_offset + T][None, None, :, :].to(x.dtype)
    x1, x2 = x[..., :D2], x[..., D2:]
    return torch.cat([x1 * c - x2 * s, x2 * c + x1 * s], dim=-1)


class SNLMBlock(nn.Module):
    def __init__(self, hidden: int, n_heads: int, n_kv_heads: int, ffn_dim: int, eps: float = 1e-5):
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden // n_heads
        self.norm1 = LlamaRMSNorm(hidden, eps)
        self.wq = nn.Linear(hidden, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(hidden, n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(n_heads * self.head_dim, hidden, bias=False)
        self.norm2 = LlamaRMSNorm(hidden, eps)
        self.w_gate = nn.Linear(hidden, ffn_dim, bias=False)
        self.w_up = nn.Linear(hidden, ffn_dim, bias=False)
        self.w_down = nn.Linear(ffn_dim, hidden, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: tuple[torch.Tensor, torch.Tensor] | None = None,
        pos_offset: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor] | None]:
        B, T, H = x.shape
        h = self.norm1(x)
        q = self.wq(h).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(h).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = apply_rope_half(q, cos, sin, pos_offset=pos_offset)
        k = apply_rope_half(k, cos, sin, pos_offset=pos_offset)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v) if use_cache else None

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k_att = k.repeat_interleave(rep, dim=1)
            v_att = v.repeat_interleave(rep, dim=1)
        else:
            k_att, v_att = k, v

        if past_kv is None:
            att = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=True)
        else:
            S = k_att.shape[2]
            if T == 1:
                att = F.scaled_dot_product_attention(q, k_att, v_att, is_causal=False)
            else:
                past_len = S - T
                mask = torch.zeros((T, S), dtype=q.dtype, device=q.device)
                causal = torch.triu(torch.full((T, T), float("-inf"), dtype=q.dtype, device=q.device), diagonal=1)
                mask[:, past_len:] = causal
                att = F.scaled_dot_product_attention(q, k_att, v_att, attn_mask=mask)

        att = att.transpose(1, 2).contiguous().view(B, T, H)
        x = x + self.wo(att)
        h2 = self.norm2(x)
        x = x + self.w_down(F.silu(self.w_gate(h2)) * self.w_up(h2))
        return x, present_kv


class FactorizedEmbedding(nn.Module):
    """Low-rank embedding E ≈ U @ V (rank r <= H). When r == 0, stores exact full [V, H]."""

    def __init__(self, vocab_size: int, hidden: int, rank: int = 0):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden = hidden
        self.rank = rank
        if rank > 0 and rank < hidden:
            self.u = nn.Embedding(vocab_size, rank)
            self.v = nn.Linear(rank, hidden, bias=False)
        else:
            self.rank = 0
            self.u = nn.Embedding(vocab_size, hidden)
            self.v = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.u(ids)
        return self.v(x) if self.v is not None else x

    def full_weight(self) -> torch.Tensor:
        if self.v is None:
            return self.u.weight
        return F.linear(self.u.weight, self.v.weight)

    def target_dot(self, h: torch.Tensor, target_ids: torch.Tensor) -> torch.Tensor:
        """Compute exact dot(h, E[target_ids]) in O(rank) without materializing [V, H]!!"""
        if self.v is None:
            e = self.u(target_ids)
            return (h * e).sum(dim=-1)
        # h: [..., H], v.weight: [H, r] -> proj = h @ v.weight -> [..., r]
        proj = torch.matmul(h, self.v.weight)
        u_t = self.u(target_ids)
        return (proj * u_t).sum(dim=-1)


class CompressedSNLM(nn.Module):
    """Compressed Pretrained Llama with Optional Embedding SVD, Weight Sharing, and SN-Head."""

    def __init__(
        self,
        vocab_size: int,
        hidden: int,
        n_layers: int,
        n_heads: int,
        n_kv_heads: int,
        ffn_dim: int,
        emb_rank: int = 0,
        tie_embeddings: bool = True,
        weight_share_pairs: bool = False,
        rope_theta: float = 10000.0,
        rms_eps: float = 1e-5,
        max_seq_len: int = 512,
    ):
        super().__init__()
        self.cfg = {
            "vocab_size": vocab_size,
            "hidden_size": hidden,
            "n_layers": n_layers,
            "n_heads": n_heads,
            "n_kv_heads": n_kv_heads,
            "ffn_dim": ffn_dim,
            "emb_rank": emb_rank,
            "tie_embeddings": tie_embeddings,
            "weight_share_pairs": weight_share_pairs,
            "rope_theta": rope_theta,
            "rms_eps": rms_eps,
            "max_seq_len": max_seq_len,
        }
        self.tok_emb = FactorizedEmbedding(vocab_size, hidden, rank=emb_rank)
        if weight_share_pairs:
            # Share unique physical layers across adjacent pairs (2x memory reduction in backbone)
            n_unique = (n_layers + 1) // 2
            uniq = nn.ModuleList([SNLMBlock(hidden, n_heads, n_kv_heads, ffn_dim, rms_eps) for _ in range(n_unique)])
            self.unique_layers = uniq
            self.layer_map = [min(i // 2, n_unique - 1) for i in range(n_layers)]
        else:
            self.unique_layers = nn.ModuleList([SNLMBlock(hidden, n_heads, n_kv_heads, ffn_dim, rms_eps) for _ in range(n_layers)])
            self.layer_map = list(range(n_layers))

        self.final_norm = LlamaRMSNorm(hidden, rms_eps)
        self.out_emb = None if tie_embeddings else FactorizedEmbedding(vocab_size, hidden, rank=emb_rank)
        # Tiny 2-layer Self-Normalizing logZ predictor: H -> 64 -> 1
        self.logz_w1 = nn.Linear(hidden, SNLM_LOGZ_HIDDEN, bias=True)
        self.logz_w2 = nn.Linear(SNLM_LOGZ_HIDDEN, 1, bias=True)
        nn.init.normal_(self.logz_w1.weight, std=0.02)
        nn.init.zeros_(self.logz_w1.bias)
        nn.init.normal_(self.logz_w2.weight, std=0.02)
        nn.init.constant_(self.logz_w2.bias, math.log(float(vocab_size)))

        cos, sin = precompute_rope_llama(max_seq_len + 8, hidden // n_heads, rope_theta)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def output_head_emb(self) -> FactorizedEmbedding:
        return self.tok_emb if self.out_emb is None else self.out_emb

    def predict_logz(self, h: torch.Tensor) -> torch.Tensor:
        return self.logz_w2(F.silu(self.logz_w1(h.float()))).squeeze(-1)

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        past_kvs: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        pos_offset: int = 0,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x = self.tok_emb(input_ids)
        new_kvs = [] if use_cache else None
        for idx, u_idx in enumerate(self.layer_map):
            pkv = past_kvs[idx] if past_kvs is not None else None
            x, nkv = self.unique_layers[u_idx](x, self.rope_cos, self.rope_sin, past_kv=pkv, pos_offset=pos_offset, use_cache=use_cache)
            if use_cache:
                new_kvs.append(nkv)
        return self.final_norm(x), new_kvs

    def forward_lm(self, input_ids: torch.Tensor, targets: torch.Tensor, sn_lambda: float = 0.15) -> dict[str, torch.Tensor]:
        """Causal LM loss + exact logSumExp MSE supervision for SN-Head."""
        h, _ = self.forward_hidden(input_ids)
        with torch.amp.autocast(device_type=input_ids.device.type, enabled=False):
            valid = targets != -100
            h_v = h[valid].float()
            y_v = targets[valid]
            out_w = self.output_head_emb().full_weight().float()
            logits = F.linear(h_v, out_w)
            ce = F.cross_entropy(logits, y_v)
            exact_lse = torch.logsumexp(logits, dim=-1)
            pred_lse = self.predict_logz(h_v)
            sn_mse = F.mse_loss(pred_lse, exact_lse)
            return {
                "loss": ce + sn_lambda * sn_mse,
                "ce_tensor": ce,
                "sn_mse_tensor": sn_mse,
                "ce": ce.detach(),
                "sn_mse": sn_mse.detach(),
                "sn_mae": (pred_lse - exact_lse).detach().abs().mean(),
                "logits": logits,
                "exact_lse": exact_lse.detach(),
            }

    def score_candidates_batch(
        self,
        prefix_ids: list[int],
        cand_id_lists: list[list[int]],
        suffix_ids: list[int],
        mode: str = "sn",
        device: torch.device = torch.device("cpu"),
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Score K candidates for ONE prompt with Prefix KV Cache!
        Follows exact Nazuna prompt protocol:
            [BOS] + left_ctx_tokens + cand_tokens + right_ctx_tokens
        Scores tokens from start of cand_tokens through end of right_ctx_tokens (exact match to Nazuna).
        Returns (scores [K], optional abs_logz_err_mean).
        """
        K = len(cand_id_lists)
        if K == 0:
            return torch.zeros(0, device=device), None
        # 1. Encode prefix ONCE -> KV cache [1, n_kv, P, hd]
        p_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        h_pref, kvs = self.forward_hidden(p_t, use_cache=True)
        P = len(prefix_ids)
        h_last_pref = h_pref[:, -1:, :].expand(K, 1, -1)  # predicts first token of candidate!

        # 2. Batch all K candidate + suffix continuations
        conts = [c + suffix_ids for c in cand_id_lists]
        max_c = max(len(c) for c in conts)
        if max_c == 0:
            return torch.zeros(K, device=device), None

        # Expand prefix KV cache across K
        exp_kvs = [(k.expand(K, -1, -1, -1).contiguous(), v.expand(K, -1, -1, -1).contiguous()) for k, v in kvs]
        pad_id = 0
        c_in = torch.full((K, max_c), pad_id, dtype=torch.long, device=device)
        c_mask = torch.zeros((K, max_c), dtype=torch.bool, device=device)
        for k, seq in enumerate(conts):
            c_in[k, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
            c_mask[k, : len(seq)] = True

        # Need hidden states for positions P-1 .. P+max_c-2 to predict tokens c_in[:, 0..max_c-1]
        if max_c > 1:
            h_cont, _ = self.forward_hidden(c_in[:, :-1], past_kvs=exp_kvs, pos_offset=P, use_cache=False)
            h_all = torch.cat([h_last_pref, h_cont], dim=1)  # [K, max_c, H]
        else:
            h_all = h_last_pref

        o_emb = self.output_head_emb()
        # Run scoring head strictly in FP32 (autocast disabled) to avoid BF16/FP32 dtype mismatches!
        with torch.amp.autocast(device_type=device.type, enabled=False):
            if mode == "sn":
                num = o_emb.target_dot(h_all.float(), c_in).float()
                logz = self.predict_logz(h_all.float()).float()
                step = (num - logz) * c_mask.float()
                return step.sum(dim=-1), None

            # Exact softmax (or both)
            h_flat = h_all[c_mask].float()
            y_flat = c_in[c_mask]
            out_w = o_emb.full_weight().float()
            logits = F.linear(h_flat, out_w)
            exact_lse = torch.logsumexp(logits, dim=-1).float()
            num_flat = o_emb.target_dot(h_flat, y_flat).float()
            step_ex = torch.zeros((K, max_c), dtype=torch.float32, device=device)
            step_ex[c_mask] = (num_flat - exact_lse).float()
            sc_ex = step_ex.sum(dim=-1)
            if mode == "exact":
                return sc_ex, None

            # mode == 'both'
            pred_lse = self.predict_logz(h_flat).float()
            step_sn = torch.zeros((K, max_c), dtype=torch.float32, device=device)
            step_sn[c_mask] = (num_flat - pred_lse).float()
            sc_sn = step_sn.sum(dim=-1)
            mae = (pred_lse - exact_lse).abs().mean()
            return (sc_sn, sc_ex), mae


# ---------------------------------------------------------------------------
# Pretrained Weight Loading + Structured Pruning + SVD Compression
# ---------------------------------------------------------------------------

def compress_from_pretrained_hf(
    hf_dir: Path,
    keep_layers: list[int],
    target_ffn: int,
    emb_rank: int,
    weight_share_pairs: bool,
    target_hidden: int = 0,
    target_heads: int = 0,
    target_kv_heads: int = 0,
    calib_token_seqs: list[list[int]] | None = None,
    device: torch.device = torch.device("cpu"),
) -> CompressedSNLM:
    """Load HF Llama safetensors -> apply Layer Pruning + Width Pruning + Activation-Weighted FFN Pruning + SVD Emb."""
    cfg = json.loads((hf_dir / "config.json").read_text())
    sd = load_safetensors(str(hf_dir / "model.safetensors"))

    V = int(cfg["vocab_size"])
    src_H = int(cfg["hidden_size"])
    src_heads = int(cfg["num_attention_heads"])
    src_kv = int(cfg["num_key_value_heads"])
    src_hd = src_H // src_heads
    src_ffn = int(cfg["intermediate_size"])
    tie = bool(cfg.get("tie_word_embeddings", True))
    eps = float(cfg.get("rms_norm_eps", 1e-5))
    theta = float(cfg.get("rope_parameters", {}).get("rope_theta", cfg.get("rope_theta", 10000.0)))

    H = target_hidden if (target_hidden > 0 and target_hidden < src_H) else src_H
    n_heads = target_heads if (target_heads > 0 and target_heads <= src_heads) else (H // src_hd)
    n_kv = target_kv_heads if (target_kv_heads > 0 and target_kv_heads <= src_kv) else min(src_kv, n_heads)
    assert H == n_heads * src_hd, f"target_hidden ({H}) must equal target_heads ({n_heads}) * head_dim ({src_hd})"
    assert n_heads % n_kv == 0

    # Width channel selection (importance = final_norm * emb_std + layer norm weights)
    if H < src_H:
        emb_w = sd["model.embed_tokens.weight"].float()
        h_imp = emb_w.std(dim=0) * sd["model.norm.weight"].float().abs()
        for l_idx in keep_layers:
            p = f"model.layers.{l_idx}"
            h_imp = h_imp + sd[f"{p}.input_layernorm.weight"].float().abs() + sd[f"{p}.post_attention_layernorm.weight"].float().abs()
        h_idx = torch.topk(h_imp, k=H, largest=True).indices.sort().values
    else:
        h_idx = None

    # 1. Measure activation-weighted SwiGLU channel importance on calibration sequences (if pruning FFN)
    ffn_importance: dict[int, torch.Tensor] = {}
    if target_ffn < src_ffn:
        if calib_token_seqs:
            # Lightweight forward through source layers on CPU/GPU to measure E[|silu(gate)*up|] * ||w_down||_2
            with torch.no_grad():
                e_w = sd["model.embed_tokens.weight"].float().to(device)
                cos, sin = precompute_rope_llama(256, src_hd, theta)
                cos, sin = cos.to(device), sin.to(device)
                seqs = calib_token_seqs[:32]
                ml = min(128, max(len(s) for s in seqs))
                inp = torch.zeros((len(seqs), ml), dtype=torch.long, device=device)
                for i, s in enumerate(seqs):
                    inp[i, : min(ml, len(s))] = torch.tensor(s[:ml], dtype=torch.long, device=device)
                x = F.embedding(inp, e_w)
                max_l = max(keep_layers)
                for l_idx in range(max_l + 1):
                    p = f"model.layers.{l_idx}"
                    w_n1 = sd[f"{p}.input_layernorm.weight"].float().to(device)
                    h = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w_n1
                    B, T, _ = h.shape
                    q = F.linear(h, sd[f"{p}.self_attn.q_proj.weight"].float().to(device)).view(B, T, src_heads, src_hd).transpose(1, 2)
                    k = F.linear(h, sd[f"{p}.self_attn.k_proj.weight"].float().to(device)).view(B, T, src_kv, src_hd).transpose(1, 2)
                    v = F.linear(h, sd[f"{p}.self_attn.v_proj.weight"].float().to(device)).view(B, T, src_kv, src_hd).transpose(1, 2)
                    q = apply_rope_half(q, cos, sin)
                    k = apply_rope_half(k, cos, sin)
                    if src_kv != src_heads:
                        k = k.repeat_interleave(src_heads // src_kv, dim=1)
                        v = v.repeat_interleave(src_heads // src_kv, dim=1)
                    att = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).contiguous().view(B, T, src_H)
                    x = x + F.linear(att, sd[f"{p}.self_attn.o_proj.weight"].float().to(device))
                    w_n2 = sd[f"{p}.post_attention_layernorm.weight"].float().to(device)
                    h2 = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) * w_n2
                    wg = sd[f"{p}.mlp.gate_proj.weight"].float().to(device)
                    wu = sd[f"{p}.mlp.up_proj.weight"].float().to(device)
                    wd = sd[f"{p}.mlp.down_proj.weight"].float().to(device)
                    act = F.silu(F.linear(h2, wg)) * F.linear(h2, wu)
                    if l_idx in keep_layers:
                        imp = act.abs().mean(dim=(0, 1)) * wd.norm(dim=0)
                        ffn_importance[l_idx] = imp.cpu()
                    x = x + F.linear(act, wd)
        else:
            for l_idx in keep_layers:
                p = f"model.layers.{l_idx}"
                wg = sd[f"{p}.mlp.gate_proj.weight"].float()
                wu = sd[f"{p}.mlp.up_proj.weight"].float()
                wd = sd[f"{p}.mlp.down_proj.weight"].float()
                ffn_importance[l_idx] = wg.norm(dim=1) * wu.norm(dim=1) * wd.norm(dim=0)

    model = CompressedSNLM(
        vocab_size=V,
        hidden=H,
        n_layers=len(keep_layers),
        n_heads=n_heads,
        n_kv_heads=n_kv,
        ffn_dim=target_ffn,
        emb_rank=emb_rank,
        tie_embeddings=tie,
        weight_share_pairs=weight_share_pairs,
        rope_theta=theta,
        rms_eps=eps,
    )

    def load_emb(target_mod: FactorizedEmbedding, src_w: torch.Tensor):
        w = src_w.float()
        if h_idx is not None:
            w = w[:, h_idx]
        if target_mod.v is None:
            target_mod.u.weight.data.copy_(w)
            return
        r = target_mod.rank
        U, S, Vh = torch.linalg.svd(w, full_matrices=False)
        s_half = torch.sqrt(S[:r].clamp(min=1e-12))
        u_mat = U[:, :r] * s_half[None, :]
        v_mat = Vh[:r, :].T * s_half[None, :]
        target_mod.u.weight.data.copy_(u_mat)
        target_mod.v.weight.data.copy_(v_mat)

    with torch.no_grad():
        load_emb(model.tok_emb, sd["model.embed_tokens.weight"])
        if model.out_emb is not None and "lm_head.weight" in sd:
            load_emb(model.out_emb, sd["lm_head.weight"])
        fn_w = sd["model.norm.weight"].float()
        model.final_norm.weight.data.copy_(fn_w[h_idx] if h_idx is not None else fn_w)

        seen_unique = set()
        for dst_i, src_l in enumerate(keep_layers):
            u_idx = model.layer_map[dst_i]
            if u_idx in seen_unique:
                continue
            seen_unique.add(u_idx)
            blk = model.unique_layers[u_idx]
            p = f"model.layers.{src_l}"
            n1 = sd[f"{p}.input_layernorm.weight"].float()
            n2 = sd[f"{p}.post_attention_layernorm.weight"].float()
            wq = sd[f"{p}.self_attn.q_proj.weight"].float()
            wk = sd[f"{p}.self_attn.k_proj.weight"].float()
            wv = sd[f"{p}.self_attn.v_proj.weight"].float()
            wo = sd[f"{p}.self_attn.o_proj.weight"].float()
            wg = sd[f"{p}.mlp.gate_proj.weight"].float()
            wu = sd[f"{p}.mlp.up_proj.weight"].float()
            wd = sd[f"{p}.mlp.down_proj.weight"].float()

            if n_heads < src_heads:
                # Select top-importance attention heads preserving exact head_dim=64 for RoPE compatibility
                wq_h = wq.view(src_heads, src_hd, src_H).norm(dim=(1, 2))
                wo_h = wo.view(src_H, src_heads, src_hd).norm(dim=(0, 2))
                keep_h = torch.topk(wq_h * wo_h, k=n_heads, largest=True).indices.sort().values
                q_ch = torch.cat([torch.arange(int(hi) * src_hd, (int(hi) + 1) * src_hd) for hi in keep_h])
                if src_kv == src_heads and n_kv == n_heads:
                    kv_ch = q_ch
                else:
                    wk_h = wk.view(src_kv, src_hd, src_H).norm(dim=(1, 2))
                    wv_h = wv.view(src_kv, src_hd, src_H).norm(dim=(1, 2))
                    keep_kv = torch.topk(wk_h * wv_h, k=n_kv, largest=True).indices.sort().values
                    kv_ch = torch.cat([torch.arange(int(ki) * src_hd, (int(ki) + 1) * src_hd) for ki in keep_kv])
                wq = wq[q_ch, :]
                wk = wk[kv_ch, :]
                wv = wv[kv_ch, :]
                wo = wo[:, q_ch]

            if h_idx is not None:
                n1 = n1[h_idx]
                n2 = n2[h_idx]
                wq = wq[:, h_idx]
                wk = wk[:, h_idx]
                wv = wv[:, h_idx]
                wo = wo[h_idx, :]
                wg = wg[:, h_idx]
                wu = wu[:, h_idx]
                wd = wd[h_idx, :]

            if target_ffn < src_ffn:
                top_idx = torch.topk(ffn_importance[src_l], k=target_ffn, largest=True, sorted=True).indices.sort().values
                wg = wg[top_idx, :]
                wu = wu[top_idx, :]
                wd = wd[:, top_idx]

            blk.norm1.weight.data.copy_(n1)
            blk.wq.weight.data.copy_(wq)
            blk.wk.weight.data.copy_(wk)
            blk.wv.weight.data.copy_(wv)
            blk.wo.weight.data.copy_(wo)
            blk.norm2.weight.data.copy_(n2)
            blk.w_gate.weight.data.copy_(wg)
            blk.w_up.weight.data.copy_(wu)
            blk.w_down.weight.data.copy_(wd)

    return model


# ---------------------------------------------------------------------------
# Mixed INT4 (Q4_0) / INT8 Export to NRV4-SNLM Binary Format (Pure C++17 NEON)
# ---------------------------------------------------------------------------

def quantize_q4_0_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric group-32 Q4_0 quantization (unsigned nibble q+8 in [0..15] packed 2 per byte).
    Returns:
      qs: uint8 [rows, cols // 2]  (low nibble = even idx, high nibble = odd idx)
      sc: float16 [rows, cols // 32]
    """
    assert w.ndim == 2 and w.shape[1] % Q4_BLOCK_SIZE == 0, f"Bad Q4_0 shape {w.shape}"
    rows, cols = w.shape
    nb = cols // Q4_BLOCK_SIZE
    wb = w.astype(np.float32).reshape(rows, nb, Q4_BLOCK_SIZE)
    amax = np.max(np.abs(wb), axis=-1)  # [rows, nb]
    sc = (amax / 7.0).astype(np.float16)
    sc_f32 = sc.astype(np.float32)
    inv = np.where(sc_f32 > 1e-12, 1.0 / sc_f32, 0.0)
    q = np.clip(np.rint(wb * inv[:, :, None]), -8, 7).astype(np.int32) + 8  # [0..15]
    q = q.reshape(rows, cols)
    lo = q[:, 0::2].astype(np.uint8)
    hi = q[:, 1::2].astype(np.uint8)
    qs = lo | (hi << 4)
    return np.ascontiguousarray(qs), np.ascontiguousarray(sc)


def quantize_int8_rows(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wf = w.astype(np.float32)
    amax = np.max(np.abs(wf), axis=-1)
    sc = np.where(amax > 1e-12, amax / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.rint(wf / sc[:, None]), -127, 127).astype(np.int8)
    return np.ascontiguousarray(q), np.ascontiguousarray(sc)


def build_spm_vocab_blob(sp: spm.SentencePieceProcessor) -> bytes:
    """Compact embedded SentencePiece vocabulary section for standalone C++ tokenization."""
    n = sp.get_piece_size()
    pieces = []
    scores = []
    for i in range(n):
        pieces.append(sp.id_to_piece(i).encode("utf-8"))
        scores.append(float(sp.get_score(i)))
    buf = bytearray()
    buf.extend(struct.pack("<II", n, sp.bos_id()))
    for sc in scores:
        buf.extend(struct.pack("<f", sc))
    for p in pieces:
        buf.extend(struct.pack("<H", len(p)))
        buf.extend(p)
    return bytes(buf)


def export_snlm_binary(model: CompressedSNLM, sp: spm.SentencePieceProcessor, out_path: Path, emb_q4: bool = False) -> int:
    """Export CompressedSNLM to compact `SNLM` v1 binary format (Q4_0 linear layers + INT8/Q4_0 Emb)."""
    c = model.cfg
    vocab_blob = build_spm_vocab_blob(sp)
    header_size = 64
    vocab_offset = align64(header_size)
    weights_offset = align64(vocab_offset + len(vocab_blob))
    wbuf = bytearray()

    def pad64():
        rem = align64(len(wbuf)) - len(wbuf)
        if rem:
            wbuf.extend(b"\x00" * rem)

    def write_f32(t: torch.Tensor):
        pad64()
        wbuf.extend(np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype=np.float32).tobytes())

    def write_q4(t: torch.Tensor):
        qs, sc = quantize_q4_0_rows(t.detach().cpu().float().numpy())
        pad64()
        wbuf.extend(qs.tobytes())
        pad64()
        wbuf.extend(sc.tobytes())

    def write_i8(t: torch.Tensor):
        q, sc = quantize_int8_rows(t.detach().cpu().float().numpy())
        pad64()
        wbuf.extend(q.tobytes())
        pad64()
        wbuf.extend(sc.tobytes())

    def write_emb(mod: FactorizedEmbedding):
        if emb_q4 and (mod.u.weight.shape[1] % Q4_BLOCK_SIZE == 0):
            write_q4(mod.u.weight)
        else:
            write_i8(mod.u.weight)
        if mod.v is not None:
            write_f32(mod.v.weight)

    write_emb(model.tok_emb)
    if model.out_emb is not None:
        write_emb(model.out_emb)

    for blk in model.unique_layers:
        write_f32(blk.norm1.weight)
        write_q4(blk.wq.weight)
        write_q4(blk.wk.weight)
        write_q4(blk.wv.weight)
        write_q4(blk.wo.weight)
        write_f32(blk.norm2.weight)
        write_q4(blk.w_gate.weight)
        write_q4(blk.w_up.weight)
        write_q4(blk.w_down.weight)

    write_f32(model.final_norm.weight)
    write_f32(model.logz_w1.weight)
    write_f32(model.logz_w1.bias)
    write_f32(model.logz_w2.weight)
    write_f32(model.logz_w2.bias)
    pad64()

    flags = 0
    if c["tie_embeddings"]:
        flags |= 0x01
    if c["weight_share_pairs"]:
        flags |= 0x02
    if emb_q4:
        flags |= 0x04

    file_size = weights_offset + len(wbuf)
    header_zero_crc = struct.pack(
        "<IIIHHHHHHHHHHffIIII",
        SNLM_MAGIC,
        SNLM_VERSION,
        c["vocab_size"],
        c["hidden_size"],
        c["n_layers"],
        len(model.unique_layers),
        c["n_heads"],
        c["n_kv_heads"],
        c["ffn_dim"],
        c["emb_rank"],
        SNLM_LOGZ_HIDDEN,
        c["max_seq_len"],
        flags,
        float(c["rope_theta"]),
        float(c["rms_eps"]),
        vocab_offset,
        weights_offset,
        file_size,
        0,  # crc32 placeholder
    )
    assert len(header_zero_crc) <= 64
    header_zero_crc = header_zero_crc.ljust(64, b"\x00")

    body = bytearray()
    body.extend(header_zero_crc)
    body.extend(b"\x00" * (vocab_offset - len(body)))
    body.extend(vocab_blob)
    body.extend(b"\x00" * (weights_offset - len(body)))
    body.extend(wbuf)
    assert len(body) == file_size

    crc = zlib.crc32(body[64:]) & 0xFFFFFFFF
    struct.pack_into("<I", body, 52, crc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(bytes(body))
    return file_size


# ---------------------------------------------------------------------------
# Evaluation (Official AJIMEE v1/v2 + Anthy Bidir/Left + Val 2k, Zero-Leak!)
# ---------------------------------------------------------------------------

def encode_nazuna_prompt(sp: spm.SentencePieceProcessor, left: str, cands: list[str], right: str, max_left_toks: int = 48, max_right_toks: int = 24):
    """Match Nazuna Llama prompt encoding cleanly without double BOS."""
    bos = sp.bos_id() if sp.bos_id() >= 0 else 1
    l_ids = sp.encode_as_ids(left)[-max_left_toks:] if left else []
    r_ids = sp.encode_as_ids(right)[:max_right_toks] if right else []
    c_ids = [sp.encode_as_ids(c) for c in cands]
    return [bos] + l_ids, c_ids, r_ids


@torch.no_grad()
def score_dataset(
    model: CompressedSNLM,
    rows: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    mode: str = "sn",
) -> tuple[list[list[float]], list[list[float]] | None, float]:
    model.eval()
    sc_main: list[list[float]] = []
    sc_alt: list[list[float]] | None = [] if mode == "both" else None
    maes = []
    for r in rows:
        cands = r.get("candidates") or []
        pref, c_ids, suff = encode_nazuna_prompt(sp, str(r.get("left") or ""), cands, str(r.get("right") or ""))
        use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            res, mae = model.score_candidates_batch(pref, c_ids, suff, mode=mode, device=device)
        if mode == "both":
            s_sn, s_ex = res
            sc_main.append([float(x) for x in s_sn.float().cpu().tolist()])
            sc_alt.append([float(x) for x in s_ex.float().cpu().tolist()])
            if mae is not None:
                maes.append(float(mae.item()))
        else:
            sc_main.append([float(x) for x in res.float().cpu().tolist()])
    return sc_main, sc_alt, (float(np.mean(maes)) if maes else -1.0)


def eval_rows(rows: list[dict[str, Any]], scores: list[list[float]], beta: float) -> dict[str, Any]:
    n = len(rows)
    oracle = exact = top5 = 0
    ed_sum = ref_sum = 0
    for r, sc in zip(rows, scores):
        cands = r["candidates"]
        vits = r.get("viterbi_costs") or [0] * len(cands)
        exp_list = r.get("expected") or ([r["target"]] if "target" in r else [])
        exp_set = set(exp_list)
        k = min(len(cands), len(sc), len(vits))
        if k == 0:
            continue
        mv = min(vits[:k])
        fused = [sc[i] - beta * ((vits[i] - mv) / 1000.0) for i in range(k)]
        order = sorted(range(k), key=lambda i: (-fused[i], i))
        if any(c in exp_set for c in cands[:k]):
            oracle += 1
        pred = cands[order[0]]
        if pred in exp_set:
            exact += 1
        if any(cands[i] in exp_set for i in order[:5]):
            top5 += 1
        ed_sum += min(edit_distance(pred, e) for e in exp_list) if exp_list else len(pred)
        ref_sum += max(1, len(exp_list[0]) if exp_list else 1)
    return {
        "n": n,
        "oracle_pct": round(100.0 * oracle / max(1, n), 2),
        "top1_pct": round(100.0 * exact / max(1, n), 2),
        "top5_pct": round(100.0 * top5 / max(1, n), 2),
        "top1_given_oracle_pct": round(100.0 * exact / max(1, oracle), 2),
        "cer_pct": round(100.0 * ed_sum / max(1, ref_sum), 2),
    }


def calib_beta(rows: list[dict], scores: list[list[float]]) -> float:
    bb, ba = 0.0, -1.0
    for bi in range(0, 41):
        b = bi * 0.1
        acc = eval_rows(rows, scores, b)["top1_pct"]
        if acc > ba:
            ba = acc
            bb = b
    return round(bb, 2)


# ---------------------------------------------------------------------------
# Stage C1 (Prose LM Recovery + SN-Head Calibration) & Stage C2 (Sumire KD)
# ---------------------------------------------------------------------------

class ProseSeqDataset(Dataset):
    def __init__(self, lines: list[str], sp: spm.SentencePieceProcessor, seq_len: int = 128):
        bos = sp.bos_id() if sp.bos_id() >= 0 else 1
        eos = sp.eos_id() if sp.eos_id() >= 0 else 2
        buf: list[int] = []
        self.chunks: list[list[int]] = []
        for ln in lines:
            ids = [bos] + sp.encode_as_ids(ln.strip()) + [eos]
            buf.extend(ids)
            while len(buf) >= seq_len + 1:
                self.chunks.append(buf[: seq_len + 1])
                buf = buf[seq_len:]

    def __len__(self):
        return len(self.chunks)

    def __getitem__(self, i):
        c = self.chunks[i]
        return torch.tensor(c[:-1], dtype=torch.long), torch.tensor(c[1:], dtype=torch.long)


def train_recovery_stage(
    student: CompressedSNLM,
    teacher: CompressedSNLM | None,
    prose_lines: list[str],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    steps: int,
    batch_size: int,
    lr: float,
    seq_len: int = 128,
    sn_lambda: float = 0.25,
) -> dict[str, Any]:
    """Stage C1: Prose LM recovery + Teacher token KL (optional) + exact-LSE SN-Head calibration."""
    if steps <= 0 or not prose_lines:
        return {"steps": 0}
    ds = ProseSeqDataset(prose_lines, sp, seq_len=seq_len)
    if len(ds) == 0:
        return {"steps": 0}
    dl = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, steps), eta_min=lr * 0.1)
    student.train()
    if teacher is not None:
        teacher.eval()
    it = iter(dl)
    ce_hist, mae_hist = [], []
    t0 = time.time()
    for step in range(1, steps + 1):
        try:
            x, y = next(it)
        except StopIteration:
            it = iter(dl)
            x, y = next(it)
        x, y = x.to(device), y.to(device)
        opt.zero_grad(set_to_none=True)
        use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            out_s = student.forward_lm(x, y, sn_lambda=sn_lambda)
            loss = out_s["loss"]
            if teacher is not None:
                with torch.no_grad():
                    out_t = teacher.forward_lm(x, y, sn_lambda=0.0)
                    p_t = F.softmax(out_t["logits"] / 1.5, dim=-1)
                log_p_s = F.log_softmax(out_s["logits"] / 1.5, dim=-1)
                kd_tok = F.kl_div(log_p_s, p_t, reduction="batchmean") * (1.5 * 1.5)
                loss = 0.5 * out_s["ce_tensor"] + 0.5 * kd_tok + sn_lambda * out_s["sn_mse_tensor"]
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        ce_hist.append(float(out_s["ce"].item()))
        mae_hist.append(float(out_s["sn_mae"].item()))
    return {
        "steps": steps,
        "final_ce": round(float(np.mean(ce_hist[-10:])), 4),
        "final_sn_mae": round(float(np.mean(mae_hist[-10:])), 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def train_sumire_kd_stage(
    student: CompressedSNLM,
    train_rows: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    epochs: int,
    lr: float,
    grad_accum: int = 16,
    sn_recalib_lambda: float = 0.20,
) -> dict[str, Any]:
    """Stage C2: Sumire candidate-pool Listwise KL + Gold CE (preserving SN-Head calibration!)."""
    if epochs <= 0 or not train_rows:
        return {"epochs": 0}
    opt = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)
    total_opt_steps = max(1, (len(train_rows) * epochs) // grad_accum)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_opt_steps, eta_min=lr * 0.1)
    student.train()
    t0 = time.time()
    losses = []
    for ep in range(epochs):
        idxs = list(range(len(train_rows)))
        random.shuffle(idxs)
        opt.zero_grad(set_to_none=True)
        acc_cnt = 0
        for step_i, ri in enumerate(idxs):
            r = train_rows[ri]
            cands = r.get("candidates") or []
            if len(cands) < 2:
                continue
            pref, c_ids, suff = encode_nazuna_prompt(sp, str(r.get("left") or ""), cands, str(r.get("right") or ""))
            use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                scores, _ = student.score_candidates_batch(pref, c_ids, suff, mode="sn", device=device)
                lbl = int(r.get("label", -1))
                loss = scores.sum() * 0.0
                if 0 <= lbl < len(cands):
                    loss = loss + 0.5 * F.cross_entropy(scores.unsqueeze(0), torch.tensor([lbl], device=device))
                t_sc = r.get("teacher_scores")
                if t_sc is not None and len(t_sc) >= len(cands):
                    t_t = torch.tensor(t_sc[: len(cands)], dtype=torch.float32, device=device)
                    p_t = F.softmax(t_t / 1.5, dim=-1)
                    log_p_s = F.log_softmax(scores / 1.5, dim=-1)
                    loss = loss + 1.0 * F.kl_div(log_p_s, p_t, reduction="sum") * (1.5 * 1.5)
                # Keep SN-Head anchored to exact logSumExp on the gold (or top-1) candidate sequence
                if sn_recalib_lambda > 0 and (step_i % 4 == 0):
                    g_seq = pref + c_ids[lbl if 0 <= lbl < len(cands) else 0] + suff
                    if len(g_seq) >= 2:
                        gx = torch.tensor([g_seq[:-1]], dtype=torch.long, device=device)
                        gy = torch.tensor([g_seq[1:]], dtype=torch.long, device=device)
                        lm_o = student.forward_lm(gx, gy, sn_lambda=1.0)
                        loss = loss + sn_recalib_lambda * (0.2 * lm_o["ce_tensor"] + lm_o["sn_mse_tensor"])
            (loss / grad_accum).backward()
            losses.append(float(loss.item()))
            acc_cnt += 1
            if acc_cnt >= grad_accum or step_i == len(idxs) - 1:
                torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                acc_cnt = 0
    return {
        "epochs": epochs,
        "mean_loss": round(float(np.mean(losses)) if losses else 0.0, 4),
        "elapsed_sec": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf-dir", required=True, help="Pretrained HF Llama dir (v6_xsmall or v6_small)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--keep-layers", required=True, help="Comma-separated layer indices to keep, e.g. 0,1,4,5")
    ap.add_argument("--target-hidden", type=int, default=0)
    ap.add_argument("--target-heads", type=int, default=0)
    ap.add_argument("--target-kv-heads", type=int, default=0)
    ap.add_argument("--target-ffn", type=int, default=1024)
    ap.add_argument("--emb-rank", type=int, default=160)
    ap.add_argument("--weight-share", action="store_true")
    ap.add_argument("--emb-q4", action="store_true")
    ap.add_argument("--prose-file", default="")
    ap.add_argument("--prose-max-lines", type=int, default=50000)
    ap.add_argument("--recovery-steps", type=int, default=400)
    ap.add_argument("--recovery-bs", type=int, default=16)
    ap.add_argument("--recovery-lr", type=float, default=3e-4)
    ap.add_argument("--use-teacher-kl", action="store_true")
    ap.add_argument("--train-kd-jsonl", default="")
    ap.add_argument("--train-kd-limit", type=int, default=0)
    ap.add_argument("--kd-epochs", type=int, default=2)
    ap.add_argument("--kd-lr", type=float, default=5e-5)
    ap.add_argument("--calib-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--ajimee-jsonl", default="")
    ap.add_argument("--anthy-bidir-jsonl", default="")
    ap.add_argument("--anthy-left-jsonl", default="")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    args = ap.parse_args()

    set_seed(args.seed)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    hf_dir = Path(args.hf_dir)
    sp = spm.SentencePieceProcessor(model_file=str(hf_dir / "tokenizer.model"))
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    keep_layers = [int(x.strip()) for x in args.keep_layers.split(",") if x.strip()]
    prose_lines = []
    if args.prose_file and Path(args.prose_file).is_file():
        with open(args.prose_file, encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    prose_lines.append(ln.strip())
                    if len(prose_lines) >= args.prose_max_lines:
                        break
    calib_toks = [sp.encode_as_ids(l)[:128] for l in prose_lines[:32]] if prose_lines else None

    print(f"[TrackC {args.name}] Compressing {hf_dir.name}: layers={keep_layers}, ffn={args.target_ffn}, emb_rank={args.emb_rank}, share={args.weight_share}", flush=True)
    student = compress_from_pretrained_hf(
        hf_dir=hf_dir,
        keep_layers=keep_layers,
        target_ffn=args.target_ffn,
        emb_rank=args.emb_rank,
        weight_share_pairs=args.weight_share,
        target_hidden=args.target_hidden,
        target_heads=args.target_heads,
        target_kv_heads=args.target_kv_heads,
        calib_token_seqs=calib_toks,
        device=device,
    ).to(device)
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[TrackC {args.name}] Compressed params: {n_params/1e6:.2f}M", flush=True)

    teacher = None
    if args.use_teacher_kl and args.recovery_steps > 0:
        src_cfg = json.loads((hf_dir / "config.json").read_text())
        teacher = compress_from_pretrained_hf(
            hf_dir=hf_dir,
            keep_layers=list(range(int(src_cfg["num_hidden_layers"]))),
            target_ffn=int(src_cfg["intermediate_size"]),
            emb_rank=0,
            weight_share_pairs=False,
            device=device,
        ).to(device)
        for p in teacher.parameters():
            p.requires_grad = False

    rec_log = train_recovery_stage(
        student, teacher, prose_lines, sp, device,
        steps=args.recovery_steps, batch_size=args.recovery_bs, lr=args.recovery_lr,
    )
    del teacher
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    kd_log = {"epochs": 0}
    if args.train_kd_jsonl and Path(args.train_kd_jsonl).is_file() and args.kd_epochs > 0:
        tr_rows = load_jsonl(Path(args.train_kd_jsonl), limit=args.train_kd_limit)
        kd_log = train_sumire_kd_stage(student, tr_rows, sp, device, epochs=args.kd_epochs, lr=args.kd_lr)

    # Export binary SNLM
    snlm_path = out_dir / f"{args.name}.snlm"
    fsize = export_snlm_binary(student, sp, snlm_path, emb_q4=args.emb_q4)
    torch.save({"model": student.state_dict(), "cfg": student.cfg}, out_dir / f"{args.name}.pt")
    print(f"[TrackC {args.name}] Exported {snlm_path} ({fsize/(1<<20):.2f} MiB)", flush=True)

    # Official zero-leak evaluation (BOTH SN-Head AND Exact Softmax on identical weights!)
    calib_rows = load_jsonl(Path(args.calib_jsonl))
    val_rows = load_jsonl(Path(args.val_jsonl))
    cal_sn, cal_ex, cal_mae = score_dataset(student, calib_rows, sp, device, mode="both")
    beta_sn = calib_beta(calib_rows, cal_sn)
    beta_ex = calib_beta(calib_rows, cal_ex)

    val_sn, val_ex, val_mae = score_dataset(student, val_rows, sp, device, mode="both")
    report: dict[str, Any] = {
        "name": args.name,
        "cfg": student.cfg,
        "params": n_params,
        "snlm_mib": round(fsize / (1 << 20), 2),
        "recovery": rec_log,
        "sumire_kd": kd_log,
        "calib_beta_sn": beta_sn,
        "calib_beta_exact": beta_ex,
        "val_2k_logz_mae": round(val_mae, 4),
        "val_2k_sn": {"pure": eval_rows(val_rows, val_sn, 0.0), "calib_fused": eval_rows(val_rows, val_sn, beta_sn)},
        "val_2k_exact": {"pure": eval_rows(val_rows, val_ex, 0.0), "calib_fused": eval_rows(val_rows, val_ex, beta_ex)},
    }

    if args.ajimee_jsonl and Path(args.ajimee_jsonl).is_file():
        aj_rows = load_jsonl(Path(args.ajimee_jsonl))
        aj_sn, aj_ex, aj_mae = score_dataset(student, aj_rows, sp, device, mode="both")
        report["ajimee_logz_mae"] = round(aj_mae, 4)
        for sp_name, pred in [
            ("AJIMEE_v1", lambda r: r.get("split") == "v1"),
            ("AJIMEE_v2_ALL", lambda r: True),
            ("AJIMEE_v2_dev", lambda r: r.get("split") == "v2_dev"),
            ("AJIMEE_v2_test", lambda r: r.get("split") == "v2_test"),
        ]:
            idxs = [i for i, r in enumerate(aj_rows) if pred(r)]
            sr = [aj_rows[i] for i in idxs]
            report[f"{sp_name}_sn"] = {"pure": eval_rows(sr, [aj_sn[i] for i in idxs], 0.0), "calib_fused": eval_rows(sr, [aj_sn[i] for i in idxs], beta_sn)}
            report[f"{sp_name}_exact"] = {"pure": eval_rows(sr, [aj_ex[i] for i in idxs], 0.0), "calib_fused": eval_rows(sr, [aj_ex[i] for i in idxs], beta_ex)}

    for key, path_s in [("Anthy_Bidir", args.anthy_bidir_jsonl), ("Anthy_LeftOnly", args.anthy_left_jsonl)]:
        if path_s and Path(path_s).is_file():
            arows = load_jsonl(Path(path_s))
            a_sn, a_ex, _ = score_dataset(student, arows, sp, device, mode="both")
            report[f"{key}_sn"] = {"pure": eval_rows(arows, a_sn, 0.0), "calib_fused": eval_rows(arows, a_sn, beta_sn)}
            report[f"{key}_exact"] = {"pure": eval_rows(arows, a_ex, 0.0), "calib_fused": eval_rows(arows, a_ex, beta_ex)}

    rep_path = out_dir / f"{args.name}_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(
        f"[TrackC {args.name} {report['snlm_mib']}MiB] Val2k(SN/Ex)={report['val_2k_sn']['calib_fused']['top1_pct']:.2f}%/{report['val_2k_exact']['calib_fused']['top1_pct']:.2f}% "
        f"logZ_MAE={val_mae:.4f} -> {rep_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
