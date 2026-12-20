"""SNLS v1 PyTorch QAT Model + Bit-Exact Integer Reference Simulator.

Depends ONLY on Python stdlib, `numpy`, and `torch` (zero `transformers` / `datasets` / `sudachipy`).
Supports CUDA and Apple Silicon MPS `bfloat16` autocast cleanly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .spec import (
    ADJ_DIM,
    BIGRAM_BUCKETS,
    CHAR_DIM,
    CONV_DILATIONS,
    CONV_KERNEL,
    CONV_LAYERS,
    EXT_POS_SENTINEL,
    HOP2_WEIGHT_Q10,
    MAX_EDGE_BONUS,
    MAX_EDGE_PENALTY,
    MAX_NODE_BONUS,
    MAX_NODE_PENALTY,
    MAX_UNI_BIAS,
    NODE_FLAG_HARD_BOUNDARY,
    NODE_FLAG_IS_BRIDGE,
    NODE_FLAG_IS_CONTENT,
    NODE_FLAG_NOISY,
    OOV_HIDDEN_DIM,
    POS_ID_CAP,
    SHAPE_BUCKETS,
    SKIP_DIM,
    SPAN_DIM,
    TOTAL_CHAR_EMB,
    TOTAL_NODE_VEC_DIM,
)


def ste_round(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.round(x) - x).detach()


def ste_floor(x: torch.Tensor) -> torch.Tensor:
    return x + (torch.floor(x) - x).detach()


def fake_quant_act_int8(x: torch.Tensor, qat: bool) -> torch.Tensor:
    xc = torch.clamp(x, -1.0, 1.0)
    if not qat:
        return xc
    q = torch.clamp(ste_round(xc * 127.0), -127.0, 127.0) / 127.0
    return q


def fake_quant_emb_int8(w: torch.Tensor, qat: bool) -> torch.Tensor:
    wc = torch.clamp(w, -1.0, 1.0)
    if not qat:
        return wc
    return torch.clamp(ste_round(wc * 127.0), -127.0, 127.0) / 127.0


class QuantizedLinear(nn.Module):
    """Per-output-channel symmetric INT8 linear layer exporting exact (w_i8, mult_q16, bias_q16)."""

    def __init__(self, in_features: int, out_features: int, bias: bool = True) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.mul_(0.5)

    def forward(self, x: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if not qat:
            return F.linear(x, self.weight, self.bias)
        max_abs = self.weight.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        scale = max_abs / 127.0
        w_q = torch.clamp(ste_round(self.weight / scale), -127.0, 127.0) * scale
        out = F.linear(x, w_q, self.bias)
        return out

    @torch.no_grad()
    def export_int8(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w_f = self.weight.detach().float().cpu()
        max_abs = w_f.abs().amax(dim=-1).clamp_min(1e-6)
        scale = max_abs / 127.0
        w_i8 = torch.clamp(torch.round(w_f / scale.unsqueeze(-1)), -127, 127).to(torch.int8).numpy()
        mult_q16 = torch.round(scale * 65536.0).to(torch.int32).numpy()
        if self.bias is not None:
            b_f = self.bias.detach().float().cpu()
            bias_q16 = (torch.round(b_f * 127.0 * 65536.0) + 32768.0).to(torch.int32).numpy()
        else:
            bias_q16 = np.full((self.out_features,), 32768, dtype=np.int32)
        return w_i8, mult_q16, bias_q16


class QuantizedDepthwiseConv1d(nn.Module):
    """Symmetric padded depthwise dilated Conv1d exporting exact (w_i8[C, K], mult_q16[C], bias_q16[C])."""

    def __init__(self, channels: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        assert kernel_size % 2 == 1
        self.channels = channels
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.pad = (kernel_size // 2) * dilation
        self.weight = nn.Parameter(torch.empty(channels, 1, kernel_size))
        self.bias = nn.Parameter(torch.zeros(channels))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        with torch.no_grad():
            self.weight.mul_(0.5)

    def forward(self, x_bct: torch.Tensor, qat: bool = False) -> torch.Tensor:
        if not qat:
            return F.conv1d(
                x_bct,
                self.weight,
                self.bias,
                padding=self.pad,
                dilation=self.dilation,
                groups=self.channels,
            )
        max_abs = self.weight.abs().amax(dim=-1, keepdim=True).clamp_min(1e-5)
        scale = max_abs / 127.0
        w_q = torch.clamp(ste_round(self.weight / scale), -127.0, 127.0) * scale
        return F.conv1d(
            x_bct,
            w_q,
            self.bias,
            padding=self.pad,
            dilation=self.dilation,
            groups=self.channels,
        )

    @torch.no_grad()
    def export_int8(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        w_f = self.weight.detach().float().cpu().squeeze(1)  # [C, K]
        max_abs = w_f.abs().amax(dim=-1).clamp_min(1e-6)
        scale = max_abs / 127.0
        w_i8 = torch.clamp(torch.round(w_f / scale.unsqueeze(-1)), -127, 127).to(torch.int8).numpy()
        mult_q16 = torch.round(scale * 65536.0).to(torch.int32).numpy()
        b_f = self.bias.detach().float().cpu()
        bias_q16 = (torch.round(b_f * 127.0 * 65536.0) + 32768.0).to(torch.int32).numpy()
        return w_i8, mult_q16, bias_q16


class ConvGluLayer(nn.Module):
    def __init__(self, dim: int, kernel_size: int, dilation: int) -> None:
        super().__init__()
        self.dw = QuantizedDepthwiseConv1d(dim, kernel_size, dilation)
        self.pw_val = QuantizedLinear(dim, dim)
        self.pw_gate = QuantizedLinear(dim, dim)

    def forward(self, x_btc: torch.Tensor, mask_bt1: torch.Tensor, qat: bool = False) -> torch.Tensor:
        # x_btc: [B, T, C] in [-1, 1], zeroed at padded positions
        z_bct = self.dw(x_btc.transpose(1, 2), qat=qat)
        z = fake_quant_act_int8(z_bct.transpose(1, 2), qat=qat) * mask_bt1
        v = fake_quant_act_int8(self.pw_val(z, qat=qat), qat=qat)
        g_pre = fake_quant_act_int8(self.pw_gate(z, qat=qat), qat=qat)
        if not qat:
            g = torch.clamp(0.5 + 0.5 * g_pre, 0.0, 1.0)
            out = torch.clamp(x_btc + v * g, -1.0, 1.0)
        else:
            # Mirror integer g_q = clamp(0, 128, 64 + ((g_pre_q + 1) >> 1)) with STE gradient flow
            g_pre_q = ste_round(g_pre * 127.0)
            g_q = torch.clamp(64.0 + ste_floor((g_pre_q + 1.0) * 0.5), 0.0, 128.0)
            v_q = ste_round(v * 127.0)
            x_q = ste_round(x_btc * 127.0)
            upd_q = ste_floor((v_q * g_q + 64.0) / 128.0)
            out = torch.clamp(x_q + upd_q, -127.0, 127.0) / 127.0
        return out * mask_bt1


class SnlsModel(nn.Module):
    """Dual-Component INT8 Neural Lattice Scorer (SNLS v1)."""

    def __init__(self, word_vocab_size: int) -> None:
        super().__init__()
        self.word_vocab_size = word_vocab_size

        # --- Component A: Bidirectional Span Context Conv1D-GLU ---
        self.char_emb = nn.Embedding(TOTAL_CHAR_EMB, CHAR_DIM, padding_idx=0)
        self.seg_emb = nn.Embedding(4, CHAR_DIM, padding_idx=3)  # 0=LEFT, 1=INPUT, 2=RIGHT, 3=PAD
        nn.init.uniform_(self.char_emb.weight, -0.35, 0.35)
        nn.init.uniform_(self.seg_emb.weight, -0.15, 0.15)
        with torch.no_grad():
            self.char_emb.weight[0].zero_()
            self.seg_emb.weight[3].zero_()

        self.conv_layers = nn.ModuleList(
            [ConvGluLayer(CHAR_DIM, CONV_KERNEL, dil) for dil in CONV_DILATIONS]
        )
        self.proj_start = QuantizedLinear(CHAR_DIM, SPAN_DIM)
        self.proj_end = QuantizedLinear(CHAR_DIM, SPAN_DIM)
        self.proj_mid = QuantizedLinear(CHAR_DIM, SPAN_DIM)
        self.proj_cl = QuantizedLinear(CHAR_DIM, SPAN_DIM, bias=False)
        self.proj_cr = QuantizedLinear(CHAR_DIM, SPAN_DIM, bias=False)

        # --- Component B: 40k Pre-Baked Word Table + Zero-OOV Compositional MLP + POS Residuals ---
        # Index `word_vocab_size` is reserved zero padding
        self.word_vec = nn.Embedding(word_vocab_size + 1, TOTAL_NODE_VEC_DIM, padding_idx=word_vocab_size)
        self.word_uni_bias = nn.Embedding(word_vocab_size + 1, 1, padding_idx=word_vocab_size)
        nn.init.uniform_(self.word_vec.weight, -0.25, 0.25)
        nn.init.zeros_(self.word_uni_bias.weight)
        with torch.no_grad():
            self.word_vec.weight[word_vocab_size].zero_()

        self.bigram_emb = nn.Embedding(BIGRAM_BUCKETS + 1, CHAR_DIM, padding_idx=BIGRAM_BUCKETS)
        self.shape_emb = nn.Embedding(SHAPE_BUCKETS, CHAR_DIM)
        self.lid_in_emb = nn.Embedding(POS_ID_CAP, CHAR_DIM)
        self.rid_in_emb = nn.Embedding(POS_ID_CAP, CHAR_DIM)
        for emb in (self.bigram_emb, self.shape_emb, self.lid_in_emb, self.rid_in_emb):
            nn.init.uniform_(emb.weight, -0.25, 0.25)
        with torch.no_grad():
            self.bigram_emb.weight[BIGRAM_BUCKETS].zero_()

        self.oov_fc1 = QuantizedLinear(CHAR_DIM, OOV_HIDDEN_DIM)
        self.oov_fc2 = QuantizedLinear(OOV_HIDDEN_DIM, TOTAL_NODE_VEC_DIM)
        self.oov_uni_head = QuantizedLinear(OOV_HIDDEN_DIM, 1)

        # Fine-grained POS residuals (EXT_POS_SENTINEL = 2655 kept at 0 for external context words)
        self.pos_l_res = nn.Embedding(POS_ID_CAP, TOTAL_NODE_VEC_DIM, padding_idx=EXT_POS_SENTINEL)
        self.pos_r_res = nn.Embedding(POS_ID_CAP, TOTAL_NODE_VEC_DIM, padding_idx=EXT_POS_SENTINEL)
        self.pos_l_bias = nn.Embedding(POS_ID_CAP, 1, padding_idx=EXT_POS_SENTINEL)
        self.pos_r_bias = nn.Embedding(POS_ID_CAP, 1, padding_idx=EXT_POS_SENTINEL)
        nn.init.uniform_(self.pos_l_res.weight, -0.08, 0.08)
        nn.init.uniform_(self.pos_r_res.weight, -0.08, 0.08)
        nn.init.zeros_(self.pos_l_bias.weight)
        nn.init.zeros_(self.pos_r_bias.weight)
        with torch.no_grad():
            self.pos_l_res.weight[EXT_POS_SENTINEL].zero_()
            self.pos_r_res.weight[EXT_POS_SENTINEL].zero_()

        # Learnable positive log-scales mapping [-1, 1] dot products to Viterbi cost units
        # Initial scale ~ 750 Viterbi cost points at full saturation
        self.log_scale_span = nn.Parameter(torch.tensor(math.log(750.0)))
        self.log_scale_adj = nn.Parameter(torch.tensor(math.log(650.0)))
        self.log_scale_skip = nn.Parameter(torch.tensor(math.log(650.0)))
        self.log_scale_uni = nn.Parameter(torch.tensor(math.log(450.0)))

    def span_cost_scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale_span.exp(), 50.0, 2400.0)

    def adj_cost_scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale_adj.exp(), 50.0, 2000.0)

    def skip_cost_scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale_skip.exp(), 50.0, 2000.0)

    def uni_cost_scale(self) -> torch.Tensor:
        return torch.clamp(self.log_scale_uni.exp(), 20.0, float(MAX_UNI_BIAS))

    def encode_sequence(
        self,
        char_ids: torch.Tensor,   # [B, T] long
        seg_ids: torch.Tensor,    # [B, T] long (3 = PAD)
        l_left: torch.Tensor,     # [B] long
        l_in: torch.Tensor,       # [B] long
        l_right: torch.Tensor,    # [B] long
        max_in_len: int,
        qat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run 4-layer Conv1D-GLU and return per-reading-pos projected tables:
        (s_start[B, max_in_len, 32], s_end[B, max_in_len, 32], p_mid[B, max_in_len+1, 32], b_ext[B, 1, 32]).
        """
        bsz, seq_len = char_ids.shape
        dev = char_ids.device
        mask = (seg_ids != 3).unsqueeze(-1).to(self.char_emb.weight.dtype)

        ce = fake_quant_emb_int8(self.char_emb.weight, qat)[char_ids]
        se = fake_quant_emb_int8(self.seg_emb.weight, qat)[seg_ids]
        x = fake_quant_act_int8(ce + se, qat=qat) * mask

        for layer in self.conv_layers:
            x = layer(x, mask, qat=qat)

        # Gather reading positions [0 .. max_in_len - 1] at index (l_left + r_pos)
        r_offsets = torch.arange(max_in_len, device=dev).unsqueeze(0)  # [1, M]
        read_idx = torch.clamp(l_left.unsqueeze(1) + r_offsets, 0, seq_len - 1)  # [B, M]
        valid_read = (r_offsets < l_in.unsqueeze(1)).unsqueeze(-1).to(x.dtype)  # [B, M, 1]

        x_read = torch.gather(x, 1, read_idx.unsqueeze(-1).expand(-1, -1, CHAR_DIM)) * valid_read
        s_start = fake_quant_act_int8(self.proj_start(x_read, qat=qat), qat=qat) * valid_read
        s_end = fake_quant_act_int8(self.proj_end(x_read, qat=qat), qat=qat) * valid_read
        s_mid = fake_quant_act_int8(self.proj_mid(x_read, qat=qat), qat=qat) * valid_read

        # Prefix sum along reading positions: p_mid[:, k] = sum_{t < k} s_mid[:, t]
        zeros = torch.zeros((bsz, 1, SPAN_DIM), dtype=s_mid.dtype, device=dev)
        p_mid = torch.cat([zeros, torch.cumsum(s_mid, dim=1)], dim=1)  # [B, M + 1, 32]

        # External boundary vectors c_L (at l_left - 1 if l_left > 0) and c_R (at l_left + l_in if l_right > 0)
        has_l = (l_left > 0).unsqueeze(-1).to(x.dtype)
        idx_l = torch.clamp(l_left - 1, 0, seq_len - 1).view(bsz, 1, 1).expand(-1, 1, CHAR_DIM)
        c_l = torch.gather(x, 1, idx_l).squeeze(1) * has_l
        proj_l = fake_quant_act_int8(self.proj_cl(c_l, qat=qat), qat=qat) * has_l

        has_r = (l_right > 0).unsqueeze(-1).to(x.dtype)
        idx_r = torch.clamp(l_left + l_in, 0, seq_len - 1).view(bsz, 1, 1).expand(-1, 1, CHAR_DIM)
        c_r = torch.gather(x, 1, idx_r).squeeze(1) * has_r
        proj_r = fake_quant_act_int8(self.proj_cr(c_r, qat=qat), qat=qat) * has_r

        b_ext = (proj_l + proj_r).unsqueeze(1)  # [B, 1, 32]
        return s_start, s_end, p_mid, b_ext

    def compute_oov_node_repr(
        self,
        first_char_id: torch.Tensor,   # [..., ] long
        last_char_id: torch.Tensor,    # [..., ] long
        bigram_ids: torch.Tensor,      # [..., K_bi] long (BIGRAM_BUCKETS = pad)
        bigram_cnt: torch.Tensor,      # [..., ] float/long >= 0
        shape_id: torch.Tensor,        # [..., ] long
        left_id: torch.Tensor,         # [..., ] long
        right_id: torch.Tensor,        # [..., ] long
        qat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ce_w = fake_quant_emb_int8(self.char_emb.weight, qat)
        bi_w = fake_quant_emb_int8(self.bigram_emb.weight, qat)
        sh_w = fake_quant_emb_int8(self.shape_emb.weight, qat)
        li_w = fake_quant_emb_int8(self.lid_in_emb.weight, qat)
        ri_w = fake_quant_emb_int8(self.rid_in_emb.weight, qat)

        e_first = ce_w[first_char_id]
        e_last = ce_w[last_char_id]
        bi_sum = bi_w[bigram_ids].sum(dim=-2)
        denom = bigram_cnt.unsqueeze(-1).clamp_min(1.0).to(bi_sum.dtype)
        has_bi = (bigram_cnt > 0).unsqueeze(-1).to(bi_sum.dtype)
        e_bi = (bi_sum / denom) * has_bi

        e_sh = sh_w[shape_id]
        e_li = li_w[torch.clamp(left_id, 0, POS_ID_CAP - 1)]
        e_ri = ri_w[torch.clamp(right_id, 0, POS_ID_CAP - 1)]

        # * 0.5 corresponds to arithmetic >> 1 in integer Q7
        comp_sum = (e_first + e_last + e_bi + e_sh + e_li + e_ri) * 0.5
        comp_in = fake_quant_act_int8(comp_sum, qat=qat)
        h = F.relu(fake_quant_act_int8(self.oov_fc1(comp_in, qat=qat), qat=qat))
        vec_oov = fake_quant_act_int8(self.oov_fc2(h, qat=qat), qat=qat)
        b_oov_norm = fake_quant_act_int8(self.oov_uni_head(h, qat=qat), qat=qat).squeeze(-1)
        return vec_oov, b_oov_norm

    def compute_lattice_nodes(
        self,
        batch: dict[str, torch.Tensor],
        qat: bool = False,
        word_dropout_prob: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute node vectors [B, U, 96], node neural costs [B, U], and OOV-alignment MSE loss."""
        s_start, s_end, p_mid, b_ext = self.encode_sequence(
            char_ids=batch["seq_char_ids"],
            seg_ids=batch["seq_seg_ids"],
            l_left=batch["l_left"],
            l_in=batch["l_in"],
            l_right=batch["l_right"],
            max_in_len=int(batch["max_in_len"]),
            qat=qat,
        )

        node_spos = batch["node_spos"]          # [B, U] long
        node_len = batch["node_len"]            # [B, U] long (>= 1 for valid, 1 for pad)
        node_mask = batch["node_mask"]          # [B, U] bool
        node_word_id = batch["node_word_id"]    # [B, U] long (-1 for OOV)
        node_lid = torch.clamp(batch["node_lid"], 0, POS_ID_CAP - 1)
        node_rid = torch.clamp(batch["node_rid"], 0, POS_ID_CAP - 1)

        max_in = s_start.shape[1]
        s_clamped = torch.clamp(node_spos, 0, max_in - 1)
        e_clamped = torch.clamp(node_spos + node_len, 1, max_in)
        e_minus_1 = torch.clamp(e_clamped - 1, 0, max_in - 1)

        st_vec = torch.gather(s_start, 1, s_clamped.unsqueeze(-1).expand(-1, -1, SPAN_DIM))
        en_vec = torch.gather(s_end, 1, e_minus_1.unsqueeze(-1).expand(-1, -1, SPAN_DIM))
        pm_e = torch.gather(p_mid, 1, e_clamped.unsqueeze(-1).expand(-1, -1, SPAN_DIM))
        pm_s = torch.gather(p_mid, 1, s_clamped.unsqueeze(-1).expand(-1, -1, SPAN_DIM))
        span_len_f = node_len.clamp_min(1).unsqueeze(-1).to(st_vec.dtype)
        mid_mean = (pm_e - pm_s) / span_len_f

        h_span = fake_quant_act_int8((st_vec + en_vec + mid_mean + b_ext) * 0.5, qat=qat)

        # Compute OOV compositional representations for all nodes (enables alignment + word dropout)
        vec_oov, b_oov_norm = self.compute_oov_node_repr(
            first_char_id=batch["node_first_char"],
            last_char_id=batch["node_last_char"],
            bigram_ids=batch["node_bigrams"],
            bigram_cnt=batch["node_bigram_cnt"],
            shape_id=batch["node_shape"],
            left_id=node_lid,
            right_id=node_rid,
            qat=qat,
        )

        in_vocab = (node_word_id >= 0) & node_mask
        safe_wid = torch.where(in_vocab, node_word_id, torch.full_like(node_word_id, self.word_vocab_size))
        wv_table = fake_quant_emb_int8(self.word_vec.weight, qat)
        wb_table = fake_quant_emb_int8(self.word_uni_bias.weight, qat).squeeze(-1)

        vec_lex = wv_table[safe_wid]
        b_lex_norm = wb_table[safe_wid]

        # Alignment loss so OOV compositional MLP matches the pre-baked word table
        if in_vocab.any():
            diff_v = (vec_oov[in_vocab] - vec_lex[in_vocab].detach()).pow(2).mean()
            diff_b = (b_oov_norm[in_vocab] - b_lex_norm[in_vocab].detach()).pow(2).mean()
            align_loss = diff_v + 0.25 * diff_b
        else:
            align_loss = vec_oov.sum() * 0.0

        use_lex = in_vocab
        if self.training and word_dropout_prob > 0.0:
            keep_mask = torch.rand_like(node_spos, dtype=torch.float32) >= word_dropout_prob
            use_lex = in_vocab & keep_mask

        vec_sel = torch.where(use_lex.unsqueeze(-1), vec_lex, vec_oov)
        b_sel_norm = torch.where(use_lex, b_lex_norm, b_oov_norm)

        pos_l_v = fake_quant_emb_int8(self.pos_l_res.weight, qat)[node_lid]
        pos_r_v = fake_quant_emb_int8(self.pos_r_res.weight, qat)[node_rid]
        vec_final = fake_quant_act_int8(vec_sel + pos_l_v + pos_r_v, qat=qat)

        pos_l_b = fake_quant_emb_int8(self.pos_l_bias.weight, qat).squeeze(-1)[node_lid]
        pos_r_b = fake_quant_emb_int8(self.pos_r_bias.weight, qat).squeeze(-1)[node_rid]
        uni_scale = self.uni_cost_scale()
        b_uni = torch.clamp((b_sel_norm + pos_l_b + pos_r_b) * uni_scale, -float(MAX_UNI_BIAS), float(MAX_UNI_BIAS))

        # Span context dot product: u_span is [..., 0:32], normalized by SPAN_DIM so dot in [-1, 1]
        u_span = vec_final[..., :SPAN_DIM]
        span_dot = (u_span * h_span).sum(dim=-1) / float(SPAN_DIM)
        span_cost = torch.clamp(span_dot * self.span_cost_scale(), -float(MAX_NODE_BONUS), float(MAX_NODE_PENALTY))
        node_delta = torch.clamp(span_cost + b_uni, -float(MAX_NODE_BONUS), float(MAX_NODE_PENALTY))
        node_delta = torch.where(node_mask, node_delta, torch.zeros_like(node_delta))
        return vec_final, node_delta, align_loss

    def get_external_word_vecs(self, ext_word_ids: torch.Tensor, qat: bool = False) -> torch.Tensor:
        """Lookup [..., 96] pre-baked word vectors for external BOS/EOS tokens (-1 -> zeros)."""
        valid = ext_word_ids >= 0
        safe = torch.where(valid, ext_word_ids, torch.full_like(ext_word_ids, self.word_vocab_size))
        wv_table = fake_quant_emb_int8(self.word_vec.weight, qat)
        return wv_table[safe] * valid.unsqueeze(-1).to(wv_table.dtype)

    def score_candidate_paths(
        self,
        vec_nodes: torch.Tensor,       # [B, U, 96]
        node_delta: torch.Tensor,      # [B, U]
        node_base_cost: torch.Tensor,  # [B, U] float
        node_lid: torch.Tensor,        # [B, U] long
        node_rid: torch.Tensor,        # [B, U] long
        node_flags: torch.Tensor,      # [B, U] long
        conn_matrix: torch.Tensor,     # [P, P] float
        bos_ext_ids: torch.Tensor,     # [B, 3] long: (bos_adj, bos_skip1, bos_skip2)
        eos_ext_ids: torch.Tensor,     # [B, 2] long: (eos_adj, eos_skip1)
        path_nodes: torch.Tensor,      # [B, M, K] long (-1 = pad)
        qat: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Vectorized exact path cost scorer over M candidate paths per lattice in batch B.

        Returns `(total_cost[B, M], neural_delta[B, M])` matching C++ & Kotlin edge rules.
        """
        bsz, num_paths, max_steps = path_nodes.shape
        dev = vec_nodes.device
        dtype = vec_nodes.dtype

        bos_vecs = self.get_external_word_vecs(bos_ext_ids, qat=qat)  # [B, 3, 96]
        eos_vecs = self.get_external_word_vecs(eos_ext_ids, qat=qat)  # [B, 2, 96]

        has_bos_adj = (bos_ext_ids[:, 0] >= 0).unsqueeze(1)    # [B, 1]
        has_bos_s1 = (bos_ext_ids[:, 1] >= 0).unsqueeze(1)     # [B, 1]
        has_bos_s2 = (bos_ext_ids[:, 2] >= 0).unsqueeze(1)     # [B, 1]
        has_eos_adj = (eos_ext_ids[:, 0] >= 0).unsqueeze(1)    # [B, 1]
        has_eos_s1 = (eos_ext_ids[:, 1] >= 0).unsqueeze(1)     # [B, 1]

        p_adj_slice = slice(64, 80)
        p_skip_slice = slice(80, 96)
        q_adj_slice = slice(32, 48)
        q_skip_slice = slice(48, 64)

        scale_adj = self.adj_cost_scale() / float(ADJ_DIM)
        scale_skip = self.skip_cost_scale() / float(SKIP_DIM)
        hop2_w = float(HOP2_WEIGHT_Q10) / 1024.0

        # Running state across step k = 0 .. max_steps - 1 for [B, M]
        prev_r = torch.zeros((bsz, num_paths), dtype=torch.long, device=dev)  # 0 = BOS rightId
        prev_p_adj = bos_vecs[:, 0, p_adj_slice].unsqueeze(1).expand(-1, num_paths, -1)
        prev_has_adj = has_bos_adj.expand(-1, num_paths)

        c1_p_skip = bos_vecs[:, 1, p_skip_slice].unsqueeze(1).expand(-1, num_paths, -1)
        c1_valid = has_bos_s1.expand(-1, num_paths)
        c2_p_skip = bos_vecs[:, 2, p_skip_slice].unsqueeze(1).expand(-1, num_paths, -1)
        c2_valid = has_bos_s2.expand(-1, num_paths)
        from_bos_only = torch.ones((bsz, num_paths), dtype=torch.bool, device=dev)
        gap_hops = torch.zeros((bsz, num_paths), dtype=torch.long, device=dev)
        last_noisy = torch.zeros((bsz, num_paths), dtype=torch.bool, device=dev)

        morph_sum = torch.zeros((bsz, num_paths), dtype=torch.float32, device=dev)
        neural_sum = torch.zeros((bsz, num_paths), dtype=torch.float32, device=dev)

        for k in range(max_steps):
            nid = path_nodes[:, :, k]  # [B, M]
            active = nid >= 0
            if not active.any():
                break
            safe_nid = torch.clamp(nid, min=0)

            cur_vec = torch.gather(vec_nodes, 1, safe_nid.unsqueeze(-1).expand(-1, -1, TOTAL_NODE_VEC_DIM))
            cur_ndelta = torch.gather(node_delta, 1, safe_nid)
            cur_base = torch.gather(node_base_cost, 1, safe_nid)
            cur_l = torch.gather(node_lid, 1, safe_nid)
            cur_r = torch.gather(node_rid, 1, safe_nid)
            cur_fl = torch.gather(node_flags, 1, safe_nid)

            is_content = (cur_fl & NODE_FLAG_IS_CONTENT) != 0
            is_bridge = (cur_fl & NODE_FLAG_IS_BRIDGE) != 0
            is_hard = (cur_fl & NODE_FLAG_HARD_BOUNDARY) != 0
            is_noisy = (cur_fl & NODE_FLAG_NOISY) != 0

            # Morphological step cost: conn(prev_r, cur_l) + node_base_cost
            step_conn = conn_matrix[prev_r, cur_l]
            morph_step = step_conn + cur_base

            # Neural edge cost: 1-hop immediate adj + skip-particle content trigram
            q_adj = cur_vec[:, :, q_adj_slice]
            c_adj = (prev_p_adj * q_adj).sum(dim=-1) * scale_adj
            c_adj = torch.where(prev_has_adj, c_adj, torch.zeros_like(c_adj))

            q_skip = cur_vec[:, :, q_skip_slice]
            d1 = torch.where(c1_valid, (c1_p_skip * q_skip).sum(dim=-1), torch.zeros_like(c_adj))
            d2 = torch.where(c2_valid, (c2_p_skip * q_skip).sum(dim=-1) * hop2_w, torch.zeros_like(c_adj))
            c_skip = torch.where(is_content, (d1 + d2) * scale_skip, torch.zeros_like(c_adj))

            edge_d = torch.clamp(c_adj + c_skip, -float(MAX_EDGE_BONUS), float(MAX_EDGE_PENALTY))
            # Attenuate external-BOS-only negative bonus on noisy nodes by 0.5x
            attenuate = is_noisy & from_bos_only & (edge_d < 0.0)
            edge_d = torch.where(attenuate, edge_d * 0.5, edge_d)

            act_f = active.to(torch.float32)
            morph_sum = morph_sum + morph_step.float() * act_f
            neural_sum = neural_sum + (cur_ndelta.float() + edge_d.float()) * act_f

            # Advance state where active
            cur_p_adj = cur_vec[:, :, p_adj_slice]
            cur_p_skip = cur_vec[:, :, p_skip_slice]

            prev_r = torch.where(active, cur_r, prev_r)
            prev_p_adj = torch.where(active.unsqueeze(-1), cur_p_adj, prev_p_adj)
            prev_has_adj = torch.where(active, ~is_hard, prev_has_adj)
            last_noisy = torch.where(active, is_noisy, last_noisy)

            # Advance content-word skip history
            # 1) Hard boundary wipes c1, c2
            # 2) Content word shifts c1 -> c2, cur -> c1, clears from_bos_only & gap_hops
            # 3) Bridge leaves c1, c2 unchanged
            # 4) Non-bridge non-content increments gap_hops; if gap_hops >= 4, wipes c1, c2
            next_gap = torch.where(
                is_hard | is_content,
                torch.zeros_like(gap_hops),
                torch.where(is_bridge, gap_hops, gap_hops + 1),
            )
            wipe = is_hard | (~is_content & ~is_bridge & (next_gap >= 4))

            new_c2_skip = torch.where(is_content.unsqueeze(-1), c1_p_skip, c2_p_skip)
            new_c2_val = torch.where(wipe, torch.zeros_like(c2_valid), torch.where(is_content, c1_valid, c2_valid))
            new_c1_skip = torch.where(is_content.unsqueeze(-1), cur_p_skip, c1_p_skip)
            new_c1_val = torch.where(
                wipe,
                torch.zeros_like(c1_valid),
                torch.where(is_content, torch.ones_like(c1_valid), c1_valid),
            )
            new_from_bos = torch.where(wipe | is_content, torch.zeros_like(from_bos_only), from_bos_only)

            c2_p_skip = torch.where(active.unsqueeze(-1), new_c2_skip, c2_p_skip)
            c2_valid = torch.where(active, new_c2_val, c2_valid)
            c1_p_skip = torch.where(active.unsqueeze(-1), new_c1_skip, c1_p_skip)
            c1_valid = torch.where(active, new_c1_val, c1_valid)
            from_bos_only = torch.where(active, new_from_bos, from_bos_only)
            gap_hops = torch.where(active, next_gap, gap_hops)

        # Final EOS transition: conn(prev_r, 0) + external rightContext lookahead
        has_any_node = path_nodes[:, :, 0] >= 0
        eos_conn = conn_matrix[prev_r, torch.zeros_like(prev_r)].float()

        eos_q_adj = eos_vecs[:, 0, q_adj_slice].unsqueeze(1).expand(-1, num_paths, -1)
        eos_c_adj = (prev_p_adj * eos_q_adj).sum(dim=-1) * scale_adj
        eos_c_adj = torch.where(prev_has_adj & has_eos_adj.expand(-1, num_paths), eos_c_adj, torch.zeros_like(eos_c_adj))

        eos_q_skip = eos_vecs[:, 1, q_skip_slice].unsqueeze(1).expand(-1, num_paths, -1)
        eos_d1 = torch.where(c1_valid, (c1_p_skip * eos_q_skip).sum(dim=-1), torch.zeros_like(eos_c_adj))
        eos_d2 = torch.where(c2_valid, (c2_p_skip * eos_q_skip).sum(dim=-1) * hop2_w, torch.zeros_like(eos_c_adj))
        eos_c_skip = torch.where(has_eos_s1.expand(-1, num_paths), (eos_d1 + eos_d2) * scale_skip, torch.zeros_like(eos_c_adj))

        eos_edge = torch.clamp(eos_c_adj + eos_c_skip, -float(MAX_EDGE_BONUS), float(MAX_EDGE_PENALTY))
        eos_edge = torch.where(last_noisy & (eos_edge < 0.0), eos_edge * 0.5, eos_edge)

        valid_path_f = has_any_node.to(torch.float32)
        morph_sum = morph_sum + eos_conn * valid_path_f
        neural_sum = neural_sum + eos_edge.float() * valid_path_f
        return morph_sum + neural_sum, neural_sum


# ==============================================================================
# Bit-Exact Pure-Integer Reference Simulator (100% identical to C++ & Kotlin)
# ==============================================================================

def _clamp_i32(v: int, lo: int, hi: int) -> int:
    return lo if v < lo else (hi if v > hi else v)


def _trunc_div(a: int, b: int) -> int:
    """C / Java / Kotlin integer division truncating toward zero."""
    if b == 0:
        return 0
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _linear_i8(
    x_i8: np.ndarray,      # [..., in_dim] int8
    w_i8: np.ndarray,      # [out_dim, in_dim] int8
    mult_q16: np.ndarray,  # [out_dim] int32
    bias_q16: np.ndarray,  # [out_dim] int32
) -> np.ndarray:
    acc = x_i8.astype(np.int32) @ w_i8.astype(np.int32).T  # [..., out_dim] int32
    scaled = (bias_q16.astype(np.int64) + acc.astype(np.int64) * mult_q16.astype(np.int64)) >> 16
    return np.clip(scaled, -127, 127).astype(np.int8)


@dataclass
class ExportedSnlsParams:
    char_map_keys: np.ndarray       # uint16[num_chars]
    char_map_vals: np.ndarray       # uint16[num_chars]
    char_emb: np.ndarray            # int8[5120, 64]
    seg_emb: np.ndarray             # int8[3, 64]
    conv_layers: list[dict[str, np.ndarray]]
    proj_start: tuple[np.ndarray, np.ndarray, np.ndarray]
    proj_end: tuple[np.ndarray, np.ndarray, np.ndarray]
    proj_mid: tuple[np.ndarray, np.ndarray, np.ndarray]
    proj_cl: tuple[np.ndarray, np.ndarray, np.ndarray]
    proj_cr: tuple[np.ndarray, np.ndarray, np.ndarray]
    word_hash_table: np.ndarray     # uint64[table_size]
    word_id_table: np.ndarray       # int32[table_size]
    word_vec: np.ndarray            # int8[V_w, 96]
    word_uni_bias: np.ndarray       # int16[V_w]
    bigram_emb: np.ndarray          # int8[2048, 64]
    shape_emb: np.ndarray           # int8[64, 64]
    lid_in_emb: np.ndarray          # int8[2656, 64]
    rid_in_emb: np.ndarray          # int8[2656, 64]
    oov_fc1: tuple[np.ndarray, np.ndarray, np.ndarray]
    oov_fc2: tuple[np.ndarray, np.ndarray, np.ndarray]
    oov_uni_head: tuple[np.ndarray, np.ndarray, np.ndarray]
    pos_l_res: np.ndarray           # int8[2656, 96]
    pos_r_res: np.ndarray           # int8[2656, 96]
    pos_l_bias: np.ndarray          # int16[2656]
    pos_r_bias: np.ndarray          # int16[2656]
    scale_span_q20: int             # int32: round((span_scale / (127*127*32)) * 2^20)
    scale_adj_q20: int              # int32: round((adj_scale / (127*127*16)) * 2^20)
    scale_skip_q20: int             # int32: round((skip_scale / (127*127*16)) * 2^20)
    scale_oov_uni_q16: int          # int32: round((uni_scale / 127) * 2^16)


class SnlsInt8Simulator:
    """Exact bit-for-bit integer reference implementation of C++ `snls_native.cpp` & Kotlin."""

    def __init__(self, p: ExportedSnlsParams) -> None:
        self.p = p
        self.char_lookup: dict[int, int] = {
            int(k): int(v) for k, v in zip(p.char_map_keys.tolist(), p.char_map_vals.tolist())
        }
        self.table_mask = len(p.word_hash_table) - 1

    def lookup_char_id(self, u16: int) -> int:
        cid = self.char_lookup.get(u16, 0)
        if cid > 0:
            return cid
        from .spec import char_hash_index
        return char_hash_index(u16)

    def lookup_word_id(self, surface: str) -> int:
        from .spec import fnv1a_64_utf16
        if not surface or len(surface) > 12:
            return -1
        h = fnv1a_64_utf16(surface)
        slot = h & self.table_mask
        while True:
            stored = int(self.p.word_hash_table[slot])
            if stored == h:
                return int(self.p.word_id_table[slot])
            if stored == 0:
                return -1
            slot = (slot + 1) & self.table_mask

    def encode_span_tables(
        self,
        left_u16: list[int],
        read_u16: list[int],
        right_u16: list[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p = self.p
        l_left = len(left_u16)
        l_in = len(read_u16)
        l_right = len(right_u16)
        all_u16 = left_u16 + read_u16 + right_u16
        t_len = len(all_u16)
        segs = [0] * l_left + [1] * l_in + [2] * l_right

        cids = [self.lookup_char_id(u) for u in all_u16]
        x = np.clip(
            p.char_emb[cids].astype(np.int32) + p.seg_emb[segs].astype(np.int32),
            -127,
            127,
        ).astype(np.int8)  # [T, 64]

        for layer in p.conv_layers:
            dil = int(layer["dilation"][0])
            dw_w = layer["dw_w"]          # [64, 5] int8
            dw_m = layer["dw_m"]          # [64] int32
            dw_b = layer["dw_b"]          # [64] int32
            acc = np.zeros((t_len, CHAR_DIM), dtype=np.int32)
            for k in range(CONV_KERNEL):
                shift = (k - (CONV_KERNEL // 2)) * dil
                for t in range(t_len):
                    src_t = t + shift
                    if 0 <= src_t < t_len:
                        acc[t] += x[src_t].astype(np.int32) * dw_w[:, k].astype(np.int32)
            z = np.clip(
                (dw_b.astype(np.int64) + acc.astype(np.int64) * dw_m.astype(np.int64)) >> 16,
                -127,
                127,
            ).astype(np.int8)
            v = _linear_i8(z, layer["val_w"], layer["val_m"], layer["val_b"])
            gp = _linear_i8(z, layer["gate_w"], layer["gate_m"], layer["gate_b"])
            gq = np.clip(64 + ((gp.astype(np.int32) + 1) >> 1), 0, 128)
            upd = (v.astype(np.int32) * gq + 64) >> 7
            x = np.clip(x.astype(np.int32) + upd, -127, 127).astype(np.int8)

        x_read = x[l_left : l_left + l_in]
        s_start = _linear_i8(x_read, *p.proj_start)  # [L, 32]
        s_end = _linear_i8(x_read, *p.proj_end)      # [L, 32]
        s_mid = _linear_i8(x_read, *p.proj_mid)      # [L, 32]

        p_mid = np.zeros((l_in + 1, SPAN_DIM), dtype=np.int32)
        p_mid[1:] = np.cumsum(s_mid.astype(np.int32), axis=0)

        b_ext = np.zeros((SPAN_DIM,), dtype=np.int32)
        if l_left > 0:
            b_ext += _linear_i8(x[l_left - 1 : l_left], *p.proj_cl)[0].astype(np.int32)
        if l_right > 0:
            b_ext += _linear_i8(x[l_left + l_in : l_left + l_in + 1], *p.proj_cr)[0].astype(np.int32)
        return s_start, s_end, p_mid, b_ext

    def compute_node_vec_and_delta(
        self,
        surface: str,
        s_pos: int,
        length: int,
        left_id: int,
        right_id: int,
        s_start: np.ndarray,
        s_end: np.ndarray,
        p_mid: np.ndarray,
        b_ext: np.ndarray,
    ) -> tuple[np.ndarray, int]:
        from .spec import char_bigram_bucket, compute_shape_id, str_to_utf16_units
        p = self.p
        lid = _clamp_i32(left_id, 0, POS_ID_CAP - 1)
        rid = _clamp_i32(right_id, 0, POS_ID_CAP - 1)
        wid = self.lookup_word_id(surface)

        if wid >= 0:
            vec_sel = p.word_vec[wid].astype(np.int32)
            b_sel = int(p.word_uni_bias[wid])
        else:
            u16s = str_to_utf16_units(surface)
            if not u16s:
                u16s = [0]
            first_cid = self.lookup_char_id(u16s[0])
            last_cid = self.lookup_char_id(u16s[-1])
            e_bi = np.zeros((CHAR_DIM,), dtype=np.int32)
            if len(u16s) >= 2:
                bi_cnt = min(len(u16s) - 1, 6)
                bi_sum = np.zeros((CHAR_DIM,), dtype=np.int32)
                for i in range(bi_cnt):
                    bi_sum += p.bigram_emb[char_bigram_bucket(u16s[i], u16s[i + 1])].astype(np.int32)
                for d in range(CHAR_DIM):
                    e_bi[d] = _trunc_div(bi_sum[d], bi_cnt)
            sh = compute_shape_id(u16s)
            comp_sum = (
                p.char_emb[first_cid].astype(np.int32)
                + p.char_emb[last_cid].astype(np.int32)
                + e_bi
                + p.shape_emb[sh].astype(np.int32)
                + p.lid_in_emb[lid].astype(np.int32)
                + p.rid_in_emb[rid].astype(np.int32)
            ) >> 1
            comp_in = np.clip(comp_sum, -127, 127).astype(np.int8)[None, :]
            h = np.maximum(0, _linear_i8(comp_in, *p.oov_fc1)).astype(np.int8)
            vec_sel = _linear_i8(h, *p.oov_fc2)[0].astype(np.int32)
            b_raw = int(_linear_i8(h, *p.oov_uni_head)[0, 0])
            b_sel = int((b_raw * p.scale_oov_uni_q16 + 32768) >> 16)

        vec_final = np.clip(
            vec_sel + p.pos_l_res[lid].astype(np.int32) + p.pos_r_res[rid].astype(np.int32),
            -127,
            127,
        ).astype(np.int8)
        b_final = _clamp_i32(b_sel + int(p.pos_l_bias[lid]) + int(p.pos_r_bias[rid]), -MAX_UNI_BIAS, MAX_UNI_BIAS)

        e_pos = s_pos + length
        mid_diff = p_mid[e_pos] - p_mid[s_pos]
        mid_mean = np.array([_trunc_div(int(mid_diff[d]), length) for d in range(SPAN_DIM)], dtype=np.int32)
        h_span = np.clip(
            (s_start[s_pos].astype(np.int32) + s_end[e_pos - 1].astype(np.int32) + mid_mean + b_ext) >> 1,
            -127,
            127,
        ).astype(np.int8)

        dot_span = int(np.sum(vec_final[:SPAN_DIM].astype(np.int32) * h_span.astype(np.int32)))
        span_cost = _clamp_i32(
            int((dot_span * p.scale_span_q20 + 524288) >> 20),
            -MAX_NODE_BONUS,
            MAX_NODE_PENALTY,
        )
        node_delta = _clamp_i32(span_cost + b_final, -MAX_NODE_BONUS, MAX_NODE_PENALTY)
        return vec_final, node_delta

    def compute_edge_delta(
        self,
        prev_vec: np.ndarray | None,
        prev_has_adj: bool,
        c1_vec: np.ndarray | None,
        c2_vec: np.ndarray | None,
        from_bos_only: bool,
        curr_vec: np.ndarray,
        curr_flags: int,
    ) -> int:
        p = self.p
        c_adj = 0
        if prev_has_adj and prev_vec is not None:
            dot_adj = int(np.sum(prev_vec[64:80].astype(np.int32) * curr_vec[32:48].astype(np.int32)))
            c_adj = int((dot_adj * p.scale_adj_q20 + 524288) >> 20)

        c_skip = 0
        if (curr_flags & NODE_FLAG_IS_CONTENT) != 0:
            q_skip = curr_vec[48:64].astype(np.int32)
            d1 = int(np.sum(c1_vec[80:96].astype(np.int32) * q_skip)) if c1_vec is not None else 0
            d2 = 0
            if c2_vec is not None:
                raw_d2 = int(np.sum(c2_vec[80:96].astype(np.int32) * q_skip))
                d2 = (raw_d2 * HOP2_WEIGHT_Q10) >> 10
            c_skip = int(((d1 + d2) * p.scale_skip_q20 + 524288) >> 20)

        edge_d = _clamp_i32(c_adj + c_skip, -MAX_EDGE_BONUS, MAX_EDGE_PENALTY)
        if (curr_flags & NODE_FLAG_NOISY) != 0 and from_bos_only and edge_d < 0:
            edge_d = _trunc_div(edge_d, 2)
        return edge_d

    def compute_eos_edge_delta(
        self,
        prev_vec: np.ndarray | None,
        prev_has_adj: bool,
        last_noisy: bool,
        c1_vec: np.ndarray | None,
        c2_vec: np.ndarray | None,
        eos_adj_vec: np.ndarray | None,
        eos_skip_vec: np.ndarray | None,
    ) -> int:
        p = self.p
        c_adj = 0
        if prev_has_adj and prev_vec is not None and eos_adj_vec is not None:
            dot_adj = int(np.sum(prev_vec[64:80].astype(np.int32) * eos_adj_vec[32:48].astype(np.int32)))
            c_adj = int((dot_adj * p.scale_adj_q20 + 524288) >> 20)

        c_skip = 0
        if eos_skip_vec is not None:
            q_skip = eos_skip_vec[48:64].astype(np.int32)
            d1 = int(np.sum(c1_vec[80:96].astype(np.int32) * q_skip)) if c1_vec is not None else 0
            d2 = 0
            if c2_vec is not None:
                raw_d2 = int(np.sum(c2_vec[80:96].astype(np.int32) * q_skip))
                d2 = (raw_d2 * HOP2_WEIGHT_Q10) >> 10
            c_skip = int(((d1 + d2) * p.scale_skip_q20 + 524288) >> 20)

        edge_d = _clamp_i32(c_adj + c_skip, -MAX_EDGE_BONUS, MAX_EDGE_PENALTY)
        if last_noisy and edge_d < 0:
            edge_d = _trunc_div(edge_d, 2)
        return edge_d
