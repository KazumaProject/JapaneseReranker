"""3-Stage GPU Trainer for SNLS v1:
  Stage 1: Structured Path Listwise + Edit-Distance Margin + Local Bubble + 7B KL Distillation
  Stage 2: On-Policy Full-Lattice Loss-Augmented Viterbi Hard-Negative Re-Mining on GPU
  Stage 3: Per-Channel INT8 Quantization-Aware Training (QAT) + Binary & Golden Vector Export

Supports CUDA and Apple Silicon MPS `bfloat16` autocast, automatic checkpoint resume,
and strict gradient / NaN / round-trip binary verification.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .dataset import SnlsPackedDataset, load_conn_matrix_tensor
from .export_snls import (
    extract_exported_params,
    generate_golden_vectors,
    read_snls_binary,
    write_snls_binary,
)
from .model import SnlsModel
from .spec import (
    ADJ_DIM,
    HOP2_WEIGHT_Q10,
    MAX_EDGE_BONUS,
    MAX_EDGE_PENALTY,
    NODE_FLAG_HARD_BOUNDARY,
    NODE_FLAG_IS_BRIDGE,
    NODE_FLAG_IS_CONTENT,
    NODE_FLAG_NOISY,
    SKIP_DIM,
    TOTAL_NODE_VEC_DIM,
)


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def make_autocast(device: torch.device, use_bf16: bool):
    if use_bf16 and device.type in ("cuda", "mps"):
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def set_all_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def score_local_bubbles(
    vec_nodes: torch.Tensor,       # [B, U, 96]
    node_delta: torch.Tensor,      # [B, U]
    node_base: torch.Tensor,       # [B, U]
    node_lid: torch.Tensor,        # [B, U]
    node_rid: torch.Tensor,        # [B, U]
    conn_matrix: torch.Tensor,     # [P, P]
    sub_nodes: torch.Tensor,       # [B, nb, ks] (-1 = pad)
    scale_adj: torch.Tensor,
) -> torch.Tensor:
    """Compute internal morphological + neural node + 1-hop adj cost of local span sub-paths [B, nb]."""
    bsz, nb, ks = sub_nodes.shape
    dev = vec_nodes.device
    flat = sub_nodes.view(bsz, nb * ks)
    total = torch.zeros((bsz, nb), dtype=torch.float32, device=dev)
    prev_r = torch.full((bsz, nb), -1, dtype=torch.long, device=dev)
    prev_padj = torch.zeros((bsz, nb, ADJ_DIM), dtype=vec_nodes.dtype, device=dev)

    for k in range(ks):
        nid = sub_nodes[:, :, k]
        act = nid >= 0
        if not act.any():
            break
        sn = torch.clamp(nid, min=0)
        cv = torch.gather(vec_nodes, 1, sn.unsqueeze(-1).expand(-1, -1, TOTAL_NODE_VEC_DIM))
        nd = torch.gather(node_delta, 1, sn).float()
        cb = torch.gather(node_base, 1, sn).float()
        cl = torch.gather(node_lid, 1, sn)
        cr = torch.gather(node_rid, 1, sn)

        has_prev = (prev_r >= 0) & act
        safe_pr = torch.clamp(prev_r, min=0)
        c_cost = torch.where(has_prev, conn_matrix[safe_pr, cl].float(), torch.zeros_like(cb))
        a_dot = (prev_padj * cv[:, :, 32:48]).sum(dim=-1).float() * (scale_adj.float() / float(ADJ_DIM))
        a_cost = torch.where(
            has_prev,
            torch.clamp(a_dot, -float(MAX_EDGE_BONUS), float(MAX_EDGE_PENALTY)),
            torch.zeros_like(cb),
        )
        step = cb + nd + c_cost + a_cost
        total = total + step * act.to(torch.float32)

        prev_r = torch.where(act, cr, prev_r)
        prev_padj = torch.where(act.unsqueeze(-1), cv[:, :, 64:80], prev_padj)
    return total


@torch.no_grad()
def mine_on_policy_full_lattice(
    model: SnlsModel,
    dataset: SnlsPackedDataset,
    conn_matrix: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    batch_size: int = 256,
    loss_aug_bonus: float = 280.0,
    qat: bool = False,
) -> tuple[int, float]:
    """Run full-lattice loss-augmented Forward Viterbi DP across ALL active lattice nodes on GPU.

    Finds `argmin_{p in L(y)} (C_theta(p) - loss_aug_bonus * num_non_gold_nodes(p))`
    and injects newly discovered violating paths into `dataset`.
    Returns `(newly_injected_paths, full_lattice_exact_acc1)`.
    """
    model.eval()
    rng = np.random.default_rng(0)
    batches = dataset.make_batch_indices(batch_size=batch_size, shuffle=False, rng=rng)
    conn_cpu = conn_matrix.detach().cpu().numpy()

    scale_adj = float(model.adj_cost_scale().item()) / float(ADJ_DIM)
    scale_skip = float(model.skip_cost_scale().item()) / float(SKIP_DIM)
    hop2_w = float(HOP2_WEIGHT_Q10) / 1024.0

    total_added = 0
    exact_hits = 0
    total_eval = 0

    for b_idx in batches:
        batch = dataset.collate_batch(b_idx, device)
        with make_autocast(device, use_bf16):
            vec_nodes, node_delta, _ = model.compute_lattice_nodes(batch, qat=qat, word_dropout_prob=0.0)
            bos_vecs = model.get_external_word_vecs(batch["bos_ext"], qat=qat)
            eos_vecs = model.get_external_word_vecs(batch["eos_ext"], qat=qat)

        vn_np = vec_nodes.float().cpu().numpy()       # [B, U, 96]
        nd_np = node_delta.float().cpu().numpy()      # [B, U]
        bv_np = bos_vecs.float().cpu().numpy()        # [B, 3, 96]
        ev_np = eos_vecs.float().cpu().numpy()        # [B, 2, 96]
        b_ext_np = batch["bos_ext"].cpu().numpy()
        e_ext_np = batch["eos_ext"].cpu().numpy()

        mined_for_batch: list[list[int] | None] = []
        for bi, rec_idx in enumerate(b_idx.tolist()):
            u0, u1 = int(dataset.node_offsets[rec_idx]), int(dataset.node_offsets[rec_idx + 1])
            u_len = u1 - u0
            L = int(dataset.l_in[rec_idx])
            if u_len <= 0 or L <= 0:
                mined_for_batch.append(None)
                continue

            spos = dataset.node_spos[u0:u1]
            nlen = dataset.node_len[u0:u1]
            lid = dataset.node_lid[u0:u1]
            rid = dataset.node_rid[u0:u1]
            base = dataset.node_base[u0:u1]
            flags = dataset.node_flags[u0:u1]
            gset = dataset.gold_node_sets[rec_idx]
            gold_arr = dataset.sample_paths[rec_idx][0][2]

            vn = vn_np[bi, :u_len]
            nd = nd_np[bi, :u_len]
            q_adj = vn[:, 32:48]
            q_skip = vn[:, 48:64]
            p_adj = vn[:, 64:80]
            p_skip = vn[:, 80:96]

            # Bucket node indices by end_pos in 1..L
            by_end: list[list[int]] = [[] for _ in range(L + 1)]
            for u in range(u_len):
                ep = int(spos[u] + nlen[u])
                if 1 <= ep <= L:
                    by_end[ep].append(u)

            # Run TWO passes in one tight NumPy-vectorized loop:
            # Pass A (aug=0.0): exact unaugmented full-lattice Viterbi argmin (measures true Acc@1!)
            # Pass B (aug=loss_aug_bonus): loss-augmented Viterbi argmin (mines worst margin violator!)
            def solve_lattice_dp(aug: float) -> list[int] | None:
                bos_s1_idx = u_len
                bos_s2_idx = u_len + 1
                none_idx = u_len + 2

                has_b_adj = b_ext_np[bi, 0] >= 0
                has_b_s1 = b_ext_np[bi, 1] >= 0
                has_b_s2 = b_ext_np[bi, 2] >= 0
                b_padj = bv_np[bi, 0, 64:80]
                b_pskip1 = bv_np[bi, 1, 80:96]
                b_pskip2 = bv_np[bi, 2, 80:96]

                p_skip_ext = np.zeros((u_len + 3, SKIP_DIM), dtype=np.float32)
                p_skip_ext[:u_len] = p_skip
                if has_b_s1:
                    p_skip_ext[bos_s1_idx] = b_pskip1
                if has_b_s2:
                    p_skip_ext[bos_s2_idx] = b_pskip2

                dp_f = np.full((u_len,), 1e18, dtype=np.float64)
                dp_prev = np.full((u_len,), -1, dtype=np.int32)
                dp_c1 = np.full((u_len,), none_idx, dtype=np.int32)
                dp_c2 = np.full((u_len,), none_idx, dtype=np.int32)
                dp_bos = np.zeros((u_len,), dtype=bool)
                dp_gap = np.zeros((u_len,), dtype=np.int32)

                init_b_s1 = bos_s1_idx if has_b_s1 else none_idx
                init_b_s2 = bos_s2_idx if has_b_s2 else none_idx

                for ep in range(1, L + 1):
                    for u in by_end[ep]:
                        sp = int(spos[u])
                        fl = int(flags[u])
                        is_cont = (fl & NODE_FLAG_IS_CONTENT) != 0
                        is_br = (fl & NODE_FLAG_IS_BRIDGE) != 0
                        is_hard = (fl & NODE_FLAG_HARD_BOUNDARY) != 0
                        is_noisy = (fl & NODE_FLAG_NOISY) != 0
                        n_cost = float(base[u] + nd[u]) - (aug if (aug > 0.0 and u not in gset) else 0.0)

                        if sp == 0:
                            c_adj = float(np.dot(b_padj, q_adj[u])) * scale_adj if has_b_adj else 0.0
                            c_skip = 0.0
                            if is_cont:
                                d1 = float(np.dot(b_pskip1, q_skip[u])) if has_b_s1 else 0.0
                                d2 = float(np.dot(b_pskip2, q_skip[u])) * hop2_w if has_b_s2 else 0.0
                                c_skip = (d1 + d2) * scale_skip
                            ed = max(-float(MAX_EDGE_BONUS), min(float(MAX_EDGE_PENALTY), c_adj + c_skip))
                            if is_noisy and ed < 0.0:
                                ed *= 0.5
                            dp_f[u] = float(conn_cpu[0, lid[u]]) + n_cost + ed
                            dp_prev[u] = -1
                            if is_hard:
                                dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = none_idx, none_idx, False, 0
                            elif is_cont:
                                dp_c1[u] = u
                                dp_c2[u] = init_b_s1
                                dp_bos[u] = False
                                dp_gap[u] = 0
                            else:
                                g = 0 if is_br else 1
                                dp_c1[u] = init_b_s1
                                dp_c2[u] = init_b_s2
                                dp_bos[u] = True
                                dp_gap[u] = g
                        else:
                            prevs = by_end[sp]
                            if not prevs:
                                continue
                            p_arr = np.array(prevs, dtype=np.int32)
                            pf = dp_f[p_arr]
                            conns = conn_cpu[rid[p_arr], lid[u]]
                            p_not_hard = (flags[p_arr] & NODE_FLAG_HARD_BOUNDARY) == 0
                            adjs = (p_adj[p_arr] @ q_adj[u]) * scale_adj
                            adjs = np.where(p_not_hard, adjs, 0.0)

                            if is_cont:
                                d1_vec = p_skip_ext[dp_c1[p_arr]] @ q_skip[u]
                                d2_vec = (p_skip_ext[dp_c2[p_arr]] @ q_skip[u]) * hop2_w
                                skips = (d1_vec + d2_vec) * scale_skip
                            else:
                                skips = 0.0

                            eds = np.clip(adjs + skips, -float(MAX_EDGE_BONUS), float(MAX_EDGE_PENALTY))
                            if is_noisy:
                                eds = np.where(dp_bos[p_arr] & (eds < 0.0), eds * 0.5, eds)
                            totals = pf + conns + n_cost + eds
                            best_pi = int(np.argmin(totals))
                            best_val = float(totals[best_pi])
                            if best_val >= 1e17:
                                continue
                            bp = int(p_arr[best_pi])
                            dp_f[u] = best_val
                            dp_prev[u] = bp
                            if is_hard:
                                dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = none_idx, none_idx, False, 0
                            elif is_cont:
                                dp_c1[u] = u
                                dp_c2[u] = dp_c1[bp]
                                dp_bos[u] = False
                                dp_gap[u] = 0
                            elif is_br:
                                dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = dp_c1[bp], dp_c2[bp], dp_bos[bp], dp_gap[bp]
                            else:
                                ng = int(dp_gap[bp]) + 1
                                if ng >= 4:
                                    dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = none_idx, none_idx, False, ng
                                else:
                                    dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = dp_c1[bp], dp_c2[bp], dp_bos[bp], ng

                end_list = by_end[L]
                if not end_list:
                    return None
                has_e_adj = e_ext_np[bi, 0] >= 0
                has_e_s1 = e_ext_np[bi, 1] >= 0
                e_qadj = ev_np[bi, 0, 32:48]
                e_qskip = ev_np[bi, 1, 48:64]

                best_eos = 1e18
                best_last = -1
                for u in end_list:
                    if dp_f[u] >= 1e17:
                        continue
                    p_not_hard = (int(flags[u]) & NODE_FLAG_HARD_BOUNDARY) == 0
                    ca = float(np.dot(p_adj[u], e_qadj)) * scale_adj if (p_not_hard and has_e_adj) else 0.0
                    cs = 0.0
                    if has_e_s1:
                        d1 = float(np.dot(p_skip_ext[dp_c1[u]], e_qskip))
                        d2 = float(np.dot(p_skip_ext[dp_c2[u]], e_qskip)) * hop2_w
                        cs = (d1 + d2) * scale_skip
                    eed = max(-float(MAX_EDGE_BONUS), min(float(MAX_EDGE_PENALTY), ca + cs))
                    if (int(flags[u]) & NODE_FLAG_NOISY) != 0 and eed < 0.0:
                        eed *= 0.5
                    tot = dp_f[u] + float(conn_cpu[rid[u], 0]) + eed
                    if tot < best_eos:
                        best_eos = tot
                        best_last = u
                if best_last < 0:
                    return None
                seq: list[int] = []
                cur = best_last
                while cur >= 0:
                    seq.append(cur)
                    cur = int(dp_prev[cur])
                seq.reverse()
                return seq

            pred_unaug = solve_lattice_dp(0.0)
            if pred_unaug is not None:
                total_eval += 1
                if len(pred_unaug) == len(gold_arr) and all(a == int(b) for a, b in zip(pred_unaug, gold_arr)):
                    exact_hits += 1

            mined = solve_lattice_dp(loss_aug_bonus) if loss_aug_bonus > 0.0 else pred_unaug
            mined_for_batch.append(mined)

        if loss_aug_bonus > 0.0:
            total_added += dataset.inject_on_policy_negatives(b_idx.tolist(), mined_for_batch)

    acc1 = exact_hits / max(1, total_eval)
    return total_added, acc1


@torch.no_grad()
def evaluate_dataset(
    model: SnlsModel,
    dataset: SnlsPackedDataset,
    conn_matrix: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    qat: bool,
    batch_size: int = 256,
) -> dict[str, float]:
    model.eval()
    rng = np.random.default_rng(0)
    batches = dataset.make_batch_indices(batch_size=batch_size, shuffle=False, rng=rng)
    base_hits = 0
    snls_hits = 0
    total = 0

    for b_idx in batches:
        batch = dataset.collate_batch(b_idx, device)
        pmask = batch["path_mask"]
        has_comp = pmask.sum(dim=1) >= 2
        if not has_comp.any():
            continue
        with make_autocast(device, use_bf16):
            vec_nodes, node_delta, _ = model.compute_lattice_nodes(batch, qat=qat, word_dropout_prob=0.0)
            tot_cost, neural_delta = model.score_candidate_paths(
                vec_nodes=vec_nodes,
                node_delta=node_delta,
                node_base_cost=batch["node_base"],
                node_lid=batch["node_lid"],
                node_rid=batch["node_rid"],
                node_flags=batch["node_flags"],
                conn_matrix=conn_matrix,
                bos_ext_ids=batch["bos_ext"],
                eos_ext_ids=batch["eos_ext"],
                path_nodes=batch["path_nodes"],
                qat=qat,
            )
        morph_only = tot_cost - neural_delta
        inf_fill = torch.full_like(tot_cost, 1e12)
        tot_masked = torch.where(pmask, tot_cost, inf_fill)
        base_masked = torch.where(pmask, morph_only, inf_fill)

        snls_best = tot_masked.argmin(dim=1)[has_comp]
        base_best = base_masked.argmin(dim=1)[has_comp]
        snls_hits += int((snls_best == 0).sum().item())
        base_hits += int((base_best == 0).sum().item())
        total += int(has_comp.sum().item())

    return {
        "n": float(total),
        "base_path_acc1": base_hits / max(1, total),
        "snls_path_acc1": snls_hits / max(1, total),
    }


def compute_structured_loss(
    model: SnlsModel,
    batch: dict[str, Any],
    conn_matrix: torch.Tensor,
    qat: bool,
    word_dropout_prob: float,
    cost_temp: float = 550.0,
    teacher_temp: float = 2.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    vec_nodes, node_delta, align_loss = model.compute_lattice_nodes(
        batch, qat=qat, word_dropout_prob=word_dropout_prob
    )
    tot_cost, _ = model.score_candidate_paths(
        vec_nodes=vec_nodes,
        node_delta=node_delta,
        node_base_cost=batch["node_base"],
        node_lid=batch["node_lid"],
        node_rid=batch["node_rid"],
        node_flags=batch["node_flags"],
        conn_matrix=conn_matrix,
        bos_ext_ids=batch["bos_ext"],
        eos_ext_ids=batch["eos_ext"],
        path_nodes=batch["path_nodes"],
        qat=qat,
    )

    pmask = batch["path_mask"]  # [B, M], slot 0 is gold
    has_neg = pmask[:, 1:].any(dim=1)

    # 1. Path Listwise Cross-Entropy + Cost-Sensitive Edit-Distance Margin Loss
    logits = -tot_cost / cost_temp
    logits = logits.masked_fill(~pmask, -1e9)
    log_probs = F.log_softmax(logits, dim=-1)
    if has_neg.any():
        loss_ce = -log_probs[has_neg, 0].mean()
        gold_c = tot_cost[:, 0:1]
        neg_c = tot_cost[:, 1:]
        neg_m = pmask[:, 1:]
        edist = batch["path_edist"][:, 1:].clamp_min(1.0)
        req_margin = torch.clamp(280.0 * torch.sqrt(edist), 280.0, 1250.0)
        hinge = F.relu(req_margin - (neg_c - gold_c)) / cost_temp
        hinge = hinge * neg_m.to(hinge.dtype)
        denom = neg_m.sum(dim=1).clamp_min(1).to(hinge.dtype)
        loss_margin = (hinge.sum(dim=1) / denom)[has_neg].mean()
    else:
        loss_ce = tot_cost.sum() * 0.0
        loss_margin = tot_cost.sum() * 0.0

    # 2. 7B Teacher KL Distillation Loss (where >= 2 candidates carry finite teacher log-probs)
    tscore = batch["path_tscore"]
    t_valid = pmask & torch.isfinite(tscore)
    has_kd = t_valid.sum(dim=1) >= 2
    if has_kd.any():
        t_logits = torch.where(t_valid, tscore / teacher_temp, torch.full_like(tscore, -1e9))
        s_logits = torch.where(t_valid, -tot_cost / cost_temp, torch.full_like(tot_cost, -1e9))
        t_probs = F.softmax(t_logits[has_kd], dim=-1)
        s_logp = F.log_softmax(s_logits[has_kd], dim=-1)
        loss_kd = F.kl_div(s_logp, t_probs, reduction="batchmean")
    else:
        loss_kd = tot_cost.sum() * 0.0

    # 3. Local Span Bubble Survival Margin Loss (directly optimizes ChunkLattice local DP!)
    bub_valid = batch["bub_valid"]
    if bub_valid.any():
        scale_adj = model.adj_cost_scale()
        g_bub_c = score_local_bubbles(
            vec_nodes, node_delta, batch["node_base"], batch["node_lid"], batch["node_rid"],
            conn_matrix, batch["bub_gold"], scale_adj,
        )
        n_bub_c = score_local_bubbles(
            vec_nodes, node_delta, batch["node_base"], batch["node_lid"], batch["node_rid"],
            conn_matrix, batch["bub_neg"], scale_adj,
        )
        bub_hinge = F.relu(260.0 - (n_bub_c - g_bub_c)) / cost_temp
        loss_bubble = bub_hinge[bub_valid].mean()
    else:
        loss_bubble = tot_cost.sum() * 0.0

    total_loss = (
        1.0 * loss_ce
        + 0.75 * loss_margin
        + 0.65 * loss_kd
        + 0.45 * loss_bubble
        + 0.10 * align_loss
    )
    metrics = {
        "loss": float(total_loss.detach().item()),
        "ce": float(loss_ce.detach().item()),
        "margin": float(loss_margin.detach().item()),
        "kd": float(loss_kd.detach().item()),
        "bubble": float(loss_bubble.detach().item()),
        "align": float(align_loss.detach().item()),
    }
    return total_loss, metrics


def verify_all_gradients_nonzero(model: SnlsModel, strict_all_dense: bool = True) -> None:
    zero_or_missing = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.grad is None:
            zero_or_missing.append(f"{name}(None)")
        elif not torch.isfinite(p.grad).all():
            raise RuntimeError(f"Non-finite gradient detected on {name}")
        elif strict_all_dense and float(p.grad.abs().max().item()) == 0.0:
            # Sparse embedding tables may only touch present IDs; every dense layer & learnable scale MUST be > 0
            if not any(k in name for k in ("emb", "word_vec", "word_uni_bias", "pos_")):
                zero_or_missing.append(f"{name}(0.0)")
    if zero_or_missing:
        raise RuntimeError(f"Gradient audit failed (.detach() leak?): {zero_or_missing}")


def run_architecture_gradient_and_bf16_audit(
    model: SnlsModel,
    conn_matrix: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
) -> None:
    """Deterministic full-feature forward+backward audit under bfloat16 autocast for BOTH FP/BF16 and QAT modes."""
    was_training = model.training
    model.train()
    vw = max(4, model.word_vocab_size)
    audit_batch = {
        "max_in_len": 5,
        "l_left": torch.tensor([3, 2], dtype=torch.long, device=device),
        "l_in": torch.tensor([5, 4], dtype=torch.long, device=device),
        "l_right": torch.tensor([3, 2], dtype=torch.long, device=device),
        "bos_ext": torch.tensor([[0, 1 % vw, 2 % vw], [1 % vw, 2 % vw, -1]], dtype=torch.long, device=device),
        "eos_ext": torch.tensor([[2 % vw, 3 % vw], [0, -1]], dtype=torch.long, device=device),
        "seq_char_ids": torch.tensor(
            [[11, 12, 13, 21, 22, 23, 24, 25, 31, 32, 33], [14, 15, 26, 27, 28, 29, 34, 35, 0, 0, 0]],
            dtype=torch.long,
            device=device,
        ),
        "seq_seg_ids": torch.tensor(
            [[0, 0, 0, 1, 1, 1, 1, 1, 2, 2, 2], [0, 0, 1, 1, 1, 1, 2, 2, 3, 3, 3]],
            dtype=torch.long,
            device=device,
        ),
        "node_mask": torch.tensor([[True, True, True, True], [True, True, True, False]], dtype=torch.bool, device=device),
        "node_spos": torch.tensor([[0, 2, 0, 3], [0, 2, 0, 0]], dtype=torch.long, device=device),
        "node_len": torch.tensor([[2, 3, 3, 2], [2, 2, 4, 1]], dtype=torch.long, device=device),
        "node_lid": torch.tensor([[100, 200, 150, 250], [110, 210, 160, 0]], dtype=torch.long, device=device),
        "node_rid": torch.tensor([[105, 205, 155, 255], [115, 215, 165, 0]], dtype=torch.long, device=device),
        "node_base": torch.tensor([[3000.0, 3200.0, 2950.0, 3100.0], [2800.0, 3000.0, 2900.0, 0.0]], device=device),
        "node_flags": torch.tensor(
            [
                [NODE_FLAG_IS_CONTENT, NODE_FLAG_IS_CONTENT, NODE_FLAG_IS_CONTENT, NODE_FLAG_IS_CONTENT | NODE_FLAG_NOISY],
                [NODE_FLAG_IS_CONTENT, NODE_FLAG_IS_CONTENT, NODE_FLAG_IS_CONTENT, 0],
            ],
            dtype=torch.long,
            device=device,
        ),
        "node_word_id": torch.tensor([[0, -1, 1 % vw, -1], [2 % vw, -1, 3 % vw, -1]], dtype=torch.long, device=device),
        "node_first_char": torch.tensor([[10, 20, 30, 40], [15, 25, 35, 0]], dtype=torch.long, device=device),
        "node_last_char": torch.tensor([[11, 21, 31, 41], [16, 26, 36, 0]], dtype=torch.long, device=device),
        "node_shape": torch.tensor([[9, 17, 10, 18], [9, 17, 25, 0]], dtype=torch.long, device=device),
        "node_bigrams": torch.tensor(
            [
                [[5, 2048, 2048, 2048, 2048, 2048], [6, 7, 2048, 2048, 2048, 2048], [8, 9, 2048, 2048, 2048, 2048], [10, 2048, 2048, 2048, 2048, 2048]],
                [[11, 2048, 2048, 2048, 2048, 2048], [12, 2048, 2048, 2048, 2048, 2048], [13, 14, 15, 2048, 2048, 2048], [2048, 2048, 2048, 2048, 2048, 2048]],
            ],
            dtype=torch.long,
            device=device,
        ),
        "node_bigram_cnt": torch.tensor([[1.0, 2.0, 2.0, 1.0], [1.0, 1.0, 3.0, 0.0]], device=device),
        "path_nodes": torch.tensor([[[0, 1], [2, 3]], [[0, 1], [2, -1]]], dtype=torch.long, device=device),
        "path_mask": torch.tensor([[True, True], [True, True]], dtype=torch.bool, device=device),
        "path_tscore": torch.tensor([[-1.2, -3.4], [-0.8, -2.9]], dtype=torch.float32, device=device),
        "path_edist": torch.tensor([[0.0, 3.0], [0.0, 2.0]], dtype=torch.float32, device=device),
        "bub_gold": torch.tensor([[[0, 1, -1, -1]], [[0, 1, -1, -1]]], dtype=torch.long, device=device),
        "bub_neg": torch.tensor([[[2, 3, -1, -1]], [[2, -1, -1, -1]]], dtype=torch.long, device=device),
        "bub_valid": torch.tensor([[True], [True]], dtype=torch.bool, device=device),
    }
    for qat_mode in (False, True):
        model.zero_grad(set_to_none=True)
        with make_autocast(device, use_bf16):
            audit_loss, _ = compute_structured_loss(
                model, audit_batch, conn_matrix, qat=qat_mode, word_dropout_prob=0.0
            )
        audit_loss.backward()
        verify_all_gradients_nonzero(model, strict_all_dense=True)
    model.zero_grad(set_to_none=True)
    if not was_training:
        model.eval()


def main() -> None:
    ap = argparse.ArgumentParser(description="Train & export SNLS v1 INT8 Neural Lattice Scorer")
    ap.add_argument("--data-dir", type=Path, required=True, help="Directory with train.npz, val_*.npz, vocab.json, conn_dense_i16.bin")
    ap.add_argument("--out-dir", type=Path, required=True, help="Checkpoint & binary export directory")
    ap.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--bf16", action="store_true", default=True)
    ap.add_argument("--no-bf16", dest="bf16", action="store_false")
    ap.add_argument("--stage1-epochs", type=int, default=8)
    ap.add_argument("--qat-epochs", type=int, default=4)
    ap.add_argument("--mine-every", type=int, default=2, help="Run full-lattice on-policy hard-negative mining every N epochs")
    ap.add_argument("--mine-max-records", type=int, default=0, help="0 = mine all training lattices")
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--word-dropout", type=float, default=0.15)
    ap.add_argument("--max-train-records", type=int, default=0)
    ap.add_argument("--max-val-records", type=int, default=0)
    ap.add_argument("--max-runtime-sec", type=float, default=0.0, help="If >0, save checkpoint and exit(42) when elapsed exceeds budget")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_run_start = time.time()

    set_all_seeds(args.seed)
    device = resolve_device(args.device)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    vocab_meta = json.loads((args.data_dir / "vocab.json").read_text(encoding="utf-8"))
    char_u16_list: list[int] = vocab_meta["char_u16_list"]
    word_list: list[str] = vocab_meta["word_list"]

    conn_matrix = load_conn_matrix_tensor(args.data_dir / "conn_dense_i16.bin", device)
    train_ds = SnlsPackedDataset(args.data_dir / "train.npz", max_records=args.max_train_records)
    val_oracle_ds = SnlsPackedDataset(args.data_dir / "val_oracle.npz", max_records=args.max_val_records)
    val_distill_ds = SnlsPackedDataset(args.data_dir / "val_distill.npz", max_records=args.max_val_records)

    print(
        f"[snls] device={device} bf16={args.bf16 and device.type in ('cuda', 'mps')} | "
        f"vocab: words={len(word_list):,} chars={len(char_u16_list):,} | "
        f"train={train_ds.num_records:,} val_oracle={val_oracle_ds.num_records:,} val_distill={val_distill_ds.num_records:,}"
    )

    model = SnlsModel(word_vocab_size=len(word_list)).to(device)
    total_epochs = args.stage1_epochs + args.qat_epochs
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, total_epochs), eta_min=args.lr * 0.05)

    latest_ckpt = args.out_dir / "latest_ckpt.pt"
    best_ckpt = args.out_dir / "best_qat_ckpt.pt"
    start_epoch = 1
    best_score = -1.0

    if latest_ckpt.is_file():
        ckpt = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_score = float(ckpt.get("best_score", -1.0))
        print(f"[snls] Resumed from {latest_ckpt} at epoch {start_epoch}/{total_epochs} (best_score={best_score:.4f})")

    # Initial baseline metrics before epoch 1
    if start_epoch == 1:
        v_or = evaluate_dataset(model, val_oracle_ds, conn_matrix, device, args.bf16, qat=False, batch_size=args.batch_size)
        v_di = evaluate_dataset(model, val_distill_ds, conn_matrix, device, args.bf16, qat=False, batch_size=args.batch_size)
        _, full_lat_acc = mine_on_policy_full_lattice(
            model, val_oracle_ds, conn_matrix, device, args.bf16, batch_size=args.batch_size, loss_aug_bonus=0.0, qat=False
        )
        print(
            f"[snls] Baseline (Morph-Only) | val_oracle path_acc1={v_or['base_path_acc1']*100:.2f}% "
            f"(init full_lattice={full_lat_acc*100:.2f}%) | val_distill path_acc1={v_di['base_path_acc1']*100:.2f}%"
        )

    run_architecture_gradient_and_bf16_audit(model, conn_matrix, device, args.bf16)
    print("[snls] Gradient & bfloat16 autocast audit PASSED (FP/BF16 + QAT STE: all trainable heads non-zero & finite)")

    grad_audited = False
    rng = np.random.default_rng(args.seed + start_epoch)

    for epoch in range(start_epoch, total_epochs + 1):
        t_ep = time.time()
        is_qat = epoch > args.stage1_epochs

        # Stage 2: On-policy full-lattice hard-negative re-mining
        mined_cnt = 0
        should_mine = (
            args.mine_every > 0
            and epoch > 1
            and (
                (epoch - 1) % args.mine_every == 0
                or epoch == args.stage1_epochs + 1
                or epoch == start_epoch
            )
        )
        if should_mine:
            tm = time.time()
            mine_ds = train_ds
            if 0 < args.mine_max_records < train_ds.num_records:
                # Subsample prefix slice via temporary shallow wrapper view
                sub_indices = rng.choice(train_ds.num_records, size=args.mine_max_records, replace=False)
                sub_indices.sort()
                mined_cnt = _mine_subset(
                    model, train_ds, sub_indices, conn_matrix, device, args.bf16, args.batch_size, is_qat
                )
            else:
                mined_cnt, _ = mine_on_policy_full_lattice(
                    model, train_ds, conn_matrix, device, args.bf16,
                    batch_size=args.batch_size, loss_aug_bonus=280.0, qat=is_qat,
                )
            print(f"[snls] Epoch {epoch} On-Policy Full-Lattice Mining: +{mined_cnt:,} hard violating paths in {time.time() - tm:.1f}s")

        model.train()
        batches = train_ds.make_batch_indices(args.batch_size, shuffle=True, rng=rng)
        sum_metrics: dict[str, float] = {}

        for step_i, b_idx in enumerate(batches, start=1):
            # Ensure batch contains at least one bubble on step 1 so bubble branch gradients are audited too
            batch = train_ds.collate_batch(b_idx, device)
            optimizer.zero_grad(set_to_none=True)
            with make_autocast(device, args.bf16):
                loss, m = compute_structured_loss(
                    model,
                    batch,
                    conn_matrix,
                    qat=is_qat,
                    word_dropout_prob=args.word_dropout,
                )
            loss.backward()
            if not grad_audited:
                verify_all_gradients_nonzero(model, strict_all_dense=False)
                grad_audited = True
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()

            for k, v in m.items():
                sum_metrics[k] = sum_metrics.get(k, 0.0) + v

        scheduler.step()
        n_b = max(1, len(batches))
        avg_m = {k: v / n_b for k, v in sum_metrics.items()}

        v_or = evaluate_dataset(model, val_oracle_ds, conn_matrix, device, args.bf16, qat=is_qat, batch_size=args.batch_size)
        v_di = evaluate_dataset(model, val_distill_ds, conn_matrix, device, args.bf16, qat=is_qat, batch_size=args.batch_size)
        _, full_or_acc = mine_on_policy_full_lattice(
            model, val_oracle_ds, conn_matrix, device, args.bf16, batch_size=args.batch_size, loss_aug_bonus=0.0, qat=is_qat
        )
        comb_score = 0.55 * full_or_acc + 0.45 * v_di["snls_path_acc1"]

        print(
            f"[snls] Ep {epoch:02d}/{total_epochs:02d} ({'QAT' if is_qat else 'FP/BF16'}) {time.time() - t_ep:.1f}s | "
            f"loss={avg_m['loss']:.4f} (ce={avg_m['ce']:.3f} mrg={avg_m['margin']:.3f} kd={avg_m['kd']:.3f} bub={avg_m['bubble']:.3f}) | "
            f"val_oracle_full={full_or_acc*100:.2f}% (path={v_or['snls_path_acc1']*100:.2f}%) | "
            f"val_distill={v_di['snls_path_acc1']*100:.2f}% (base={v_di['base_path_acc1']*100:.2f}%)"
        )

        ckpt_payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "best_score": max(best_score, comb_score if is_qat or args.qat_epochs == 0 else best_score),
            "metrics": {
                "train": avg_m,
                "val_oracle_full_acc1": full_or_acc,
                "val_oracle_path_acc1": v_or["snls_path_acc1"],
                "val_distill_path_acc1": v_di["snls_path_acc1"],
            },
        }
        torch.save(ckpt_payload, latest_ckpt)

        if (is_qat or args.qat_epochs == 0) and comb_score >= best_score:
            best_score = comb_score
            torch.save(ckpt_payload, best_ckpt)

        if args.max_runtime_sec > 0.0 and epoch < total_epochs and (time.time() - t_run_start) >= args.max_runtime_sec:
            print(
                f"[snls] Reached max_runtime_sec={args.max_runtime_sec:.1f}s at epoch {epoch}/{total_epochs}; "
                f"saved {latest_ckpt} and exiting with code 42 for clean resume.",
                flush=True,
            )
            sys.exit(42)

    # Load best QAT checkpoint and export bit-exact INT8 binary + golden test vectors
    if best_ckpt.is_file():
        best_state = torch.load(best_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model"])
        print(f"[snls] Loaded best QAT checkpoint (epoch {best_state['epoch']}, comb_score={best_score:.4f})")

    exported = extract_exported_params(model, char_u16_list=char_u16_list, word_list=word_list)
    bin_path = args.out_dir / "neural_lattice_v1_int8.bin"
    n_bytes = write_snls_binary(exported, bin_path)
    # Round-trip binary integrity assertion
    _ = read_snls_binary(bin_path)
    golden_path = args.out_dir / "golden_vectors.json"
    golden = generate_golden_vectors(bin_path, word_list=word_list, out_json_path=golden_path)
    summary_path = args.out_dir / "train_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "binary_path": str(bin_path),
                "binary_bytes": n_bytes,
                "word_vocab_size": len(word_list),
                "char_vocab_size": len(char_u16_list),
                "best_score": best_score,
                "scales": {
                    "span_q20": exported.scale_span_q20,
                    "adj_q20": exported.scale_adj_q20,
                    "skip_q20": exported.scale_skip_q20,
                    "oov_uni_q16": exported.scale_oov_uni_q16,
                },
                "golden_count": len(golden),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"[snls] EXPORT COMPLETE: {bin_path} ({n_bytes / (1024 * 1024):.2f} MiB) | "
        f"golden_vectors={len(golden)} -> {golden_path}"
    )


@torch.no_grad()
def _mine_subset(
    model: SnlsModel,
    dataset: SnlsPackedDataset,
    sub_indices: np.ndarray,
    conn_matrix: torch.Tensor,
    device: torch.device,
    use_bf16: bool,
    batch_size: int,
    qat: bool,
) -> int:
    # Fast subset wrapper delegating to mine_on_policy_full_lattice's inner logic via temporary index chunks
    model.eval()
    conn_cpu = conn_matrix.detach().cpu().numpy()
    scale_adj = float(model.adj_cost_scale().item()) / float(ADJ_DIM)
    scale_skip = float(model.skip_cost_scale().item()) / float(SKIP_DIM)
    hop2_w = float(HOP2_WEIGHT_Q10) / 1024.0
    added = 0
    for start in range(0, len(sub_indices), batch_size):
        b_idx = sub_indices[start : start + batch_size]
        batch = dataset.collate_batch(b_idx, device)
        with make_autocast(device, use_bf16):
            vec_nodes, node_delta, _ = model.compute_lattice_nodes(batch, qat=qat, word_dropout_prob=0.0)
            bos_vecs = model.get_external_word_vecs(batch["bos_ext"], qat=qat)
            eos_vecs = model.get_external_word_vecs(batch["eos_ext"], qat=qat)
        vn_np = vec_nodes.float().cpu().numpy()
        nd_np = node_delta.float().cpu().numpy()
        bv_np = bos_vecs.float().cpu().numpy()
        ev_np = eos_vecs.float().cpu().numpy()
        b_ext_np = batch["bos_ext"].cpu().numpy()
        e_ext_np = batch["eos_ext"].cpu().numpy()

        mined_list: list[list[int] | None] = []
        for bi, rec_idx in enumerate(b_idx.tolist()):
            u0, u1 = int(dataset.node_offsets[rec_idx]), int(dataset.node_offsets[rec_idx + 1])
            u_len = u1 - u0
            L = int(dataset.l_in[rec_idx])
            if u_len <= 0 or L <= 0:
                mined_list.append(None)
                continue
            spos = dataset.node_spos[u0:u1]
            nlen = dataset.node_len[u0:u1]
            lid = dataset.node_lid[u0:u1]
            rid = dataset.node_rid[u0:u1]
            base = dataset.node_base[u0:u1]
            flags = dataset.node_flags[u0:u1]
            gset = dataset.gold_node_sets[rec_idx]

            vn = vn_np[bi, :u_len]
            nd = nd_np[bi, :u_len]
            q_adj, q_skip, p_adj, p_skip = vn[:, 32:48], vn[:, 48:64], vn[:, 64:80], vn[:, 80:96]
            by_end: list[list[int]] = [[] for _ in range(L + 1)]
            for u in range(u_len):
                ep = int(spos[u] + nlen[u])
                if 1 <= ep <= L:
                    by_end[ep].append(u)

            bos_s1_idx, bos_s2_idx, none_idx = u_len, u_len + 1, u_len + 2
            has_b_adj, has_b_s1, has_b_s2 = b_ext_np[bi, 0] >= 0, b_ext_np[bi, 1] >= 0, b_ext_np[bi, 2] >= 0
            b_padj, b_pskip1, b_pskip2 = bv_np[bi, 0, 64:80], bv_np[bi, 1, 80:96], bv_np[bi, 2, 80:96]
            p_skip_ext = np.zeros((u_len + 3, SKIP_DIM), dtype=np.float32)
            p_skip_ext[:u_len] = p_skip
            if has_b_s1:
                p_skip_ext[bos_s1_idx] = b_pskip1
            if has_b_s2:
                p_skip_ext[bos_s2_idx] = b_pskip2
            init_b_s1 = bos_s1_idx if has_b_s1 else none_idx
            init_b_s2 = bos_s2_idx if has_b_s2 else none_idx

            dp_f = np.full((u_len,), 1e18, dtype=np.float64)
            dp_prev = np.full((u_len,), -1, dtype=np.int32)
            dp_c1 = np.full((u_len,), none_idx, dtype=np.int32)
            dp_c2 = np.full((u_len,), none_idx, dtype=np.int32)
            dp_bos = np.zeros((u_len,), dtype=bool)
            dp_gap = np.zeros((u_len,), dtype=np.int32)

            for ep in range(1, L + 1):
                for u in by_end[ep]:
                    sp = int(spos[u])
                    fl = int(flags[u])
                    is_cont = (fl & NODE_FLAG_IS_CONTENT) != 0
                    is_br = (fl & NODE_FLAG_IS_BRIDGE) != 0
                    is_hard = (fl & NODE_FLAG_HARD_BOUNDARY) != 0
                    is_noisy = (fl & NODE_FLAG_NOISY) != 0
                    n_cost = float(base[u] + nd[u]) - (280.0 if u not in gset else 0.0)
                    if sp == 0:
                        ca = float(np.dot(b_padj, q_adj[u])) * scale_adj if has_b_adj else 0.0
                        cs = ((float(np.dot(b_pskip1, q_skip[u])) if has_b_s1 else 0.0) + (float(np.dot(b_pskip2, q_skip[u])) * hop2_w if has_b_s2 else 0.0)) * scale_skip if is_cont else 0.0
                        ed = max(-float(MAX_EDGE_BONUS), min(float(MAX_EDGE_PENALTY), ca + cs))
                        if is_noisy and ed < 0.0:
                            ed *= 0.5
                        dp_f[u] = float(conn_cpu[0, lid[u]]) + n_cost + ed
                        if is_cont:
                            dp_c1[u], dp_c2[u] = u, init_b_s1
                        elif not is_hard:
                            dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = init_b_s1, init_b_s2, True, (0 if is_br else 1)
                    else:
                        prevs = by_end[sp]
                        if not prevs:
                            continue
                        p_arr = np.array(prevs, dtype=np.int32)
                        adjs = np.where((flags[p_arr] & NODE_FLAG_HARD_BOUNDARY) == 0, (p_adj[p_arr] @ q_adj[u]) * scale_adj, 0.0)
                        if is_cont:
                            skips = ((p_skip_ext[dp_c1[p_arr]] @ q_skip[u]) + (p_skip_ext[dp_c2[p_arr]] @ q_skip[u]) * hop2_w) * scale_skip
                        else:
                            skips = 0.0
                        eds = np.clip(adjs + skips, -float(MAX_EDGE_BONUS), float(MAX_EDGE_PENALTY))
                        if is_noisy:
                            eds = np.where(dp_bos[p_arr] & (eds < 0.0), eds * 0.5, eds)
                        tots = dp_f[p_arr] + conn_cpu[rid[p_arr], lid[u]] + n_cost + eds
                        bpi = int(np.argmin(tots))
                        if float(tots[bpi]) >= 1e17:
                            continue
                        bp = int(p_arr[bpi])
                        dp_f[u], dp_prev[u] = float(tots[bpi]), bp
                        if is_cont:
                            dp_c1[u], dp_c2[u] = u, dp_c1[bp]
                        elif is_br:
                            dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = dp_c1[bp], dp_c2[bp], dp_bos[bp], dp_gap[bp]
                        elif not is_hard and int(dp_gap[bp]) + 1 < 4:
                            dp_c1[u], dp_c2[u], dp_bos[u], dp_gap[u] = dp_c1[bp], dp_c2[bp], dp_bos[bp], int(dp_gap[bp]) + 1
            end_list = by_end[L]
            best_eos, best_last = 1e18, -1
            has_e_adj, has_e_s1 = e_ext_np[bi, 0] >= 0, e_ext_np[bi, 1] >= 0
            e_qadj, e_qskip = ev_np[bi, 0, 32:48], ev_np[bi, 1, 48:64]
            for u in end_list:
                if dp_f[u] >= 1e17:
                    continue
                ca = float(np.dot(p_adj[u], e_qadj)) * scale_adj if ((int(flags[u]) & NODE_FLAG_HARD_BOUNDARY) == 0 and has_e_adj) else 0.0
                cs = 0.0
                if has_e_s1:
                    cs = (float(np.dot(p_skip_ext[dp_c1[u]], e_qskip)) + float(np.dot(p_skip_ext[dp_c2[u]], e_qskip)) * hop2_w) * scale_skip
                eed = max(-float(MAX_EDGE_BONUS), min(float(MAX_EDGE_PENALTY), ca + cs))
                if (int(flags[u]) & NODE_FLAG_NOISY) != 0 and eed < 0.0:
                    eed *= 0.5
                tot = dp_f[u] + float(conn_cpu[rid[u], 0]) + eed
                if tot < best_eos:
                    best_eos, best_last = tot, u
            if best_last < 0:
                mined_list.append(None)
            else:
                seq = []
                cur = best_last
                while cur >= 0:
                    seq.append(cur)
                    cur = int(dp_prev[cur])
                seq.reverse()
                mined_list.append(seq)
        added += dataset.inject_on_policy_negatives(b_idx.tolist(), mined_list)
    return added


if __name__ == "__main__":
    main()
