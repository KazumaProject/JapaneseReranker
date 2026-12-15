#!/usr/bin/env python3
"""
Phase 0.9 Track B — 8-Method Knowledge Distillation & Training Pilot for DR-Ultra (2.91M, 8.44 MiB, ~2ms).
Compares on IDENTICAL initial checkpoint (DR-Ultra 50M or 100M LM) & teacher pools:
  1) b1_gold_only_ce        : Gold-only 1-hot CE baseline (lr=3e-4)
  2) b2_listwise_kd         : Pure Listwise KL Divergence (T=1.5) against soft teacher distribution
  3) b3_pairwise_rank_kd    : Teacher-margin-weighted Pairwise Ranking Distillation
  4) b4_gold_plus_soft_kd   : Gold CE + Soft Teacher Listwise KL Divergence
  5) b5_hard_negative       : Gold CE + Soft KL + 2.0x Hard-Negative upweighting (orthography/homophone/seg)
  6) b6_lm_plus_ranking     : Joint Causal LM Loss (gold target) + Gold CE + Soft KL (anti-forgetting)
  7) b7_ctx_delta_distill   : Context-Dependent Score Delta Distillation (S(c|L,R)-S(c|empty) vs Teacher delta)
  8) b8_low_lr_freeze_es    : Best KD + Low LR (8e-5) + Weight Decay + Context-Encoder Freezing + Early Stopping

Evaluates EVERY variant on:
  - AJIMEE v1 (N=200), AJIMEE v2 ALL (N=628) / dev (298) / test (130)
  - Anthy Bidirectional (N=1,747) & Anthy Left-Only (N=1,747)
  - Internal Val 2k (N=2,000)
Fusion beta is calibrated STRICTLY on calib_2k_from_train.jsonl (ZERO tuning on AJIMEE / Anthy!).
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import sentencepiece as spm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from python.nrv4.sn_tcdr import SNTCDRModel
from python.nrv4.tcdr_ref import CONFIGS, TOK_BOS_CAND, TOK_EOS, TOK_PAD, TOK_SEP, py_style_tok


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


class TrackBKDDataset(Dataset):
    """Dataset storing tokenized context, empty context, candidates, gold label, teacher scores,
    optional no-ctx teacher scores (for context-delta distillation), and hard-negative flags."""

    def __init__(self, rows: list[dict[str, Any]], sp: spm.SentencePieceProcessor, max_ctx: int = 64, max_cand: int = 40):
        self.items = []
        for r in rows:
            cands = r.get("candidates") or []
            if not cands:
                continue
            l_ids = sp.encode_as_ids(str(r.get("left") or ""))[-(max_ctx - 4):]
            r_ids = sp.encode_as_ids(str(r.get("right") or ""))[: max(0, max_ctx - 4 - len(l_ids))]
            style_id = 1
            ctx = [py_style_tok(style_id)] + l_ids + [TOK_SEP] + r_ids
            empty_ctx = [py_style_tok(style_id), TOK_SEP]
            c_ids = [[TOK_BOS_CAND] + sp.encode_as_ids(c)[: max_cand - 1] for c in cands]
            lbl = int(r.get("label", -1))
            t_scores = r.get("teacher_scores")
            t_noctx = r.get("teacher_scores_noctx")
            vits = r.get("viterbi_costs") or [0] * len(cands)
            hn_raw = r.get("is_hard_negative")
            hn_flags = hn_raw if isinstance(hn_raw, list) else ([bool(hn_raw)] * len(cands) if hn_raw else [False] * len(cands))
            # Also mark top-4 non-gold candidates with small Viterbi gap as hard negatives
            mv = min(vits) if vits else 0
            hn_w = []
            for idx in range(len(cands)):
                is_hn = bool(hn_flags[idx]) if idx < len(hn_flags) else False
                if idx != lbl and (vits[idx] - mv) <= 1500:
                    is_hn = True
                hn_w.append(2.0 if (is_hn and idx != lbl) else 1.0)
            self.items.append({
                "ctx": ctx,
                "empty_ctx": empty_ctx,
                "c_ids": c_ids,
                "label": lbl if (0 <= lbl < len(cands)) else -1,
                "t_scores": [float(x) for x in t_scores[:len(cands)]] if t_scores else None,
                "t_noctx": [float(x) for x in t_noctx[:len(cands)]] if t_noctx else None,
                "hn_w": hn_w,
            })

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]


def collate_kd(batch: list[dict[str, Any]]) -> dict[str, torch.Tensor]:
    B = len(batch)
    max_t = max(len(x["ctx"]) for x in batch)
    max_k = max(len(x["c_ids"]) for x in batch)
    max_l = max(len(c) for x in batch for c in x["c_ids"])

    ctx_ids = torch.full((B, max_t), TOK_PAD, dtype=torch.long)
    ctx_mask = torch.zeros((B, max_t), dtype=torch.bool)
    ectx_ids = torch.full((B, 2), TOK_PAD, dtype=torch.long)
    ectx_mask = torch.ones((B, 2), dtype=torch.bool)
    cand_ids = torch.full((B, max_k, max_l), TOK_PAD, dtype=torch.long)
    cand_mask = torch.zeros((B, max_k, max_l), dtype=torch.bool)
    pool_mask = torch.zeros((B, max_k), dtype=torch.bool)
    labels = torch.full((B,), -1, dtype=torch.long)
    t_scores = torch.zeros((B, max_k), dtype=torch.float32)
    t_mask = torch.zeros((B,), dtype=torch.bool)
    t_noctx = torch.zeros((B, max_k), dtype=torch.float32)
    t_noctx_mask = torch.zeros((B,), dtype=torch.bool)
    hn_w = torch.ones((B, max_k), dtype=torch.float32)

    for b, x in enumerate(batch):
        lt = len(x["ctx"])
        ctx_ids[b, :lt] = torch.tensor(x["ctx"], dtype=torch.long)
        ctx_mask[b, :lt] = True
        ectx_ids[b, :2] = torch.tensor(x["empty_ctx"], dtype=torch.long)
        labels[b] = x["label"]
        for k, cid in enumerate(x["c_ids"]):
            lc = len(cid)
            cand_ids[b, k, :lc] = torch.tensor(cid, dtype=torch.long)
            if lc > 1:
                cand_mask[b, k, 1:lc] = True
            pool_mask[b, k] = True
            hn_w[b, k] = x["hn_w"][k]
        for k in range(len(x["c_ids"]), max_k):
            cand_ids[b, k, 0] = TOK_BOS_CAND
        if x["t_scores"] is not None:
            k_len = len(x["t_scores"])
            t_scores[b, :k_len] = torch.tensor(x["t_scores"], dtype=torch.float32)
            t_mask[b] = True
        if x["t_noctx"] is not None:
            k_len = len(x["t_noctx"])
            t_noctx[b, :k_len] = torch.tensor(x["t_noctx"], dtype=torch.float32)
            t_noctx_mask[b] = True

    return {
        "ctx_ids": ctx_ids, "ctx_mask": ctx_mask,
        "ectx_ids": ectx_ids, "ectx_mask": ectx_mask,
        "cand_ids": cand_ids, "cand_mask": cand_mask, "pool_mask": pool_mask,
        "labels": labels, "t_scores": t_scores, "t_mask": t_mask,
        "t_noctx": t_noctx, "t_noctx_mask": t_noctx_mask, "hn_w": hn_w,
    }


@torch.no_grad()
def score_rows_sn(model: SNTCDRModel, rows: list[dict[str, Any]], sp: spm.SentencePieceProcessor, device: torch.device, batch_size: int = 64) -> list[list[float]]:
    model.eval()
    ds = TrackBKDDataset(rows, sp)
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, collate_fn=collate_kd)
    out = []
    idx = 0
    for batch in dl:
        ctx_ids = batch["ctx_ids"].to(device)
        ctx_mask = batch["ctx_mask"].to(device)
        cand_ids = batch["cand_ids"].to(device)
        cand_mask = batch["cand_mask"].to(device)
        use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            sc = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="sn").float().cpu().numpy()
        for b in range(sc.shape[0]):
            k = len(rows[idx]["candidates"])
            out.append([float(x) for x in sc[b, :k]])
            idx += 1
    return out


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
        best_ed = min(edit_distance(pred, e) for e in exp_list) if exp_list else len(pred)
        ed_sum += best_ed
        ref_sum += max(1, len(exp_list[0]) if exp_list else 1)
    return {
        "n": n,
        "oracle_pct": round(100.0 * oracle / max(1, n), 2),
        "top1_pct": round(100.0 * exact / max(1, n), 2),
        "top5_pct": round(100.0 * top5 / max(1, n), 2),
        "top1_given_oracle_pct": round(100.0 * exact / max(1, oracle), 2),
        "cer_pct": round(100.0 * ed_sum / max(1, ref_sum), 2),
    }


def calib_beta(rows, scores) -> float:
    bb, ba = 0.0, -1.0
    for bi in range(0, 41):
        b = bi * 0.1
        m = eval_rows(rows, scores, b)
        if m["top1_pct"] > ba:
            ba = m["top1_pct"]
            bb = b
    return round(bb, 2)


def compute_method_loss(
    method: str,
    model: SNTCDRModel,
    batch: dict[str, torch.Tensor],
    device: torch.device,
) -> torch.Tensor:
    ctx_ids = batch["ctx_ids"].to(device)
    ctx_mask = batch["ctx_mask"].to(device)
    cand_ids = batch["cand_ids"].to(device)
    cand_mask = batch["cand_mask"].to(device)
    pool_mask = batch["pool_mask"].to(device)
    labels = batch["labels"].to(device)
    t_scores = batch["t_scores"].to(device)
    t_mask = batch["t_mask"].to(device)
    hn_w = batch["hn_w"].to(device)

    scores = model.score_pools(ctx_ids, ctx_mask, cand_ids, cand_mask, mode="sn")
    scores_m = scores.masked_fill(~pool_mask, -1e4)

    # Helper: Gold CE (strictly masks label < 0 gold_missing rows!)
    def gold_ce_loss(use_hn_weight: bool = False) -> torch.Tensor:
        valid = labels >= 0
        if not valid.any():
            return scores.sum() * 0.0
        s_v = scores_m[valid]
        y_v = labels[valid]
        if use_hn_weight:
            # Upweight hard negatives via log-margin boost: add log(hn_w) to negative logits
            w_v = hn_w[valid]
            s_v = s_v + torch.log(w_v.clamp(min=1.0)) * (F.one_hot(y_v, s_v.size(1)) == 0).float()
        return F.cross_entropy(s_v, y_v, label_smoothing=0.05 if method in ("b8_low_lr_freeze_es",) else 0.0)

    # Helper: Listwise Soft Teacher KL Divergence
    def listwise_kd_loss(temp: float = 1.5, use_hn_weight: bool = False) -> torch.Tensor:
        if not t_mask.any():
            return scores.sum() * 0.0
        pm = pool_mask[t_mask]
        s_v = scores[t_mask].masked_fill(~pm, -1e4)
        t_v = t_scores[t_mask].masked_fill(~pm, -1e4)
        if use_hn_weight:
            # Emphasize hard negatives by sharpening loss around close teacher competitors
            w_v = hn_w[t_mask]
            p_t = F.softmax(t_v / temp, dim=-1)
            log_p_s = F.log_softmax(s_v / temp, dim=-1)
            kl = -(p_t * log_p_s * w_v * pm.float()).sum(dim=-1) / (w_v * p_t * pm.float()).sum(dim=-1).clamp(min=1e-6)
            return kl.mean() * (temp * temp)
        p_t = F.softmax(t_v / temp, dim=-1)
        log_p_s = F.log_softmax(s_v / temp, dim=-1)
        return F.kl_div(log_p_s, p_t, reduction="batchmean") * (temp * temp)

    # Helper: Pairwise Ranking Distillation weighted by teacher score gaps
    def pairwise_kd_loss() -> torch.Tensor:
        if not t_mask.any():
            return scores.sum() * 0.0
        pm = pool_mask[t_mask]
        s_v = scores[t_mask]
        t_v = t_scores[t_mask]
        # Pairwise matrices [B, K, K]
        tdiff = t_v[:, :, None] - t_v[:, None, :]
        sdiff = s_v[:, :, None] - s_v[:, None, :]
        valid_pair = pm[:, :, None] & pm[:, None, :] & (tdiff > 0.25)
        if not valid_pair.any():
            return scores.sum() * 0.0
        weights = tdiff.clamp(0.0, 5.0) * valid_pair.float()
        pair_loss = F.softplus(-sdiff) * weights
        return pair_loss.sum() / weights.sum().clamp(min=1e-6)

    # Helper: Auxiliary Causal LM Loss on gold target candidate (prevents forgetting!)
    def aux_lm_loss() -> torch.Tensor:
        valid = labels >= 0
        if not valid.any():
            return scores.sum() * 0.0
        b_idx = torch.nonzero(valid, as_tuple=False).squeeze(-1)
        g_idx = labels[valid]
        g_cand = cand_ids[b_idx, g_idx]         # [Bv, L]
        g_mask = cand_mask[b_idx, g_idx]        # [Bv, L]
        lens = g_mask.long().sum(dim=-1)
        L = g_cand.size(1)
        pos = torch.arange(L, device=device)[None, :]
        step_m = (lens[:, None] > 0) & (pos <= lens[:, None])
        tgt = torch.full_like(g_cand, -100)
        if L > 1:
            tgt[:, :-1] = g_cand[:, 1:]
        eos_pos = lens.clamp(max=L - 1)
        tgt.scatter_(1, eos_pos[:, None], TOK_EOS)
        tgt = tgt.masked_fill(~step_m, -100)
        out_lm = model.forward_lm(ctx_ids[valid], ctx_mask[valid], g_cand, tgt, sn_lambda=0.05)
        return out_lm["loss"]

    # Helper: Context-Dependent Score Delta Distillation
    def ctx_delta_loss() -> torch.Tensor:
        t_nm = batch["t_noctx_mask"].to(device) & t_mask
        if not t_nm.any():
            # Fallback if no-ctx teacher scores not provided: distill centered candidate variance
            return listwise_kd_loss(temp=1.5)
        ectx_ids = batch["ectx_ids"].to(device)[t_nm]
        ectx_mask = batch["ectx_mask"].to(device)[t_nm]
        t_noctx_dev = batch["t_noctx"].to(device)
        pm = pool_mask[t_nm]
        s_ctx = scores[t_nm]
        s_noctx = model.score_pools(ectx_ids, ectx_mask, cand_ids[t_nm], cand_mask[t_nm], mode="sn")
        s_delta = s_ctx - s_noctx
        t_delta = t_scores[t_nm] - t_noctx_dev[t_nm]
        # Center deltas per pool (ranking depends only on relative delta across candidates)
        cnt = pm.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        s_d = (s_delta - (s_delta * pm.float()).sum(dim=-1, keepdim=True) / cnt) * pm.float()
        t_d = (t_delta - (t_delta * pm.float()).sum(dim=-1, keepdim=True) / cnt) * pm.float()
        return F.smooth_l1_loss(s_d[pm], t_d[pm])

    if method == "b1_gold_only_ce":
        return gold_ce_loss(False)
    if method == "b2_listwise_kd":
        return listwise_kd_loss(temp=1.5)
    if method == "b3_pairwise_rank_kd":
        return pairwise_kd_loss()
    if method == "b4_gold_plus_soft_kd":
        return 0.5 * gold_ce_loss(False) + 1.0 * listwise_kd_loss(temp=1.5)
    if method == "b5_hard_negative":
        return 0.5 * gold_ce_loss(True) + 1.0 * listwise_kd_loss(temp=1.5, use_hn_weight=True)
    if method == "b6_lm_plus_ranking":
        return 0.5 * gold_ce_loss(False) + 1.0 * listwise_kd_loss(temp=1.5) + 0.25 * aux_lm_loss()
    if method == "b7_ctx_delta_distill":
        return 0.5 * gold_ce_loss(False) + 0.8 * listwise_kd_loss(temp=1.5) + 0.5 * ctx_delta_loss()
    if method == "b8_low_lr_freeze_es":
        return 0.5 * gold_ce_loss(False) + 1.0 * listwise_kd_loss(temp=1.5) + 0.20 * aux_lm_loss()
    raise ValueError(f"Unknown Track B method: {method}")


def evaluate_all_benchmarks(
    model: SNTCDRModel,
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    calib_rows: list[dict],
    val_rows: list[dict],
    ajimee_rows: list[dict] | None,
    anthy_bidir_rows: list[dict] | None,
    anthy_left_rows: list[dict] | None,
) -> dict[str, Any]:
    cal_sc = score_rows_sn(model, calib_rows, sp, device)
    beta = calib_beta(calib_rows, cal_sc)
    val_sc = score_rows_sn(model, val_rows, sp, device)
    out: dict[str, Any] = {
        "calib_beta": beta,
        "val_2k": {"pure": eval_rows(val_rows, val_sc, 0.0), "calib_fused": eval_rows(val_rows, val_sc, beta)},
    }
    if ajimee_rows:
        aj_sc = score_rows_sn(model, ajimee_rows, sp, device)
        for sp_name, pred in [
            ("AJIMEE_v1", lambda r: r.get("split") == "v1"),
            ("AJIMEE_v2_ALL", lambda r: True),
            ("AJIMEE_v2_dev", lambda r: r.get("split") == "v2_dev"),
            ("AJIMEE_v2_test", lambda r: r.get("split") == "v2_test"),
        ]:
            idxs = [i for i, r in enumerate(ajimee_rows) if pred(r)]
            sr = [ajimee_rows[i] for i in idxs]
            ss = [aj_sc[i] for i in idxs]
            out[sp_name] = {"pure": eval_rows(sr, ss, 0.0), "calib_fused": eval_rows(sr, ss, beta)}
    if anthy_bidir_rows:
        ab_sc = score_rows_sn(model, anthy_bidir_rows, sp, device)
        out["Anthy_Bidir"] = {"pure": eval_rows(anthy_bidir_rows, ab_sc, 0.0), "calib_fused": eval_rows(anthy_bidir_rows, ab_sc, beta)}
    if anthy_left_rows:
        al_sc = score_rows_sn(model, anthy_left_rows, sp, device)
        out["Anthy_LeftOnly"] = {"pure": eval_rows(anthy_left_rows, al_sc, 0.0), "calib_fused": eval_rows(anthy_left_rows, al_sc, beta)}
    return out


ALL_METHODS = [
    "b1_gold_only_ce",
    "b2_listwise_kd",
    "b3_pairwise_rank_kd",
    "b4_gold_plus_soft_kd",
    "b5_hard_negative",
    "b6_lm_plus_ranking",
    "b7_ctx_delta_distill",
    "b8_low_lr_freeze_es",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", default="dr_ultra")
    ap.add_argument("--init-ckpt", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--calib-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--ajimee-jsonl", default="")
    ap.add_argument("--anthy-bidir-jsonl", default="")
    ap.add_argument("--anthy-left-jsonl", default="")
    ap.add_argument("--methods", nargs="*", default=ALL_METHODS)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto", help="auto|cuda|mps|cpu")
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    sp = spm.SentencePieceProcessor(model_file=args.tokenizer)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_rows = load_jsonl(Path(args.train_jsonl), limit=args.train_limit)
    calib_rows = load_jsonl(Path(args.calib_jsonl))
    val_rows = load_jsonl(Path(args.val_jsonl))
    ajimee_rows = load_jsonl(Path(args.ajimee_jsonl)) if args.ajimee_jsonl and Path(args.ajimee_jsonl).is_file() else None
    anthy_bidir = load_jsonl(Path(args.anthy_bidir_jsonl)) if args.anthy_bidir_jsonl and Path(args.anthy_bidir_jsonl).is_file() else None
    anthy_left = load_jsonl(Path(args.anthy_left_jsonl)) if args.anthy_left_jsonl and Path(args.anthy_left_jsonl).is_file() else None

    ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    base_state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    cfg = dict(CONFIGS[args.arch])
    vocab_size = sp.get_piece_size()

    ds = TrackBKDDataset(train_rows, sp)
    report: dict[str, Any] = {
        "tag": args.tag,
        "arch": args.arch,
        "init_ckpt": args.init_ckpt,
        "train_rows": len(ds),
        "epochs": args.epochs,
        "methods": {},
    }

    best_overall = (-1.0, None, None)

    for method in args.methods:
        set_seed(args.seed)
        mt0 = time.time()
        model = SNTCDRModel(cfg, vocab_size=vocab_size).to(device)
        model.load_state_dict(base_state, strict=False)

        lr = 8e-5 if method == "b8_low_lr_freeze_es" else args.lr
        wd = 0.02 if method == "b8_low_lr_freeze_es" else 0.01
        if method == "b8_low_lr_freeze_es":
            # Freeze bottom context encoder layer & embedding table to preserve pretrained LM knowledge
            for p in model.emb.parameters():
                p.requires_grad = False
            if len(model.ctx_layers) > 0:
                for p in model.ctx_layers[0].parameters():
                    p.requires_grad = False

        trainable_params = [p for p in model.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(trainable_params, lr=lr, weight_decay=wd)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate_kd, drop_last=False)
        total_steps = max(1, len(dl) * args.epochs)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.1)

        best_val_acc = -1.0
        best_state = None
        ep_logs = []
        for ep in range(1, args.epochs + 1):
            model.train()
            loss_sum = 0.0
            n_steps = 0
            for batch in dl:
                opt.zero_grad(set_to_none=True)
                use_bf16 = (device.type == "cuda" and torch.cuda.is_bf16_supported())
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                    loss = compute_method_loss(method, model, batch, device)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
                opt.step()
                sched.step()
                loss_sum += float(loss.item())
                n_steps += 1

            # Early-stopping selection strictly on internal Val 2k (NEVER on AJIMEE / Anthy!)
            cal_sc = score_rows_sn(model, calib_rows, sp, device)
            b_ep = calib_beta(calib_rows, cal_sc)
            val_sc = score_rows_sn(model, val_rows, sp, device)
            v_fus = eval_rows(val_rows, val_sc, b_ep)
            v_pur = eval_rows(val_rows, val_sc, 0.0)
            ep_logs.append({"epoch": ep, "train_loss": round(loss_sum / max(1, n_steps), 4), "val_pure": v_pur["top1_pct"], "val_fused": v_fus["top1_pct"], "beta": b_ep})
            if v_fus["top1_pct"] > best_val_acc:
                best_val_acc = v_fus["top1_pct"]
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})

        assert best_state is not None
        model.load_state_dict(best_state)
        eval_res = evaluate_all_benchmarks(model, sp, device, calib_rows, val_rows, ajimee_rows, anthy_bidir, anthy_left)
        eval_res["elapsed_sec"] = round(time.time() - mt0, 1)
        eval_res["epoch_history"] = ep_logs
        report["methods"][method] = eval_res
        # Persist incremental progress after every method so results are never lost
        (out_dir / f"phase09_trackB_{args.tag}_partial.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")

        v1_s = eval_res.get("AJIMEE_v1", {}).get("calib_fused", {}).get("top1_pct", -1.0)
        v2_s = eval_res.get("AJIMEE_v2_ALL", {}).get("calib_fused", {}).get("top1_pct", -1.0)
        an_s = eval_res.get("Anthy_Bidir", {}).get("calib_fused", {}).get("top1_pct", -1.0)
        print(
            f"[TrackB {method:22s}] Val2k={eval_res['val_2k']['calib_fused']['top1_pct']:5.2f}% (Pure={eval_res['val_2k']['pure']['top1_pct']:5.2f}%) | "
            f"v1={v1_s:5.2f}% v2={v2_s:5.2f}% Anthy={an_s:5.2f}% ({eval_res['elapsed_sec']}s)",
            flush=True,
        )

        if eval_res["val_2k"]["calib_fused"]["top1_pct"] > best_overall[0]:
            best_overall = (eval_res["val_2k"]["calib_fused"]["top1_pct"], method, best_state)

    if best_overall[2] is not None:
        win_m = best_overall[1]
        model = SNTCDRModel(cfg, vocab_size=vocab_size).to(device)
        model.load_state_dict(best_overall[2])
        nrv4_out = out_dir / f"trackB_{args.tag}_{win_m}.nrv4"
        model.export_nrv4_sn(nrv4_out, sp)
        torch.save({"model": best_overall[2], "arch": args.arch, "method": win_m}, out_dir / f"trackB_{args.tag}_{win_m}.pt")
        report["winner"] = {"method": win_m, "nrv4_path": str(nrv4_out), "nrv4_mib": round(nrv4_out.stat().st_size / (1 << 20), 2)}

    rep_path = out_dir / f"phase09_trackB_{args.tag}_report.json"
    rep_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Saved Track B report -> {rep_path}")


if __name__ == "__main__":
    main()
