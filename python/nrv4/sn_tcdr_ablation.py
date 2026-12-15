#!/usr/bin/env python3
"""Phase 0.8 Track A4: 6-Way SN-TCDR Head & Length-Bias Ablation (Non-Destructive).

Compares on identical LM-pretrained weights (e.g. DR-Ultra 10M LM) and identical training/calib/val data:
  1. exact_softmax:        Gold FT optimizing Exact 16,384-way Softmax log-probs
  2. sn_tcdr_current:      Current SN-TCDR (logZ_hat trainable freely during Gold FT)
  3. sn_tcdr_logz_frozen:  SN-TCDR with logZ_hat frozen during Gold FT
  4. sn_tcdr_logz_reg:     SN-TCDR with logZ_hat trainable + mild aux exact-LSE anchor (0.02 * MSE)
  5. sn_tcdr_len_norm:     SN-TCDR with learnable token-length correction (+ gamma * L)
  6. exact_plus_residual:  Exact Softmax + learnable per-step residual head r(h)

Records signed logZ error, per-token & per-candidate errors, length ranking bias,
gold-vs-pred token length diff, short/long accuracy, Pure & CalibFused (calib_2k beta),
MRR_all & MRR_oracle, and Paired Bootstrap 95% CI.
"""

from __future__ import annotations

import argparse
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
from torch.utils.data import DataLoader

from python.nrv4.sn_tcdr import (
    DEFAULT_BETAS,
    SNTCDRModel,
    calibrate_fusion_beta,
    collate_pools_mixed,
    get_git_commit,
    load_base_xsmall_hits,
    paired_bootstrap_ci,
    sha256_file_short,
)
from python.nrv4.tcdr_ref import CONFIGS, TOK_EOS, TOK_PAD
from python.nrv4.train_tcdr_gold import PoolDataset


class AblationWrapper(nn.Module):
    """Non-destructive wrapper over SNTCDRModel implementing all 6 Track A4 scoring variants."""

    def __init__(self, base: SNTCDRModel, variant: str):
        super().__init__()
        self.base = base
        self.variant = variant
        H = base.cfg["hidden_size"]
        # Variant 5: learnable per-token length bias gamma (initialized at 0.0 -> neutral)
        self.len_gamma = nn.Parameter(torch.zeros(1)) if variant == "sn_tcdr_len_norm" else None
        # Variant 6: learnable residual correction MLP on top of Exact Softmax (same capacity as logZ MLP)
        if variant == "exact_plus_residual":
            self.res_w1 = nn.Linear(H, 32, bias=True)
            self.res_w2 = nn.Linear(32, 1, bias=True)
            nn.init.normal_(self.res_w1.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.res_w1.bias)
            nn.init.zeros_(self.res_w2.weight)
            nn.init.zeros_(self.res_w2.bias)
        else:
            self.res_w1 = None
            self.res_w2 = None

        if variant == "sn_tcdr_logz_frozen":
            for n, p in self.base.named_parameters():
                if n.startswith("logz_"):
                    p.requires_grad = False

    def forward_detailed(
        self,
        ctx_ids: torch.Tensor,
        ctx_mask: torch.Tensor,
        cand_ids: torch.Tensor,
        cand_mask: torch.Tensor,
        need_exact_diag: bool = False,
    ) -> dict[str, torch.Tensor]:
        B, K, L = cand_ids.shape
        T_ctx = ctx_ids.shape[1]
        m = self.base

        h_ctx = m.encode_context(ctx_ids, ctx_mask)
        cross_kv = []
        for ly in m.cand_layers:
            ck, cv = ly.project_ctx_kv(h_ctx)
            ck_e = ck[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, ck.shape[-1])
            cv_e = cv[:, None, :, :, :].expand(B, K, -1, T_ctx, -1).reshape(B * K, -1, T_ctx, cv.shape[-1])
            cross_kv.append((ck_e, cv_e))
        ctx_pad_exp = ctx_mask[:, None, None, None, :].expand(B, K, 1, 1, T_ctx).reshape(B * K, 1, 1, T_ctx)

        cx = m.embed_ids(cand_ids.reshape(B * K, L))
        for idx, ly in enumerate(m.cand_layers):
            ck_e, cv_e = cross_kv[idx]
            cx = ly(cx, ck_e, cv_e, ctx_pad_exp, m.rope_cos, m.rope_sin)

        h = m.final_norm(cx).view(B, K, L, -1)
        u = (m.out_proj(h) if m.out_proj is not None else h).float()
        emb_w = m.get_emb_weight().float()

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
        num = (u * target_emb).sum(dim=-1) + m.vocab_bias.float()[y]
        pred_logz = m.predict_logz(h)

        need_lse = need_exact_diag or self.variant in ("exact_softmax", "exact_plus_residual", "sn_tcdr_logz_reg")
        exact_lse_flat = None
        scores_exact = None
        if need_lse:
            u_flat = u[step_mask]
            logits = F.linear(u_flat, emb_w, m.vocab_bias.float())
            exact_lse_flat = torch.logsumexp(logits, dim=-1)
            step_ex = torch.zeros_like(num)
            step_ex[step_mask] = num[step_mask] - exact_lse_flat
            scores_exact = (step_ex * step_mask.float()).sum(dim=-1)

        if self.variant == "exact_softmax":
            scores = scores_exact
        elif self.variant == "exact_plus_residual":
            assert self.res_w1 is not None and self.res_w2 is not None
            r = self.res_w2(F.gelu(self.res_w1(h.float()), approximate="none")).squeeze(-1)
            scores = scores_exact + (r * step_mask.float()).sum(dim=-1)
        elif self.variant == "sn_tcdr_len_norm":
            assert self.len_gamma is not None
            step_sn = num - pred_logz
            scores = (step_sn * step_mask.float()).sum(dim=-1) + self.len_gamma * cand_lens.float()
        else:
            step_sn = num - pred_logz
            scores = (step_sn * step_mask.float()).sum(dim=-1)

        out: dict[str, torch.Tensor] = {"scores": scores}
        if exact_lse_flat is not None:
            # Signed logZ error: pred_logz - exact_lse (positive = over-penalizing candidate!)
            out["signed_logz_err"] = pred_logz[step_mask] - exact_lse_flat
            out["scores_exact"] = scores_exact
        return out


@torch.no_grad()
def evaluate_variant(
    wrap: AblationWrapper,
    calib_loader: DataLoader,
    val_loader: DataLoader,
    val_raw_rows: list[dict[str, Any]],
    sp: spm.SentencePieceProcessor,
    device: torch.device,
    bx_hits: list[int] | None = None,
) -> tuple[dict[str, Any], list[int]]:
    wrap.eval()

    # 1. Calibrate beta strictly on independent calib_2k
    c_sc, c_vit, c_lbl = [], [], []
    for batch in calib_loader:
        pm = batch["pool_mask"].numpy()
        vits = batch["vits"].numpy()
        labels = batch["labels"].numpy()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = wrap.forward_detailed(
                batch["ctx_ids"].to(device), batch["ctx_mask"].to(device),
                batch["cand_ids"].to(device), batch["cand_mask"].to(device), need_exact_diag=False,
            )
            sc = out["scores"].float().masked_fill(~batch["pool_mask"].to(device), -1e9).cpu().numpy()
        for b in range(sc.shape[0]):
            k = int(pm[b].sum())
            c_sc.append(sc[b, :k]); c_vit.append(vits[b, :k]); c_lbl.append(int(labels[b]))
    best_beta, best_ch = 0.0, -1
    for beta in DEFAULT_BETAS:
        ch = 0
        for s, v, y in zip(c_sc, c_vit, c_lbl):
            if 0 <= y < len(s):
                vr = (v - np.min(v)) / 1000.0
                if int(np.argmax(s - beta * vr)) == y: ch += 1
        if ch > best_ch: best_ch = ch; best_beta = beta

    # 2. Evaluate Val 2k with full signed logZ + length bias diagnostics
    v_sc, v_ex, v_vit, v_lbl = [], [], [], []
    signed_lz_list = []
    for batch in val_loader:
        pm = batch["pool_mask"].numpy()
        vits = batch["vits"].numpy()
        labels = batch["labels"].numpy()
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            out = wrap.forward_detailed(
                batch["ctx_ids"].to(device), batch["ctx_mask"].to(device),
                batch["cand_ids"].to(device), batch["cand_mask"].to(device), need_exact_diag=True,
            )
            sc = out["scores"].float().masked_fill(~batch["pool_mask"].to(device), -1e9).cpu().numpy()
            ex = out["scores_exact"].float().masked_fill(~batch["pool_mask"].to(device), -1e9).cpu().numpy()
            signed_lz_list.append(out["signed_logz_err"].float().cpu().numpy())
        for b in range(sc.shape[0]):
            k = int(pm[b].sum())
            v_sc.append(sc[b, :k]); v_ex.append(ex[b, :k]); v_vit.append(vits[b, :k]); v_lbl.append(int(labels[b]))

    n_tot = len(v_lbl)
    n_orac = sum(1 for y in v_lbl if y >= 0)
    sumire_hits = [int(y == 0) for y in v_lbl]
    signed_lz = np.concatenate(signed_lz_list)

    def summarize(beta: float) -> tuple[dict[str, Any], list[int]]:
        hits = top3 = top5 = 0
        mrr_sum = 0.0
        short_ok = short_n = long_ok = long_n = 0
        gold_lens, pred_lens, err_len_diffs = [], [], []
        all_s_flat, all_l_flat = [], []
        per_item = []
        for r, s, v, y in zip(val_raw_rows, v_sc, v_vit, v_lbl):
            cands = r["candidates"][: len(s)]
            lens = [max(1, len(sp.encode(c, out_type=int))) for c in cands]
            all_s_flat.extend(s.tolist()); all_l_flat.extend(lens)
            if y < 0 or y >= len(s):
                per_item.append(0); continue
            vr = (v - np.min(v)) / 1000.0
            fused = s - beta * vr
            pred = int(np.argmax(fused))
            rank = 1 + int(np.sum(fused > fused[y]))
            ok = int(rank == 1)
            per_item.append(ok)
            hits += ok
            if rank <= 3: top3 += 1
            if rank <= 5: top5 += 1
            mrr_sum += 1.0 / rank
            gold_lens.append(lens[y]); pred_lens.append(lens[pred])
            if not ok:
                err_len_diffs.append(lens[pred] - lens[y])
            rl = len(r.get("reading", ""))
            if rl <= 10: short_n += 1; short_ok += ok
            elif rl > 20: long_n += 1; long_ok += ok

        corr_sl = float(np.corrcoef(all_s_flat, all_l_flat)[0, 1])
        d = {
            "beta": beta,
            "top1_all": round(100.0 * hits / max(1, n_tot), 2),
            "top1_oracle": round(100.0 * hits / max(1, n_orac), 2),
            "top3_all": round(100.0 * top3 / max(1, n_tot), 2),
            "top5_all": round(100.0 * top5 / max(1, n_tot), 2),
            "mrr_all": round(mrr_sum / max(1, n_tot), 4),
            "mrr_oracle": round(mrr_sum / max(1, n_orac), 4),
            "short_le10_orac_pct": round(100.0 * short_ok / max(1, short_n), 2),
            "long_gt20_orac_pct": round(100.0 * long_ok / max(1, long_n), 2),
            "corr_score_toklen": round(corr_sl, 4),
            "mean_gold_toklen": round(float(np.mean(gold_lens)), 3),
            "mean_pred_toklen": round(float(np.mean(pred_lens)), 3),
            "mean_err_pred_minus_gold_toklen": round(float(np.mean(err_len_diffs)), 3) if err_len_diffs else 0.0,
            "ci_vs_sumire": paired_bootstrap_ci(per_item, sumire_hits),
        }
        if bx_hits is not None:
            d["ci_vs_base_xsmall"] = paired_bootstrap_ci(per_item, bx_hits)
        return d, per_item

    pure_d, _ = summarize(0.0)
    fused_d, fused_hits = summarize(best_beta)
    cand_diffs = np.concatenate([np.abs(a - b) for a, b in zip(v_sc, v_ex)])
    cand_signed = np.concatenate([a - b for a, b in zip(v_sc, v_ex)])

    res = {
        "variant": wrap.variant,
        "len_gamma": round(float(wrap.len_gamma.item()), 4) if wrap.len_gamma is not None else None,
        "pure": pure_d,
        "calib_fused": fused_d,
        "logz_error_signed": {
            "mean": round(float(np.mean(signed_lz)), 5),
            "std": round(float(np.std(signed_lz)), 5),
            "p05": round(float(np.percentile(signed_lz, 5)), 5),
            "p50": round(float(np.percentile(signed_lz, 50)), 5),
            "p95": round(float(np.percentile(signed_lz, 95)), 5),
            "mae": round(float(np.mean(np.abs(signed_lz))), 5),
            "rmse": round(float(np.sqrt(np.mean(signed_lz ** 2))), 5),
            "abs_p95": round(float(np.percentile(np.abs(signed_lz), 95)), 5),
            "abs_p99": round(float(np.percentile(np.abs(signed_lz), 99)), 5),
        },
        "candidate_score_vs_exact": {
            "signed_mean": round(float(np.mean(cand_signed)), 4),
            "mae": round(float(np.mean(cand_diffs)), 4),
            "p95_abs": round(float(np.percentile(cand_diffs, 95)), 4),
        },
        "mobile_inference_note": (
            "FULL_16K_SOFTMAX_SLOW (~10-15x slower on Pixel 6)"
            if wrap.variant in ("exact_softmax", "exact_plus_residual")
            else "O(1)_FAST_NRV4 (~1.9ms Pixel 6 P50)"
        ),
    }
    return res, fused_hits


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(CONFIGS.keys()), default="dr_ultra")
    ap.add_argument("--init-ckpt", type=Path, required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, required=True)
    ap.add_argument("--calib-jsonl", type=Path, required=True)
    ap.add_argument("--val-jsonl", type=Path, required=True)
    ap.add_argument("--base-xsmall-scores", type=Path, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--train-limit", type=int, default=30000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    cfg = CONFIGS[args.arch]
    init_sd = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    init_weights = init_sd.get("model", init_sd)

    train_ds = PoolDataset(args.train_jsonl, sp, max_cands=16, filter_gold_present=True, limit=args.train_limit, assign_all_styles_train=True)
    calib_ds = PoolDataset(args.calib_jsonl, sp, max_cands=16, filter_gold_present=True, assign_all_styles_train=False)
    val_ds = PoolDataset(args.val_jsonl, sp, max_cands=16, filter_gold_present=False, assign_all_styles_train=False)
    val_raw = [json.loads(l) for l in open(args.val_jsonl, "r", encoding="utf-8") if l.strip()]
    bx_hits = load_base_xsmall_hits(val_raw, args.base_xsmall_scores)

    calib_loader = DataLoader(calib_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_pools_mixed)
    val_loader = DataLoader(val_ds, batch_size=64, shuffle=False, num_workers=2, collate_fn=collate_pools_mixed)

    variants = [
        "exact_softmax",
        "sn_tcdr_current",
        "sn_tcdr_logz_frozen",
        "sn_tcdr_logz_reg",
        "sn_tcdr_len_norm",
        "exact_plus_residual",
    ]
    results = []
    hits_by_var: dict[str, list[int]] = {}
    t_all = time.time()

    for var in variants:
        t0 = time.time()
        random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
        base = SNTCDRModel(cfg, vocab_size=sp.get_piece_size()).to(device)
        base.load_state_dict(init_weights, strict=True)
        wrap = AblationWrapper(base, var).to(device)

        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=2,
                                  pin_memory=(device.type == "cuda"), collate_fn=collate_pools_mixed)
        opt = torch.optim.AdamW([p for p in wrap.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
        total_steps = args.epochs * len(train_loader)
        warmup = max(10, int(0.05 * total_steps))
        sched = torch.optim.lr_scheduler.LambdaLR(
            opt,
            lambda s: (s + 1) / warmup if s < warmup else 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / max(1, total_steps - warmup)))),
        )

        for ep in range(1, args.epochs + 1):
            wrap.train()
            for batch in train_loader:
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    out = wrap.forward_detailed(
                        batch["ctx_ids"].to(device, non_blocking=True),
                        batch["ctx_mask"].to(device, non_blocking=True),
                        batch["cand_ids"].to(device, non_blocking=True),
                        batch["cand_mask"].to(device, non_blocking=True),
                        need_exact_diag=(var == "sn_tcdr_logz_reg"),
                    )
                    pm = batch["pool_mask"].to(device, non_blocking=True)
                    lbl = batch["labels"].to(device, non_blocking=True)
                    valid = lbl >= 0
                    loss = F.cross_entropy(out["scores"].float().masked_fill(~pm, -1e9)[valid], lbl[valid])
                    if var == "sn_tcdr_logz_reg":
                        loss = loss + 0.02 * (out["signed_logz_err"].float() ** 2).mean()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(wrap.parameters(), 1.0)
                opt.step()
                sched.step()

        ev, f_hits = evaluate_variant(wrap, calib_loader, val_loader, val_raw, sp, device, bx_hits=bx_hits)
        ev["elapsed_sec"] = round(time.time() - t0, 1)
        results.append(ev)
        hits_by_var[var] = f_hits
        print(
            f"[A4 {var:20s}] Pure={ev['pure']['top1_all']:5.2f}% | CalibFused={ev['calib_fused']['top1_all']:5.2f}% (b={ev['calib_fused']['beta']}) "
            f"| Short/Long={ev['calib_fused']['short_le10_orac_pct']:.1f}/{ev['calib_fused']['long_gt20_orac_pct']:.1f}% "
            f"| logZ_mean={ev['logz_error_signed']['mean']:+.3f} MAE={ev['logz_error_signed']['mae']:.3f} | {ev['elapsed_sec']}s",
            flush=True,
        )

    # Add pairwise bootstrap CI vs sn_tcdr_current and exact_softmax
    ref_sn = hits_by_var["sn_tcdr_current"]
    ref_ex = hits_by_var["exact_softmax"]
    for ev in results:
        v = ev["variant"]
        ev["ci_vs_sn_tcdr_current"] = paired_bootstrap_ci(hits_by_var[v], ref_sn)
        ev["ci_vs_exact_softmax"] = paired_bootstrap_ci(hits_by_var[v], ref_ex)

    report = {
        "arch": args.arch,
        "git_commit": get_git_commit(),
        "seed": args.seed,
        "train_limit": args.train_limit,
        "epochs": args.epochs,
        "init_ckpt": str(args.init_ckpt),
        "data_sha256": {
            "train": sha256_file_short(args.train_jsonl),
            "calib": sha256_file_short(args.calib_jsonl),
            "val": sha256_file_short(args.val_jsonl),
        },
        "total_sec": round(time.time() - t_all, 1),
        "variants": results,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print("SAVED A4 REPORT:", args.out_json)


if __name__ == "__main__":
    main()
