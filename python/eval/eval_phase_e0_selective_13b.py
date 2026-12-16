"""Phase E0 Follow-up (0 CU, CPU only): Single-Condition Selective 13B Escalation Audit.

Strict protocol:
  1. Loads frozen ``strat_calib_2k.jsonl`` and ``blind_dev_3k.jsonl`` with exact SHA-256 verification
     (forbids Holdout / AJIMEE / Anthy).
  2. Loads saved per-row score JSONLs for ``T0_llmjp_1_8b`` and ``T3_llmjp31_13b`` with full row-level
     integrity audit (row_idx uniqueness 0..N-1, doc_hash, label, candidate count, finite scores).
  3. Single pre-registered escalation condition:
       Escalate a row to 13B iff ``margin_1.8b = top1_score - top2_score < tau``.
     All hyperparameters (beta, temperature, tau) are tuned STRICTLY on ``strat_calib_2k`` only,
     then frozen and evaluated once on ``blind_dev_3k`` without re-tuning.
  4. Reports improved/regressed/net counts, 95% bootstrap CI, exact McNemar p vs 1.8B and vs 100% 13B,
     13B usage rate, effective A100-80GB CU cost per 100k rows, and 421/420 error decomposition.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from python.eval.run_phase_e0_teacher_bench import (
    FROZEN_BLIND_DEV_SHA256,
    FROZEN_STRAT_CALIB_SHA256,
    _fuse_linear,
    _load_saved_scores,
    _rank_of_label,
    _softmax,
    _top1_idx,
    calibrate_on_strat_calib,
    compute_ece,
    evaluate_scores_on_split,
    load_frozen_split,
    paired_comparison,
)

# Real Phase E0 A100-SXM4-80GB measured BlindDev 3k K=16 scoring rates
A100_REC_PER_S_1_8B = 123.83
A100_REC_PER_S_13B = 21.19
A100_CU_PER_HOUR = 12.5


def top1_top2_margin(scores: list[float]) -> float:
    """Return top1 - top2 score gap (nat). Returns +inf if fewer than 2 candidates."""
    if len(scores) < 2:
        return float("inf")
    s_sorted = sorted(scores, reverse=True)
    return float(s_sorted[0] - s_sorted[1])


def _effective_scores(
    rows: list[dict[str, Any]],
    raw_scores: list[list[float]],
    beta: float,
) -> list[list[float]]:
    return [_fuse_linear(raw, r["viterbi_costs"], beta) for r, raw in zip(rows, raw_scores, strict=True)]


def _blend_logp(scores_a: list[float], scores_b: list[float], temp_a: float, temp_b: float) -> list[float]:
    la = [math.log(max(p, 1e-12)) for p in _softmax(scores_a, temp=temp_a)]
    lb = [math.log(max(p, 1e-12)) for p in _softmax(scores_b, temp=temp_b)]
    return [0.5 * a + 0.5 * b for a, b in zip(la, lb, strict=True)]


def apply_selective_rule(
    eff_primary: list[list[float]],
    eff_secondary: list[list[float]],
    *,
    tau: float,
    mode: str = "replace",
    temp_primary: float = 1.0,
    temp_secondary: float = 1.0,
) -> tuple[list[list[float]], list[bool]]:
    """Escalate iff top1_top2_margin(eff_primary[i]) < tau."""
    out_scores: list[list[float]] = []
    escalated: list[bool] = []
    for sp, ss in zip(eff_primary, eff_secondary, strict=True):
        m = top1_top2_margin(sp)
        if m < tau:
            escalated.append(True)
            if mode == "replace":
                out_scores.append(ss)
            elif mode == "blend_50_50":
                out_scores.append(_blend_logp(sp, ss, temp_primary, temp_secondary))
            else:
                raise ValueError(f"Unknown escalation mode: {mode}")
        else:
            escalated.append(False)
            out_scores.append(sp)
    return out_scores, escalated


def _eval_eff_scores(
    rows: list[dict[str, Any]],
    eff_scores: list[list[float]],
    *,
    temp: float = 1.0,
) -> dict[str, Any]:
    n = len(rows)
    gp = 0
    hits_vec: list[int] = []
    mrr_all = 0.0
    mrr_gp = 0.0
    confs_gp: list[float] = []
    corr_gp: list[int] = []
    for r, eff in zip(rows, eff_scores, strict=True):
        lbl = int(r["label"])
        pred = _top1_idx(eff)
        probs = _softmax(eff, temp=temp)
        is_hit = int(0 <= lbl < len(eff) and pred == lbl)
        hits_vec.append(is_hit)
        if 0 <= lbl < len(eff):
            gp += 1
            rank = _rank_of_label(eff, lbl)
            mrr_all += 1.0 / rank
            mrr_gp += 1.0 / rank
            confs_gp.append(probs[pred])
            corr_gp.append(is_hit)
    top1_hits = sum(hits_vec)
    return {
        "n": n,
        "gold_present": gp,
        "top1_hits": top1_hits,
        "top1_pct": round(100.0 * top1_hits / n, 2),
        "cond_top1_pct": round(100.0 * top1_hits / max(gp, 1), 2),
        "mrr_all": round(mrr_all / n, 4),
        "mrr_gold_present": round(mrr_gp / max(gp, 1), 4),
        "ece_gold_present": compute_ece(confs_gp, corr_gp),
        "hits_vec": hits_vec,
    }


def _fit_temp_eff(rows: list[dict[str, Any]], eff_scores: list[list[float]]) -> float:
    best_t = 1.0
    best_nll = float("inf")
    for step in range(1, 81):
        t = round(step * 0.1, 2)
        nll = 0.0
        cnt = 0
        for r, eff in zip(rows, eff_scores, strict=True):
            lbl = int(r["label"])
            if lbl < 0:
                continue
            probs = _softmax(eff, temp=t)
            nll -= math.log(max(probs[lbl], 1e-12))
            cnt += 1
        mean_nll = nll / max(cnt, 1)
        if mean_nll < best_nll:
            best_nll = mean_nll
            best_t = t
    return best_t


def tune_tau_on_strat_calib(
    sc_rows: list[dict[str, Any]],
    sc_eff_1_8b: list[list[float]],
    sc_eff_13b: list[list[float]],
    *,
    max_usage_rate: float = 1.0,
    mode: str = "replace",
    temp_1_8b: float = 1.0,
    temp_13b: float = 1.0,
) -> dict[str, Any]:
    """Select tau STRICTLY on StratCalib 2k maximizing Top-1 under usage_rate <= max_usage_rate.

    Tie-break: lowest 13B usage rate (prefers cheaper escalation when Top-1 ties).
    """
    n = len(sc_rows)
    grid = [round(step * 0.05, 2) for step in range(0, 121)]  # 0.00 .. 6.00 nat
    best: dict[str, Any] | None = None
    for tau in grid:
        sel_scores, esc = apply_selective_rule(
            sc_eff_1_8b,
            sc_eff_13b,
            tau=tau,
            mode=mode,
            temp_primary=temp_1_8b,
            temp_secondary=temp_13b,
        )
        usage = sum(esc) / n
        if usage > max_usage_rate + 1e-9:
            continue
        hits = sum(
            1
            for r, eff in zip(sc_rows, sel_scores, strict=True)
            if 0 <= int(r["label"]) < len(eff) and _top1_idx(eff) == int(r["label"])
        )
        cand = {
            "tau": tau,
            "calib_hits": hits,
            "calib_top1_pct": round(100.0 * hits / n, 2),
            "calib_usage_count": sum(esc),
            "calib_usage_rate_pct": round(100.0 * usage, 2),
        }
        if best is None or (cand["calib_hits"] > best["calib_hits"]) or (
            cand["calib_hits"] == best["calib_hits"] and cand["calib_usage_count"] < best["calib_usage_count"]
        ):
            best = cand
    assert best is not None
    return best


def effective_cu_per_100k(usage_rate: float) -> float:
    cu_1_8b = (100_000.0 / A100_REC_PER_S_1_8B) / 3600.0 * A100_CU_PER_HOUR
    cu_13b = (100_000.0 / A100_REC_PER_S_13B) / 3600.0 * A100_CU_PER_HOUR
    return round(cu_1_8b + usage_rate * cu_13b, 2)


def run_selective_13b_study(
    blind_dev_path: Path,
    strat_calib_path: Path,
    scores_dir: Path,
    output_json: Path,
) -> dict[str, Any]:
    bd_rows, bd_sha = load_frozen_split(blind_dev_path, expected_sha256=FROZEN_BLIND_DEV_SHA256)
    sc_rows, sc_sha = load_frozen_split(strat_calib_path, expected_sha256=FROZEN_STRAT_CALIB_SHA256)

    sc_1_8b, audit_sc_1_8b = _load_saved_scores(scores_dir / "T0_llmjp_1_8b_strat_calib_2k_scores.jsonl", sc_rows)
    bd_1_8b, audit_bd_1_8b = _load_saved_scores(scores_dir / "T0_llmjp_1_8b_blind_dev_3k_scores.jsonl", bd_rows)
    sc_13b, audit_sc_13b = _load_saved_scores(scores_dir / "T3_llmjp31_13b_strat_calib_2k_scores.jsonl", sc_rows)
    bd_13b, audit_bd_13b = _load_saved_scores(scores_dir / "T3_llmjp31_13b_blind_dev_3k_scores.jsonl", bd_rows)

    cal_1_8b = calibrate_on_strat_calib(sc_rows, sc_1_8b)
    cal_13b = calibrate_on_strat_calib(sc_rows, sc_13b)

    report: dict[str, Any] = {
        "schema_version": "1.0.0",
        "phase": "E0_FOLLOWUP_SELECTIVE_13B_0CU",
        "integrity_audits": {
            "T0_llmjp_1_8b_strat_calib": audit_sc_1_8b,
            "T0_llmjp_1_8b_blind_dev": audit_bd_1_8b,
            "T3_llmjp31_13b_strat_calib": audit_sc_13b,
            "T3_llmjp31_13b_blind_dev": audit_bd_13b,
        },
        "inputs": {
            "blind_dev_3k": {"sha256": bd_sha, "n": len(bd_rows)},
            "strat_calib_2k": {"sha256": sc_sha, "n": len(sc_rows)},
        },
        "calibration_strictly_on_strat_calib": {
            "T0_llmjp_1_8b": cal_1_8b,
            "T3_llmjp31_13b": cal_13b,
        },
        "tracks": {},
    }

    for track_name, use_fused in (("fused_primary", True), ("pure_lm", False)):
        b1 = cal_1_8b["beta"] if use_fused else 0.0
        b2 = cal_13b["beta"] if use_fused else 0.0
        t1 = cal_1_8b["temp_fused"] if use_fused else cal_1_8b["temp_pure"]
        t2 = cal_13b["temp_fused"] if use_fused else cal_13b["temp_pure"]

        sc_e1 = _effective_scores(sc_rows, sc_1_8b, b1)
        sc_e2 = _effective_scores(sc_rows, sc_13b, b2)
        bd_e1 = _effective_scores(bd_rows, bd_1_8b, b1)
        bd_e2 = _effective_scores(bd_rows, bd_13b, b2)

        ev_1_8b = _eval_eff_scores(bd_rows, bd_e1, temp=t1)
        ev_13b = _eval_eff_scores(bd_rows, bd_e2, temp=t2)
        hits_1_8b = ev_1_8b["hits_vec"]
        hits_13b = ev_13b["hits_vec"]

        operating_points: dict[str, Any] = {}
        # Pre-registered StratCalib-only operating points:
        # 1. Primary: replace with 13B, unconstrained best StratCalib tau (usage <= 50% cap and unconstrained)
        # 2. Cost-capped StratCalib operating points (<=20%, <=35%)
        # 3. Secondary diagnostic: 50/50 calibrated log-prob blend on escalated rows (same 0 extra GPU cost)
        specs = [
            ("replace_best_calib_le50pct", "replace", 0.50),
            ("replace_best_calib_unconstrained", "replace", 1.00),
            ("replace_calib_cap_20pct", "replace", 0.20),
            ("replace_calib_cap_35pct", "replace", 0.35),
            ("blend50_best_calib_le50pct", "blend_50_50", 0.50),
            ("blend50_best_calib_unconstrained", "blend_50_50", 1.00),
        ]
        for op_name, mode, cap in specs:
            tuned = tune_tau_on_strat_calib(
                sc_rows,
                sc_e1,
                sc_e2,
                max_usage_rate=cap,
                mode=mode,
                temp_1_8b=t1,
                temp_13b=t2,
            )
            tau = tuned["tau"]
            sc_sel, _ = apply_selective_rule(
                sc_e1, sc_e2, tau=tau, mode=mode, temp_primary=t1, temp_secondary=t2
            )
            sel_temp = _fit_temp_eff(sc_rows, sc_sel)
            bd_sel, bd_esc = apply_selective_rule(
                bd_e1, bd_e2, tau=tau, mode=mode, temp_primary=t1, temp_secondary=t2
            )
            ev_sel = _eval_eff_scores(bd_rows, bd_sel, temp=sel_temp)
            usage_bd = sum(bd_esc) / len(bd_rows)

            operating_points[op_name] = {
                "mode": mode,
                "calib_usage_cap": cap,
                "tuned_on_strat_calib": tuned,
                "calibrated_temp": sel_temp,
                "blind_dev_usage_count": sum(bd_esc),
                "blind_dev_usage_rate_pct": round(100.0 * usage_bd, 2),
                "effective_cu_per_100k_a100_80gb": effective_cu_per_100k(usage_bd),
                "blind_dev_metrics": {k: v for k, v in ev_sel.items() if k != "hits_vec"},
                "vs_T0_llmjp_1_8b": paired_comparison(ev_sel["hits_vec"], hits_1_8b),
                "vs_T3_llmjp31_13b": paired_comparison(ev_sel["hits_vec"], hits_13b),
            }

        # Error decomposition on BlindDev 3k (gold_missing vs 1.8B gold_present misses)
        n_gold_missing = sum(1 for r in bd_rows if int(r["label"]) < 0)
        n_1_8b_gp_wrong = sum(
            1 for r, h in zip(bd_rows, hits_1_8b, strict=True) if int(r["label"]) >= 0 and h == 0
        )
        n_both_gp_wrong = sum(
            1
            for r, h1, h2 in zip(bd_rows, hits_1_8b, hits_13b, strict=True)
            if int(r["label"]) >= 0 and h1 == 0 and h2 == 0
        )
        # Margin quartiles / bins for 1.8B right vs 1.8B wrong (gold_present)
        margin_bins = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0, float("inf")]
        bin_stats: list[dict[str, Any]] = []
        lo = 0.0
        for hi in margin_bins:
            rows_in_bin = []
            for idx, (r, s1, h1, h2) in enumerate(zip(bd_rows, bd_e1, hits_1_8b, hits_13b, strict=True)):
                m = top1_top2_margin(s1)
                if lo <= m < hi:
                    rows_in_bin.append((int(r["label"]) >= 0, h1, h2))
            imp = sum(1 for gp, h1, h2 in rows_in_bin if h1 == 0 and h2 == 1)
            reg = sum(1 for gp, h1, h2 in rows_in_bin if h1 == 1 and h2 == 0)
            bin_stats.append(
                {
                    "margin_range": f"[{lo:.1f}, {'inf' if math.isinf(hi) else f'{hi:.1f}'})",
                    "n_rows": len(rows_in_bin),
                    "pct_of_3k": round(100.0 * len(rows_in_bin) / len(bd_rows), 2),
                    "1_8b_hits": sum(h1 for _, h1, _ in rows_in_bin),
                    "13b_hits": sum(h2 for _, _, h2 in rows_in_bin),
                    "13b_improved_vs_1_8b": imp,
                    "13b_regressed_vs_1_8b": reg,
                    "net": imp - reg,
                }
            )
            lo = hi

        report["tracks"][track_name] = {
            "baselines_blind_dev": {
                "T0_llmjp_1_8b": {
                    **{k: v for k, v in ev_1_8b.items() if k != "hits_vec"},
                    "effective_cu_per_100k_a100_80gb": effective_cu_per_100k(0.0),
                },
                "T3_llmjp31_13b_100pct": {
                    **{k: v for k, v in ev_13b.items() if k != "hits_vec"},
                    "effective_cu_per_100k_a100_80gb": round((100_000.0 / A100_REC_PER_S_13B) / 3600.0 * A100_CU_PER_HOUR, 2),
                },
            },
            "error_decomposition_blind_dev_3k": {
                "total_rows": len(bd_rows),
                "gold_missing_candidate_gen_problem": n_gold_missing,
                "gold_present_1_8b_correct": ev_1_8b["top1_hits"],
                "gold_present_1_8b_wrong": n_1_8b_gp_wrong,
                "gold_present_both_1_8b_and_13b_wrong": n_both_gp_wrong,
                "13b_rescues_among_1_8b_wrong": sum(1 for h1, h2 in zip(hits_1_8b, hits_13b, strict=True) if h1 == 0 and h2 == 1),
                "13b_regresses_among_1_8b_correct": sum(1 for h1, h2 in zip(hits_1_8b, hits_13b, strict=True) if h1 == 1 and h2 == 0),
                "by_1_8b_margin_bin": bin_stats,
            },
            "operating_points": operating_points,
        }

    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase E0 Follow-up: Selective 13B Escalation (0 CU)")
    ap.add_argument("--blind-dev", type=Path, required=True)
    ap.add_argument("--strat-calib", type=Path, required=True)
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args(argv)
    rep = run_selective_13b_study(args.blind_dev, args.strat_calib, args.scores_dir, args.output_json)
    print(json.dumps({"status": "OK", "output": str(args.output_json), "tracks": list(rep["tracks"].keys())}))


if __name__ == "__main__":
    main()
