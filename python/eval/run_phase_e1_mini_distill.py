"""Phase E1-mini: Controlled 2-Arm Small-Scale Distillation Comparison (Arm A: 1.8B Pure vs Arm B: 1.8B + Selective 13B Pure Blend).

Strict Scientific Contract (ZERO Viterbi double-counting):
  1. Hard-case routing rule (ONLY decides WHICH rows invoke 13B):
       f_1.8b = s_1.8b_pure - BETA_ROUTE * (viterbi_costs - min(viterbi_costs)) / 1000.0
       escalate = (top1(f_1.8b) - top2(f_1.8b)) < TAU_ROUTE
     with BETA_ROUTE = 0.95 and TAU_ROUTE = 1.90 frozen strictly from E0 StratCalib 2k.
     ``viterbi_costs`` is NEVER written into ``teacher_scores``.
  2. Distilled teacher targets (100% Pure LM log-likelihoods, ZERO dictionary cost inside):
       - Arm A (Control):   teacher_scores = s_1.8b_pure on 100% of rows
       - Arm B (Treatment): teacher_scores = 0.5 * s_1.8b_pure + 0.5 * s_13b_pure if escalate else s_1.8b_pure
  3. Student Stage-2 training (identical candidate pool, student init, data, seed, budget, optimizer):
       - ``use_viterbi_fusion = False`` -> BOTH Gold Listwise CE and Teacher KL train the student's
         Pure LM ``score_matrix`` directly, making dictionary-cost double-counting impossible.
  4. Inference / Evaluation (Viterbi applied EXACTLY ONCE):
       - Calibrate student inference ``beta`` and temperature ``T`` STRICTLY on ``strat_calib_2k``.
       - Evaluate Pure (beta=0) and Single-Layer Fused on unused ``e1_mini_val_unused_2k``,
         ``blind_dev_3k``, and official held-out benchmarks (AJIMEE v1, AJIMEE v2 all/dev/test,
         Anthy bidirectional, Anthy left-only). Never tune on held-out benchmarks.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import torch

from python.eval.eval_phase_e0_selective_13b import top1_top2_margin
from python.eval.run_phase_e0_teacher_bench import (
    E0_TEACHER_SPECS,
    FROZEN_BLIND_DEV_SHA256,
    FROZEN_STRAT_CALIB_SHA256,
    _fuse_linear,
    _load_saved_scores,
    _rank_of_label,
    _softmax,
    _top1_idx,
    calibrate_on_strat_calib,
    compute_ece,
    detect_device_and_gpu_info,
    evaluate_scores_on_split,
    load_frozen_split,
    load_teacher,
    paired_comparison,
    score_full_split_resumable,
    score_records_chunked,
    sha256_file,
)
from python.train.train_stage2 import Stage2Config, train_stage2

# Frozen E0 StratCalib-calibrated routing & teacher parameters (NEVER re-tuned on BlindDev/Benchmarks)
BETA_ROUTE_1_8B = 0.95
TAU_ROUTE_1_8B = 1.90
TEACHER_BETA_ARM_A = 0.95
TEACHER_BETA_ARM_B = 0.15
TEACHER_TEMP_PURE = 1.4


def compute_routing_mask(
    rows: list[dict[str, Any]],
    scores_1_8b_pure: list[list[float]],
    *,
    beta_route: float = BETA_ROUTE_1_8B,
    tau_route: float = TAU_ROUTE_1_8B,
) -> list[bool]:
    """Return True iff 1.8B fused top1-top2 margin < tau_route (hard-case selection ONLY)."""
    mask: list[bool] = []
    for r, s1 in zip(rows, scores_1_8b_pure, strict=True):
        fused = _fuse_linear(s1, r["viterbi_costs"], beta_route)
        mask.append(top1_top2_margin(fused) < tau_route)
    return mask


def build_pure_teacher_targets(
    scores_1_8b_pure: list[list[float]],
    scores_13b_by_row: dict[int, list[float]],
    escalate_mask: list[bool],
) -> tuple[list[list[float]], list[list[float]]]:
    """Construct Arm A (1.8B pure) and Arm B (1.8B + 0.5*13B pure on escalated rows ONLY).

    Guaranteed ZERO Viterbi cost inside either Arm A or Arm B teacher targets.
    """
    arm_a: list[list[float]] = []
    arm_b: list[list[float]] = []
    for idx, (s1, esc) in enumerate(zip(scores_1_8b_pure, escalate_mask, strict=True)):
        s1_f = [float(x) for x in s1]
        arm_a.append(list(s1_f))
        if esc:
            if idx not in scores_13b_by_row:
                raise KeyError(f"Missing 13B pure score for escalated row_idx={idx}")
            s2_f = [float(x) for x in scores_13b_by_row[idx]]
            if len(s2_f) != len(s1_f):
                raise ValueError(f"Candidate count mismatch at row {idx}: 1.8B={len(s1_f)} vs 13B={len(s2_f)}")
            arm_b.append([0.5 * a + 0.5 * b for a, b in zip(s1_f, s2_f, strict=True)])
        else:
            arm_b.append(list(s1_f))
    return arm_a, arm_b


def _score_sparse_escalated_resumable(
    model: Any,
    tokenizer: Any,
    rows: list[dict[str, Any]],
    escalate_indices: list[int],
    out_jsonl: Path,
    *,
    device: torch.device,
    max_batch_seqs: int = 64,
    chunk_records: int = 128,
) -> tuple[dict[int, list[float]], dict[str, Any]]:
    """Score ONLY the escalated row indices with 13B, saving resumable JSONL."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    loaded: dict[int, list[float]] = {}
    if out_jsonl.is_file():
        for line in out_jsonl.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            loaded[int(rec["row_idx"])] = [float(x) for x in rec["raw_scores"]]

    todo = [idx for idx in escalate_indices if idx not in loaded]
    scoring_s = 0.0
    if todo:
        with out_jsonl.open("a", encoding="utf-8") as fout:
            for start in range(0, len(todo), chunk_records):
                chunk_ids = todo[start : start + chunk_records]
                chunk_rows = [rows[i] for i in chunk_ids]
                scs_list, dt = score_records_chunked(
                    model, tokenizer, chunk_rows, device=device, max_batch_seqs=max_batch_seqs, k_limit=None
                )
                scoring_s += dt
                for ridx, rec, scs in zip(chunk_ids, chunk_rows, scs_list, strict=True):
                    assert len(scs) == len(rec["candidates"])
                    loaded[ridx] = [float(x) for x in scs]
                    fout.write(
                        json.dumps(
                            {
                                "row_idx": ridx,
                                "doc_hash": rec.get("doc_hash"),
                                "label": int(rec["label"]),
                                "raw_scores": scs,
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                fout.flush()

    meta = {
        "out_jsonl": str(out_jsonl),
        "n_escalated_total": len(escalate_indices),
        "n_newly_scored": len(todo),
        "scoring_s": round(scoring_s, 3),
        "rec_per_s": round(len(todo) / max(scoring_s, 1e-6), 2) if todo else None,
    }
    return loaded, meta


def _write_distill_jsonl(rows: list[dict[str, Any]], teacher_scores: list[list[float]], out_path: Path) -> str:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for r, ts in zip(rows, teacher_scores, strict=True):
            item = dict(r)
            item["teacher_scores"] = ts
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")
    return sha256_file(out_path)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def evaluate_multi_expected_split(
    rows: list[dict[str, Any]],
    scores_list: list[list[float]],
    *,
    beta: float,
    temp: float = 1.0,
) -> dict[str, Any]:
    """Evaluate official benchmark rows where gold may be ``expected: list[str]`` or ``label: int``."""
    n = len(rows)
    gp = 0
    hits_vec: list[int] = []
    mrr_all = 0.0
    mrr_gp = 0.0
    confs_gp: list[float] = []
    corr_gp: list[int] = []

    for r, raw in zip(rows, scores_list, strict=True):
        cands = list(r["candidates"])
        vit = [float(c) for c in r["viterbi_costs"]]
        eff = _fuse_linear(raw, vit, beta)
        pred = _top1_idx(eff)
        probs = _softmax(eff, temp=temp)

        if "expected" in r and isinstance(r["expected"], list):
            exp_set = set(str(x) for x in r["expected"])
            gold_idxs = [i for i, c in enumerate(cands) if c in exp_set]
        else:
            lbl = int(r.get("label", -1))
            gold_idxs = [lbl] if 0 <= lbl < len(cands) else []

        is_hit = int(pred in gold_idxs)
        hits_vec.append(is_hit)
        if gold_idxs:
            gp += 1
            best_rank = min(_rank_of_label(eff, gi) for gi in gold_idxs)
            mrr_all += 1.0 / best_rank
            mrr_gp += 1.0 / best_rank
            confs_gp.append(probs[pred])
            corr_gp.append(is_hit)

    top1_hits = sum(hits_vec)
    return {
        "n": n,
        "gold_present": gp,
        "oracle_pct": round(100.0 * gp / max(n, 1), 2),
        "top1_hits": top1_hits,
        "top1_pct": round(100.0 * top1_hits / max(n, 1), 2),
        "cond_top1_pct": round(100.0 * top1_hits / max(gp, 1), 2),
        "mrr_all": round(mrr_all / max(n, 1), 4),
        "mrr_gold_present": round(mrr_gp / max(gp, 1), 4),
        "ece_gold_present": compute_ece(confs_gp, corr_gp),
        "hits_vec": hits_vec,
    }


def _render_e1_mini_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Phase E1-mini: Controlled 2-Arm Distillation Report (1.8B Pure vs 1.8B + Selective 13B Pure Blend)",
        "",
        "## Fixed Scientific Contract (Zero Viterbi Double-Counting)",
        "- **Hard-case routing**: `margin_fused_1.8b < 1.90` (`beta_route=0.95`, fixed from E0 `StratCalib 2k`; `viterbi_costs` used ONLY in boolean routing mask).",
        "- **Arm A teacher target**: 100% Pure `llm-jp-3-1.8b` log-likelihoods (ZERO Viterbi cost).",
        "- **Arm B teacher target**: 100% Pure `0.5 * 1.8B + 0.5 * 13B` on escalated rows, `1.8B` elsewhere (ZERO Viterbi cost).",
        "- **Stage-2 student training**: Identical `v6_xsmall`, identical 30k pool, identical seed/optimizer/budget, `use_viterbi_fusion=False` (Viterbi applied ONCE at inference).",
        "",
        "## Student Comparison Table (Arm A vs Arm B vs Base `v6_xsmall`)",
        "",
        "| Benchmark (`n`, Oracle@16) | Base Pure / CalibFused | Arm A Pure / CalibFused | Arm B Pure / CalibFused | Arm B vs Arm A Pure (`+imp/-reg`, Δ, p) | Arm B vs Arm A Fused (`+imp/-reg`, Δ, p) | Arm B vs Base Fused (Δ, p) |",
        "|---|---|---|---|---|---|---|",
    ]

    def _fmt_cmp(c: dict[str, Any] | None) -> str:
        if not c:
            return "—"
        sig = "*" if c.get("significant_95") else ""
        return f"+{c['improved']}/-{c['regressed']} ({c['delta_pt']:+.2f}pt{sig}, p={c['mcnemar_p']:.4f})"

    for bname, bdata in report["benchmarks"].items():
        m_base = bdata["models"]["base_v6_xsmall"]
        m_a = bdata["models"]["arm_a_1_8b_pure"]
        m_b = bdata["models"]["arm_b_sel13b_pure"]
        ora = m_base["pure"]["oracle_pct"]
        n_rows = m_base["pure"]["n"]
        c_ba_p = bdata["comparisons"]["arm_b_vs_arm_a_pure"]
        c_ba_f = bdata["comparisons"]["arm_b_vs_arm_a_calib_fused"]
        c_bb_f = bdata["comparisons"]["arm_b_vs_base_calib_fused"]
        lines.append(
            f"| `{bname}` (`{n_rows}`, {ora:.2f}%) "
            f"| {m_base['pure']['top1_pct']:.2f}% / {m_base['calib_fused']['top1_pct']:.2f}% "
            f"| {m_a['pure']['top1_pct']:.2f}% / {m_a['calib_fused']['top1_pct']:.2f}% "
            f"| **{m_b['pure']['top1_pct']:.2f}% / {m_b['calib_fused']['top1_pct']:.2f}%** "
            f"| {_fmt_cmp(c_ba_p)} | {_fmt_cmp(c_ba_f)} | {c_bb_f['delta_pt']:+.2f}pt (p={c_bb_f['mcnemar_p']:.4f}) |"
        )

    lines.extend([
        "",
        "## Student Calibration (Strictly on `StratCalib 2k` Only)",
        "",
    ])
    for mname, cal in report["student_calibrations_on_strat_calib"].items():
        lines.append(f"- `{mname}`: `beta={cal['beta']:.2f}`, `temp_pure={cal['temp_pure']:.1f}`, `temp_fused={cal['temp_fused']:.1f}`")
    lines.append("")
    return "\n".join(lines)


def stage_score_teachers(args: argparse.Namespace) -> None:
    device, gpu_info = detect_device_and_gpu_info(args.device)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    train_rows = _load_jsonl(args.train_pool)
    val_rows = _load_jsonl(args.unused_val)
    if args.max_rows_smoke > 0:
        train_rows = train_rows[: args.max_rows_smoke]
        val_rows = val_rows[: args.max_rows_smoke]

    t1_repo = args.teacher_1_8b_override or E0_TEACHER_SPECS["T0_llmjp_1_8b"]["repo_id"]
    t1_rev = None if args.teacher_1_8b_override else E0_TEACHER_SPECS["T0_llmjp_1_8b"]["revision"]
    t2_repo = args.teacher_13b_override or E0_TEACHER_SPECS["T3_llmjp31_13b"]["repo_id"]
    t2_rev = None if args.teacher_13b_override else E0_TEACHER_SPECS["T3_llmjp31_13b"]["revision"]

    # 1. Score 100% of unused_val + train_30k with primary teacher (1.8B)
    tr_1_8_p = out / "t_1_8b_train_scores.jsonl"
    va_1_8_p = out / "t_1_8b_unused_val_scores.jsonl"
    need_1_8 = not (
        tr_1_8_p.is_file()
        and va_1_8_p.is_file()
        and sum(1 for l in tr_1_8_p.read_text(encoding="utf-8").splitlines() if l.strip()) == len(train_rows)
        and sum(1 for l in va_1_8_p.read_text(encoding="utf-8").splitlines() if l.strip()) == len(val_rows)
    )
    meta_1_8: dict[str, Any] = {"skipped_already_complete": not need_1_8}
    if need_1_8:
        model1, tok1, load1_s = load_teacher(t1_repo, t1_rev, device, local_files_only=args.local_files_only)
        va_m1 = score_full_split_resumable(
            model1, tok1, val_rows, va_1_8_p, device=device, max_batch_seqs=args.bs_1_8b, chunk_records=256
        )
        tr_m1 = score_full_split_resumable(
            model1, tok1, train_rows, tr_1_8_p, device=device, max_batch_seqs=args.bs_1_8b, chunk_records=256
        )
        meta_1_8 = {"model_load_s": load1_s, "unused_val": va_m1, "train": tr_m1}
        del model1
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    tr_s1, tr_aud1 = _load_saved_scores(tr_1_8_p, train_rows)
    va_s1, va_aud1 = _load_saved_scores(va_1_8_p, val_rows)

    # 2. Apply frozen hard-case routing mask (margin_fused_1.8b < 1.90)
    tr_esc = compute_routing_mask(train_rows, tr_s1)
    va_esc = compute_routing_mask(val_rows, va_s1)
    tr_esc_idxs = [i for i, e in enumerate(tr_esc) if e]
    va_esc_idxs = [i for i, e in enumerate(va_esc) if e]
    print(
        f"[E1-mini-route] train escalated={len(tr_esc_idxs)}/{len(train_rows)} ({100*len(tr_esc_idxs)/len(train_rows):.2f}%), "
        f"unused_val escalated={len(va_esc_idxs)}/{len(val_rows)} ({100*len(va_esc_idxs)/len(val_rows):.2f}%)",
        flush=True,
    )

    # 3. Score ONLY escalated rows with 13B
    tr_13_p = out / "t_13b_train_escalated_scores.jsonl"
    va_13_p = out / "t_13b_unused_val_escalated_scores.jsonl"
    model2, tok2, load2_s = load_teacher(t2_repo, t2_rev, device, local_files_only=args.local_files_only)
    va_s2_map, va_m2 = _score_sparse_escalated_resumable(
        model2, tok2, val_rows, va_esc_idxs, va_13_p, device=device, max_batch_seqs=args.bs_13b
    )
    tr_s2_map, tr_m2 = _score_sparse_escalated_resumable(
        model2, tok2, train_rows, tr_esc_idxs, tr_13_p, device=device, max_batch_seqs=args.bs_13b
    )
    del model2
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 4. Build PURE LM teacher targets (ZERO Viterbi in teacher_scores!)
    tr_arm_a, tr_arm_b = build_pure_teacher_targets(tr_s1, tr_s2_map, tr_esc)
    va_arm_a, va_arm_b = build_pure_teacher_targets(va_s1, va_s2_map, va_esc)

    arm_a_path = out / "arm_a_train_distill.jsonl"
    arm_b_path = out / "arm_b_train_distill.jsonl"
    sha_a = _write_distill_jsonl(train_rows, tr_arm_a, arm_a_path)
    sha_b = _write_distill_jsonl(train_rows, tr_arm_b, arm_b_path)

    # 5. Immediate Teacher-level check on 100% UNUSED validation set
    ev_ta_p = evaluate_scores_on_split(val_rows, va_arm_a, beta=0.0, temp=TEACHER_TEMP_PURE)
    ev_tb_p = evaluate_scores_on_split(val_rows, va_arm_b, beta=0.0, temp=TEACHER_TEMP_PURE)
    ev_ta_f = evaluate_scores_on_split(val_rows, va_arm_a, beta=TEACHER_BETA_ARM_A, temp=TEACHER_TEMP_PURE)
    ev_tb_f = evaluate_scores_on_split(val_rows, va_arm_b, beta=TEACHER_BETA_ARM_B, temp=TEACHER_TEMP_PURE)
    cmp_p = paired_comparison(ev_tb_p["hits_vec"], ev_ta_p["hits_vec"])
    cmp_f = paired_comparison(ev_tb_f["hits_vec"], ev_ta_f["hits_vec"])

    teacher_rep = {
        "stage": "score_teachers",
        "gpu_info": gpu_info,
        "routing_rule": {"beta_route": BETA_ROUTE_1_8B, "tau_route": TAU_ROUTE_1_8B},
        "teacher_target_contract": "PURE_LM_ONLY_ZERO_VITERBI_IN_TEACHER_SCORES",
        "train_stats": {
            "n_total": len(train_rows),
            "n_escalated_13b": len(tr_esc_idxs),
            "usage_rate_pct": round(100.0 * len(tr_esc_idxs) / len(train_rows), 2),
            "arm_a_jsonl": str(arm_a_path),
            "arm_a_sha256": sha_a,
            "arm_b_jsonl": str(arm_b_path),
            "arm_b_sha256": sha_b,
        },
        "unused_val_teacher_check": {
            "n_total": len(val_rows),
            "n_escalated_13b": len(va_esc_idxs),
            "usage_rate_pct": round(100.0 * len(va_esc_idxs) / len(val_rows), 2),
            "arm_a_pure": {k: v for k, v in ev_ta_p.items() if k != "hits_vec"},
            "arm_b_pure": {k: v for k, v in ev_tb_p.items() if k != "hits_vec"},
            "arm_a_fused_e0beta": {k: v for k, v in ev_ta_f.items() if k != "hits_vec"},
            "arm_b_fused_e0beta": {k: v for k, v in ev_tb_f.items() if k != "hits_vec"},
            "arm_b_vs_arm_a_pure": cmp_p,
            "arm_b_vs_arm_a_fused": cmp_f,
        },
        "timing": {"t_1_8b": meta_1_8, "t_13b": {"model_load_s": load2_s, "unused_val": va_m2, "train": tr_m2}},
        "integrity_audits": {"train_1_8b": tr_aud1, "unused_val_1_8b": va_aud1},
    }
    (out / "teacher_unused_val_report.json").write_text(
        json.dumps(teacher_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[E1-mini-unused-val-TEACHER] Pure: A={ev_ta_p['top1_pct']:.2f}% -> B={ev_tb_p['top1_pct']:.2f}% "
        f"(+{cmp_p['improved']}/-{cmp_p['regressed']}, net={cmp_p['net']:+d}, p={cmp_p['mcnemar_p']:.5f}) | "
        f"Fused: A={ev_ta_f['top1_pct']:.2f}% -> B={ev_tb_f['top1_pct']:.2f}% "
        f"(+{cmp_f['improved']}/-{cmp_f['regressed']}, net={cmp_f['net']:+d}, p={cmp_f['mcnemar_p']:.5f})",
        flush=True,
    )


def stage_train_2arms(args: argparse.Namespace) -> None:
    device, gpu_info = detect_device_and_gpu_info(args.device)
    out = args.output_dir
    train_summary: dict[str, Any] = {"stage": "train_2arms", "gpu_info": gpu_info, "arms": {}}

    for arm_name, train_file in (
        ("arm_a_1_8b_pure", out / "arm_a_train_distill.jsonl"),
        ("arm_b_sel13b_pure", out / "arm_b_train_distill.jsonl"),
    ):
        arm_out = out / f"student_{arm_name}"
        marker = arm_out / "train_complete.json"
        if marker.is_file():
            print(f"[E1-mini-train] SKIP {arm_name} (already complete: {marker})", flush=True)
            train_summary["arms"][arm_name] = json.loads(marker.read_text(encoding="utf-8"))
            continue
        if not train_file.is_file():
            raise FileNotFoundError(f"Distill training file missing: {train_file}")

        cfg = Stage2Config(
            input_paths=(train_file,),
            tokenizer_dir=args.student_base,
            output_dir=arm_out,
            model_path_or_config=args.student_base,
            mode="prose",
            seq_len=192,
            max_left_chars=64,
            max_right_chars=24,
            max_candidates=16,
            length_penalty_alpha=0.0,
            temperature_tau=1.0,
            lm_loss_lambda=0.10,
            # STRICTLY ZERO Viterbi in Stage-2 student training (Viterbi applied ONCE at inference)
            use_viterbi_fusion=False,
            use_context_adaptive_fusion=False,
            fusion_cost_weight=0.0,
            fusion_rank_weight=0.0,
            teacher_kd_lambda=0.55,
            teacher_tau=TEACHER_TEMP_PURE,
            ref_kl_lambda=0.04,
            score_anchor_lambda=0.0,
            style_margin=0.0,
            hard_neg_margin=0.0,
            batch_size=args.train_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            max_lr=args.max_lr,
            min_lr_ratio=0.1,
            weight_decay=0.01,
            warmup_steps=args.warmup_steps,
            max_steps=args.max_steps if args.max_steps > 0 else None,
            epochs=args.epochs,
            max_grad_norm=1.0,
            save_every_steps=0,
            device=str(device),
            seed=args.seed,
            embed_lr_scale=0.25,
            freeze_embeddings=False,
            stop_teacher_on_confident_mismatch=True,
            teacher_mismatch_threshold=0.2,
            teacher_entropy_weighting=True,
        )
        t0 = time.perf_counter()
        print(f"[E1-mini-train] START {arm_name} from {args.student_base} on {device}", flush=True)
        res = train_stage2(cfg)
        dt = time.perf_counter() - t0
        info = {
            "arm": arm_name,
            "train_file": str(train_file),
            "student_base": str(args.student_base),
            "output_dir": str(arm_out),
            "global_step": res.global_step,
            "initial_loss": round(res.initial_loss, 5),
            "final_loss": round(res.final_loss, 5),
            "num_parameters": res.num_parameters,
            "wall_s": round(dt, 2),
            "use_viterbi_fusion": False,
            "teacher_kd_lambda": cfg.teacher_kd_lambda,
            "teacher_tau": cfg.teacher_tau,
            "seed": cfg.seed,
        }
        marker.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        train_summary["arms"][arm_name] = info
        print(
            f"[E1-mini-train] DONE {arm_name}: steps={res.global_step} loss={res.initial_loss:.4f}->{res.final_loss:.4f} wall={dt:.1f}s",
            flush=True,
        )
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (out / "train_2arms_summary.json").write_text(
        json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def stage_eval_all(args: argparse.Namespace) -> None:
    device, gpu_info = detect_device_and_gpu_info(args.device)
    out = args.output_dir

    sc_rows, sc_sha = load_frozen_split(args.strat_calib, expected_sha256=FROZEN_STRAT_CALIB_SHA256)
    bd_rows, bd_sha = load_frozen_split(args.blind_dev, expected_sha256=FROZEN_BLIND_DEV_SHA256)
    unused_val_rows = _load_jsonl(args.unused_val)
    aj_all_rows = _load_jsonl(args.ajimee_k16)
    anthy_bi_rows = _load_jsonl(args.anthy_bidir_k16)
    anthy_left_rows = _load_jsonl(args.anthy_left_k16)

    if args.max_rows_smoke > 0:
        sc_rows = sc_rows[: args.max_rows_smoke]
        bd_rows = bd_rows[: args.max_rows_smoke]
        unused_val_rows = unused_val_rows[: args.max_rows_smoke]
        aj_all_rows = aj_all_rows[: args.max_rows_smoke]
        anthy_bi_rows = anthy_bi_rows[: args.max_rows_smoke]
        anthy_left_rows = anthy_left_rows[: args.max_rows_smoke]

    bench_sets: dict[str, list[dict[str, Any]]] = {
        "unused_val_2k": unused_val_rows,
        "blind_dev_3k": bd_rows,
        "ajimee_v1": [r for r in aj_all_rows if str(r.get("split", "")) == "v1"] or aj_all_rows,
        "ajimee_v2_all": aj_all_rows,
        "ajimee_v2_dev": [r for r in aj_all_rows if str(r.get("split", "")) == "dev"],
        "ajimee_v2_test": [r for r in aj_all_rows if str(r.get("split", "")) == "test"],
        "anthy_bidir": anthy_bi_rows,
        "anthy_left": anthy_left_rows,
    }
    bench_sets = {k: v for k, v in bench_sets.items() if v}

    model_dirs = {
        "base_v6_xsmall": args.student_base,
        "arm_a_1_8b_pure": out / "student_arm_a_1_8b_pure",
        "arm_b_sel13b_pure": out / "student_arm_b_sel13b_pure",
    }

    calibrations: dict[str, dict[str, float]] = {}
    bench_hits: dict[str, dict[str, dict[str, list[int]]]] = {b: {} for b in bench_sets}
    bench_metrics: dict[str, dict[str, Any]] = {b: {"models": {}} for b in bench_sets}

    for mname, mdir in model_dirs.items():
        print(f"[E1-mini-eval] Scoring model={mname} path={mdir} on {device}", flush=True)
        model, tok, load_s = load_teacher(str(mdir), None, device, local_files_only=True)

        # 1. Calibrate inference beta & T STRICTLY on StratCalib 2k
        sc_scs, _ = score_records_chunked(model, tok, sc_rows, device=device, max_batch_seqs=args.eval_batch_seqs)
        cal = calibrate_on_strat_calib(sc_rows, sc_scs)
        calibrations[mname] = cal

        # 2. Score each benchmark ONCE, evaluate Pure + Calib-Fused + Prod-Fused (0.35 / 1.30)
        for bname, brows in bench_sets.items():
            b_scs, dt = score_records_chunked(model, tok, brows, device=device, max_batch_seqs=args.eval_batch_seqs)
            ev_pure = evaluate_multi_expected_split(brows, b_scs, beta=0.0, temp=cal["temp_pure"])
            ev_cf = evaluate_multi_expected_split(brows, b_scs, beta=cal["beta"], temp=cal["temp_fused"])
            ev_b035 = evaluate_multi_expected_split(brows, b_scs, beta=0.35, temp=cal["temp_fused"])
            ev_b130 = evaluate_multi_expected_split(brows, b_scs, beta=1.30, temp=cal["temp_fused"])

            bench_hits[bname][mname] = {
                "pure": ev_pure["hits_vec"],
                "calib_fused": ev_cf["hits_vec"],
                "fused_b035": ev_b035["hits_vec"],
                "fused_b130": ev_b130["hits_vec"],
            }
            bench_metrics[bname]["models"][mname] = {
                "scoring_s": round(dt, 3),
                "pure": {k: v for k, v in ev_pure.items() if k != "hits_vec"},
                "calib_fused": {k: v for k, v in ev_cf.items() if k != "hits_vec"},
                "fused_b035": {k: v for k, v in ev_b035.items() if k != "hits_vec"},
                "fused_b130": {k: v for k, v in ev_b130.items() if k != "hits_vec"},
            }

        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    for bname in bench_sets:
        h = bench_hits[bname]
        bench_metrics[bname]["comparisons"] = {
            "arm_b_vs_arm_a_pure": paired_comparison(h["arm_b_sel13b_pure"]["pure"], h["arm_a_1_8b_pure"]["pure"]),
            "arm_b_vs_arm_a_calib_fused": paired_comparison(h["arm_b_sel13b_pure"]["calib_fused"], h["arm_a_1_8b_pure"]["calib_fused"]),
            "arm_b_vs_arm_a_b035": paired_comparison(h["arm_b_sel13b_pure"]["fused_b035"], h["arm_a_1_8b_pure"]["fused_b035"]),
            "arm_b_vs_arm_a_b130": paired_comparison(h["arm_b_sel13b_pure"]["fused_b130"], h["arm_a_1_8b_pure"]["fused_b130"]),
            "arm_b_vs_base_pure": paired_comparison(h["arm_b_sel13b_pure"]["pure"], h["base_v6_xsmall"]["pure"]),
            "arm_b_vs_base_calib_fused": paired_comparison(h["arm_b_sel13b_pure"]["calib_fused"], h["base_v6_xsmall"]["calib_fused"]),
            "arm_a_vs_base_calib_fused": paired_comparison(h["arm_a_1_8b_pure"]["calib_fused"], h["base_v6_xsmall"]["calib_fused"]),
        }

    report = {
        "schema_version": "1.0.0",
        "phase": "E1_MINI_SELECTIVE13B_2ARM_DISTILL",
        "gpu_info": gpu_info,
        "inputs": {
            "strat_calib_2k_sha256": sc_sha,
            "blind_dev_3k_sha256": bd_sha,
            "unused_val_2k_sha256": sha256_file(args.unused_val),
        },
        "student_calibrations_on_strat_calib": calibrations,
        "benchmarks": bench_metrics,
    }
    rep_json = out / "phase_e1_mini_report.json"
    rep_md = out / "phase_e1_mini_report.md"
    rep_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = _render_e1_mini_markdown(report)
    rep_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase E1-mini 2-Arm Controlled Selective-13B Distillation Runner")
    ap.add_argument("--stage", choices=("score_teachers", "train_2arms", "eval_all"), required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--train-pool", type=Path, default=None)
    ap.add_argument("--unused-val", type=Path, default=None)
    ap.add_argument("--strat-calib", type=Path, default=None)
    ap.add_argument("--blind-dev", type=Path, default=None)
    ap.add_argument("--ajimee-k16", type=Path, default=None)
    ap.add_argument("--anthy-bidir-k16", type=Path, default=None)
    ap.add_argument("--anthy-left-k16", type=Path, default=None)
    ap.add_argument("--student-base", type=Path, default=None)
    ap.add_argument("--teacher-1-8b-override", type=str, default=None)
    ap.add_argument("--teacher-13b-override", type=str, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--bs-1-8b", type=int, default=128)
    ap.add_argument("--bs-13b", type=int, default=64)
    ap.add_argument("--eval-batch-seqs", type=int, default=128)
    ap.add_argument("--train-batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--max-lr", type=float, default=2.0e-5)
    ap.add_argument("--warmup-steps", type=int, default=150)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--max-rows-smoke", type=int, default=0)
    ap.add_argument("--local-files-only", action="store_true")
    args = ap.parse_args(argv)

    if args.stage == "score_teachers":
        stage_score_teachers(args)
    elif args.stage == "train_2arms":
        stage_train_2arms(args)
    elif args.stage == "eval_all":
        stage_eval_all(args)


if __name__ == "__main__":
    main()
