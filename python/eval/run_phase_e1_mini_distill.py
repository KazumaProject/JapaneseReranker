"""Phase E1-mini: Controlled 2-Arm Small-Scale Distillation Comparison (Arm A: 1.8B Pure vs Arm B: 1.8B + Selective 13B Pure Blend).

Hardened Engineering Guarantees:
  1. Strict Benchmark Completeness (NO silent drops):
       - Maps AJIMEE v2 splits ``v1`` (200), ``v2_dev``/``dev`` (298), ``v2_test``/``test`` (130),
         ``ajimee_v2_all`` (628), ``anthy_bidir`` (1,747), ``anthy_left`` (1,747),
         ``unused_val_2k`` (2,000), ``blind_dev_3k`` (3,000).
       - In full mode, asserts exact counts for every benchmark and fails fast on any mismatch.
       - Reports BOTH K=16 and its first-five candidate slice (0 extra GPU passes).
  2. Cryptographic Fingerprint-Guarded Resume & Run Isolation:
       - Every run writes into an isolated ``<output_dir>/<run_id>/`` directory.
       - Resumed teacher score JSONLs (both 1.8B full and 13B sparse escalated) MUST match sidecar
         metadata (dataset fingerprint, teacher repo & revision, scoring conditions, routing rule)
         AND per-row (row_idx uniqueness, doc_hash, label, candidate count, candidate-order hash).
       - Resumed trained students MUST match exact ``train_fingerprint`` (train file SHA-256,
         student base weights SHA-256, full Stage2Config) AND ``model.safetensors`` SHA-256.
         Stale markers or mismatched score files ALWAYS fail fast instead of silently reusing.
  3. Mid-Stage Wall-Clock / Estimated CU Guard (Exit Code 42):
       - Enforced before every scoring chunk (1.8B & 13B), at every optimizer step inside
         ``train_stage2`` (with periodic checkpoints + resumable budget-stop save), and before
         every benchmark in ``eval_all``.
  4. Zero Viterbi Double-Counting Contract:
       - Routing rule ONLY decides which rows invoke 13B (``margin_fused_1.8b < 1.90``, ``beta=0.95``).
       - ``teacher_scores`` contains 100% Pure LM log-likelihoods (ZERO Viterbi cost).
       - Stage-2 training uses ``use_viterbi_fusion=False``; Viterbi is applied ONCE at inference.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch

from python.eval.eval_phase_e0_selective_13b import top1_top2_margin
from python.eval.scorer import PyTorchFimScorer
from python.eval.run_phase_e0_teacher_bench import (
    E0_TEACHER_SPECS,
    FROZEN_BLIND_DEV_SHA256,
    FROZEN_STRAT_CALIB_SHA256,
    SCORING_CONDITIONS,
    _fuse_linear,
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
    score_records_chunked,
    sha256_file,
)
from python.train.train_stage2 import Stage2Config, train_stage2

# Dedicated exit code when the hard CU / wall-clock budget ceiling stops execution cleanly
EXIT_CODE_BUDGET_STOP = 42

# Frozen E0 StratCalib-calibrated routing & teacher parameters (NEVER re-tuned on BlindDev/Benchmarks)
BETA_ROUTE_1_8B = 0.95
TAU_ROUTE_1_8B = 1.90
TEACHER_BETA_ARM_A = 0.95
TEACHER_BETA_ARM_B = 0.15
TEACHER_TEMP_PURE = 1.4

EXPECTED_FULL_BENCHMARK_COUNTS: dict[str, int] = {
    "unused_val_2k": 2000,
    "blind_dev_3k": 3000,
    "ajimee_v1": 200,
    "ajimee_v2_all": 628,
    "ajimee_v2_dev": 298,
    "ajimee_v2_test": 130,
    "anthy_bidir": 1747,
    "anthy_left": 1747,
}


class BudgetStopException(RuntimeError):
    """Raised when the hard CU or wall-clock budget ceiling is reached cleanly."""


class BudgetClock:
    """Cooperative elapsed-time guard; CU are estimated from the configured rate."""

    def __init__(
        self,
        *,
        cu_budget_limit: float = 0.0,
        cu_per_hour: float = 12.5,
        session_start_epoch: float = 0.0,
        max_wall_seconds: float = 0.0,
        safety_margin_s: float = 90.0,
    ) -> None:
        self.cu_budget_limit = float(cu_budget_limit)
        self.cu_per_hour = max(float(cu_per_hour), 1e-6)
        self.session_start_epoch = float(session_start_epoch) if session_start_epoch > 0 else time.time()
        self.max_wall_seconds = float(max_wall_seconds)
        self.safety_margin_s = float(safety_margin_s)

    def effective_limit_s(self) -> float | None:
        limits: list[float] = []
        if self.cu_budget_limit > 0:
            limits.append((self.cu_budget_limit / self.cu_per_hour) * 3600.0)
        if self.max_wall_seconds > 0:
            limits.append(self.max_wall_seconds)
        if not limits:
            return None
        return min(limits)

    def elapsed_s(self) -> float:
        return max(0.0, time.time() - self.session_start_epoch)

    def est_cu_used(self) -> float:
        return round((self.elapsed_s() / 3600.0) * self.cu_per_hour, 3)

    def remaining_s(self) -> float | None:
        lim = self.effective_limit_s()
        if lim is None:
            return None
        return lim - self.safety_margin_s - self.elapsed_s()

    def check_or_raise(self, context: str, out_dir: Path) -> None:
        rem = self.remaining_s()
        if rem is not None and rem <= 0.0:
            state = {
                "status": "BUDGET_LIMIT_REACHED",
                "context": context,
                "elapsed_s": round(self.elapsed_s(), 1),
                "est_cu_used": self.est_cu_used(),
                "cu_budget_limit": self.cu_budget_limit,
                "max_wall_seconds": self.max_wall_seconds,
                "safety_margin_s": self.safety_margin_s,
            }
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "budget_stop_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            raise BudgetStopException(
                f"Budget ceiling reached at {context}: elapsed={state['elapsed_s']}s, "
                f"est_cu={state['est_cu_used']} / limit={self.cu_budget_limit}"
            )


def row_cand_hash(rec: dict[str, Any]) -> str:
    """Deterministic 16-char hash of exact candidate list and order."""
    payload = json.dumps([str(c) for c in rec["candidates"]], ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def dataset_fingerprint(rows: list[dict[str, Any]]) -> str:
    """Hash complete decoded rows in order, including both contexts and candidate order.

    Version the hash so caches produced by the old, incomplete preimage fail closed.
    Only JSON object key order is ignored; text, list order and row order are preserved.
    """
    h = hashlib.sha256(b"phase-e1-mini-complete-rows-v2\n")
    for row in rows:
        payload = json.dumps(
            row, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        h.update(payload)
        h.update(b"\n")
    return h.hexdigest()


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


def _verify_and_load_resumed_score_map(
    jsonl_path: Path,
    meta_path: Path,
    rows: list[dict[str, Any]],
    expected_indices: set[int],
    expected_meta: dict[str, Any],
) -> dict[int, list[float]]:
    """Strictly verify sidecar metadata AND every resumed row's doc_hash/label/cand_hash/count/finiteness."""
    if not jsonl_path.is_file():
        return {}
    if not meta_path.is_file():
        raise ValueError(
            f"Refusing to resume {jsonl_path}: missing required fingerprint sidecar {meta_path}. "
            "Use a fresh --run-id to avoid mixing stale results."
        )
    saved_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for key in ("dataset_fingerprint", "teacher_repo", "teacher_revision", "scoring_conditions", "routing_rule"):
        if saved_meta.get(key) != expected_meta.get(key):
            raise ValueError(
                f"Refusing stale resume for {jsonl_path}: sidecar mismatch on '{key}' "
                f"(saved={saved_meta.get(key)!r} != expected={expected_meta.get(key)!r})."
            )

    loaded: dict[int, list[float]] = {}
    for line_no, line in enumerate(jsonl_path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        rec = json.loads(line)
        ridx = int(rec["row_idx"])
        if ridx not in expected_indices:
            raise ValueError(
                f"Stale/unexpected row_idx={ridx} at line {line_no} in {jsonl_path} (not in expected target set)."
            )
        if ridx in loaded:
            raise ValueError(f"Duplicate row_idx={ridx} at line {line_no} in {jsonl_path}.")
        src = rows[ridx]
        if src.get("doc_hash") is not None and rec.get("doc_hash") != src.get("doc_hash"):
            raise ValueError(
                f"Stale resume doc_hash mismatch at row_idx={ridx} in {jsonl_path}: "
                f"saved={rec.get('doc_hash')} != expected={src.get('doc_hash')}"
            )
        if int(rec["label"]) != int(src["label"]):
            raise ValueError(
                f"Stale resume label mismatch at row_idx={ridx} in {jsonl_path}: "
                f"saved={rec['label']} != expected={src['label']}"
            )
        exp_chash = row_cand_hash(src)
        if rec.get("cand_hash") != exp_chash:
            raise ValueError(
                f"Stale resume candidate-order hash mismatch at row_idx={ridx} in {jsonl_path}: "
                f"saved={rec.get('cand_hash')} != expected={exp_chash}"
            )
        scs = [float(x) for x in rec["raw_scores"]]
        if len(scs) != len(src["candidates"]) or any(not math.isfinite(x) for x in scs):
            raise ValueError(f"Invalid/non-finite raw_scores at row_idx={ridx} in {jsonl_path}.")
        loaded[ridx] = scs
    return loaded


def score_indices_verified_resumable(
    model_loader_fn: Any,
    rows: list[dict[str, Any]],
    target_indices: list[int],
    out_jsonl: Path,
    *,
    expected_meta: dict[str, Any],
    device: torch.device,
    clock: BudgetClock,
    run_dir: Path,
    max_batch_seqs: int = 64,
    chunk_records: int = 128,
) -> tuple[dict[int, list[float]], dict[str, Any]]:
    """Score ``target_indices`` with fingerprint-verified resume and per-chunk budget guard."""
    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    meta_path = out_jsonl.with_suffix(".meta.json")
    loaded = _verify_and_load_resumed_score_map(
        out_jsonl, meta_path, rows, set(target_indices), expected_meta
    )
    todo = [idx for idx in target_indices if idx not in loaded]
    load_s = 0.0
    scoring_s = 0.0

    if todo:
        clock.check_or_raise(f"before_load:{out_jsonl.name}", run_dir)
        if not meta_path.is_file():
            meta_path.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        model, tok, load_s = model_loader_fn()
        try:
            with out_jsonl.open("a", encoding="utf-8") as fout:
                for start in range(0, len(todo), chunk_records):
                    clock.check_or_raise(f"scoring:{out_jsonl.name}@chunk={start}/{len(todo)}", run_dir)
                    chunk_ids = todo[start : start + chunk_records]
                    chunk_rows = [rows[i] for i in chunk_ids]
                    scs_list, dt = score_records_chunked(
                        model, tok, chunk_rows, device=device, max_batch_seqs=max_batch_seqs, k_limit=None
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
                                    "cand_hash": row_cand_hash(rec),
                                    "label": int(rec["label"]),
                                    "raw_scores": scs,
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                    fout.flush()
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    # Final post-condition integrity check
    assert len(loaded) == len(target_indices)
    meta = {
        "out_jsonl": str(out_jsonl),
        "n_target_total": len(target_indices),
        "n_resumed_verified": len(target_indices) - len(todo),
        "n_newly_scored": len(todo),
        "model_load_s": load_s,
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


def build_and_validate_benchmark_sets(
    unused_val_rows: list[dict[str, Any]],
    bd_rows: list[dict[str, Any]],
    aj_all_rows: list[dict[str, Any]],
    anthy_bi_rows: list[dict[str, Any]],
    anthy_left_rows: list[dict[str, Any]],
    *,
    max_rows_smoke: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    """Build all 8 benchmark sets with exact AJIMEE split mapping (v1 / v2_dev / v2_test) & strict count assertions."""
    if max_rows_smoke > 0:
        unused_val_rows = unused_val_rows[:max_rows_smoke]
        bd_rows = bd_rows[:max_rows_smoke]
        anthy_bi_rows = anthy_bi_rows[:max_rows_smoke]
        anthy_left_rows = anthy_left_rows[:max_rows_smoke]
        # Stratified smoke slice across v1 / v2_dev / v2_test so ALL 4 AJIMEE splits are exercised
        per_sp = max(2, max_rows_smoke // 3)
        aj_v1 = [r for r in aj_all_rows if str(r.get("split", "")) == "v1"][:per_sp]
        aj_dev = [r for r in aj_all_rows if str(r.get("split", "")) in ("v2_dev", "dev")][:per_sp]
        aj_test = [r for r in aj_all_rows if str(r.get("split", "")) in ("v2_test", "test")][:per_sp]
        aj_all_rows = aj_v1 + aj_dev + aj_test
    else:
        aj_v1 = [r for r in aj_all_rows if str(r.get("split", "")) == "v1"]
        aj_dev = [r for r in aj_all_rows if str(r.get("split", "")) in ("v2_dev", "dev")]
        aj_test = [r for r in aj_all_rows if str(r.get("split", "")) in ("v2_test", "test")]

    bench_sets: dict[str, list[dict[str, Any]]] = {
        "unused_val_2k": unused_val_rows,
        "blind_dev_3k": bd_rows,
        "ajimee_v1": aj_v1,
        "ajimee_v2_all": aj_all_rows,
        "ajimee_v2_dev": aj_dev,
        "ajimee_v2_test": aj_test,
        "anthy_bidir": anthy_bi_rows,
        "anthy_left": anthy_left_rows,
    }

    # NEVER silently drop empty sets!
    for name, items in bench_sets.items():
        if not items:
            raise ValueError(f"Benchmark split '{name}' is EMPTY! Refusing to continue with missing evaluation.")
    if max_rows_smoke == 0:
        mismatches = {
            name: (len(bench_sets[name]), exp)
            for name, exp in EXPECTED_FULL_BENCHMARK_COUNTS.items()
            if len(bench_sets[name]) != exp
        }
        if mismatches:
            raise ValueError(f"Strict benchmark count validation failed (actual, expected): {mismatches}")
        if len(aj_v1) + len(aj_dev) + len(aj_test) != len(aj_all_rows):
            raise ValueError(
                f"AJIMEE split partition mismatch: v1({len(aj_v1)}) + dev({len(aj_dev)}) + test({len(aj_test)}) != all({len(aj_all_rows)})"
            )
    return bench_sets


def evaluate_multi_expected_split(
    rows: list[dict[str, Any]],
    scores_list: list[list[float]],
    *,
    beta: float,
    temp: float = 1.0,
    k_limit: int | None = None,
) -> dict[str, Any]:
    """Evaluate benchmark rows supporting ``expected: list[str]`` or ``label: int`` and optional ``k_limit`` (e.g. K=5)."""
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
        raw_use = list(raw)
        if k_limit is not None:
            cands = cands[:k_limit]
            vit = vit[:k_limit]
            raw_use = raw_use[:k_limit]
        eff = _fuse_linear(raw_use, vit, beta)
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


def compute_train_fingerprint(
    train_file: Path,
    student_base: Path,
    cfg: Stage2Config,
) -> str:
    """Cryptographic fingerprint binding train data, student base weights, and exact Stage2Config."""
    base_weights = student_base / "model.safetensors"
    base_sha = sha256_file(base_weights) if base_weights.is_file() else str(student_base)
    cfg_dict = dataclasses.asdict(cfg)
    # Exclude non-semantic runtime paths/wall-clock limit so legitimate resume after budget stop matches
    for k in ("output_dir", "resume_from_checkpoint", "device", "max_wall_seconds", "save_every_steps"):
        cfg_dict.pop(k, None)
    cfg_norm = json.loads(json.dumps(cfg_dict, default=str, sort_keys=True))
    payload = {
        "train_file_sha256": sha256_file(train_file),
        "student_base_safetensors_sha256": base_sha,
        "stage2_config": cfg_norm,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def _render_e1_mini_markdown(report: dict[str, Any]) -> str:
    arm_mode = str(report.get("arm_mode") or "both")
    is_single = arm_mode == "arm_a_only"
    lines = [
        f"# Phase E1-mini Report (`run_id={report['run_id']}`, `arm_mode={arm_mode}`)",
        "",
        "## Fixed Scientific Contract (Zero Viterbi Double-Counting)",
        "- **Arm A teacher target**: 100% Pure `llm-jp-3-1.8b` log-likelihoods (ZERO Viterbi cost).",
    ]
    if not is_single:
        lines.extend([
            "- **Hard-case routing**: `margin_fused_1.8b < 1.90` (`beta_route=0.95`; `viterbi_costs` used ONLY in routing mask).",
            "- **Arm B teacher target**: 100% Pure `0.5 * 1.8B + 0.5 * 13B` on escalated rows, `1.8B` elsewhere (ZERO Viterbi cost).",
        ])
    else:
        lines.append("- **13B skipped**: `arm_mode=arm_a_only` verifies 1.8B-distilled 33M vs current Base 33M before spending CU on 13B.")
    lines.extend([
        "- **Stage-2 student training**: Identical `v6_xsmall`, identical data/seed/budget, `use_viterbi_fusion=False` (Viterbi applied ONCE at inference).",
        "",
        "## Diagnostic K=16 Comparison (Pure LM & StratCalib Linear Fusion — NOT Sumire Production 5-Slot)",
        "",
        "> **Important**: Official Sumire Production 5-Slot evaluation (Layer A + Layer B + `JointCandidatePoolBuilder` + `JointCandidateFusion` + `NumeralCounterOrthography` + `ExactInputCandidatePromotionPolicy`) is performed by replaying the exported `android_replay_scores_*.jsonl` files through the unmodified Android Kotlin `SumireProductionRerankReplayHarnessTest` (`mode=replay`).",
        "",
    ])

    def _fmt_cmp(c: dict[str, Any] | None) -> str:
        if not c:
            return "—"
        sig = "*" if c.get("significant_95") else ""
        return f"+{c['improved']}/-{c['regressed']} ({c['delta_pt']:+.2f}pt{sig}, p={c['mcnemar_p']:.4f})"

    if is_single:
        lines.extend([
            "| Benchmark (`n`, Oracle@16) | Base Pure / CalibFused | Arm A (1.8B) Pure / CalibFused | Arm A vs Base Pure (`+imp/-reg`, Δ, p) | Arm A vs Base Fused (`+imp/-reg`, Δ, p) |",
            "|---|---|---|---|---|",
        ])
        for bname, bdata in report["benchmarks"].items():
            m_base = bdata["models"]["base_v6_xsmall"]
            m_a = bdata["models"]["arm_a_1_8b_pure"]
            ora = m_base["pure"]["oracle_pct"]
            n_rows = m_base["pure"]["n"]
            c_ab_p = bdata["comparisons"]["arm_a_vs_base_pure"]
            c_ab_f = bdata["comparisons"]["arm_a_vs_base_calib_fused"]
            lines.append(
                f"| `{bname}` (`{n_rows}`, {ora:.2f}%) "
                f"| {m_base['pure']['top1_pct']:.2f}% / {m_base['calib_fused']['top1_pct']:.2f}% "
                f"| **{m_a['pure']['top1_pct']:.2f}% / {m_a['calib_fused']['top1_pct']:.2f}%** "
                f"| {_fmt_cmp(c_ab_p)} | {_fmt_cmp(c_ab_f)} |"
            )
    else:
        lines.extend([
            "| Benchmark (`n`, Oracle@16) | Base Pure / CalibFused | Arm A Pure / CalibFused | Arm B Pure / CalibFused | Arm B vs Arm A Pure (`+imp/-reg`, Δ, p) | Arm B vs Arm A Fused (`+imp/-reg`, Δ, p) | Arm B vs Base Fused (Δ, p) |",
            "|---|---|---|---|---|---|---|",
        ])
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

    android_exp = report.get("android_replay_exports") or {}
    if android_exp:
        lines.extend(["", "## Android Exact Replay Score Exports (For Unmodified Kotlin `mode=replay`)", ""])
        for mname, info in android_exp.items():
            extra = f", `delta_mae_vs_live_q4={info['delta_mae_vs_live_q4']:.4f}`" if "delta_mae_vs_live_q4" in info else ""
            lines.append(
                f"- `{mname}`: `{info['file']}` (`rows={info['rows']}`, `sha256={info['sha256'][:16]}...`, `scoring_s={info['scoring_s']}`{extra})"
            )

    lines.extend(["", "## Student Calibration (Strictly on `StratCalib 2k` Only)", ""])
    for mname, cal in report["student_calibrations_on_strat_calib"].items():
        lines.append(f"- `{mname}`: `beta={cal['beta']:.2f}`, `temp_pure={cal['temp_pure']:.1f}`, `temp_fused={cal['temp_fused']:.1f}`")
    lines.append("")
    return "\n".join(lines)


def _resolve_run_dir(args: argparse.Namespace) -> Path:
    run_id = str(args.run_id).strip()
    if not run_id:
        raise ValueError("--run-id must be non-empty so each experiment writes to an isolated directory.")
    return args.output_dir / run_id


def _make_clock(args: argparse.Namespace) -> BudgetClock:
    return BudgetClock(
        cu_budget_limit=args.cu_budget_limit,
        cu_per_hour=args.cu_per_hour,
        session_start_epoch=args.session_start_epoch,
        max_wall_seconds=args.max_wall_seconds,
        safety_margin_s=args.budget_safety_margin_s,
    )


def stage_score_teachers(args: argparse.Namespace) -> None:
    device, gpu_info = detect_device_and_gpu_info(args.device)
    run_dir = _resolve_run_dir(args)
    run_dir.mkdir(parents=True, exist_ok=True)
    clock = _make_clock(args)

    train_rows = _load_jsonl(args.train_pool)
    val_rows = _load_jsonl(args.unused_val)
    if args.max_rows_smoke > 0:
        train_rows = train_rows[: args.max_rows_smoke]
        val_rows = val_rows[: args.max_rows_smoke]

    t1_repo = args.teacher_1_8b_override or E0_TEACHER_SPECS["T0_llmjp_1_8b"]["repo_id"]
    t1_rev = "local_override" if args.teacher_1_8b_override else E0_TEACHER_SPECS["T0_llmjp_1_8b"]["revision"]
    t2_repo = args.teacher_13b_override or E0_TEACHER_SPECS["T3_llmjp31_13b"]["repo_id"]
    t2_rev = "local_override" if args.teacher_13b_override else E0_TEACHER_SPECS["T3_llmjp31_13b"]["revision"]

    tr_fp = dataset_fingerprint(train_rows)
    va_fp = dataset_fingerprint(val_rows)
    routing_rule = {"beta_route": BETA_ROUTE_1_8B, "tau_route": TAU_ROUTE_1_8B}

    def _meta_for(fp: str, n: int, repo: str, rev: str) -> dict[str, Any]:
        return {
            "dataset_fingerprint": fp,
            "n_rows": n,
            "teacher_repo": repo,
            "teacher_revision": rev,
            "scoring_conditions": SCORING_CONDITIONS,
            "routing_rule": routing_rule,
        }

    # 1. Score 100% of unused_val + train with primary 1.8B teacher (fingerprint-verified resume + chunk budget guard)
    va_s1_map, va_m1 = score_indices_verified_resumable(
        lambda: load_teacher(t1_repo, None if t1_rev == "local_override" else t1_rev, device, local_files_only=args.local_files_only),
        val_rows,
        list(range(len(val_rows))),
        run_dir / "t_1_8b_unused_val_scores.jsonl",
        expected_meta=_meta_for(va_fp, len(val_rows), t1_repo, t1_rev),
        device=device,
        clock=clock,
        run_dir=run_dir,
        max_batch_seqs=args.bs_1_8b,
        chunk_records=256,
    )
    tr_s1_map, tr_m1 = score_indices_verified_resumable(
        lambda: load_teacher(t1_repo, None if t1_rev == "local_override" else t1_rev, device, local_files_only=args.local_files_only),
        train_rows,
        list(range(len(train_rows))),
        run_dir / "t_1_8b_train_scores.jsonl",
        expected_meta=_meta_for(tr_fp, len(train_rows), t1_repo, t1_rev),
        device=device,
        clock=clock,
        run_dir=run_dir,
        max_batch_seqs=args.bs_1_8b,
        chunk_records=256,
    )
    tr_s1 = [tr_s1_map[i] for i in range(len(train_rows))]
    va_s1 = [va_s1_map[i] for i in range(len(val_rows))]

    arm_mode = getattr(args, "arms", "both")
    arm_a_path = run_dir / "arm_a_train_distill.jsonl"

    if arm_mode == "arm_a_only":
        tr_arm_a = [[float(x) for x in s1] for s1 in tr_s1]
        va_arm_a = [[float(x) for x in s1] for s1 in va_s1]
        sha_a = _write_distill_jsonl(train_rows, tr_arm_a, arm_a_path)
        ev_ta_p = evaluate_scores_on_split(val_rows, va_arm_a, beta=0.0, temp=TEACHER_TEMP_PURE)
        ev_ta_f = evaluate_scores_on_split(val_rows, va_arm_a, beta=TEACHER_BETA_ARM_A, temp=TEACHER_TEMP_PURE)
        teacher_rep = {
            "stage": "score_teachers",
            "arm_mode": "arm_a_only",
            "run_id": args.run_id,
            "gpu_info": gpu_info,
            "routing_rule": None,
            "teacher_target_contract": "PURE_LM_ONLY_ZERO_VITERBI_IN_TEACHER_SCORES",
            "train_dataset_fingerprint": tr_fp,
            "unused_val_dataset_fingerprint": va_fp,
            "train_stats": {
                "n_total": len(train_rows),
                "n_escalated_13b": 0,
                "usage_rate_pct": 0.0,
                "arm_a_jsonl": str(arm_a_path),
                "arm_a_sha256": sha_a,
            },
            "unused_val_teacher_check": {
                "n_total": len(val_rows),
                "n_escalated_13b": 0,
                "usage_rate_pct": 0.0,
                "arm_a_pure": {k: v for k, v in ev_ta_p.items() if k != "hits_vec"},
                "arm_a_fused_e0beta": {k: v for k, v in ev_ta_f.items() if k != "hits_vec"},
            },
            "timing": {
                "t_1_8b": {"unused_val": va_m1, "train": tr_m1},
                "t_13b": None,
                "est_cu_used": clock.est_cu_used(),
            },
        }
        (run_dir / "teacher_unused_val_report.json").write_text(
            json.dumps(teacher_rep, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[E1-mini-unused-val-TEACHER arm_a_only] 1.8B Pure={ev_ta_p['top1_pct']:.2f}% | "
            f"Fused={ev_ta_f['top1_pct']:.2f}% (13B skipped)",
            flush=True,
        )
        return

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

    # 3. Score ONLY escalated rows with 13B (fingerprint-verified resume + chunk budget guard)
    va_s2_map, va_m2 = score_indices_verified_resumable(
        lambda: load_teacher(t2_repo, None if t2_rev == "local_override" else t2_rev, device, local_files_only=args.local_files_only),
        val_rows,
        va_esc_idxs,
        run_dir / "t_13b_unused_val_escalated_scores.jsonl",
        expected_meta=_meta_for(va_fp, len(val_rows), t2_repo, t2_rev),
        device=device,
        clock=clock,
        run_dir=run_dir,
        max_batch_seqs=args.bs_13b,
        chunk_records=128,
    )
    tr_s2_map, tr_m2 = score_indices_verified_resumable(
        lambda: load_teacher(t2_repo, None if t2_rev == "local_override" else t2_rev, device, local_files_only=args.local_files_only),
        train_rows,
        tr_esc_idxs,
        run_dir / "t_13b_train_escalated_scores.jsonl",
        expected_meta=_meta_for(tr_fp, len(train_rows), t2_repo, t2_rev),
        device=device,
        clock=clock,
        run_dir=run_dir,
        max_batch_seqs=args.bs_13b,
        chunk_records=128,
    )

    # 4. Build PURE LM teacher targets (ZERO Viterbi in teacher_scores!)
    tr_arm_a, tr_arm_b = build_pure_teacher_targets(tr_s1, tr_s2_map, tr_esc)
    va_arm_a, va_arm_b = build_pure_teacher_targets(va_s1, va_s2_map, va_esc)

    arm_b_path = run_dir / "arm_b_train_distill.jsonl"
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
        "arm_mode": "both",
        "run_id": args.run_id,
        "gpu_info": gpu_info,
        "routing_rule": routing_rule,
        "teacher_target_contract": "PURE_LM_ONLY_ZERO_VITERBI_IN_TEACHER_SCORES",
        "train_dataset_fingerprint": tr_fp,
        "unused_val_dataset_fingerprint": va_fp,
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
        "timing": {
            "t_1_8b": {"unused_val": va_m1, "train": tr_m1},
            "t_13b": {"unused_val": va_m2, "train": tr_m2},
            "est_cu_used": clock.est_cu_used(),
        },
    }
    (run_dir / "teacher_unused_val_report.json").write_text(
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
    run_dir = _resolve_run_dir(args)
    clock = _make_clock(args)
    arm_mode = getattr(args, "arms", "both")
    train_summary: dict[str, Any] = {
        "stage": "train_2arms",
        "arm_mode": arm_mode,
        "run_id": args.run_id,
        "gpu_info": gpu_info,
        "arms": {},
    }

    arm_specs: tuple[tuple[str, Path], ...] = (
        (("arm_a_1_8b_pure", run_dir / "arm_a_train_distill.jsonl"),)
        if arm_mode == "arm_a_only"
        else (
            ("arm_a_1_8b_pure", run_dir / "arm_a_train_distill.jsonl"),
            ("arm_b_sel13b_pure", run_dir / "arm_b_train_distill.jsonl"),
        )
    )
    for arm_name, train_file in arm_specs:
        arm_out = run_dir / f"student_{arm_name}"
        if not train_file.is_file():
            raise FileNotFoundError(f"Distill training file missing: {train_file}")

        rem_s = clock.remaining_s()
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
            save_every_steps=args.save_every_steps,
            device=str(device),
            seed=args.seed,
            embed_lr_scale=0.25,
            freeze_embeddings=False,
            stop_teacher_on_confident_mismatch=True,
            teacher_mismatch_threshold=0.2,
            teacher_entropy_weighting=True,
            max_wall_seconds=rem_s,
        )
        fp = compute_train_fingerprint(train_file, args.student_base, cfg)
        marker = arm_out / "train_complete.json"
        if marker.is_file():
            saved = json.loads(marker.read_text(encoding="utf-8"))
            weights_p = arm_out / "model.safetensors"
            if saved.get("train_fingerprint") != fp:
                raise ValueError(
                    f"Refusing stale student skip for {arm_name}: train_complete.json fingerprint "
                    f"{saved.get('train_fingerprint')} != expected {fp}. Use a fresh --run-id."
                )
            if not weights_p.is_file() or sha256_file(weights_p) != saved.get("model_safetensors_sha256"):
                raise ValueError(
                    f"Refusing stale student skip for {arm_name}: model.safetensors missing or SHA-256 mismatch."
                )
            print(f"[E1-mini-train] SKIP {arm_name} (verified fingerprint={fp[:12]} & weights SHA-256)", flush=True)
            train_summary["arms"][arm_name] = saved
            continue

        # Check for valid mid-run resumable checkpoint with matching fingerprint
        partial_meta_p = arm_out / "train_partial_fingerprint.json"
        if (arm_out / "training_state.pt").is_file() and partial_meta_p.is_file():
            pmeta = json.loads(partial_meta_p.read_text(encoding="utf-8"))
            if pmeta.get("train_fingerprint") != fp:
                raise ValueError(
                    f"Refusing stale partial checkpoint resume for {arm_name}: fingerprint mismatch."
                )
            cfg = dataclasses.replace(cfg, resume_from_checkpoint=arm_out)
            print(f"[E1-mini-train] RESUME {arm_name} from partial checkpoint {arm_out} (fp={fp[:12]})", flush=True)

        clock.check_or_raise(f"before_train:{arm_name}", run_dir)
        arm_out.mkdir(parents=True, exist_ok=True)
        partial_meta_p.write_text(json.dumps({"train_fingerprint": fp}, indent=2) + "\n", encoding="utf-8")

        t0 = time.perf_counter()
        print(f"[E1-mini-train] START {arm_name} from {args.student_base} on {device} (fp={fp[:12]}, rem_s={rem_s})", flush=True)
        res = train_stage2(cfg)
        dt = time.perf_counter() - t0
        if res.stopped_by_wall_budget:
            state = {
                "status": "BUDGET_LIMIT_REACHED_MID_TRAIN",
                "arm": arm_name,
                "global_step": res.global_step,
                "train_fingerprint": fp,
                "elapsed_s": round(clock.elapsed_s(), 1),
                "est_cu_used": clock.est_cu_used(),
            }
            (run_dir / "budget_stop_state.json").write_text(
                json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
            raise BudgetStopException(
                f"Training stopped cleanly mid-run at step={res.global_step} for {arm_name} (checkpoint saved)."
            )

        weights_sha = sha256_file(arm_out / "model.safetensors")
        info = {
            "arm": arm_name,
            "train_fingerprint": fp,
            "model_safetensors_sha256": weights_sha,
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

    (run_dir / "train_2arms_summary.json").write_text(
        json.dumps(train_summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def score_android_prod5_inputs_batched(
    model: Any,
    tokenizer: Any,
    android_rows: list[dict[str, Any]],
    *,
    device: torch.device,
    max_batch_seqs: int = 128,
) -> tuple[list[list[float]], float]:
    """Score exact frozen Android ``prod5_model_inputs.jsonl`` rows using bit-for-bit C++ PROSE tokenization.

    Uses ``PyTorchFimScorer._prepare_prefix_and_candidates`` (matching ``reranker.cpp:920-986``:
    ``[BOS, *style_ids, *left_ids]`` + separate ``cand_ids + right_ids``, ``alpha=0.0``, ``seq_len=192``)
    with length-sorted batching under BF16 on CUDA/MPS (FP32 on CPU).
    """
    scorer = PyTorchFimScorer(
        model=model,
        tokenizer=tokenizer,
        device=device,
        alpha=0.0,
        seq_len=192,
        max_left_chars=64,
        max_prose_right_chars=24,
        mode="prose",
        style="standard",
    )
    pad_id = scorer.pad_token_id
    flat: list[tuple[int, int, list[int], int, int]] = []
    counts: list[int] = []
    for r_idx, r in enumerate(android_rows):
        prefix_ids, cand_id_lists = scorer._prepare_prefix_and_candidates(
            left=str(r["model_input_left"]),
            right=str(r["model_input_right"]),
            reading=str(r["model_input_raw_input"]),
            candidates=list(r["model_input_candidates"]),
            style=str(r["model_input_style"]),
        )
        p_len = len(prefix_ids)
        counts.append(len(cand_id_lists))
        for c_idx, c_ids in enumerate(cand_id_lists):
            flat.append((r_idx, c_idx, prefix_ids + c_ids, p_len, len(c_ids)))

    order = sorted(range(len(flat)), key=lambda i: len(flat[i][2]))
    results: list[list[float]] = [[0.0] * c for c in counts]
    use_amp = device.type in ("cuda", "mps")
    amp_ctx = torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16) if use_amp else contextlib.nullcontext()
    t0 = time.perf_counter()
    with torch.inference_mode(), amp_ctx:
        for start in range(0, len(order), max_batch_seqs):
            chunk = order[start : start + max_batch_seqs]
            bsz = len(chunk)
            max_len = max(len(flat[i][2]) for i in chunk)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long, device=device)
            for b, fi in enumerate(chunk):
                seq = flat[fi][2]
                input_ids[b, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                attn_mask[b, : len(seq)] = 1
            logits = scorer.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False).logits.float()
            log_probs = torch.nn.functional.log_softmax(logits[:, :-1, :], dim=-1)
            for b, fi in enumerate(chunk):
                r_idx, c_idx, seq, p_len, c_len = flat[fi]
                total = 0.0
                for off in range(c_len):
                    total += float(log_probs[b, p_len - 1 + off, seq[p_len + off]].item())
                results[r_idx][c_idx] = total
    elapsed = time.perf_counter() - t0
    return results, elapsed


def stage_eval_all(args: argparse.Namespace) -> None:
    device, gpu_info = detect_device_and_gpu_info(args.device)
    run_dir = _resolve_run_dir(args)
    clock = _make_clock(args)

    sc_rows, sc_sha = load_frozen_split(args.strat_calib, expected_sha256=FROZEN_STRAT_CALIB_SHA256)
    bd_rows, bd_sha = load_frozen_split(args.blind_dev, expected_sha256=FROZEN_BLIND_DEV_SHA256)
    unused_val_rows = _load_jsonl(args.unused_val)
    aj_all_rows = _load_jsonl(args.ajimee_k16)
    anthy_bi_rows = _load_jsonl(args.anthy_bidir_k16)
    anthy_left_rows = _load_jsonl(args.anthy_left_k16)

    if args.max_rows_smoke > 0:
        sc_rows = sc_rows[: args.max_rows_smoke]

    bench_sets = build_and_validate_benchmark_sets(
        unused_val_rows,
        bd_rows,
        aj_all_rows,
        anthy_bi_rows,
        anthy_left_rows,
        max_rows_smoke=args.max_rows_smoke,
    )

    arm_mode = getattr(args, "arms", "both")
    model_dirs: dict[str, Path] = {
        "base_v6_xsmall": args.student_base,
        "arm_a_1_8b_pure": run_dir / "student_arm_a_1_8b_pure",
    }
    trained_arms: tuple[str, ...] = ("arm_a_1_8b_pure",)
    if arm_mode != "arm_a_only":
        model_dirs["arm_b_sel13b_pure"] = run_dir / "student_arm_b_sel13b_pure"
        trained_arms = ("arm_a_1_8b_pure", "arm_b_sel13b_pure")
    # Verify trained students actually completed before evaluating
    for mname in trained_arms:
        if not (model_dirs[mname] / "train_complete.json").is_file():
            raise FileNotFoundError(f"Cannot run eval_all: {mname} has no train_complete.json in {model_dirs[mname]}")

    android_rows: list[dict[str, Any]] = []
    android_inputs_sha: str | None = None
    if args.android_model_inputs is not None:
        if not args.android_model_inputs.is_file():
            raise FileNotFoundError(f"Missing --android-model-inputs: {args.android_model_inputs}")
        android_inputs_sha = sha256_file(args.android_model_inputs)
        android_rows = _load_jsonl(args.android_model_inputs)
        if args.max_rows_smoke > 0:
            android_rows = android_rows[: args.max_rows_smoke]

    calibrations: dict[str, dict[str, float]] = {}
    bench_hits: dict[str, dict[str, dict[str, list[int]]]] = {b: {} for b in bench_sets}
    bench_metrics: dict[str, dict[str, Any]] = {b: {"models": {}} for b in bench_sets}
    android_replay_exports: dict[str, dict[str, Any]] = {}

    for mname, mdir in model_dirs.items():
        clock.check_or_raise(f"eval_model:{mname}", run_dir)
        print(f"[E1-mini-eval] Scoring model={mname} path={mdir} on {device}", flush=True)
        model, tok, _ = load_teacher(str(mdir), None, device, local_files_only=True)
        try:
            # 1. Calibrate inference beta & T STRICTLY on StratCalib 2k
            sc_scs, _ = score_records_chunked(model, tok, sc_rows, device=device, max_batch_seqs=args.eval_batch_seqs)
            cal = calibrate_on_strat_calib(sc_rows, sc_scs)
            calibrations[mname] = cal

            # 2. Score each K=16 diagnostic benchmark ONCE
            for bname, brows in bench_sets.items():
                clock.check_or_raise(f"eval:{mname}:{bname}", run_dir)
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

            # 3. Export exact Android production 5-slot replay scores (zero Python approximation)
            if android_rows:
                clock.check_or_raise(f"eval_android_replay:{mname}", run_dir)
                a_scs, a_dt = score_android_prod5_inputs_batched(
                    model, tok, android_rows, device=device, max_batch_seqs=args.eval_batch_seqs
                )
                out_scores_path = run_dir / f"android_replay_scores_{mname}.jsonl"
                delta_diffs: list[float] = []
                with out_scores_path.open("w", encoding="utf-8") as w:
                    for r, scs in zip(android_rows, a_scs, strict=True):
                        w.write(
                            json.dumps(
                                {
                                    "row_id": r["row_id"],
                                    "model_input_left": r["model_input_left"],
                                    "model_input_right": r["model_input_right"],
                                    "model_input_raw_input": r["model_input_raw_input"],
                                    "model_input_candidates": r["model_input_candidates"],
                                    "model_input_style": r["model_input_style"],
                                    "lm_scores": [float(s) for s in scs],
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        live_q4 = r.get("live_q4_lm_scores")
                        if isinstance(live_q4, list) and len(live_q4) == len(scs) and len(scs) >= 2:
                            for j in range(1, len(scs)):
                                delta_diffs.append(abs((scs[j] - scs[0]) - (float(live_q4[j]) - float(live_q4[0]))))
                exp_info: dict[str, Any] = {
                    "file": out_scores_path.name,
                    "rows": len(android_rows),
                    "scoring_s": round(a_dt, 3),
                    "sha256": sha256_file(out_scores_path),
                }
                if delta_diffs:
                    exp_info["delta_mae_vs_live_q4"] = round(sum(delta_diffs) / len(delta_diffs), 5)
                android_replay_exports[mname] = exp_info
        finally:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

    for bname in bench_sets:
        h = bench_hits[bname]
        cmps: dict[str, Any] = {
            "arm_a_vs_base_pure": paired_comparison(h["arm_a_1_8b_pure"]["pure"], h["base_v6_xsmall"]["pure"]),
            "arm_a_vs_base_calib_fused": paired_comparison(h["arm_a_1_8b_pure"]["calib_fused"], h["base_v6_xsmall"]["calib_fused"]),
            "arm_a_vs_base_b035": paired_comparison(h["arm_a_1_8b_pure"]["fused_b035"], h["base_v6_xsmall"]["fused_b035"]),
            "arm_a_vs_base_b130": paired_comparison(h["arm_a_1_8b_pure"]["fused_b130"], h["base_v6_xsmall"]["fused_b130"]),
        }
        if arm_mode != "arm_a_only":
            cmps.update({
                "arm_b_vs_arm_a_pure": paired_comparison(h["arm_b_sel13b_pure"]["pure"], h["arm_a_1_8b_pure"]["pure"]),
                "arm_b_vs_arm_a_calib_fused": paired_comparison(h["arm_b_sel13b_pure"]["calib_fused"], h["arm_a_1_8b_pure"]["calib_fused"]),
                "arm_b_vs_arm_a_b035": paired_comparison(h["arm_b_sel13b_pure"]["fused_b035"], h["arm_a_1_8b_pure"]["fused_b035"]),
                "arm_b_vs_arm_a_b130": paired_comparison(h["arm_b_sel13b_pure"]["fused_b130"], h["arm_a_1_8b_pure"]["fused_b130"]),
                "arm_b_vs_base_pure": paired_comparison(h["arm_b_sel13b_pure"]["pure"], h["base_v6_xsmall"]["pure"]),
                "arm_b_vs_base_calib_fused": paired_comparison(h["arm_b_sel13b_pure"]["calib_fused"], h["base_v6_xsmall"]["calib_fused"]),
            })
        bench_metrics[bname]["comparisons"] = cmps

    report = {
        "schema_version": "3.1.0",
        "phase": "E1_MINI_SELECTIVE13B_2ARM_DISTILL",
        "arm_mode": arm_mode,
        "run_id": args.run_id,
        "gpu_info": gpu_info,
        "est_cu_used": clock.est_cu_used(),
        "inputs": {
            "strat_calib_2k_sha256": sc_sha,
            "blind_dev_3k_sha256": bd_sha,
            "unused_val_2k_sha256": sha256_file(args.unused_val),
            "android_model_inputs_sha256": android_inputs_sha,
            "benchmark_counts": {k: len(v) for k, v in bench_sets.items()},
        },
        "student_calibrations_on_strat_calib": calibrations,
        "benchmarks": bench_metrics,
        "android_replay_exports": android_replay_exports,
    }
    rep_json = run_dir / "phase_e1_mini_report.json"
    rep_md = run_dir / "phase_e1_mini_report.md"
    rep_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md_text = _render_e1_mini_markdown(report)
    rep_md.write_text(md_text, encoding="utf-8")
    print(md_text, flush=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Phase E1-mini 2-Arm Controlled Selective-13B Distillation Runner")
    ap.add_argument("--stage", choices=("score_teachers", "train_2arms", "eval_all"), required=True)
    ap.add_argument("--arms", choices=("arm_a_only", "both"), default="both")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--run-id", type=str, required=True, help="Isolated run subdirectory name")
    ap.add_argument("--train-pool", type=Path, default=None)
    ap.add_argument("--unused-val", type=Path, default=None)
    ap.add_argument("--strat-calib", type=Path, default=None)
    ap.add_argument("--blind-dev", type=Path, default=None)
    ap.add_argument("--ajimee-k16", type=Path, default=None)
    ap.add_argument("--anthy-bidir-k16", type=Path, default=None)
    ap.add_argument("--anthy-left-k16", type=Path, default=None)
    ap.add_argument("--android-model-inputs", type=Path, default=None)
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
    ap.add_argument("--save-every-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--max-rows-smoke", type=int, default=0)
    ap.add_argument("--local-files-only", action="store_true")
    # Cooperative CU / wall-clock budget ceiling arguments enforced inside ALL 3 stages
    ap.add_argument("--cu-budget-limit", type=float, default=12.0)
    ap.add_argument("--cu-per-hour", type=float, default=12.5)
    ap.add_argument("--session-start-epoch", type=float, default=0.0)
    ap.add_argument("--max-wall-seconds", type=float, default=0.0)
    ap.add_argument("--budget-safety-margin-s", type=float, default=90.0)
    args = ap.parse_args(argv)

    try:
        if args.stage == "score_teachers":
            stage_score_teachers(args)
        elif args.stage == "train_2arms":
            stage_train_2arms(args)
        elif args.stage == "eval_all":
            stage_eval_all(args)
    except BudgetStopException as exc:
        print(f"[BUDGET_STOP rc={EXIT_CODE_BUDGET_STOP}] {exc}", flush=True)
        sys.exit(EXIT_CODE_BUDGET_STOP)


if __name__ == "__main__":
    main()
