"""Strict Quality & Release Gates for Nazuna Semantic-K16 (Design v4.2).

Enforces non-negotiable pass/fail gates across EVERY stage (hardened Round #4):
  1. Stage 1.5 Dev Val Gate (K=16 & K=5 Fused + Pure vs Base V6; halts BEFORE Stage 2).
  2. Stage 3 WiSE-FT Selection Gate (ZERO fallback; K=16 & K=5 Fused + Pure + ALL slices).
  3. Stage 4a Independent Holdout Gate (K=16 & K=5 Fused + Pure + ALL slices vs Base V6).
  4. Stage 4b Official Benchmark Gate (AJIMEE v1, AJIMEE v2 ALL/dev/test, Anthy Bidirectional
     & Left-Only at BOTH K=16 AND K=5 — requires real ``reading_to_nbest_k16.jsonl``, parses
     nested ``hypothesis.viterbi_cost`` / ``dict_cost`` accurately, checks BOTH fused & pure).
  5. Stage 4c GGUF Post-Quantization Verification Gate (verifies BOTH Q8_0 and Q4_K_M artifacts,
     tokenizer parity via ``verify_gguf``, and C++ ``ime_reranker_cli`` accuracy parity vs HF
     when CLI binary is present; marks unverified GGUF accuracy as blocking production release).
  6. Stage 4d Pixel Hardware Speed & Memory Gate (strict JSON parser rejecting NaN/Infinity/bool,
     mandatory non-null GGUF SHA-256 match, K=5/K=16 p95 latency & peak RSS ceilings).
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from python.eval.validation import _CLI as DEFAULT_CPP_CLI
from python.eval.validation import Row, gguf_scorer, load_rows, paired_metrics, top1
from python.tokenizer.train_tokenizer import load_tokenizer
from python.train.modeling import load_or_init_model
from python.train.train_stage2 import Stage2Config, validation_hits_batched
from python.utils.device import get_default_dtype, select_device

EXPECTED_OFFICIAL_COUNTS: dict[str, int] = {
    "ajimee_v1": 200,
    "ajimee_v2_all": 628,
    "ajimee_v2_dev": 298,
    "ajimee_v2_test": 130,
    "anthy_bidir": 1747,
    "anthy_left": 1747,
}

PIXEL_BUDGETS_BY_TIER: dict[str, dict[str, float]] = {
    "xsmall": {
        "max_k5_p95_ms": 40.0,
        "max_k16_p95_ms": 120.0,
        "max_peak_rss_mb": 120.0,
    },
    "small": {
        "max_k5_p95_ms": 80.0,
        "max_k16_p95_ms": 220.0,
        "max_peak_rss_mb": 220.0,
    },
}


def _clear_accelerator_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    elif device.type == "mps":
        torch.mps.empty_cache()


def slice_rows_to_k(rows: Sequence[Row], k: int) -> list[Row]:
    """Return a copy of ``rows`` truncated to top-``k`` candidates (setting gold_idx=-1 if dropped)."""
    out: list[Row] = []
    for r in rows:
        lim = min(len(r.candidates), k)
        new_cands = list(r.candidates[:lim])
        new_costs = list(r.costs[:lim])
        new_gold_idx = r.gold_idx if (0 <= r.gold_idx < lim) else -1
        out.append(
            replace(
                r,
                candidates=new_cands,
                costs=new_costs,
                gold_idx=new_gold_idx,
            )
        )
    return out


def summarize_paired_slices(
    rows: Sequence[Row],
    slices: Sequence[tuple[str, int, int]],
    cand_fused: Sequence[bool],
    cand_pure: Sequence[bool],
    base_fused: Sequence[bool],
    base_pure: Sequence[bool],
) -> dict[str, Any]:
    """Compute overall + per-slice paired metrics (strict Top-1, W/L/Net/Harm)."""
    gm_f = paired_metrics(list(rows), list(cand_fused), list(base_fused))
    gm_p = paired_metrics(list(rows), list(cand_pure), list(base_pure))
    base_f_acc = sum(base_fused) / max(1, len(rows))
    base_p_acc = sum(base_pure) / max(1, len(rows))

    slice_rep: dict[str, dict[str, Any]] = {}
    all_slices_w_ge_l = True
    regressing_slices: list[str] = []
    for sname, s0, s1 in slices:
        if s1 <= s0:
            continue
        sf = paired_metrics(list(rows[s0:s1]), list(cand_fused[s0:s1]), list(base_fused[s0:s1]))
        sp = paired_metrics(list(rows[s0:s1]), list(cand_pure[s0:s1]), list(base_pure[s0:s1]))
        slice_rep[sname] = {
            "n": s1 - s0,
            "fused": round(sf["strict"], 5),
            "pure": round(sp["strict"], 5),
            "w": sf["wins"],
            "l": sf["losses"],
            "net": sf["net"],
            "pure_w": sp["wins"],
            "pure_l": sp["losses"],
            "pure_net": sp["net"],
        }
        if sf["wins"] < sf["losses"]:
            all_slices_w_ge_l = False
            regressing_slices.append(f"{sname}(W={sf['wins']},L={sf['losses']})")

    return {
        "n": len(rows),
        "base_fused_top1": round(base_f_acc, 5),
        "base_pure_top1": round(base_p_acc, 5),
        "fused_top1": round(gm_f["strict"], 5),
        "pure_top1": round(gm_p["strict"], 5),
        "fused_delta": round(gm_f["strict"] - base_f_acc, 5),
        "pure_delta": round(gm_p["strict"] - base_p_acc, 5),
        "fused_wins": gm_f["wins"],
        "fused_losses": gm_f["losses"],
        "fused_net": gm_f["net"],
        "fused_harm": gm_f["harm"],
        "pure_wins": gm_p["wins"],
        "pure_losses": gm_p["losses"],
        "pure_net": gm_p["net"],
        "pure_harm": gm_p["harm"],
        "all_slices_w_ge_l": all_slices_w_ge_l,
        "regressing_slices": regressing_slices,
        "slices": slice_rep,
    }


def evaluate_stage1_5_gate(
    *,
    k16_metrics: Mapping[str, Any],
    k5_metrics: Mapping[str, Any],
    min_fused_delta: float = 0.0,
    min_pure_delta: float = 0.0,
    max_single_slice_drop_pt: float = 1.0,
) -> dict[str, Any]:
    """Strict Stage 1.5 gate: blocks Stage 2 if Stage 1.5 regresses below Base V6 at K=16 or K=5."""
    failures: list[str] = []
    if float(k16_metrics["fused_delta"]) < float(min_fused_delta) - 1e-9:
        failures.append(
            f"Stage 1.5 K=16 fused regressed vs Base V6: "
            f"{k16_metrics['fused_top1']*100:.2f}% vs {k16_metrics['base_fused_top1']*100:.2f}% "
            f"(delta={k16_metrics['fused_delta']*100:+.2f}pt < {min_fused_delta*100:+.2f}pt)"
        )
    if float(k16_metrics["pure_delta"]) < float(min_pure_delta) - 1e-9:
        failures.append(
            f"Stage 1.5 K=16 pure regressed vs Base V6: "
            f"{k16_metrics['pure_top1']*100:.2f}% vs {k16_metrics['base_pure_top1']*100:.2f}% "
            f"(delta={k16_metrics['pure_delta']*100:+.2f}pt < {min_pure_delta*100:+.2f}pt)"
        )
    if float(k5_metrics["fused_delta"]) < float(min_fused_delta) - 1e-9:
        failures.append(
            f"Stage 1.5 K=5 fused regressed vs Base V6: "
            f"{k5_metrics['fused_top1']*100:.2f}% vs {k5_metrics['base_fused_top1']*100:.2f}% "
            f"(delta={k5_metrics['fused_delta']*100:+.2f}pt < {min_fused_delta*100:+.2f}pt)"
        )
    if float(k5_metrics["pure_delta"]) < float(min_pure_delta) - 1e-9:
        failures.append(
            f"Stage 1.5 K=5 pure regressed vs Base V6: "
            f"{k5_metrics['pure_top1']*100:.2f}% vs {k5_metrics['base_pure_top1']*100:.2f}% "
            f"(delta={k5_metrics['pure_delta']*100:+.2f}pt < {min_pure_delta*100:+.2f}pt)"
        )
    for sname, srep in (k16_metrics.get("slices") or {}).items():
        n = max(1, int(srep["n"]))
        net_pt = 100.0 * int(srep["net"]) / n
        if net_pt < -abs(max_single_slice_drop_pt) - 1e-9:
            failures.append(f"Stage 1.5 slice {sname} dropped {net_pt:+.2f}pt (limit -{max_single_slice_drop_pt:.2f}pt)")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "min_fused_delta": min_fused_delta,
            "min_pure_delta": min_pure_delta,
            "max_single_slice_drop_pt": max_single_slice_drop_pt,
        },
        "k16": dict(k16_metrics),
        "k5": dict(k5_metrics),
    }


def evaluate_wise_ft_candidate_eligibility(
    *,
    k16_metrics: Mapping[str, Any],
    k5_metrics: Mapping[str, Any],
    require_strict_improvement: bool = True,
) -> tuple[bool, list[str]]:
    """Strict WiSE-FT & Holdout candidate quality gate (ZERO fallback allowed)."""
    reasons: list[str] = []
    if not k16_metrics.get("all_slices_w_ge_l", False):
        reasons.append(f"k16_slice_regression:{','.join(k16_metrics.get('regressing_slices', []))}")
    if not k5_metrics.get("all_slices_w_ge_l", True):
        reasons.append(f"k5_slice_regression:{','.join(k5_metrics.get('regressing_slices', []))}")
    min_net = 1 if require_strict_improvement else 0
    if int(k16_metrics["fused_net"]) < min_net:
        reasons.append(f"k16_fused_net={k16_metrics['fused_net']}<{min_net}")
    if int(k16_metrics["pure_net"]) < min_net:
        reasons.append(f"k16_pure_net={k16_metrics['pure_net']}<{min_net}")
    if int(k5_metrics["fused_net"]) < 0:
        reasons.append(f"k5_fused_net={k5_metrics['fused_net']}<0")
    if int(k5_metrics["pure_net"]) < 0:
        reasons.append(f"k5_pure_net={k5_metrics['pure_net']}<0")
    return len(reasons) == 0, reasons


def evaluate_holdout_gate(
    *,
    k16_metrics: Mapping[str, Any],
    k5_metrics: Mapping[str, Any],
    require_strict_improvement: bool = True,
) -> dict[str, Any]:
    """Strict Independent Holdout Gate (K=16 and K=5 vs Base V6)."""
    ok, reasons = evaluate_wise_ft_candidate_eligibility(
        k16_metrics=k16_metrics,
        k5_metrics=k5_metrics,
        require_strict_improvement=require_strict_improvement,
    )
    return {
        "passed": ok,
        "failures": reasons,
        "k16": dict(k16_metrics),
        "k5": dict(k5_metrics),
    }


def _load_nbest_cache_k16(cache_path: Path | None) -> dict[str, tuple[list[str], list[float]]]:
    if cache_path is None or not cache_path.is_file():
        return {}
    out: dict[str, tuple[list[str], list[float]]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        reading = str(rec.get("reading", "")).strip()
        raw_cands = rec.get("candidates") or []
        raw_costs = rec.get("costs") or []
        if not reading or not raw_cands:
            continue
        seen: set[str] = set()
        surfs: list[str] = []
        costs: list[float] = []
        for i, s in enumerate(raw_cands):
            st = str(s)
            if not st or st in seen:
                continue
            seen.add(st)
            surfs.append(st)
            costs.append(float(raw_costs[i]) if i < len(raw_costs) else float(i * 1000.0))
        out[reading] = (surfs, costs)
    return out


def extract_replay_candidate_cost(item: Mapping[str, Any], fallback_idx: int) -> float:
    """Extract true Viterbi cost matching ``nazuna_eval/fusion.py`` (nested hypothesis.viterbi_cost / dict_cost)."""
    hyp = item.get("hypothesis")
    if isinstance(hyp, Mapping):
        if "viterbi_cost" in hyp and hyp["viterbi_cost"] is not None:
            return float(hyp["viterbi_cost"])
        if "cost" in hyp and hyp["cost"] is not None:
            return float(hyp["cost"])
    for key in ("viterbi_cost", "dict_cost", "cost"):
        val = item.get(key)
        if val is not None and not isinstance(val, bool):
            return float(val)
    return float(fallback_idx * 1000.0)


def _parse_official_replay_row(
    rec: Mapping[str, Any],
    *,
    idx: int,
    force_empty_right: bool = False,
    nbest_cache: Mapping[str, tuple[list[str], list[float]]] | None = None,
    max_k: int = 16,
) -> tuple[Row, frozenset[str]]:
    reading = str(rec.get("reading", ""))
    fi = rec.get("fusion_inputs") or {}
    left = str(fi.get("scorer_left_context", rec.get("left_context", rec.get("left", ""))))
    right = "" if force_empty_right else str(fi.get("scorer_right_context", rec.get("right_context", rec.get("right", ""))))
    style = str(rec.get("style", ""))

    if nbest_cache and reading in nbest_cache:
        surfs, costs = nbest_cache[reading]
        lim = min(len(surfs), max_k)
        cands = list(surfs[:lim])
        cand_costs = list(costs[:lim])
    else:
        raw_cands = rec.get("candidates") or []
        cands = []
        cand_costs = []
        raw_costs = rec.get("costs", rec.get("viterbi_costs"))
        raw_vscores = rec.get("viterbi_scores")
        for i, item in enumerate(raw_cands[:max_k]):
            if isinstance(item, Mapping):
                cands.append(str(item.get("surface", item.get("text", ""))))
                cand_costs.append(extract_replay_candidate_cost(item, i))
            else:
                cands.append(str(item))
                if isinstance(raw_costs, list) and i < len(raw_costs):
                    cand_costs.append(float(raw_costs[i]))
                elif isinstance(raw_vscores, list) and i < len(raw_vscores):
                    cand_costs.append(-float(raw_vscores[i]))
                else:
                    cand_costs.append(float(i * 1000.0))

    accepted: set[str] = set()
    for key in ("accepted_surfaces", "acceptable_answers", "expected"):
        val = rec.get(key)
        if isinstance(val, list):
            accepted.update(str(x) for x in val if x)
        elif isinstance(val, str) and val:
            accepted.add(val)
    if rec.get("gold_surface"):
        accepted.add(str(rec["gold_surface"]))
    if not accepted and "label" in rec:
        lbl = int(rec["label"])
        if 0 <= lbl < len(cands):
            accepted.add(cands[lbl])

    gold_idx = next((i for i, c in enumerate(cands) if c in accepted), -1)
    gold_surf = cands[gold_idx] if gold_idx >= 0 else (next(iter(accepted), ""))
    row = Row(
        example_id=str(rec.get("sample_id", rec.get("id", f"off-{idx}"))),
        left=left,
        right=right,
        reading=reading,
        style=style,
        candidates=cands,
        gold_idx=gold_idx,
        gold=gold_surf,
        costs=cand_costs,
        noisy=bool(rec.get("is_noisy", False)),
    )
    return row, frozenset(accepted)


def _eval_official_split_hits(
    model: torch.nn.Module,
    tok: Any,
    rows_with_acc: Sequence[tuple[Row, frozenset[str]]],
    s2_cfg: Stage2Config,
    device: torch.device,
    dtype: torch.dtype,
    max_k: int,
) -> tuple[list[bool], list[bool], list[Row]]:
    """Evaluate hits where ANY accepted surface counts as correct (exact AJIMEE/Anthy rule)."""
    rows = slice_rows_to_k([r for r, _ in rows_with_acc], max_k)
    adjusted_rows: list[Row] = []
    for row, (_, acc) in zip(rows, rows_with_acc, strict=True):
        g_idx = next((i for i, c in enumerate(row.candidates) if c in acc), -1)
        adjusted_rows.append(replace(row, gold_idx=g_idx, gold=(row.candidates[g_idx] if g_idx >= 0 else "")))

    acc_list = [acc for _, acc in rows_with_acc]
    f_hits, p_hits = validation_hits_batched(
        model,
        tok,
        adjusted_rows,
        s2_cfg,
        None,
        device,
        dtype,
        accepted_surfaces_per_row=acc_list,
    )
    return f_hits, p_hits, adjusted_rows


def run_official_benchmark_gate(
    *,
    official_bench_dir: Path | None,
    base_model_dir: Path,
    cand_model_dir: Path,
    s2_cfg: Stage2Config,
    device_name: str | None,
    verify_exact_counts: bool = True,
    require_strict_improvement: bool = True,
    require_k16_cache: bool = True,
) -> dict[str, Any]:
    """Evaluate AJIMEE v1, AJIMEE v2 (ALL/dev/test), Anthy (Bidir & Left-Only) at BOTH K=16 AND K=5."""
    if official_bench_dir is None:
        return {
            "passed": False,
            "status": "PENDING_NOT_RUN",
            "failures": ["Official benchmark directory (--official-bench-dir) was not provided."],
            "splits": {},
        }
    if not official_bench_dir.is_dir():
        return {
            "passed": False,
            "status": "MISSING_BENCHMARK_DIR",
            "failures": [f"Official benchmark directory does not exist: {official_bench_dir}"],
            "splits": {},
        }

    aj_path = official_bench_dir / "ajimee_v2.jsonl"
    an_path = official_bench_dir / "anthy.jsonl"
    v1_path = official_bench_dir / "legacy_v1.json"
    dev_path = official_bench_dir / "dev.json"
    test_path = official_bench_dir / "test.json"
    nbest_path = official_bench_dir / "reading_to_nbest_k16.jsonl"

    required_files = [aj_path, an_path, v1_path, dev_path, test_path]
    if require_k16_cache:
        required_files.append(nbest_path)
    missing = [str(p.name) for p in required_files if not p.is_file()]
    if missing:
        return {
            "passed": False,
            "status": "INCOMPLETE_BENCHMARK_DIR",
            "failures": [f"Missing required official benchmark files in {official_bench_dir}: {missing}"],
            "splits": {},
        }

    nbest_cache = _load_nbest_cache_k16(nbest_path if nbest_path.is_file() else None)
    aj_raw = [json.loads(ln) for ln in aj_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    an_raw = [json.loads(ln) for ln in an_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    v1_ids = {f"ajimee-{x['index']}" for x in json.loads(v1_path.read_text(encoding="utf-8"))}
    dev_ids = {f"ajimee-{x['index']}" for x in json.loads(dev_path.read_text(encoding="utf-8"))}
    test_ids = {f"ajimee-{x['index']}" for x in json.loads(test_path.read_text(encoding="utf-8"))}

    # K=16 splits use K=16 nbest cache; K=5 splits use original 5-cand replay (exact K=5 production parity!)
    aj_all_k16 = [_parse_official_replay_row(r, idx=i, nbest_cache=nbest_cache, max_k=16) for i, r in enumerate(aj_raw)]
    aj_all_k5 = [_parse_official_replay_row(r, idx=i, nbest_cache=None, max_k=5) for i, r in enumerate(aj_raw)]

    if require_k16_cache:
        mean_k_aj = sum(len(r.candidates) for r, _ in aj_all_k16) / max(1, len(aj_all_k16))
        if mean_k_aj <= 5.5:
            return {
                "passed": False,
                "status": "K16_DEGENERATED_TO_K5",
                "failures": [
                    f"Official K=16 average candidates is {mean_k_aj:.2f} (<= 5.5); "
                    f"reading_to_nbest_k16.jsonl failed to expand candidates."
                ],
                "splits": {},
            }

    splits_k16: dict[str, list[tuple[Row, frozenset[str]]]] = {
        "ajimee_v1": [x for x in aj_all_k16 if x[0].example_id in v1_ids],
        "ajimee_v2_all": aj_all_k16,
        "ajimee_v2_dev": [x for x in aj_all_k16 if x[0].example_id in dev_ids],
        "ajimee_v2_test": [x for x in aj_all_k16 if x[0].example_id in test_ids],
        "anthy_bidir": [_parse_official_replay_row(r, idx=i, force_empty_right=False, nbest_cache=nbest_cache, max_k=16) for i, r in enumerate(an_raw)],
        "anthy_left": [_parse_official_replay_row(r, idx=i, force_empty_right=True, nbest_cache=nbest_cache, max_k=16) for i, r in enumerate(an_raw)],
    }
    splits_k5: dict[str, list[tuple[Row, frozenset[str]]]] = {
        "ajimee_v1": [x for x in aj_all_k5 if x[0].example_id in v1_ids],
        "ajimee_v2_all": aj_all_k5,
        "ajimee_v2_dev": [x for x in aj_all_k5 if x[0].example_id in dev_ids],
        "ajimee_v2_test": [x for x in aj_all_k5 if x[0].example_id in test_ids],
        "anthy_bidir": [_parse_official_replay_row(r, idx=i, force_empty_right=False, nbest_cache=None, max_k=5) for i, r in enumerate(an_raw)],
        "anthy_left": [_parse_official_replay_row(r, idx=i, force_empty_right=True, nbest_cache=None, max_k=5) for i, r in enumerate(an_raw)],
    }

    if verify_exact_counts:
        count_mismatches = [
            f"{k}: got {len(splits_k16[k])} != expected {exp}"
            for k, exp in EXPECTED_OFFICIAL_COUNTS.items()
            if len(splits_k16[k]) != exp
        ]
        if count_mismatches:
            return {
                "passed": False,
                "status": "OFFICIAL_SPLIT_COUNT_MISMATCH",
                "failures": count_mismatches,
                "splits": {},
            }

    device = select_device(device_name)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(base_model_dir)

    base_model = load_or_init_model(base_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
    base_res: dict[tuple[str, int], tuple[list[bool], list[bool], list[Row]]] = {}
    for sname in splits_k16:
        base_res[(sname, 16)] = _eval_official_split_hits(base_model, tok, splits_k16[sname], s2_cfg, device, dtype, 16)
        base_res[(sname, 5)] = _eval_official_split_hits(base_model, tok, splits_k5[sname], s2_cfg, device, dtype, 5)
    del base_model
    _clear_accelerator_cache(device)

    cand_model = load_or_init_model(cand_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
    split_reports: dict[str, dict[str, Any]] = {}
    for sname in splits_k16:
        cf16, cp16, rows16 = _eval_official_split_hits(cand_model, tok, splits_k16[sname], s2_cfg, device, dtype, 16)
        bf16, bp16, _ = base_res[(sname, 16)]
        cf5, cp5, rows5 = _eval_official_split_hits(cand_model, tok, splits_k5[sname], s2_cfg, device, dtype, 5)
        bf5, bp5, _ = base_res[(sname, 5)]
        split_reports[sname] = {
            "k16": summarize_paired_slices(rows16, [(sname, 0, len(rows16))], cf16, cp16, bf16, bp16),
            "k5": summarize_paired_slices(rows5, [(sname, 0, len(rows5))], cf5, cp5, bf5, bp5),
        }
    del cand_model
    _clear_accelerator_cache(device)

    failures: list[str] = []
    for sname in ("ajimee_v1", "ajimee_v2_all", "ajimee_v2_dev", "ajimee_v2_test", "anthy_bidir", "anthy_left"):
        for k_key in ("k16", "k5"):
            rep = split_reports[sname][k_key]
            if int(rep["fused_net"]) < 0:
                failures.append(
                    f"Official {sname} ({k_key}) fused regressed vs Base V6: "
                    f"W={rep['fused_wins']}, L={rep['fused_losses']} (net={rep['fused_net']:+d})"
                )
            if int(rep["pure_net"]) < 0:
                failures.append(
                    f"Official {sname} ({k_key}) pure LM regressed vs Base V6: "
                    f"W={rep['pure_wins']}, L={rep['pure_losses']} (net={rep['pure_net']:+d})"
                )
    if require_strict_improvement:
        if int(split_reports["ajimee_v2_all"]["k16"]["fused_net"]) <= 0:
            failures.append("Official ajimee_v2_all (K=16) did not strictly improve over Base V6.")
        if int(split_reports["anthy_bidir"]["k16"]["fused_net"]) <= 0:
            failures.append("Official anthy_bidir (K=16) did not strictly improve over Base V6.")
        k5_total_net = (
            int(split_reports["ajimee_v2_all"]["k5"]["fused_net"])
            + int(split_reports["anthy_bidir"]["k5"]["fused_net"])
        )
        if k5_total_net <= 0:
            failures.append(
                f"Official K=5 combined net gain (ajimee_v2_all + anthy_bidir) must be > 0, got {k5_total_net:+d}."
            )

    return {
        "passed": len(failures) == 0,
        "status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "splits": split_reports,
    }


def evaluate_gguf_gate(
    *,
    gguf_dir: Path | None,
    tier: str,
    hf_model_dir: Path,
    holdout_rows: Sequence[Row] | None = None,
    hf_holdout_pure_hits: Sequence[bool] | None = None,
    max_quant_drop_pt: float = 0.5,
    cpp_cli_path: Path | None = None,
) -> dict[str, Any]:
    """Verify BOTH Q8_0 and Q4_K_M GGUF artifacts: file integrity, tokenizer metadata parity, and CLI accuracy."""
    if gguf_dir is None or not gguf_dir.is_dir():
        return {
            "passed": False,
            "accuracy_verified": False,
            "status": "GGUF_NOT_EXPORTED",
            "failures": ["GGUF directory missing or --skip-gguf was set."],
        }

    q8_path = gguf_dir / f"nazuna-{tier}-q8_0.gguf"
    q4_path = gguf_dir / f"nazuna-{tier}-q4_k_m.gguf"
    failures: list[str] = []
    artifacts: dict[str, dict[str, Any]] = {}

    try:
        from python.export.verify_gguf import find_llama_cpp_paths, verify_gguf_file
    except ModuleNotFoundError as exc:
        if exc.name == "gguf":
            return {
                "passed": False,
                "accuracy_verified": False,
                "status": "MISSING_GGUF_DEPENDENCY",
                "failures": [f"Cannot verify GGUF without 'gguf' package: {exc}"],
            }
        raise

    llama_paths = find_llama_cpp_paths()
    for label, gpath in (("q8_0", q8_path), ("q4_k_m", q4_path)):
        if not gpath.is_file() or gpath.stat().st_size == 0:
            failures.append(f"Missing or empty GGUF artifact: {gpath.name}")
            continue
        try:
            vrep = verify_gguf_file(
                gpath,
                hf_tokenizer_dir=hf_model_dir,
                expected_special_tokens=None,
                llama_tokenize_bin=llama_paths.tokenize_bin if llama_paths.can_tokenize else None,
            )
            artifacts[label] = {
                "path": str(gpath),
                "sha256": _sha256_file(gpath),
                "size_mib": round(vrep.file_size_mib, 2),
                "vocab_size": vrep.vocab_size,
                "hf_parity_checked": vrep.hf_parity_checked,
                "tokenize_parity_checked": vrep.tokenize_parity_checked,
            }
            if not vrep.hf_parity_checked:
                failures.append(f"{gpath.name}: HF tokenizer metadata parity check failed/skipped")
        except Exception as exc:
            failures.append(f"{gpath.name}: verify_gguf_file failed: {exc}")

    # Optional C++ CLI post-quantization accuracy check on exact stratified Holdout rows (same rows as HF!)
    env_cli = os.environ.get("IME_RERANKER_CLI", "").strip()
    cli_bin = cpp_cli_path or (Path(env_cli) if env_cli else DEFAULT_CPP_CLI)
    accuracy_verified = False
    if not failures and cli_bin.is_file() and holdout_rows:
        n_total = len(holdout_rows)
        if hf_holdout_pure_hits is not None and len(hf_holdout_pure_hits) != n_total:
            raise ValueError(
                f"hf_holdout_pure_hits length ({len(hf_holdout_pure_hits)}) != holdout_rows ({n_total})"
            )
        # Deterministic stratified sample across ALL slices (stride across full Holdout)
        if n_total <= 256:
            sample_idxs = list(range(n_total))
        else:
            stride = n_total / 256.0
            sample_idxs = sorted({min(n_total - 1, int(i * stride)) for i in range(256)})
        hf_sample_acc: float | None = None
        if hf_holdout_pure_hits is not None:
            hf_sample_acc = sum(bool(hf_holdout_pure_hits[i]) for i in sample_idxs) / max(1, len(sample_idxs))

        for label, gpath in (("q8_0", q8_path), ("q4_k_m", q4_path)):
            old_env = os.environ.get("IME_RERANKER_CLI")
            os.environ["IME_RERANKER_CLI"] = str(cli_bin)
            try:
                hits = 0
                with gguf_scorer(gpath) as sc:
                    for idx in sample_idxs:
                        r = holdout_rows[idx]
                        scores = sc.score_candidates(**r.inputs())
                        if len(scores) != len(r.candidates) or not all(math.isfinite(x) for x in scores):
                            raise RuntimeError(f"Non-finite GGUF scores on {r.example_id}")
                        if r.gold_idx >= 0 and top1(scores) == r.gold_idx:
                            hits += 1
                acc = hits / max(1, len(sample_idxs))
                artifacts[label]["cli_sample_n"] = len(sample_idxs)
                artifacts[label]["cli_holdout_pure_top1"] = round(acc, 5)
                if hf_sample_acc is not None:
                    drop_pt = (hf_sample_acc - acc) * 100.0
                    artifacts[label]["hf_same_sample_pure_top1"] = round(hf_sample_acc, 5)
                    artifacts[label]["quant_drop_vs_hf_pt"] = round(drop_pt, 3)
                    if drop_pt > max_quant_drop_pt:
                        failures.append(
                            f"{gpath.name} quantization drop {drop_pt:.2f}pt > limit {max_quant_drop_pt:.2f}pt"
                        )
            except Exception as exc:
                failures.append(f"{gpath.name} C++ CLI scoring failed: {exc}")
            finally:
                if old_env is None:
                    os.environ.pop("IME_RERANKER_CLI", None)
                else:
                    os.environ["IME_RERANKER_CLI"] = old_env
        if not failures:
            accuracy_verified = True
    elif not failures:
        failures.append(
            "GGUF post-quantization accuracy was not verified by ime_reranker_cli "
            "(build cpp/build/ime_reranker_cli or run release_gate with --cpp-cli)."
        )

    return {
        "passed": len(failures) == 0,
        "accuracy_verified": accuracy_verified,
        "status": "PASSED" if not failures else ("METADATA_OK_PENDING_CLI_ACCURACY" if not accuracy_verified and len(failures) == 1 and "ime_reranker_cli" in failures[0] else "FAILED"),
        "failures": failures,
        "artifacts": artifacts,
    }


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Invalid non-finite JSON constant: {token}")


def check_pixel_device_gate(
    report_path: Path | None,
    *,
    tier: str,
    expected_gguf_path: Path | None,
) -> dict[str, Any]:
    """Validate Pixel hardware latency (K=5 & K=16), peak RSS, and mandatory GGUF SHA-256 match."""
    budgets = PIXEL_BUDGETS_BY_TIER[tier]
    if report_path is None:
        return {
            "passed": False,
            "status": "PENDING_PIXEL_BENCHMARK",
            "failures": ["Pixel hardware speed/memory report (--pixel-bench-report) not provided."],
            "budgets": budgets,
        }
    if not report_path.is_file():
        return {
            "passed": False,
            "status": "MISSING_PIXEL_REPORT",
            "failures": [f"Pixel report not found: {report_path}"],
            "budgets": budgets,
        }
    if expected_gguf_path is None or not expected_gguf_path.is_file():
        return {
            "passed": False,
            "status": "MISSING_EXPECTED_GGUF_FOR_SHA_BINDING",
            "failures": ["Cannot verify Pixel report without an existing exported GGUF file to match gguf_sha256."],
            "budgets": budgets,
        }
    try:
        data = json.loads(report_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        if not isinstance(data, dict):
            raise ValueError("Root JSON must be an object.")
    except Exception as exc:
        return {
            "passed": False,
            "status": "INVALID_PIXEL_REPORT",
            "failures": [f"Failed to parse strict Pixel report JSON: {exc}"],
            "budgets": budgets,
        }

    failures: list[str] = []
    device_model = str(data.get("device_model", ""))
    if "pixel" not in device_model.lower():
        failures.append(f"device_model must be a Pixel device, got {device_model!r}")

    for key in ("k5_p50_ms", "k5_p95_ms", "k16_p50_ms", "k16_p95_ms", "peak_rss_mb"):
        val = data.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)) or float(val) <= 0.0:
            failures.append(f"Missing, boolean, non-finite, or non-positive Pixel metric: {key}={val!r}")

    if not failures:
        if float(data["k5_p95_ms"]) > budgets["max_k5_p95_ms"]:
            failures.append(f"Pixel K=5 p95 {data['k5_p95_ms']:.1f}ms > limit {budgets['max_k5_p95_ms']:.1f}ms")
        if float(data["k16_p95_ms"]) > budgets["max_k16_p95_ms"]:
            failures.append(f"Pixel K=16 p95 {data['k16_p95_ms']:.1f}ms > limit {budgets['max_k16_p95_ms']:.1f}ms")
        if float(data["peak_rss_mb"]) > budgets["max_peak_rss_mb"]:
            failures.append(f"Pixel peak RSS {data['peak_rss_mb']:.1f}MB > limit {budgets['max_peak_rss_mb']:.1f}MB")

    expected_sha = _sha256_file(expected_gguf_path)
    if str(data.get("gguf_sha256", "")).lower() != expected_sha.lower():
        failures.append(
            f"Pixel report gguf_sha256 mismatch: got {str(data.get('gguf_sha256', ''))[:12]} vs {expected_sha[:12]}"
        )

    return {
        "passed": len(failures) == 0,
        "status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "budgets": budgets,
        "measured": data,
    }


def evaluate_release_decision(
    *,
    stage1_5_gate: Mapping[str, Any] | None,
    wise_ft_gate_passed: bool,
    holdout_gate: Mapping[str, Any],
    official_gate: Mapping[str, Any],
    gguf_gate: Mapping[str, Any],
    pixel_gate: Mapping[str, Any],
) -> dict[str, Any]:
    """Determine staging vs production release eligibility from ALL 6 hard gates."""
    staging_blockers: list[str] = []
    if stage1_5_gate is not None and not stage1_5_gate.get("passed", False):
        staging_blockers.append("stage1_5_gate_failed")
    if not wise_ft_gate_passed:
        staging_blockers.append("wise_ft_gate_failed")
    if not holdout_gate.get("passed", False):
        staging_blockers.append("holdout_gate_failed")
    if not official_gate.get("passed", False):
        staging_blockers.append(f"official_benchmark_gate:{official_gate.get('status', 'FAILED')}")
    # For staging, require GGUF metadata parity if GGUF was exported (do not allow broken GGUFs to stage!)
    gguf_status = str(gguf_gate.get("status", "FAILED"))
    if gguf_status not in ("PASSED", "METADATA_OK_PENDING_CLI_ACCURACY"):
        staging_blockers.append(f"gguf_gate:{gguf_status}")

    prod_blockers = list(staging_blockers)
    if not gguf_gate.get("passed", False):
        tag = f"gguf_gate:{gguf_status}"
        if tag not in prod_blockers:
            prod_blockers.append(tag)
    if not pixel_gate.get("passed", False):
        prod_blockers.append(f"pixel_device_gate:{pixel_gate.get('status', 'FAILED')}")

    return {
        "staging_upload_allowed": len(staging_blockers) == 0,
        "production_release_allowed": len(prod_blockers) == 0,
        "staging_blockers": staging_blockers,
        "production_blockers": prod_blockers,
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Standalone release promotion verifier (Holdout + Official AJIMEE/Anthy + GGUF CLI + Pixel report)."""
    ap = argparse.ArgumentParser(description="Verify full Nazuna Semantic-K16 release gate before production promotion.")
    ap.add_argument("--tier", choices=("xsmall", "small"), required=True)
    ap.add_argument("--base-model-dir", type=Path, required=True)
    ap.add_argument("--cand-model-dir", type=Path, required=True)
    ap.add_argument("--stage2-config", type=Path, required=True)
    ap.add_argument("--holdout-dir", type=Path, required=True)
    ap.add_argument("--official-bench-dir", type=Path, required=True)
    ap.add_argument("--gguf-dir", type=Path, required=True)
    ap.add_argument("--cpp-cli", type=Path, default=None)
    ap.add_argument("--pixel-bench-report", type=Path, default=None)
    ap.add_argument("--pixel-target-quant", choices=("q4_k_m", "q8_0"), default="q4_k_m")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args(argv)

    s2_cfg = Stage2Config.from_yaml(
        args.stage2_config,
        input_paths=(args.holdout_dir,),
        tokenizer_dir=args.base_model_dir,
        output_dir=args.output_json.parent,
        model_path_or_config=args.base_model_dir,
    )
    device = select_device(args.device)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)
    tok = load_tokenizer(args.base_model_dir)

    hold_files = sorted(args.holdout_dir.glob("*.parquet"))
    hold_rows: list[Row] = []
    hold_slices: list[tuple[str, int, int]] = []
    for hf in hold_files:
        s0 = len(hold_rows)
        hold_rows.extend(load_rows(hf))
        hold_slices.append((hf.stem, s0, len(hold_rows)))
    hold_rows_k5 = slice_rows_to_k(hold_rows, 5)

    base_m = load_or_init_model(args.base_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
    bf16, bp16 = validation_hits_batched(base_m, tok, hold_rows, s2_cfg, None, device, dtype)
    bf5, bp5 = validation_hits_batched(base_m, tok, hold_rows_k5, s2_cfg, None, device, dtype)
    del base_m
    _clear_accelerator_cache(device)

    cand_m = load_or_init_model(args.cand_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
    cf16, cp16 = validation_hits_batched(cand_m, tok, hold_rows, s2_cfg, None, device, dtype)
    cf5, cp5 = validation_hits_batched(cand_m, tok, hold_rows_k5, s2_cfg, None, device, dtype)
    del cand_m
    _clear_accelerator_cache(device)

    hold_gate = evaluate_holdout_gate(
        k16_metrics=summarize_paired_slices(hold_rows, hold_slices, cf16, cp16, bf16, bp16),
        k5_metrics=summarize_paired_slices(hold_rows_k5, hold_slices, cf5, cp5, bf5, bp5),
    )
    off_gate = run_official_benchmark_gate(
        official_bench_dir=args.official_bench_dir,
        base_model_dir=args.base_model_dir,
        cand_model_dir=args.cand_model_dir,
        s2_cfg=s2_cfg,
        device_name=args.device,
    )
    gguf_gate = evaluate_gguf_gate(
        gguf_dir=args.gguf_dir,
        tier=args.tier,
        hf_model_dir=args.cand_model_dir,
        holdout_rows=hold_rows,
        hf_holdout_pure_hits=cp16,
        cpp_cli_path=args.cpp_cli,
    )
    target_gguf = args.gguf_dir / f"nazuna-{args.tier}-{args.pixel_target_quant}.gguf"
    pix_gate = check_pixel_device_gate(
        args.pixel_bench_report, tier=args.tier, expected_gguf_path=target_gguf
    )
    decision = evaluate_release_decision(
        stage1_5_gate=None,
        wise_ft_gate_passed=True,
        holdout_gate=hold_gate,
        official_gate=off_gate,
        gguf_gate=gguf_gate,
        pixel_gate=pix_gate,
    )
    out = {
        "tier": args.tier,
        "decision": decision,
        "holdout_gate": hold_gate,
        "official_benchmark_gate": off_gate,
        "gguf_gate": gguf_gate,
        "pixel_device_gate": pix_gate,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(decision, ensure_ascii=False, indent=2), flush=True)
    if not decision["production_release_allowed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
