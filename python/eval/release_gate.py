"""Strict Quality & Release Gates for Nazuna Semantic-K16 (Design v4.3).

Enforces non-negotiable pass/fail gates across EVERY stage (hardened Rounds #4-#7):
  1. Stage 1.5 Dev Val Gate (K=16 & K=5 Fused + Pure vs Base V6; halts BEFORE Stage 2).
  2. Stage 3 WiSE-FT Selection Gate (ZERO fallback; K=16 & K=5 Fused + Pure + ALL slices
     + exact one-sided McNemar statistical significance).
  3. Stage 4a Independent Holdout Gate (K=16 & K=5 Fused + Pure + ALL slices vs Base V6
     + exact one-sided McNemar statistical significance & minimum practical margin).
  4. Stage 4b Official Benchmark Gate (AJIMEE v1, AJIMEE v2 ALL/dev/test, Anthy Bidirectional
     & Left-Only at BOTH K=16 AND K=5 — requires real ``reading_to_nbest_k16.jsonl``, parses
     nested ``hypothesis.viterbi_cost`` / ``dict_cost`` accurately, checks BOTH fused & pure,
     and enforces exact one-sided McNemar significance + minimum margin so random +1 flips fail).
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
import re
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


_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

_CHECKPOINT_EXACT_FILES: frozenset[str] = frozenset(
    {
        "config.json",
        "generation_config.json",
        "adapter_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.model",
        "spiece.model",
        "added_tokens.json",
        "merges.txt",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    }
)
_EXCLUDED_NON_MODEL_BIN_NAMES: frozenset[str] = frozenset(
    {
        "training_args.bin",
        "optimizer.bin",
        "scheduler.bin",
    }
)


def _is_nonbool_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_nonbool_finite_float(val: Any) -> bool:
    return not isinstance(val, bool) and isinstance(val, (int, float)) and math.isfinite(float(val))


def _is_checkpoint_weight_file(name: str) -> bool:
    if name.endswith(".safetensors"):
        return True
    if name.endswith(".bin") and name not in _EXCLUDED_NON_MODEL_BIN_NAMES:
        return True
    return False


def _is_checkpoint_tracked_aux_file(name: str) -> bool:
    if name in _CHECKPOINT_EXACT_FILES:
        return True
    if name.endswith(".index.json") or name.endswith(".py"):
        return True
    if name.startswith("tokenizer.") or name.startswith("vocab."):
        return True
    if name.startswith("sentencepiece") and name.endswith(".model"):
        return True
    if name.startswith("chat_template") and name.endswith(".jinja"):
        return True
    return False


def _validate_files_manifest_digest(files_manifest: Any, expected_sha256: Any) -> tuple[bool, str | None]:
    """Verify files_manifest schema (size>=0, 64-hex sha256) and canonical digest parity with expected_sha256."""
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        return False, f"invalid_or_missing_checkpoint_sha256:{expected_sha256!r}"
    if not isinstance(files_manifest, Mapping) or not files_manifest:
        return False, "invalid_or_empty_checkpoint_files_manifest"
    normalized: dict[str, dict[str, Any]] = {}
    has_cfg = False
    has_weight = False
    for fname, entry in files_manifest.items():
        if not isinstance(fname, str) or not fname or "/" in fname or "\\" in fname:
            return False, f"invalid_manifest_filename:{fname!r}"
        if not isinstance(entry, Mapping):
            return False, f"invalid_manifest_entry:{fname}"
        sz = entry.get("size")
        fsha = entry.get("sha256")
        if not _is_nonbool_int(sz) or int(sz) < 0:
            return False, f"invalid_manifest_size:{fname}={sz!r}"
        if not isinstance(fsha, str) or not _HEX64_RE.match(fsha):
            return False, f"invalid_manifest_sha256:{fname}={fsha!r}"
        if fname == "config.json" and int(sz) > 0:
            has_cfg = True
        if _is_checkpoint_weight_file(fname) and int(sz) > 0:
            has_weight = True
        normalized[fname] = {"size": int(sz), "sha256": fsha}
    if not has_cfg or not has_weight:
        return False, "manifest_missing_config_or_weights"
    digest = hashlib.sha256(
        json.dumps(normalized, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if digest != expected_sha256:
        return False, f"manifest_digest_mismatch(computed={digest[:12]} vs expected={expected_sha256[:12]})"
    return True, None


def compute_checkpoint_fingerprint(ckpt_dir: Path) -> dict[str, Any]:
    """Compute a deterministic SHA-256 manifest over ALL config, weight, adapter, code, and tokenizer files."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    cfg_path = ckpt_dir / "config.json"
    if not cfg_path.is_file() or cfg_path.stat().st_size == 0:
        raise FileNotFoundError(f"Checkpoint missing non-empty config.json: {ckpt_dir}")

    weight_files = sorted(
        p for p in ckpt_dir.iterdir() if p.is_file() and _is_checkpoint_weight_file(p.name)
    )
    if not weight_files:
        raise FileNotFoundError(f"Checkpoint missing model weight files (*.safetensors / *.bin): {ckpt_dir}")

    selected_paths: dict[str, Path] = {p.name: p for p in weight_files}
    for p in sorted(ckpt_dir.iterdir()):
        if p.is_file() and _is_checkpoint_tracked_aux_file(p.name):
            selected_paths[p.name] = p

    files_manifest: dict[str, dict[str, Any]] = {}
    for fname in sorted(selected_paths.keys()):
        fp = selected_paths[fname]
        files_manifest[fname] = {
            "size": int(fp.stat().st_size),
            "sha256": _sha256_file(fp),
        }

    digest = hashlib.sha256(
        json.dumps(files_manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return {
        "checkpoint_sha256": digest,
        "files": files_manifest,
    }


def verify_checkpoint_fingerprint(
    ckpt_dir: Path,
    *,
    expected_sha256: Any,
    expected_files: Any = None,
) -> tuple[bool, str | None]:
    """Verify that ``ckpt_dir`` on disk cryptographically matches its evaluated SHA-256 fingerprint."""
    if not isinstance(expected_sha256, str) or not _HEX64_RE.match(expected_sha256):
        return False, f"invalid_or_missing_checkpoint_sha256:{expected_sha256!r}"
    if expected_files is not None:
        ok_m, err_m = _validate_files_manifest_digest(expected_files, expected_sha256)
        if not ok_m:
            return False, err_m
    try:
        actual = compute_checkpoint_fingerprint(ckpt_dir)
    except Exception as exc:
        return False, f"checkpoint_fingerprint_compute_failed:{exc}"

    if actual["checkpoint_sha256"] != expected_sha256:
        return (
            False,
            f"checkpoint_sha256_mismatch(actual={actual['checkpoint_sha256'][:12]} vs expected={expected_sha256[:12]})",
        )
    if expected_files is not None and actual["files"] != dict(expected_files):
        return False, "checkpoint_files_manifest_mismatch"
    return True, None


def validate_paired_metrics_schema(
    metrics: Any,
    *,
    label: str,
    require_slices: bool = True,
) -> list[str]:
    """Strictly validate paired evaluation metrics (rejects empty dicts, n=0, NaN, bool, and inconsistent math)."""
    errors: list[str] = []
    if not isinstance(metrics, Mapping) or not metrics:
        return [f"{label}: missing or empty metrics dict"]

    n = metrics.get("n")
    if not _is_nonbool_int(n) or int(n) < 1:
        errors.append(f"{label}: invalid sample count n={n!r}")
        return errors
    n_i = int(n)

    for key in ("base_fused_top1", "base_pure_top1", "fused_top1", "pure_top1"):
        val = metrics.get(key)
        if not _is_nonbool_finite_float(val) or not (0.0 <= float(val) <= 1.0):
            errors.append(f"{label}: invalid probability {key}={val!r}")

    for key in ("fused_delta", "pure_delta"):
        val = metrics.get(key)
        if not _is_nonbool_finite_float(val) or not (-1.0 <= float(val) <= 1.0):
            errors.append(f"{label}: invalid delta {key}={val!r}")

    for prefix in ("fused", "pure"):
        w = metrics.get(f"{prefix}_wins")
        l = metrics.get(f"{prefix}_losses")
        net = metrics.get(f"{prefix}_net")
        p_val = metrics.get(f"{prefix}_mcnemar_p")
        if not _is_nonbool_int(w) or int(w) < 0:
            errors.append(f"{label}: invalid {prefix}_wins={w!r}")
        if not _is_nonbool_int(l) or int(l) < 0:
            errors.append(f"{label}: invalid {prefix}_losses={l!r}")
        if not _is_nonbool_int(net):
            errors.append(f"{label}: invalid {prefix}_net={net!r}")
        if not _is_nonbool_finite_float(p_val) or not (0.0 <= float(p_val) <= 1.0):
            errors.append(f"{label}: invalid {prefix}_mcnemar_p={p_val!r}")
        if _is_nonbool_int(w) and _is_nonbool_int(l) and int(w) >= 0 and int(l) >= 0:
            if int(w) + int(l) > n_i:
                errors.append(f"{label}: {prefix}_wins({w}) + {prefix}_losses({l}) > n({n_i})")
            if _is_nonbool_int(net) and int(net) != int(w) - int(l):
                errors.append(f"{label}: {prefix}_net({net}) != {prefix}_wins({w}) - {prefix}_losses({l})")
            if _is_nonbool_finite_float(p_val):
                exp_p = exact_mcnemar_one_sided_p(int(w), int(l))
                if abs(float(p_val) - exp_p) > 2e-4:
                    errors.append(f"{label}: {prefix}_mcnemar_p({p_val}) != exact({exp_p:.6f})")
            if _is_nonbool_finite_float(metrics.get(f"{prefix}_delta")):
                exp_delta = (int(w) - int(l)) / float(n_i)
                if abs(float(metrics[f"{prefix}_delta"]) - exp_delta) > 2e-4:
                    errors.append(f"{label}: {prefix}_delta({metrics[f'{prefix}_delta']}) != net/n({exp_delta:.5f})")

    if not errors:
        if abs((float(metrics["fused_top1"]) - float(metrics["base_fused_top1"])) - float(metrics["fused_delta"])) > 2e-4:
            errors.append(f"{label}: fused_top1 - base_fused_top1 != fused_delta")
        if abs((float(metrics["pure_top1"]) - float(metrics["base_pure_top1"])) - float(metrics["pure_delta"])) > 2e-4:
            errors.append(f"{label}: pure_top1 - base_pure_top1 != pure_delta")

    slices = metrics.get("slices")
    if require_slices:
        if not isinstance(slices, Mapping) or not slices:
            errors.append(f"{label}: missing or empty slices dict")
        else:
            slice_n_sum = 0
            slice_w_sum = 0
            slice_l_sum = 0
            all_slices_ok = True
            for sname, srep in slices.items():
                if not isinstance(srep, Mapping):
                    errors.append(f"{label}.slices[{sname!r}]: must be dict")
                    continue
                sn = srep.get("n")
                sw = srep.get("w")
                sl = srep.get("l")
                snet = srep.get("net")
                if not _is_nonbool_int(sn) or int(sn) < 1:
                    errors.append(f"{label}.slices[{sname!r}]: invalid n={sn!r}")
                    continue
                slice_n_sum += int(sn)
                if not _is_nonbool_int(sw) or int(sw) < 0 or not _is_nonbool_int(sl) or int(sl) < 0:
                    errors.append(f"{label}.slices[{sname!r}]: invalid w={sw!r}/l={sl!r}")
                else:
                    slice_w_sum += int(sw)
                    slice_l_sum += int(sl)
                    if int(sw) < int(sl):
                        all_slices_ok = False
                    if int(sw) + int(sl) > int(sn):
                        errors.append(f"{label}.slices[{sname!r}]: w+l > n")
                if not _is_nonbool_int(snet) or (_is_nonbool_int(sw) and _is_nonbool_int(sl) and int(snet) != int(sw) - int(sl)):
                    errors.append(f"{label}.slices[{sname!r}]: invalid net={snet!r}")
                for sk in ("fused", "pure"):
                    sv = srep.get(sk)
                    if not _is_nonbool_finite_float(sv) or not (0.0 <= float(sv) <= 1.0):
                        errors.append(f"{label}.slices[{sname!r}]: invalid {sk}={sv!r}")
            if slice_n_sum != n_i:
                errors.append(f"{label}: sum(slice.n)={slice_n_sum} != total n={n_i}")
            if _is_nonbool_int(metrics.get("fused_wins")) and slice_w_sum != int(metrics["fused_wins"]):
                errors.append(f"{label}: sum(slice.w)={slice_w_sum} != fused_wins={metrics['fused_wins']}")
            if _is_nonbool_int(metrics.get("fused_losses")) and slice_l_sum != int(metrics["fused_losses"]):
                errors.append(f"{label}: sum(slice.l)={slice_l_sum} != fused_losses={metrics['fused_losses']}")
            if "all_slices_w_ge_l" in metrics and metrics["all_slices_w_ge_l"] is not all_slices_ok:
                errors.append(
                    f"{label}: all_slices_w_ge_l={metrics['all_slices_w_ge_l']!r} contradicts slice counts ({all_slices_ok!r})"
                )

    return errors


def validate_stage1_5_gate_report(
    report: Any,
    *,
    allow_failed_for_smoke: bool = False,
) -> list[str]:
    """Validate Stage 1.5 gate JSON structure, non-empty K=16/K=5 metrics, thresholds, and recomputed verdict."""
    if not isinstance(report, Mapping):
        return ["stage1_5_gate: must be a dict"]

    errors: list[str] = []
    errors.extend(validate_paired_metrics_schema(report.get("k16"), label="stage1_5.k16", require_slices=True))
    errors.extend(validate_paired_metrics_schema(report.get("k5"), label="stage1_5.k5", require_slices=True))

    thresholds = report.get("thresholds")
    min_f = 0.0
    min_p = 0.0
    max_drop = 1.0
    if not isinstance(thresholds, Mapping):
        errors.append("stage1_5_gate: missing thresholds dict")
    else:
        mf = thresholds.get("min_fused_delta")
        mp = thresholds.get("min_pure_delta")
        md = thresholds.get("max_single_slice_drop_pt")
        if not _is_nonbool_finite_float(mf) or float(mf) < 0.0:
            errors.append(f"stage1_5_gate: invalid min_fused_delta={mf!r} (must be >= 0.0)")
        else:
            min_f = float(mf)
        if not _is_nonbool_finite_float(mp) or float(mp) < 0.0:
            errors.append(f"stage1_5_gate: invalid min_pure_delta={mp!r} (must be >= 0.0)")
        else:
            min_p = float(mp)
        if not _is_nonbool_finite_float(md) or not (0.0 <= float(md) <= 1.0):
            errors.append(f"stage1_5_gate: invalid max_single_slice_drop_pt={md!r} (must be in [0, 1])")
        else:
            max_drop = float(md)

    if errors:
        return errors

    k16 = report["k16"]
    k5 = report["k5"]
    if int(k16["n"]) != int(k5["n"]):
        errors.append(f"stage1_5_gate: k16.n({k16['n']}) != k5.n({k5['n']})")
        return errors

    recomp = evaluate_stage1_5_gate(
        k16_metrics=k16,
        k5_metrics=k5,
        min_fused_delta=min_f,
        min_pure_delta=min_p,
        max_single_slice_drop_pt=max_drop,
    )
    if report.get("passed") is not recomp["passed"]:
        errors.append(
            f"stage1_5_gate: stored passed={report.get('passed')!r} contradicts recomputed passed={recomp['passed']!r}"
        )
    if not allow_failed_for_smoke:
        if recomp["passed"] is not True:
            errors.append(f"stage1_5_gate: recomputed gate FAILED: {recomp['failures']}")
        if bool(report.get("failures")):
            errors.append(f"stage1_5_gate: non-empty failures={report.get('failures')!r}")
    return errors


def validate_wise_ft_report(
    report: Any,
    *,
    allow_failed_for_smoke: bool = False,
) -> list[str]:
    """Validate Stage 3 wise_ft_sweep_report.json metrics & recompute strict WiSE-FT eligibility."""
    if not isinstance(report, Mapping):
        return ["wise_ft_report: must be a dict"]
    errors: list[str] = []
    sel = report.get("selected")
    if not isinstance(sel, Mapping):
        return ["wise_ft_report: missing selected candidate dict"]

    k16 = sel.get("k16")
    k5 = sel.get("k5")
    errors.extend(validate_paired_metrics_schema(k16, label="wise_ft.selected.k16", require_slices=True))
    errors.extend(validate_paired_metrics_schema(k5, label="wise_ft.selected.k5", require_slices=True))
    if errors:
        return errors

    assert isinstance(k16, Mapping) and isinstance(k5, Mapping)
    if int(k16["n"]) != int(k5["n"]):
        return [f"wise_ft_report: selected k16.n({k16['n']}) != k5.n({k5['n']})"]

    # Verify summary fields on `selected` match the underlying k16/k5 paired metrics (no tampering!)
    checks = (
        ("fused_top1", float(k16["fused_top1"])),
        ("pure_top1", float(k16["pure_top1"])),
        ("k5_fused_top1", float(k5["fused_top1"])),
        ("k5_pure_top1", float(k5["pure_top1"])),
    )
    for field_name, expected_f in checks:
        val = sel.get(field_name)
        if not _is_nonbool_finite_float(val) or abs(float(val) - expected_f) > 2e-4:
            errors.append(f"wise_ft_report: selected.{field_name}({val!r}) != metrics({expected_f})")
    int_checks = (
        ("fused_net", int(k16["fused_net"])),
        ("pure_net", int(k16["pure_net"])),
        ("k5_fused_net", int(k5["fused_net"])),
        ("k5_pure_net", int(k5["pure_net"])),
    )
    for field_name, expected_i in int_checks:
        val = sel.get(field_name)
        if not _is_nonbool_int(val) or int(val) != expected_i:
            errors.append(f"wise_ft_report: selected.{field_name}({val!r}) != metrics({expected_i})")

    for bkey, expected_b in (
        ("base_fused_top1", float(k16["base_fused_top1"])),
        ("base_pure_top1", float(k16["base_pure_top1"])),
        ("base_k5_fused_top1", float(k5["base_fused_top1"])),
        ("base_k5_pure_top1", float(k5["base_pure_top1"])),
    ):
        if bkey in report:
            bv = report.get(bkey)
            if not _is_nonbool_finite_float(bv) or abs(float(bv) - expected_b) > 2e-4:
                errors.append(f"wise_ft_report: {bkey}({bv!r}) != metrics({expected_b})")

    if errors:
        return errors

    recomp_ok, recomp_reasons = evaluate_wise_ft_candidate_eligibility(
        k16_metrics=k16, k5_metrics=k5, require_strict_improvement=True
    )
    if sel.get("eligible") is not recomp_ok:
        errors.append(
            f"wise_ft_report: selected.eligible={sel.get('eligible')!r} contradicts recomputed={recomp_ok!r}"
        )
    if not allow_failed_for_smoke:
        elig_cnt = report.get("eligible_count")
        if report.get("gate_passed") is not True:
            errors.append(f"wise_ft_report: gate_passed={report.get('gate_passed')!r} != True")
        if not _is_nonbool_int(elig_cnt) or int(elig_cnt) < 1:
            errors.append(f"wise_ft_report: eligible_count={elig_cnt!r} < 1")
        if not recomp_ok:
            errors.append(f"wise_ft_report: recomputed WiSE-FT eligibility FAILED: {recomp_reasons}")
    return errors


def validate_holdout_gate_report(report: Any) -> list[str]:
    """Validate Stage 4a holdout_gate report schema & recompute exact McNemar holdout eligibility."""
    if not isinstance(report, Mapping):
        return ["holdout_gate: must be a dict"]
    errors: list[str] = []
    errors.extend(validate_paired_metrics_schema(report.get("k16"), label="holdout.k16", require_slices=True))
    errors.extend(validate_paired_metrics_schema(report.get("k5"), label="holdout.k5", require_slices=True))
    if errors:
        return errors
    k16 = report["k16"]
    k5 = report["k5"]
    if int(k16["n"]) != int(k5["n"]):
        return [f"holdout_gate: k16.n({k16['n']}) != k5.n({k5['n']})"]
    recomp = evaluate_holdout_gate(k16_metrics=k16, k5_metrics=k5, require_strict_improvement=True)
    if report.get("passed") is not True or recomp["passed"] is not True or bool(report.get("failures")):
        errors.append(
            f"holdout_gate: failed recomputed verification (stored={report.get('passed')!r}, "
            f"recomputed={recomp['passed']!r}, reasons={recomp['failures']})"
        )
    return errors


def validate_official_gate_report(report: Any) -> list[str]:
    """Validate Stage 4b official_gate report schema across all 6 splits + pooled primary & recompute McNemar."""
    if not isinstance(report, Mapping):
        return ["official_gate: must be a dict"]
    if report.get("status") != "PASSED" or report.get("passed") is not True or bool(report.get("failures")):
        return [f"official_gate: status={report.get('status')!r}, passed={report.get('passed')!r}"]
    splits = report.get("splits")
    pooled = report.get("pooled_primary")
    if not isinstance(splits, Mapping) or not isinstance(pooled, Mapping):
        return ["official_gate: missing splits or pooled_primary dicts"]

    errors: list[str] = []
    req_splits = ("ajimee_v1", "ajimee_v2_all", "ajimee_v2_dev", "ajimee_v2_test", "anthy_bidir", "anthy_left")
    for sname in req_splits:
        sdict = splits.get(sname)
        if not isinstance(sdict, Mapping):
            errors.append(f"official_gate: missing split {sname}")
            continue
        for k_key in ("k16", "k5"):
            errors.extend(
                validate_paired_metrics_schema(sdict.get(k_key), label=f"official.{sname}.{k_key}", require_slices=False)
            )
    for k_key in ("k16", "k5"):
        errors.extend(
            validate_paired_metrics_schema(pooled.get(k_key), label=f"official.pooled.{k_key}", require_slices=False)
        )
    if errors:
        return errors

    # Verify pooled_primary equals exact disjoint sum of ajimee_v2_all + anthy_bidir
    for k_key in ("k16", "k5"):
        aj = splits["ajimee_v2_all"][k_key]
        an = splits["anthy_bidir"][k_key]
        pl = pooled[k_key]
        for key in ("n", "fused_wins", "fused_losses", "pure_wins", "pure_losses"):
            if int(pl[key]) != int(aj[key]) + int(an[key]):
                errors.append(
                    f"official_gate: pooled.{k_key}.{key}({pl[key]}) != ajimee_v2_all({aj[key]}) + anthy_bidir({an[key]})"
                )
    if errors:
        return errors

    recomp = evaluate_official_split_reports(
        splits,
        pooled_k16=pooled["k16"],
        pooled_k5=pooled["k5"],
        require_strict_improvement=True,
    )
    if recomp["passed"] is not True:
        errors.append(f"official_gate: recomputed McNemar verification FAILED: {recomp['failures']}")
    return errors


def _clear_accelerator_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
    elif device.type == "mps":
        torch.mps.empty_cache()


def exact_mcnemar_one_sided_p(wins: int, losses: int) -> float:
    """Exact one-sided McNemar binomial p-value for H1: P(win) > 0.5 (zero external deps).

    Computes ``P(X >= wins | X ~ Binomial(wins + losses, 0.5))`` exactly for ``n <= 1000``
    and via log-gamma log-sum-exp for ``n > 1000``. Returns ``1.0`` when ``wins + losses == 0``
    or ``wins == 0``.
    """
    w = int(wins)
    l = int(losses)
    if w < 0 or l < 0:
        raise ValueError(f"wins and losses must be non-negative, got wins={w}, losses={l}")
    n = w + l
    if n == 0 or w == 0:
        return 1.0
    if n <= 1000:
        tail = sum(math.comb(n, k) for k in range(w, n + 1))
        return min(1.0, float(tail) / float(1 << n))
    # Numerically stable log-sum-exp for large discordant counts
    log_half = -math.log(2.0)
    lg_n1 = math.lgamma(n + 1)
    log_terms = [
        lg_n1 - math.lgamma(k + 1) - math.lgamma(n - k + 1) + n * log_half
        for k in range(w, n + 1)
    ]
    m = max(log_terms)
    p = math.exp(m) * sum(math.exp(lt - m) for lt in log_terms)
    return min(1.0, max(0.0, p))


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
            "mcnemar_p": round(exact_mcnemar_one_sided_p(sf["wins"], sf["losses"]), 6),
            "pure_w": sp["wins"],
            "pure_l": sp["losses"],
            "pure_net": sp["net"],
            "pure_mcnemar_p": round(exact_mcnemar_one_sided_p(sp["wins"], sp["losses"]), 6),
        }
        if sf["wins"] < sf["losses"]:
            all_slices_w_ge_l = False
            regressing_slices.append(f"{sname}(W={sf['wins']},L={sf['losses']})")

    fused_p = exact_mcnemar_one_sided_p(gm_f["wins"], gm_f["losses"])
    pure_p = exact_mcnemar_one_sided_p(gm_p["wins"], gm_p["losses"])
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
        "fused_mcnemar_p": round(fused_p, 6),
        "pure_wins": gm_p["wins"],
        "pure_losses": gm_p["losses"],
        "pure_net": gm_p["net"],
        "pure_harm": gm_p["harm"],
        "pure_mcnemar_p": round(pure_p, 6),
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
    for k_lbl, m in (("K=16", k16_metrics), ("K=5", k5_metrics)):
        if not isinstance(m, Mapping) or not m:
            failures.append(f"Stage 1.5 {k_lbl} metrics dict is missing or empty.")
            continue
        for req_k in ("base_fused_top1", "fused_top1", "fused_delta", "base_pure_top1", "pure_top1", "pure_delta"):
            if not _is_nonbool_finite_float(m.get(req_k)):
                failures.append(f"Stage 1.5 {k_lbl} missing or invalid numeric field {req_k}={m.get(req_k)!r}")
        if "n" in m and (not _is_nonbool_int(m["n"]) or int(m["n"]) < 1):
            failures.append(f"Stage 1.5 {k_lbl} invalid sample count n={m['n']!r}")

    if failures:
        return {
            "passed": False,
            "failures": failures,
            "thresholds": {
                "min_fused_delta": min_fused_delta,
                "min_pure_delta": min_pure_delta,
                "max_single_slice_drop_pt": max_single_slice_drop_pt,
            },
            "k16": dict(k16_metrics) if isinstance(k16_metrics, Mapping) else {},
            "k5": dict(k5_metrics) if isinstance(k5_metrics, Mapping) else {},
        }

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


def _resolve_metric_p_and_delta(
    metrics: Mapping[str, Any],
    *,
    prefix: str,
) -> tuple[float, float]:
    """Extract (delta, exact_mcnemar_p) from paired metrics dict (computes p from W/L if absent)."""
    if f"{prefix}_wins" in metrics and f"{prefix}_losses" in metrics:
        p_val = exact_mcnemar_one_sided_p(int(metrics[f"{prefix}_wins"]), int(metrics[f"{prefix}_losses"]))
    elif f"{prefix}_mcnemar_p" in metrics:
        p_val = float(metrics[f"{prefix}_mcnemar_p"])
    else:
        p_val = 1.0
    if f"{prefix}_delta" in metrics:
        delta_val = float(metrics[f"{prefix}_delta"])
    elif "n" in metrics and int(metrics["n"]) > 0 and f"{prefix}_net" in metrics:
        delta_val = float(metrics[f"{prefix}_net"]) / float(metrics["n"])
    else:
        delta_val = 0.0
    return delta_val, p_val


def evaluate_wise_ft_candidate_eligibility(
    *,
    k16_metrics: Mapping[str, Any],
    k5_metrics: Mapping[str, Any],
    require_strict_improvement: bool = True,
    min_k16_fused_delta: float = 0.003,
    min_k16_pure_delta: float = 0.003,
    max_k16_mcnemar_p: float = 0.01,
) -> tuple[bool, list[str]]:
    """Strict WiSE-FT Dev Val candidate quality gate (ZERO fallback, statistically significant K=16)."""
    reasons: list[str] = []
    if not k16_metrics.get("all_slices_w_ge_l", False):
        reasons.append(f"k16_slice_regression:{','.join(k16_metrics.get('regressing_slices', []))}")
    if not k5_metrics.get("all_slices_w_ge_l", False):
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

    if require_strict_improvement:
        f_delta, f_p = _resolve_metric_p_and_delta(k16_metrics, prefix="fused")
        p_delta, p_p = _resolve_metric_p_and_delta(k16_metrics, prefix="pure")
        if f_delta < min_k16_fused_delta - 1e-9:
            reasons.append(f"k16_fused_delta={f_delta*100:+.2f}pt<{min_k16_fused_delta*100:+.2f}pt")
        if f_p >= max_k16_mcnemar_p:
            reasons.append(f"k16_fused_mcnemar_p={f_p:.4g}>={max_k16_mcnemar_p}")
        if p_delta < min_k16_pure_delta - 1e-9:
            reasons.append(f"k16_pure_delta={p_delta*100:+.2f}pt<{min_k16_pure_delta*100:+.2f}pt")
        if p_p >= max_k16_mcnemar_p:
            reasons.append(f"k16_pure_mcnemar_p={p_p:.4g}>={max_k16_mcnemar_p}")

    return len(reasons) == 0, reasons


def evaluate_holdout_gate(
    *,
    k16_metrics: Mapping[str, Any],
    k5_metrics: Mapping[str, Any],
    require_strict_improvement: bool = True,
    min_k16_fused_delta: float = 0.005,
    min_k16_pure_delta: float = 0.005,
    max_k16_mcnemar_p: float = 0.01,
    min_k5_fused_delta: float = 0.002,
    max_k5_mcnemar_p: float = 0.05,
) -> dict[str, Any]:
    """Strict Independent Holdout Gate (K=16 and K=5 vs Base V6 with exact McNemar significance)."""
    ok, reasons = evaluate_wise_ft_candidate_eligibility(
        k16_metrics=k16_metrics,
        k5_metrics=k5_metrics,
        require_strict_improvement=require_strict_improvement,
        min_k16_fused_delta=min_k16_fused_delta,
        min_k16_pure_delta=min_k16_pure_delta,
        max_k16_mcnemar_p=max_k16_mcnemar_p,
    )
    failures = list(reasons)
    if require_strict_improvement:
        k5_f_delta, k5_f_p = _resolve_metric_p_and_delta(k5_metrics, prefix="fused")
        if k5_f_delta < min_k5_fused_delta - 1e-9:
            failures.append(f"k5_fused_delta={k5_f_delta*100:+.2f}pt<{min_k5_fused_delta*100:+.2f}pt")
        if k5_f_p >= max_k5_mcnemar_p:
            failures.append(f"k5_fused_mcnemar_p={k5_f_p:.4g}>={max_k5_mcnemar_p}")
    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "min_k16_fused_delta": min_k16_fused_delta,
            "min_k16_pure_delta": min_k16_pure_delta,
            "max_k16_mcnemar_p": max_k16_mcnemar_p,
            "min_k5_fused_delta": min_k5_fused_delta,
            "max_k5_mcnemar_p": max_k5_mcnemar_p,
        },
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


def evaluate_official_split_reports(
    split_reports: Mapping[str, Mapping[str, Any]],
    *,
    pooled_k16: Mapping[str, Any],
    pooled_k5: Mapping[str, Any],
    require_strict_improvement: bool = True,
    min_split_k16_fused_delta: float = 0.005,
    max_split_k16_mcnemar_p: float = 0.05,
    min_pooled_k16_fused_delta: float = 0.005,
    min_pooled_k16_pure_delta: float = 0.005,
    max_pooled_k16_mcnemar_p: float = 0.01,
    min_pooled_k5_fused_delta: float = 0.0025,
    max_pooled_k5_mcnemar_p: float = 0.05,
) -> dict[str, Any]:
    """Evaluate statistical & practical pass/fail criteria on official AJIMEE/Anthy reports.

    Rejects statistically meaningless +1 net flips via exact one-sided McNemar tests AND
    minimum practical effect sizes across BOTH individual primary splits and pooled primary
    benchmarks (``ajimee_v2_all + anthy_bidir``, N=2,375 disjoint rows).
    """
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
        for primary in ("ajimee_v2_all", "anthy_bidir"):
            rep16 = split_reports[primary]["k16"]
            f_delta, f_p = _resolve_metric_p_and_delta(rep16, prefix="fused")
            if f_delta < min_split_k16_fused_delta - 1e-9:
                failures.append(
                    f"Official {primary} (K=16) fused gain too small: "
                    f"{f_delta*100:+.2f}pt < {min_split_k16_fused_delta*100:+.2f}pt "
                    f"(W={rep16['fused_wins']}, L={rep16['fused_losses']})"
                )
            if f_p >= max_split_k16_mcnemar_p:
                failures.append(
                    f"Official {primary} (K=16) fused gain NOT statistically significant: "
                    f"exact McNemar one-sided p={f_p:.4g} >= {max_split_k16_mcnemar_p} "
                    f"(W={rep16['fused_wins']}, L={rep16['fused_losses']})"
                )

        p16_f_delta, p16_f_p = _resolve_metric_p_and_delta(pooled_k16, prefix="fused")
        p16_p_delta, p16_p_p = _resolve_metric_p_and_delta(pooled_k16, prefix="pure")
        if p16_f_delta < min_pooled_k16_fused_delta - 1e-9:
            failures.append(
                f"Official pooled primary K=16 fused gain too small: "
                f"{p16_f_delta*100:+.2f}pt < {min_pooled_k16_fused_delta*100:+.2f}pt"
            )
        if p16_f_p >= max_pooled_k16_mcnemar_p:
            failures.append(
                f"Official pooled primary K=16 fused NOT significant: "
                f"McNemar p={p16_f_p:.4g} >= {max_pooled_k16_mcnemar_p}"
            )
        if p16_p_delta < min_pooled_k16_pure_delta - 1e-9:
            failures.append(
                f"Official pooled primary K=16 pure LM gain too small: "
                f"{p16_p_delta*100:+.2f}pt < {min_pooled_k16_pure_delta*100:+.2f}pt"
            )
        if p16_p_p >= max_pooled_k16_mcnemar_p:
            failures.append(
                f"Official pooled primary K=16 pure LM NOT significant: "
                f"McNemar p={p16_p_p:.4g} >= {max_pooled_k16_mcnemar_p}"
            )

        p5_f_delta, p5_f_p = _resolve_metric_p_and_delta(pooled_k5, prefix="fused")
        if p5_f_delta < min_pooled_k5_fused_delta - 1e-9:
            failures.append(
                f"Official pooled primary K=5 fused gain too small: "
                f"{p5_f_delta*100:+.2f}pt < {min_pooled_k5_fused_delta*100:+.2f}pt"
            )
        if p5_f_p >= max_pooled_k5_mcnemar_p:
            failures.append(
                f"Official pooled primary K=5 fused NOT significant: "
                f"McNemar p={p5_f_p:.4g} >= {max_pooled_k5_mcnemar_p}"
            )

    return {
        "passed": len(failures) == 0,
        "status": "PASSED" if not failures else "FAILED",
        "failures": failures,
        "thresholds": {
            "min_split_k16_fused_delta": min_split_k16_fused_delta,
            "max_split_k16_mcnemar_p": max_split_k16_mcnemar_p,
            "min_pooled_k16_fused_delta": min_pooled_k16_fused_delta,
            "min_pooled_k16_pure_delta": min_pooled_k16_pure_delta,
            "max_pooled_k16_mcnemar_p": max_pooled_k16_mcnemar_p,
            "min_pooled_k5_fused_delta": min_pooled_k5_fused_delta,
            "max_pooled_k5_mcnemar_p": max_pooled_k5_mcnemar_p,
        },
        "pooled_primary": {
            "k16": dict(pooled_k16),
            "k5": dict(pooled_k5),
        },
        "splits": {k: dict(v) for k, v in split_reports.items()},
    }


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
    if require_k16_cache:
        mean_k_an = sum(len(r.candidates) for r, _ in splits_k16["anthy_bidir"]) / max(1, len(splits_k16["anthy_bidir"]))
        if mean_k_an <= 5.5:
            return {
                "passed": False,
                "status": "K16_DEGENERATED_TO_K5",
                "failures": [
                    f"Official Anthy K=16 average candidates is {mean_k_an:.2f} (<= 5.5); "
                    f"reading_to_nbest_k16.jsonl failed to expand Anthy candidates."
                ],
                "splits": {},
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

    base_model: torch.nn.Module | None = None
    base_res: dict[tuple[str, int], tuple[list[bool], list[bool], list[Row]]] = {}
    try:
        base_model = load_or_init_model(base_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
        for sname in splits_k16:
            base_res[(sname, 16)] = _eval_official_split_hits(base_model, tok, splits_k16[sname], s2_cfg, device, dtype, 16)
            base_res[(sname, 5)] = _eval_official_split_hits(base_model, tok, splits_k5[sname], s2_cfg, device, dtype, 5)
    finally:
        base_model = None
        _clear_accelerator_cache(device)

    cand_model: torch.nn.Module | None = None
    split_reports: dict[str, dict[str, Any]] = {}
    cand_res: dict[tuple[str, int], tuple[list[bool], list[bool], list[Row]]] = {}
    try:
        cand_model = load_or_init_model(cand_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
        for sname in splits_k16:
            cf16, cp16, rows16 = _eval_official_split_hits(cand_model, tok, splits_k16[sname], s2_cfg, device, dtype, 16)
            bf16, bp16, _ = base_res[(sname, 16)]
            cf5, cp5, rows5 = _eval_official_split_hits(cand_model, tok, splits_k5[sname], s2_cfg, device, dtype, 5)
            bf5, bp5, _ = base_res[(sname, 5)]
            cand_res[(sname, 16)] = (cf16, cp16, rows16)
            cand_res[(sname, 5)] = (cf5, cp5, rows5)
            split_reports[sname] = {
                "k16": summarize_paired_slices(rows16, [(sname, 0, len(rows16))], cf16, cp16, bf16, bp16),
                "k5": summarize_paired_slices(rows5, [(sname, 0, len(rows5))], cf5, cp5, bf5, bp5),
            }
    finally:
        cand_model = None
        _clear_accelerator_cache(device)

    # Disjoint primary pool: ajimee_v2_all (628) + anthy_bidir (1,747) = 2,375 independent rows
    p16_rows = list(cand_res[("ajimee_v2_all", 16)][2]) + list(cand_res[("anthy_bidir", 16)][2])
    n_aj16 = len(cand_res[("ajimee_v2_all", 16)][2])
    pooled_k16 = summarize_paired_slices(
        p16_rows,
        [("ajimee_v2_all", 0, n_aj16), ("anthy_bidir", n_aj16, len(p16_rows))],
        list(cand_res[("ajimee_v2_all", 16)][0]) + list(cand_res[("anthy_bidir", 16)][0]),
        list(cand_res[("ajimee_v2_all", 16)][1]) + list(cand_res[("anthy_bidir", 16)][1]),
        list(base_res[("ajimee_v2_all", 16)][0]) + list(base_res[("anthy_bidir", 16)][0]),
        list(base_res[("ajimee_v2_all", 16)][1]) + list(base_res[("anthy_bidir", 16)][1]),
    )

    p5_rows = list(cand_res[("ajimee_v2_all", 5)][2]) + list(cand_res[("anthy_bidir", 5)][2])
    n_aj5 = len(cand_res[("ajimee_v2_all", 5)][2])
    pooled_k5 = summarize_paired_slices(
        p5_rows,
        [("ajimee_v2_all", 0, n_aj5), ("anthy_bidir", n_aj5, len(p5_rows))],
        list(cand_res[("ajimee_v2_all", 5)][0]) + list(cand_res[("anthy_bidir", 5)][0]),
        list(cand_res[("ajimee_v2_all", 5)][1]) + list(cand_res[("anthy_bidir", 5)][1]),
        list(base_res[("ajimee_v2_all", 5)][0]) + list(base_res[("anthy_bidir", 5)][0]),
        list(base_res[("ajimee_v2_all", 5)][1]) + list(base_res[("anthy_bidir", 5)][1]),
    )

    return evaluate_official_split_reports(
        split_reports,
        pooled_k16=pooled_k16,
        pooled_k5=pooled_k5,
        require_strict_improvement=require_strict_improvement,
    )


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
    """Determine staging vs production release eligibility from ALL 6 hard gates (strictly fail-closed)."""
    staging_blockers: list[str] = []
    if stage1_5_gate is None:
        staging_blockers.append("stage1_5_gate_missing")
    else:
        s15_errs = validate_stage1_5_gate_report(stage1_5_gate, allow_failed_for_smoke=False)
        if s15_errs:
            staging_blockers.append("stage1_5_gate_failed")
    if wise_ft_gate_passed is not True:
        staging_blockers.append("wise_ft_gate_failed")
    if validate_holdout_gate_report(holdout_gate):
        staging_blockers.append("holdout_gate_failed")
    if validate_official_gate_report(official_gate):
        off_status = official_gate.get("status", "FAILED") if isinstance(official_gate, Mapping) else "INVALID"
        staging_blockers.append(f"official_benchmark_gate:{off_status}")
    # For staging, require GGUF metadata parity if GGUF was exported (do not allow broken GGUFs to stage!)
    gguf_status = str(gguf_gate.get("status", "FAILED")) if isinstance(gguf_gate, Mapping) else "INVALID"
    if gguf_status not in ("PASSED", "METADATA_OK_PENDING_CLI_ACCURACY"):
        staging_blockers.append(f"gguf_gate:{gguf_status}")

    prod_blockers = list(staging_blockers)
    if (
        not isinstance(gguf_gate, Mapping)
        or gguf_gate.get("passed") is not True
        or gguf_status != "PASSED"
        or bool(gguf_gate.get("failures"))
        or gguf_gate.get("accuracy_verified") is False
    ):
        tag = f"gguf_gate:{gguf_status}"
        if tag not in prod_blockers:
            prod_blockers.append(tag)
    if (
        not isinstance(pixel_gate, Mapping)
        or pixel_gate.get("passed") is not True
        or pixel_gate.get("status") != "PASSED"
        or bool(pixel_gate.get("failures"))
    ):
        pix_status = pixel_gate.get("status", "FAILED") if isinstance(pixel_gate, Mapping) else "INVALID"
        prod_blockers.append(f"pixel_device_gate:{pix_status}")

    return {
        "staging_upload_allowed": len(staging_blockers) == 0,
        "production_release_allowed": len(prod_blockers) == 0,
        "staging_blockers": staging_blockers,
        "production_blockers": prod_blockers,
    }


def _load_validated_stage1_5_gate_json(
    path: Path | None,
    *,
    expected_base_dir: Path | None = None,
    expected_s15_dir: Path | None = None,
) -> tuple[dict[str, Any] | None, str | None]:
    """Fail-closed loader for Stage 1.5 stage1_5_gate.json (verifies metrics, manifest digest & on-disk SHA-256)."""
    if path is None:
        return None, "missing_arg"
    if not path.is_file():
        return {"passed": False, "failures": [f"Missing stage1_5_gate.json: {path}"]}, "missing_file"
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except Exception as exc:
        return {"passed": False, "failures": [f"Corrupted stage1_5_gate.json ({path}): {exc}"]}, "corrupt_json"
    if not isinstance(loaded, dict):
        return {"passed": False, "failures": [f"Invalid stage1_5_gate.json root ({path})"]}, "invalid_root"

    schema_errs = validate_stage1_5_gate_report(loaded, allow_failed_for_smoke=False)
    if schema_errs:
        return {"passed": False, "failures": schema_errs}, "invalid_metrics_or_failed"

    eval_ckpt = loaded.get("evaluated_checkpoint")
    eval_sha = loaded.get("evaluated_checkpoint_sha256")
    eval_files = loaded.get("evaluated_checkpoint_files")
    if not isinstance(eval_ckpt, str) or not eval_ckpt.strip():
        return {
            "passed": False,
            "failures": [f"stage1_5_gate.json ({path}) missing evaluated_checkpoint path"],
        }, "missing_evaluated_checkpoint"
    ok_man, err_man = _validate_files_manifest_digest(eval_files, eval_sha)
    if not ok_man:
        return {
            "passed": False,
            "failures": [f"stage1_5_gate.json ({path}) invalid evaluated_checkpoint manifest: {err_man}"],
        }, f"invalid_checkpoint_manifest:{err_man}"

    # Verify on-disk checkpoint whenever expected_s15_dir is specified OR checkpoint dir exists locally
    # (also supports relocated directories where stage1_5_gate.json sits alongside the synced checkpoint).
    disk_dir: Path | None = expected_s15_dir
    if disk_dir is None:
        raw_p = Path(eval_ckpt.strip())
        if raw_p.is_dir():
            disk_dir = raw_p
        elif raw_p.name and raw_p.name != path.parent.name and (path.parent / raw_p.name).is_dir():
            disk_dir = path.parent / raw_p.name
        elif raw_p.name == path.parent.name and (path.parent / "config.json").is_file():
            disk_dir = path.parent

    if disk_dir is not None:
        ok_disk, err_disk = verify_checkpoint_fingerprint(
            disk_dir, expected_sha256=eval_sha, expected_files=eval_files
        )
        if not ok_disk:
            return {
                "passed": False,
                "failures": [f"stage1_5_gate.json checkpoint SHA-256 mismatch on {disk_dir}: {err_disk}"],
            }, f"checkpoint_sha256_mismatch:{err_disk}"

    if expected_base_dir is not None and expected_base_dir.is_dir():
        base_sha_saved = loaded.get("base_model_sha256")
        ok_base, base_err = verify_checkpoint_fingerprint(expected_base_dir, expected_sha256=base_sha_saved)
        if not ok_base:
            return {
                "passed": False,
                "failures": [f"stage1_5_gate.json base_model_sha256 mismatch: {base_err}"],
            }, "base_model_sha256_mismatch"

    return loaded, None


def _load_validated_wise_ft_report_json(
    path: Path | None,
    *,
    expected_cand_dir: Path | None = None,
    expected_base_dir: Path | None = None,
    expected_s15_sha256: str | None = None,
) -> tuple[bool, str | None]:
    """Fail-closed loader for Stage 3 wise_ft_sweep_report.json (recomputes WiSE-FT eligibility & verifies SHA-256)."""
    if path is None:
        return False, "missing_arg"
    if not path.is_file():
        return False, f"missing_file:{path}"
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
    except Exception as exc:
        return False, f"corrupt_json:{exc}"
    if not isinstance(loaded, dict):
        return False, "invalid_root"

    w_errs = validate_wise_ft_report(loaded, allow_failed_for_smoke=False)
    if w_errs:
        return False, f"invalid_or_failed_wise_ft:{'; '.join(w_errs)}"

    merged_sha = loaded.get("merged_checkpoint_sha256")
    merged_files = loaded.get("merged_checkpoint_files")
    ok_man, err_man = _validate_files_manifest_digest(merged_files, merged_sha)
    if not ok_man:
        return False, f"invalid_merged_manifest:{err_man}"

    if expected_cand_dir is not None:
        ok_m, err_m = verify_checkpoint_fingerprint(
            expected_cand_dir, expected_sha256=merged_sha, expected_files=merged_files
        )
        if not ok_m:
            return False, f"cand_model_sha256_mismatch:{err_m}"

    if expected_base_dir is not None and expected_base_dir.is_dir():
        ok_b, err_b = verify_checkpoint_fingerprint(
            expected_base_dir, expected_sha256=loaded.get("base_model_sha256")
        )
        if not ok_b:
            return False, f"base_model_sha256_mismatch:{err_b}"

    if expected_s15_sha256 is not None:
        saved_s15_sha = loaded.get("stage1_5_anchor_sha256")
        if not isinstance(saved_s15_sha, str) or saved_s15_sha != expected_s15_sha256:
            return False, f"stage1_5_anchor_sha256_mismatch(got={saved_s15_sha!r} vs expected={expected_s15_sha256[:12]})"

    return True, None


def main(argv: Sequence[str] | None = None) -> None:
    """Standalone release promotion verifier (Stage 1.5 + WiSE-FT + Holdout + Official + GGUF + Pixel)."""
    ap = argparse.ArgumentParser(description="Verify full Nazuna Semantic-K16 release gate before production promotion.")
    ap.add_argument("--tier", choices=("xsmall", "small"), required=True)
    ap.add_argument("--base-model-dir", type=Path, required=True)
    ap.add_argument("--cand-model-dir", type=Path, required=True)
    ap.add_argument("--stage2-config", type=Path, required=True)
    ap.add_argument("--holdout-dir", type=Path, required=True)
    ap.add_argument("--official-bench-dir", type=Path, required=True)
    ap.add_argument("--stage1-5-gate-json", type=Path, default=None, help="Saved Stage 1.5 stage1_5_gate.json report (REQUIRED for release).")
    ap.add_argument("--wise-ft-report-json", type=Path, default=None, help="Saved Stage 3 wise_ft_sweep_report.json report (REQUIRED for release).")
    ap.add_argument("--gguf-dir", type=Path, required=True)
    ap.add_argument("--cpp-cli", type=Path, default=None)
    ap.add_argument("--pixel-bench-report", type=Path, default=None)
    ap.add_argument("--pixel-target-quant", choices=("q4_k_m", "q8_0"), default="q4_k_m")
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--output-json", type=Path, required=True)
    args = ap.parse_args(argv)

    # Validate upstream Stage 1.5 & Stage 3 JSON reports + checkpoint SHA-256 bindings upfront!
    s15_gate_loaded, s15_load_err = _load_validated_stage1_5_gate_json(
        args.stage1_5_gate_json, expected_base_dir=args.base_model_dir
    )
    expected_s15_sha = (
        s15_gate_loaded.get("evaluated_checkpoint_sha256")
        if (s15_load_err is None and isinstance(s15_gate_loaded, Mapping))
        else None
    )
    wise_passed, wise_load_err = _load_validated_wise_ft_report_json(
        args.wise_ft_report_json,
        expected_cand_dir=args.cand_model_dir,
        expected_base_dir=args.base_model_dir,
        expected_s15_sha256=expected_s15_sha,
    )
    if s15_load_err is not None:
        print(f"[release-gate] Stage 1.5 report check: {s15_load_err}", flush=True)
    if wise_load_err is not None:
        print(f"[release-gate] Stage 3 WiSE-FT report check: {wise_load_err}", flush=True)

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

    base_m: torch.nn.Module | None = None
    try:
        base_m = load_or_init_model(args.base_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
        bf16, bp16 = validation_hits_batched(base_m, tok, hold_rows, s2_cfg, None, device, dtype)
        bf5, bp5 = validation_hits_batched(base_m, tok, hold_rows_k5, s2_cfg, None, device, dtype)
    finally:
        base_m = None
        _clear_accelerator_cache(device)

    cand_m: torch.nn.Module | None = None
    try:
        cand_m = load_or_init_model(args.cand_model_dir, tokenizer=tok).to(device=device, dtype=dtype).eval()
        cf16, cp16 = validation_hits_batched(cand_m, tok, hold_rows, s2_cfg, None, device, dtype)
        cf5, cp5 = validation_hits_batched(cand_m, tok, hold_rows_k5, s2_cfg, None, device, dtype)
    finally:
        cand_m = None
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
        stage1_5_gate=s15_gate_loaded,
        wise_ft_gate_passed=wise_passed,
        holdout_gate=hold_gate,
        official_gate=off_gate,
        gguf_gate=gguf_gate,
        pixel_gate=pix_gate,
    )
    out = {
        "tier": args.tier,
        "decision": decision,
        "stage1_5_gate": s15_gate_loaded,
        "stage1_5_load_error": s15_load_err,
        "wise_ft_gate_passed": wise_passed,
        "wise_ft_load_error": wise_load_err,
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
