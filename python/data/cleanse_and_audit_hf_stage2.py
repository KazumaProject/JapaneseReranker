"""Full-shard Stage 2 + Dev/Holdout Val Cleansing & 100%-Shard Forensic Audit for HF Dataset.

Fixes every single defect found by external & forensic review on ``KazumaNaka/nazuna-semantic-k16``:
  1. Exact model-input duplicates (171,318 rows -> **0**) inside Train, Dev Val, and Holdout Val.
  2. Conflicting gold labels on identical model inputs (547 keys / 2,420 rows -> **0**):
     drops ALL rows belonging to any conflicting ``(style, left, right, reading)`` OR
     conflicting non-style_orthography ``(left, right, reading)`` key, plus any ``style_bait``
     key that collides with ``style_orthography``.
  3. Ultra-short punctuation-only contexts (e.g. ``left='', right='。'``) on context-dependent
     pillars: requires ``>= 3`` non-punctuation/non-whitespace context characters.
  4. Cross-split leakage (Train vs Dev, Train vs Holdout, Dev vs Holdout -> **0** under ALL):
       - exact ``(style, left, right, reading, candidates)``
       - ``(style, left, right, reading)``
       - style-stripped ``(left, right, reading)``
       - exact ``left + gold + right`` (len >= 4)
       - ``>= 15``-char Rust Aho-Corasick substring match
       - B3 ``zero_ctx_short_k16`` reading disjointness
       - official benchmarks (AJIMEE v1=200, AJIMEE v2=628, Anthy=1747)
  5. Transitive Stage 1.5 zero-leak verification against ``pass0_leak_guard.json``:
     ensures every retained ``>= 15``-char Val text was already excluded during Pass 1 Stage 1.5!
  6. Runs a 100% ALL-SHARD verification pass (asserting literal 0 on every defect metric)
     before uploading cleaned shards and deleting any stale trailing shards on HF.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from huggingface_hub import CommitOperationDelete, HfApi, snapshot_download

from python.data.build_semantic_k16_v4 import (
    FastAhoLeakFilter,
    _extract_official_benchmark_texts,
)
from python.data.build_semantic_k16_vnext import (
    _FURIGANA_LEFT_END_RE,
    _FURIGANA_RIGHT_START_RE,
    _SPAM_KEYWORDS_RE,
)
from python.train.style import STYLE_FORMAL, STYLE_KANA

_PUNCT_SPACE_RE = re.compile(r"[。、！？!?…・「」『』（）()\[\]【】《》〈〉,:;.\-\s　]+")

# Pillar priority when deduplicating identical conflict-free inputs (higher = kept)
_PILLAR_PRIORITY: dict[str, int] = {
    "style_orthography_k16": 100,
    "style_bait_k16": 95,
    "sense_contrast_k16": 90,
    "hiragana_guard_k16": 85,
    "zero_ctx_short_k16": 80,
    "omission_flick_rescue_k16": 75,
    "omission_flick_guard_k16": 70,
    "homophone_zipf_k16": 60,
    "general_prose_k16": 50,
    "sumire_k16_replay": 40,
}


def _effective_context_len(left: str, right: str) -> int:
    return len(_PUNCT_SPACE_RE.sub("", left + right))


def _row_gold(r: dict[str, Any]) -> str:
    return str(r["candidates"][int(r["label"])])


def _row_full_text(r: dict[str, Any]) -> str:
    return f"{r['left']}{_row_gold(r)}{r['right']}"


def _is_basic_valid(r: dict[str, Any], official_lf: FastAhoLeakFilter, min_ctx_chars: int = 3) -> bool:
    cands = r.get("candidates") or []
    costs = r.get("viterbi_costs") or []
    lbl = int(r.get("label", -1))
    if not (2 <= len(cands) <= 16) or len(costs) != len(cands) or not (0 <= lbl < len(cands)):
        return False
    if any(not c for c in cands) or not all(math.isfinite(float(x)) for x in costs):
        return False
    lc = str(r.get("left", ""))
    rc = str(r.get("right", ""))
    p = str(r.get("pillar", ""))
    st = str(r.get("style", ""))
    if p != "zero_ctx_short_k16":
        if _effective_context_len(lc, rc) < min_ctx_chars:
            return False
    if p == "hiragana_guard_k16":
        if _FURIGANA_LEFT_END_RE.search(lc) or _FURIGANA_RIGHT_START_RE.search(rc):
            return False
    if p not in ("style_bait_k16", "style_orthography_k16"):
        if st in (STYLE_KANA, STYLE_FORMAL):
            return False
    full = _row_full_text(r)
    if _SPAM_KEYWORDS_RE.search(full) or official_lf.is_leaked(full):
        return False
    return True


def _cleanse_split_internal(
    rows: list[dict[str, Any]],
    official_lf: FastAhoLeakFilter,
    *,
    split_name: str,
    min_ctx_chars: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Remove invalid rows, ALL label-conflicting keys, and ALL duplicate inputs inside a split."""
    stats: dict[str, int] = Counter()
    stats["input_rows"] = len(rows)

    # 1. Basic structural / context-length / official-leak validity
    valid_rows: list[dict[str, Any]] = []
    for r in rows:
        if _is_basic_valid(r, official_lf, min_ctx_chars=min_ctx_chars):
            valid_rows.append(r)
        else:
            stats["dropped_basic_or_short_ctx"] += 1

    # 2. Identify ALL conflicting keys across:
    #    (a) slrr = (style, left, right, reading) -> gold must be 100% unique
    #    (b) non-style_orthography lrr = (left, right, reading) -> gold must be 100% unique
    #    (c) style_bait vs style_orthography collision on lrr
    slrr_golds: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
    non_ortho_lrr_golds: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    ortho_lrrs: set[tuple[str, str, str]] = set()
    bait_lrrs: set[tuple[str, str, str]] = set()

    for r in valid_rows:
        st, lc, rc, rd = str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"])
        gold = _row_gold(r)
        p = str(r["pillar"])
        slrr_golds[(st, lc, rc, rd)].add(gold)
        if p == "style_orthography_k16":
            ortho_lrrs.add((lc, rc, rd))
        else:
            non_ortho_lrr_golds[(lc, rc, rd)].add(gold)
            if p == "style_bait_k16":
                bait_lrrs.add((lc, rc, rd))

    bad_slrr = {k for k, gs in slrr_golds.items() if len(gs) > 1}
    bad_non_ortho_lrr = {k for k, gs in non_ortho_lrr_golds.items() if len(gs) > 1}
    bait_ortho_collision = ortho_lrrs & bait_lrrs

    # 3. Filter out conflicts and deduplicate:
    #    - For style_orthography_k16: keep 1 per slrr = (style, left, right, reading)
    #    - For ALL other pillars (including zero_ctx_short_k16): keep 1 per lrr = (left, right, reading)
    #      AND never share slrr with style_orthography_k16!
    best_ortho_by_slrr: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    best_other_by_lrr: dict[tuple[str, str, str], dict[str, Any]] = {}

    for r in valid_rows:
        st, lc, rc, rd = str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"])
        p = str(r["pillar"])
        slrr = (st, lc, rc, rd)
        lrr = (lc, rc, rd)

        if slrr in bad_slrr:
            stats["dropped_slrr_conflict"] += 1
            continue
        if p == "style_orthography_k16":
            if lrr in bait_ortho_collision:
                stats["dropped_bait_ortho_collision"] += 1
                continue
            if slrr not in best_ortho_by_slrr:
                best_ortho_by_slrr[slrr] = r
            else:
                stats["dropped_dup"] += 1
        else:
            if lrr in bad_non_ortho_lrr:
                stats["dropped_lrr_conflict"] += 1
                continue
            if p == "style_bait_k16" and lrr in bait_ortho_collision:
                stats["dropped_bait_ortho_collision"] += 1
                continue
            prev = best_other_by_lrr.get(lrr)
            if prev is None:
                best_other_by_lrr[lrr] = r
            else:
                stats["dropped_dup"] += 1
                if _PILLAR_PRIORITY.get(p, 0) > _PILLAR_PRIORITY.get(str(prev["pillar"]), 0):
                    best_other_by_lrr[lrr] = r

    # Prevent any remaining exact slrr overlap between style_orthography and non-ortho rows
    ortho_slrr_set = set(best_ortho_by_slrr.keys())
    cleaned: list[dict[str, Any]] = list(best_ortho_by_slrr.values())
    for r in best_other_by_lrr.values():
        slrr = (str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"]))
        if slrr in ortho_slrr_set:
            stats["dropped_dup"] += 1
            continue
        cleaned.append(r)

    stats["output_rows"] = len(cleaned)
    print(f"[cleanse:{split_name}] {dict(stats)}", flush=True)
    return cleaned, dict(stats)


def verify_zero_defects_all_shards(
    train_dir: Path,
    dev_dir: Path,
    holdout_dir: Path,
    official_lf: FastAhoLeakFilter,
    pass0_val_lf: FastAhoLeakFilter | None = None,
) -> dict[str, Any]:
    """100% ALL-SHARD verification asserting literal 0 on EVERY duplicate, conflict, and leak."""
    def _load(d: Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for pf in sorted(d.glob("*.parquet")):
            out.extend(pq.read_table(pf).to_pylist())
        return out

    dev_rows = _load(dev_dir)
    hold_rows = _load(holdout_dir)
    tr_rows = _load(train_dir)

    def _audit_single(rows: list[dict[str, Any]], name: str) -> dict[str, Any]:
        ex_cnt = Counter()
        slrr_cnt = Counter()
        slrr_golds: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        non_ortho_lrr_golds: dict[tuple[str, str, str], set[str]] = defaultdict(set)
        lrr_set: set[tuple[str, str, str]] = set()
        slrr_set: set[tuple[str, str, str, str]] = set()
        full_set: set[str] = set()
        b3_rds: set[str] = set()
        short_ctx = 0
        official_hits = 0
        spam_hits = 0
        furigana_hits = 0
        bad_style_hits = 0
        bad_schema = 0
        pass0_uncovered = 0
        pillars = Counter()
        tiers = Counter()

        for r in rows:
            p = str(r.get("pillar", ""))
            pillars[p] += 1
            tiers[int(r.get("distill_tier", -1))] += 1
            cands = r.get("candidates") or []
            costs = r.get("viterbi_costs") or []
            lbl = int(r.get("label", -1))
            if not (2 <= len(cands) <= 16) or len(costs) != len(cands) or not (0 <= lbl < len(cands)):
                bad_schema += 1
                continue
            st, lc, rc, rd = str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"])
            gold = str(cands[lbl])
            full = f"{lc}{gold}{rc}"
            if p != "zero_ctx_short_k16" and _effective_context_len(lc, rc) < 3:
                short_ctx += 1
            if official_lf.is_leaked(full):
                official_hits += 1
            if _SPAM_KEYWORDS_RE.search(full):
                spam_hits += 1
            if p == "hiragana_guard_k16" and (_FURIGANA_LEFT_END_RE.search(lc) or _FURIGANA_RIGHT_START_RE.search(rc)):
                furigana_hits += 1
            if p not in ("style_bait_k16", "style_orthography_k16") and st in (STYLE_KANA, STYLE_FORMAL):
                bad_style_hits += 1
            if pass0_val_lf is not None and name != "train" and len(full) >= 15 and not pass0_val_lf.is_leaked(full):
                pass0_uncovered += 1

            ex_k = (st, lc, rc, rd, tuple(cands))
            slrr_k = (st, lc, rc, rd)
            lrr_k = (lc, rc, rd)
            ex_cnt[ex_k] += 1
            slrr_cnt[slrr_k] += 1
            slrr_golds[slrr_k].add(gold)
            if p != "style_orthography_k16":
                non_ortho_lrr_golds[lrr_k].add(gold)
            lrr_set.add(lrr_k)
            slrr_set.add(slrr_k)
            if len(full) >= 4:
                full_set.add(full)
            if p == "zero_ctx_short_k16":
                b3_rds.add(rd)

        return {
            "rows": len(rows),
            "pillars": dict(pillars),
            "tiers": {str(k): v for k, v in sorted(tiers.items())},
            "exact_dups": sum(c - 1 for c in ex_cnt.values() if c > 1),
            "slrr_dups": sum(c - 1 for c in slrr_cnt.values() if c > 1),
            "slrr_label_conflicts": sum(1 for gs in slrr_golds.values() if len(gs) > 1),
            "non_ortho_lrr_label_conflicts": sum(1 for gs in non_ortho_lrr_golds.values() if len(gs) > 1),
            "short_ctx_lt3": short_ctx,
            "official_leaks": official_hits,
            "spam_hits": spam_hits,
            "furigana_hits": furigana_hits,
            "bad_style_hits": bad_style_hits,
            "bad_schema": bad_schema,
            "pass0_s15_guard_uncovered": pass0_uncovered,
            "_lrr_set": lrr_set,
            "_slrr_set": slrr_set,
            "_full_set": full_set,
            "_b3_rds": b3_rds,
        }

    dev_m = _audit_single(dev_rows, "dev_val")
    hold_m = _audit_single(hold_rows, "holdout_val")
    tr_m = _audit_single(tr_rows, "train")

    # Cross-split exact, lrr, full_text, B3 reading, and >=15-char substring checks!
    dev_sub_lf = FastAhoLeakFilter([_row_full_text(r) for r in dev_rows])
    hold_sub_lf = FastAhoLeakFilter([_row_full_text(r) for r in hold_rows])

    tr_sub_dev = sum(1 for r in tr_rows if dev_sub_lf.is_leaked(_row_full_text(r)))
    tr_sub_hold = sum(1 for r in tr_rows if hold_sub_lf.is_leaked(_row_full_text(r)))
    dev_sub_hold = sum(1 for r in dev_rows if hold_sub_lf.is_leaked(_row_full_text(r)))

    cross = {
        "train_dev_slrr_overlap": len(tr_m["_slrr_set"] & dev_m["_slrr_set"]),
        "train_dev_lrr_overlap": len(tr_m["_lrr_set"] & dev_m["_lrr_set"]),
        "train_dev_fulltext_overlap": len(tr_m["_full_set"] & dev_m["_full_set"]),
        "train_dev_substring15_leaks": tr_sub_dev,
        "train_dev_b3_reading_overlap": len(tr_m["_b3_rds"] & dev_m["_b3_rds"]),
        "train_holdout_slrr_overlap": len(tr_m["_slrr_set"] & hold_m["_slrr_set"]),
        "train_holdout_lrr_overlap": len(tr_m["_lrr_set"] & hold_m["_lrr_set"]),
        "train_holdout_fulltext_overlap": len(tr_m["_full_set"] & hold_m["_full_set"]),
        "train_holdout_substring15_leaks": tr_sub_hold,
        "train_holdout_b3_reading_overlap": len(tr_m["_b3_rds"] & hold_m["_b3_rds"]),
        "dev_holdout_slrr_overlap": len(dev_m["_slrr_set"] & hold_m["_slrr_set"]),
        "dev_holdout_lrr_overlap": len(dev_m["_lrr_set"] & hold_m["_lrr_set"]),
        "dev_holdout_fulltext_overlap": len(dev_m["_full_set"] & hold_m["_full_set"]),
        "dev_holdout_substring15_leaks": dev_sub_hold,
        "dev_holdout_b3_reading_overlap": len(dev_m["_b3_rds"] & hold_m["_b3_rds"]),
    }

    report = {
        "train": {k: v for k, v in tr_m.items() if not k.startswith("_")},
        "dev_val": {k: v for k, v in dev_m.items() if not k.startswith("_")},
        "holdout_val": {k: v for k, v in hold_m.items() if not k.startswith("_")},
        "cross_split": cross,
        "defects": [],
    }
    for sname in ("train", "dev_val", "holdout_val"):
        for mk in (
            "exact_dups",
            "slrr_dups",
            "slrr_label_conflicts",
            "non_ortho_lrr_label_conflicts",
            "short_ctx_lt3",
            "official_leaks",
            "spam_hits",
            "furigana_hits",
            "bad_style_hits",
            "bad_schema",
            "pass0_s15_guard_uncovered",
        ):
            val = report[sname][mk]
            if val != 0:
                report["defects"].append(f"{sname}.{mk}={val}")
    for ck, cv in cross.items():
        if cv != 0:
            report["defects"].append(f"cross_split.{ck}={cv}")
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Cleanse & 100%-shard audit HF Stage 2 + Dev/Holdout Val.")
    ap.add_argument("--hf-repo", type=str, default="KazumaNaka/nazuna-semantic-k16")
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--pass0-guard-json", type=Path, default=None)
    ap.add_argument("--shard-size", type=int, default=25000)
    ap.add_argument("--seed", type=int, default=606)
    ap.add_argument("--upload", action="store_true")
    args = ap.parse_args()

    t0 = time.monotonic()
    rng = random.Random(args.seed)
    dl_dir = args.work_dir / "hf_raw_snapshot"
    clean_dir = args.work_dir / "cleaned_out"
    if clean_dir.exists():
        shutil.rmtree(clean_dir)
    (clean_dir / "stage2_k16_val").mkdir(parents=True, exist_ok=True)
    (clean_dir / "stage2_k16_holdout").mkdir(parents=True, exist_ok=True)
    (clean_dir / "stage2_k16_raw").mkdir(parents=True, exist_ok=True)

    print(f"[1/6] Downloading ALL Stage 2 raw + Dev Val + Holdout Val shards from {args.hf_repo}...", flush=True)
    snapshot_download(
        repo_id=args.hf_repo,
        repo_type="dataset",
        allow_patterns=["stage2_k16_raw/*.parquet", "stage2_k16_val/*.parquet", "stage2_k16_holdout/*.parquet"],
        local_dir=str(dl_dir),
    )

    bench_texts, bench_counts = _extract_official_benchmark_texts()
    official_lf = FastAhoLeakFilter(bench_texts)
    print(f"[2/6] Official benchmarks loaded: {bench_counts}", flush=True)

    pass0_val_lf: FastAhoLeakFilter | None = None
    if args.pass0_guard_json and args.pass0_guard_json.is_file():
        g = json.loads(args.pass0_guard_json.read_text(encoding="utf-8"))
        pass0_val_lf = FastAhoLeakFilter(g.get("val_source_sentences", []))
        print(f"[2/6] Loaded pass0 Stage 1.5 leak guard ({len(pass0_val_lf)} source sentences)", flush=True)

    # Load Val slices preserving original slice filenames
    def _load_slices(d: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for pf in sorted(d.glob("*.parquet")):
            for r in pq.read_table(pf).to_pylist():
                r["_slice_name"] = pf.stem
                rows.append(r)
        return rows

    dev_raw = _load_slices(dl_dir / "stage2_k16_val")
    hold_raw = _load_slices(dl_dir / "stage2_k16_holdout")

    # Cleanse Holdout first, then Dev (enforcing zero Dev∩Holdout overlap!), and ensure Stage 1.5 guard coverage
    hold_clean, _ = _cleanse_split_internal(hold_raw, official_lf, split_name="holdout_val")
    if pass0_val_lf is not None:
        before = len(hold_clean)
        hold_clean = [r for r in hold_clean if len(_row_full_text(r)) < 15 or pass0_val_lf.is_leaked(_row_full_text(r))]
        print(f"[3/6] Holdout Stage 1.5 transitive guard filter: {before} -> {len(hold_clean)}", flush=True)

    hold_slrr = {(str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"])) for r in hold_clean}
    hold_lrr = {(str(r["left"]), str(r["right"]), str(r["reading"])) for r in hold_clean}
    hold_full = {_row_full_text(r) for r in hold_clean if len(_row_full_text(r)) >= 4}
    hold_b3 = {str(r["reading"]) for r in hold_clean if r["pillar"] == "zero_ctx_short_k16"}
    hold_sub_lf = FastAhoLeakFilter([_row_full_text(r) for r in hold_clean])

    dev_clean, _ = _cleanse_split_internal(dev_raw, official_lf, split_name="dev_val")
    dev_final: list[dict[str, Any]] = []
    dev_dropped_cross = 0
    for r in dev_clean:
        ft = _row_full_text(r)
        if pass0_val_lf is not None and len(ft) >= 15 and not pass0_val_lf.is_leaked(ft):
            dev_dropped_cross += 1
            continue
        slrr = (str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"]))
        lrr = (str(r["left"]), str(r["right"]), str(r["reading"]))
        if (
            slrr in hold_slrr
            or lrr in hold_lrr
            or (len(ft) >= 4 and ft in hold_full)
            or hold_sub_lf.is_leaked(ft)
            or (r["pillar"] == "zero_ctx_short_k16" and str(r["reading"]) in hold_b3)
        ):
            dev_dropped_cross += 1
            continue
        dev_final.append(r)
    print(f"[3/6] Dev after Holdout/S1.5 isolation: {len(dev_clean)} -> {len(dev_final)} (dropped {dev_dropped_cross})", flush=True)

    # Write cleaned Val slices (dropping temp _slice_name)
    for split_rows, out_sub in ((dev_final, clean_dir / "stage2_k16_val"), (hold_clean, clean_dir / "stage2_k16_holdout")):
        by_slice: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in split_rows:
            sn = r.pop("_slice_name")
            by_slice[sn].append(r)
        for sn, lst in sorted(by_slice.items()):
            pq.write_table(pa.Table.from_pylist(lst), out_sub / f"{sn}.parquet", compression="zstd")

    # Build combined Val exclusion structures for Train
    all_val_rows = dev_final + hold_clean
    val_slrr = {(str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"])) for r in all_val_rows}
    val_lrr = {(str(r["left"]), str(r["right"]), str(r["reading"])) for r in all_val_rows}
    val_full = {_row_full_text(r) for r in all_val_rows if len(_row_full_text(r)) >= 4}
    val_b3 = {str(r["reading"]) for r in all_val_rows if r["pillar"] == "zero_ctx_short_k16"}
    val_sub_lf = FastAhoLeakFilter([_row_full_text(r) for r in all_val_rows])

    # Load ALL 152 Train shards
    print("[4/6] Loading & cleansing ALL Stage 2 Train shards...", flush=True)
    tr_raw: list[dict[str, Any]] = []
    old_train_files = sorted((dl_dir / "stage2_k16_raw").glob("*.parquet"))
    for pf in old_train_files:
        tr_raw.extend(pq.read_table(pf).to_pylist())
    print(f"[4/6] Loaded {len(tr_raw):,} raw Train rows across {len(old_train_files)} shards", flush=True)

    tr_clean, _ = _cleanse_split_internal(tr_raw, official_lf, split_name="train")
    del tr_raw

    # Strip ANY Train row colliding with Dev or Holdout under ANY criterion
    tr_final: list[dict[str, Any]] = []
    tr_val_drop = Counter()
    for r in tr_clean:
        slrr = (str(r["style"]), str(r["left"]), str(r["right"]), str(r["reading"]))
        lrr = (str(r["left"]), str(r["right"]), str(r["reading"]))
        ft = _row_full_text(r)
        if slrr in val_slrr:
            tr_val_drop["slrr"] += 1
            continue
        if lrr in val_lrr:
            tr_val_drop["lrr"] += 1
            continue
        if len(ft) >= 4 and ft in val_full:
            tr_val_drop["fulltext"] += 1
            continue
        if val_sub_lf.is_leaked(ft):
            tr_val_drop["sub15"] += 1
            continue
        if r["pillar"] == "zero_ctx_short_k16" and str(r["reading"]) in val_b3:
            tr_val_drop["b3_rd"] += 1
            continue
        tr_final.append(r)
    del tr_clean
    print(f"[4/6] Train after Val isolation: {len(tr_final):,} rows (dropped vs Val: {dict(tr_val_drop)})", flush=True)

    # Shuffle globally & repack into balanced 25,000-row Zstd Parquet shards
    rng.shuffle(tr_final)
    new_shard_names: list[str] = []
    for s_idx, off in enumerate(range(0, len(tr_final), args.shard_size)):
        chunk = tr_final[off : off + args.shard_size]
        sname = f"shard_{s_idx:03d}.parquet"
        pq.write_table(pa.Table.from_pylist(chunk), clean_dir / "stage2_k16_raw" / sname, compression="zstd")
        new_shard_names.append(sname)
    del tr_final
    print(f"[4/6] Repacked clean Train into {len(new_shard_names)} balanced shards", flush=True)

    # 100% ALL-SHARD verification BEFORE touching HF!
    print("[5/6] Running 100% ALL-SHARD zero-defect verification...", flush=True)
    report = verify_zero_defects_all_shards(
        clean_dir / "stage2_k16_raw",
        clean_dir / "stage2_k16_val",
        clean_dir / "stage2_k16_holdout",
        official_lf,
        pass0_val_lf=pass0_val_lf,
    )
    (clean_dir / "full_shard_audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if report["defects"]:
        raise SystemExit(f"CLEANSE AUDIT FAILED with {len(report['defects'])} defects: {report['defects']}")
    print("=== 100% ALL-SHARD ZERO-DEFECT VERIFICATION PASSED (0 DUP / 0 CONFLICT / 0 LEAK) ===", flush=True)

    if args.upload:
        print(f"[6/6] Uploading cleaned Stage 2 + Dev/Holdout shards to {args.hf_repo}...", flush=True)
        api = HfApi()
        api.upload_folder(
            folder_path=str(clean_dir / "stage2_k16_val"),
            path_in_repo="stage2_k16_val",
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"Replace Dev Selection Val with 0-dup/0-conflict/0-leak cleansed slices ({report['dev_val']['rows']} rows)",
        )
        api.upload_folder(
            folder_path=str(clean_dir / "stage2_k16_holdout"),
            path_in_repo="stage2_k16_holdout",
            repo_id=args.hf_repo,
            repo_type="dataset",
            commit_message=f"Replace Untouched Holdout Val with 0-dup/0-conflict/0-leak cleansed slices ({report['holdout_val']['rows']} rows)",
        )
        # Upload repacked Stage 2 raw shards in batches of 20 (<=8 commits)
        for off in range(0, len(new_shard_names), 20):
            batch = new_shard_names[off : off + 20]
            api.upload_folder(
                folder_path=str(clean_dir / "stage2_k16_raw"),
                path_in_repo="stage2_k16_raw",
                repo_id=args.hf_repo,
                repo_type="dataset",
                allow_patterns=batch,
                commit_message=f"Upload cleansed v4.2 stage2_k16_raw ({batch[0]}..{batch[-1]})",
            )
        # Delete any trailing stale shard files on HF if shard count decreased
        old_names = {p.name for p in old_train_files}
        stale = sorted(old_names - set(new_shard_names))
        if stale:
            api.create_commit(
                repo_id=args.hf_repo,
                repo_type="dataset",
                operations=[CommitOperationDelete(path_in_repo=f"stage2_k16_raw/{s}") for s in stale],
                commit_message=f"Remove {len(stale)} stale trailing stage2_k16_raw shards after deduplication",
            )
            print(f"[6/6] Deleted {len(stale)} stale trailing shards on HF: {stale}", flush=True)

    print(f"[done] Total elapsed: {time.monotonic() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
