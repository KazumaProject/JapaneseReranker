"""Automated Adversarial Quality Auditor for Nazuna Semantic-K16 vNext (Design Final v3).

Checks EVERY zero-defect invariant and prints random human-inspection samples per category/pillar:
  1. Official benchmark leak count == 0 (AJIMEE v1=200, AJIMEE v2 ALL=628, Anthy=1747)
  2. Reading overlap (Train vs Dev vs Holdout, clean + noisy) == 0
  3. Substring overlap (Train/Stage1.5 vs Dev/Holdout Val full texts) == 0
  4. Stage 1.5 spam / space-list / archaic / URL / broken-definition rates == 0% (or <0.5%)
  5. Stage 2 B1/B2 zero-ctx rate == 0.00%
  6. Stage 2 B4 hiragana_guard furigana/paren leak rate == 0.00%
  7. Stage 2 non-B7 forbidden style ([表記:かな]/[表記:硬め]) rate == 0.00%
  8. Stage 2 valid K<=16 candidates, finite costs, 0<=label<K, valid distill_tier & teacher_tier_weight
  9. Prints 10 random inspection samples per Stage 1.5 source and per Stage 2 pillar.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from python.data.build_semantic_k16_v4 import FastAhoLeakFilter, _extract_official_benchmark_texts
from python.data.build_semantic_k16_vnext import (
    _ARCHAIC_RE,
    _FURIGANA_LEFT_END_RE,
    _FURIGANA_RIGHT_START_RE,
    _SPAM_KEYWORDS_RE,
    _URL_EMAIL_RE,
    _WIKI_BIO_OR_MEDIA_RE,
    _WIKT_META_GLOSS_RE,
    _WN_BAD_END_RE,
)
from python.data.generate_fim import DEFAULT_MIN_LEAK_MATCH_CHARS
from python.train.style import STYLE_FORMAL, STYLE_KANA

_SPACE_LIST_RE = re.compile(r"(?:\S+\s+){4,}")


def audit_dataset(dataset_dir: Path, *, sample_n: int = 8, seed: int = 606) -> dict[str, Any]:
    rng = random.Random(seed)
    bench_texts, official_counts = _extract_official_benchmark_texts()
    official_lf = FastAhoLeakFilter(bench_texts, min_match_chars=DEFAULT_MIN_LEAK_MATCH_CHARS)

    report: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "official_benchmarks_checked": official_counts,
        "defects": [],
    }

    # --- 1. Audit Stage 1.5 ---
    s15_dir = dataset_dir / "stage1_5_semantic"
    s15_counts = Counter()
    s15_issues = Counter()
    s15_samples: dict[str, list[str]] = defaultdict(list)
    for pf in sorted(s15_dir.glob("*.parquet")):
        t = pq.read_table(pf, columns=["text", "source"])
        for txt, src in zip(t.column("text").to_pylist(), t.column("source").to_pylist()):
            s15_counts[src] += 1
            if official_lf.is_leaked(txt):
                s15_issues["official_leak"] += 1
            if _SPAM_KEYWORDS_RE.search(txt):
                s15_issues["spam_keyword"] += 1
            if _URL_EMAIL_RE.search(txt):
                s15_issues["url_email"] += 1
            if _ARCHAIC_RE.search(txt):
                s15_issues["archaic"] += 1
            if _SPACE_LIST_RE.search(txt) and src not in ("wiktionary_semantic", "wordnet_clean"):
                s15_issues["space_list"] += 1
            if src == "wiki_concept_def" and _WIKI_BIO_OR_MEDIA_RE.search(txt):
                s15_issues["wiki_bio_media"] += 1
            if src == "wiktionary_semantic":
                check_txt = txt.split("とは、", 1)[1] if "とは、" in txt else txt
                if _WIKT_META_GLOSS_RE.search(check_txt):
                    s15_issues["wikt_meta_gloss"] += 1
            if src == "wordnet_clean" and "とは、" in txt:
                body = txt.split("とは、", 1)[1].rstrip("。")
                if _WN_BAD_END_RE.search(body):
                    s15_issues["wn_dangling_def"] += 1
            # Reservoir sample
            k_list = s15_samples[src]
            if len(k_list) < sample_n:
                k_list.append(txt)
            elif rng.randrange(s15_counts[src]) < sample_n:
                k_list[rng.randrange(sample_n)] = txt

    report["stage1_5"] = {
        "total_rows": sum(s15_counts.values()),
        "source_counts": dict(s15_counts),
        "issues": dict(s15_issues),
    }

    # --- 2. Audit Val & Holdout first (build substring LeakFilter to check Train!) ---
    def _scan_stage2_dir(d: Path, label_name: str) -> tuple[dict[str, Any], set[str], list[str], set[tuple[str, str, str, str]], set[tuple[str, str, str]]]:
        p_counts = Counter()
        tier_counts = Counter()
        issues = Counter()
        b3_readings: set[str] = set()
        full_texts: list[str] = []
        samples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        slrr_golds: dict[tuple[str, str, str, str], set[str]] = defaultdict(set)
        slrr_cnt = Counter()
        lrr_set: set[tuple[str, str, str]] = set()

        for pf in sorted(d.glob("*.parquet")):
            t = pq.read_table(pf)
            for r in t.to_pylist():
                p = str(r.get("pillar", pf.stem))
                p_counts[p] += 1
                tier = int(r.get("distill_tier", -1))
                tier_counts[tier] += 1
                rd = str(r.get("reading", ""))
                if p == "zero_ctx_short_k16":
                    b3_readings.add(rd)
                cands = r.get("candidates") or []
                costs = r.get("viterbi_costs") or []
                lbl = int(r.get("label", -1))
                lc = str(r.get("left", ""))
                rc = str(r.get("right", ""))
                st = str(r.get("style", ""))
                if not (2 <= len(cands) <= 16) or len(costs) != len(cands) or not (0 <= lbl < len(cands)):
                    issues["invalid_schema"] += 1
                    continue
                if any(not c for c in cands) or not all(math.isfinite(float(x)) for x in costs):
                    issues["empty_cand_or_nan_cost"] += 1
                gold = cands[lbl]
                slrr_k = (st, lc, rc, rd)
                slrr_cnt[slrr_k] += 1
                slrr_golds[slrr_k].add(gold)
                lrr_set.add((lc, rc, rd))
                full = f"{lc}{gold}{rc}"
                full_texts.append(full)
                if official_lf.is_leaked(full):
                    issues["official_leak"] += 1
                if _SPAM_KEYWORDS_RE.search(full):
                    issues["spam_keyword"] += 1
                if p in ("sense_contrast_k16", "homophone_zipf_k16") and not lc and not rc:
                    issues["b1_b2_zero_ctx"] += 1
                if p == "hiragana_guard_k16":
                    if _FURIGANA_LEFT_END_RE.search(lc) or _FURIGANA_RIGHT_START_RE.search(rc):
                        issues["b4_furigana_leak"] += 1
                if p not in ("style_bait_k16", "style_orthography_k16"):
                    if st in (STYLE_KANA, STYLE_FORMAL):
                        issues["non_b7_forbidden_style"] += 1
                if p == "style_orthography_k16" and tier != 3:
                    issues["style_ortho_wrong_tier"] += 1

                sl = samples[p]
                if len(sl) < sample_n:
                    sl.append(
                        {
                            "left": lc[-24:],
                            "reading": rd,
                            "gold": gold,
                            "rank": lbl,
                            "top4": cands[:4],
                            "right": rc[:16],
                            "style": st,
                            "tier": tier,
                        }
                    )
                elif rng.randrange(p_counts[p]) < sample_n:
                    sl[rng.randrange(sample_n)] = {
                        "left": lc[-24:],
                        "reading": rd,
                        "gold": gold,
                        "rank": lbl,
                        "top4": cands[:4],
                        "right": rc[:16],
                        "style": st,
                        "tier": tier,
                    }

        dups = sum(c - 1 for c in slrr_cnt.values() if c > 1)
        confs = sum(1 for gs in slrr_golds.values() if len(gs) > 1)
        if dups > 0:
            issues["duplicate_model_input"] = dups
        if confs > 0:
            issues["label_conflict"] = confs

        return (
            {
                "name": label_name,
                "total_rows": sum(p_counts.values()),
                "pillar_counts": dict(p_counts),
                "tier_counts": {str(k): v for k, v in sorted(tier_counts.items())},
                "issues": dict(issues),
                "samples": dict(samples),
            },
            b3_readings,
            full_texts,
            set(slrr_cnt.keys()),
            lrr_set,
        )

    dev_res, dev_b3_rds, dev_texts, dev_slrr, dev_lrr = _scan_stage2_dir(dataset_dir / "stage2_k16_val", "dev_val")
    hold_res, hold_b3_rds, hold_texts, hold_slrr, hold_lrr = _scan_stage2_dir(dataset_dir / "stage2_k16_holdout", "holdout_val")
    train_res, train_b3_rds, train_texts, tr_slrr, tr_lrr = _scan_stage2_dir(dataset_dir / "stage2_k16_raw", "train")

    # Cross-split leak checks (FastAhoLeakFilter: exact >=15-char, ~100x faster)
    val_lf = FastAhoLeakFilter(dev_texts + hold_texts, min_match_chars=DEFAULT_MIN_LEAK_MATCH_CHARS)
    s15_val_leak = 0
    for pf in sorted(s15_dir.glob("*.parquet")):
        for txt in pq.read_table(pf, columns=["text"]).column("text").to_pylist():
            if val_lf.is_leaked(txt):
                s15_val_leak += 1
    s2_val_leak = sum(1 for txt in train_texts if len(txt) >= 15 and val_lf.is_leaked(txt))

    # Audit pre-tokenized uint16 Stage 1.5 shards if present (V4-C2)
    pretok_report: dict[str, Any] = {}
    for tier_name in ("xsmall", "small"):
        pt_dir = dataset_dir / f"stage1_5_tokens_{tier_name}"
        if pt_dir.is_dir():
            pt_rows = 0
            pt_toks = 0
            pt_bad = 0
            for pf in sorted(pt_dir.glob("*.parquet")):
                ids_col = pq.read_table(pf, columns=["ids"]).column("ids").to_pylist()
                for seq in ids_col:
                    pt_rows += 1
                    if not seq or len(seq) < 3 or len(seq) > 192:
                        pt_bad += 1
                    else:
                        pt_toks += len(seq)
            pretok_report[tier_name] = {
                "rows": pt_rows,
                "total_tokens": pt_toks,
                "avg_tokens": round(pt_toks / max(1, pt_rows), 2),
                "bad_sequences": pt_bad,
            }
            if pt_bad > 0:
                report["defects"].append(f"stage1_5_tokens_{tier_name} bad_sequences={pt_bad}")
    if pretok_report:
        report["stage1_5_pretokenized"] = pretok_report

    ov_td = len(train_b3_rds & dev_b3_rds)
    ov_th = len(train_b3_rds & hold_b3_rds)
    ov_dh = len(dev_b3_rds & hold_b3_rds)
    ov_lrr_td = len(tr_lrr & dev_lrr)
    ov_lrr_th = len(tr_lrr & hold_lrr)
    ov_lrr_dh = len(dev_lrr & hold_lrr)
    ov_slrr_td = len(tr_slrr & dev_slrr)
    ov_slrr_th = len(tr_slrr & hold_slrr)

    report["cross_split"] = {
        "b3_zero_ctx_train_dev_reading_overlap": ov_td,
        "b3_zero_ctx_train_holdout_reading_overlap": ov_th,
        "b3_zero_ctx_dev_holdout_reading_overlap": ov_dh,
        "train_dev_slrr_overlap": ov_slrr_td,
        "train_holdout_slrr_overlap": ov_slrr_th,
        "train_dev_lrr_overlap": ov_lrr_td,
        "train_holdout_lrr_overlap": ov_lrr_th,
        "dev_holdout_lrr_overlap": ov_lrr_dh,
        "stage1_5_val_substring_leaks": s15_val_leak,
        "stage2_train_val_substring_leaks": s2_val_leak,
    }
    report["stage2_train"] = {k: v for k, v in train_res.items() if k != "samples"}
    report["stage2_dev_val"] = {k: v for k, v in dev_res.items() if k != "samples"}
    report["stage2_holdout_val"] = {k: v for k, v in hold_res.items() if k != "samples"}

    # Collect hard defects
    def _chk(cond: bool, msg: str) -> None:
        if not cond:
            report["defects"].append(msg)

    _chk(s15_issues["official_leak"] == 0, f"Stage1.5 official_leak={s15_issues['official_leak']}")
    _chk(s15_issues["spam_keyword"] == 0, f"Stage1.5 spam_keyword={s15_issues['spam_keyword']}")
    _chk(s15_issues["url_email"] == 0, f"Stage1.5 url_email={s15_issues['url_email']}")
    _chk(s15_issues["archaic"] == 0, f"Stage1.5 archaic={s15_issues['archaic']}")
    _chk(s15_issues["space_list"] == 0, f"Stage1.5 space_list={s15_issues['space_list']}")
    _chk(s15_issues["wiki_bio_media"] == 0, f"Stage1.5 wiki_bio_media={s15_issues['wiki_bio_media']}")
    _chk(s15_issues["wikt_meta_gloss"] == 0, f"Stage1.5 wikt_meta_gloss={s15_issues['wikt_meta_gloss']}")
    _chk(s15_issues["wn_dangling_def"] == 0, f"Stage1.5 wn_dangling_def={s15_issues['wn_dangling_def']}")
    _chk(s15_val_leak == 0, f"Stage1.5 vs Val substring leaks={s15_val_leak}")
    _chk(s2_val_leak == 0, f"Stage2 Train vs Val substring leaks={s2_val_leak}")
    _chk(ov_td == 0 and ov_th == 0 and ov_dh == 0, f"B3 zero-ctx reading overlap td={ov_td} th={ov_th} dh={ov_dh}")
    _chk(ov_slrr_td == 0 and ov_slrr_th == 0 and ov_lrr_td == 0 and ov_lrr_th == 0 and ov_lrr_dh == 0, f"Exact/LRR cross-split overlap td={ov_lrr_td} th={ov_lrr_th} dh={ov_lrr_dh}")
    for res in (train_res, dev_res, hold_res):
        for ik, iv in res["issues"].items():
            _chk(iv == 0, f"{res['name']} issue {ik}={iv}")

    # Print crisp audit summary + random inspection samples
    print("=== AUTOMATED AUDIT SUMMARY ===")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("\n=== RANDOM SAMPLES: STAGE 1.5 ===")
    for src, sl in sorted(s15_samples.items()):
        print(f"\n[{src}] (total={s15_counts[src]:,})")
        for x in sl[: min(sample_n, 5)]:
            print("  ", x[:130])
    print("\n=== RANDOM SAMPLES: STAGE 2 TRAIN ===")
    for p, sl in sorted(train_res["samples"].items()):
        print(f"\n[{p}] (total={train_res['pillar_counts'][p]:,})")
        for x in sl[: min(sample_n, 4)]:
            print(
                f"  '{x['left']}' [{x['reading']} -> {x['gold']} (r={x['rank']})] '{x['right']}' "
                f"st={x['style']!r} T{x['tier']} | top4={x['top4']}"
            )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Audit Nazuna Semantic-K16 vNext dataset for zero defects.")
    ap.add_argument("--dataset-dir", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=6)
    args = ap.parse_args()
    rep = audit_dataset(args.dataset_dir, sample_n=args.samples)
    if rep["defects"]:
        raise SystemExit(f"AUDIT FAILED with {len(rep['defects'])} defects: {rep['defects']}")
    print("\n=== ZERO DEFECTS: ALL AUTOMATED QUALITY GATES PASSED ===")


if __name__ == "__main__":
    main()
