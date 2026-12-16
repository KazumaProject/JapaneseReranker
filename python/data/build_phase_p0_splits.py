"""Phase P0 reproducible, model-blind evaluation split builder & E2E data throughput benchmark.

Constructs three strictly disjoint, leak-audited, SHA-256 frozen evaluation datasets from clean
Japanese sentences WITHOUT ever force-inserting gold into candidate pools and WITHOUT tuning
against any model's scores:
  1. ``blind_dev_3k.jsonl``: 1,000 Long (16-45ch) + 1,000 Short-Bunsetsu (2-8ch, with L/R ctx)
     + 1,000 Colloquial/Conversational (8-35ch). Used for internal model/method selection.
  2. ``strat_calib_2k.jsonl``: 2,000 stratified rows (Long/Short/Colloquial) for beta/temp/imatrix
     calibration only.
  3. ``holdout_p0_2k_isolated.jsonl``: 2,000 stratified rows strictly isolated until final freeze.

Also measures full end-to-end data construction throughput (Sudachi reading extraction +
KotlinBatchConverter real Sumire candidate generation + quality/leak filtering + dedup + I/O).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import tempfile
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

from sudachipy import Dictionary, Tokenizer

_NSFW_RE = re.compile(r"(セックス|アダルト|エロ|風俗|援交|中出し|痴漢|巨乳|AV女優|無修正|デリヘル)")
_KANJI_RE = re.compile(r"[\u4E00-\u9FFF]")
_COLLOQ_RE = re.compile(r"(てる|ちゃう|じゃん|かな[。！？]?$|だね|だよ|ですね|ますね|けど|って|なんだ|かも|すごい|めっちゃ|ちょっと|やっぱり|ありがとう|お願い)")
_VALID_READING_RE = re.compile(r"^[ぁ-ゖー]+$")
_KATA_TO_HIRA = str.maketrans(
    "".join(chr(c) for c in range(0x30A1, 0x30F7)),
    "".join(chr(c) for c in range(0x3041, 0x3097)),
)


def _kata_to_hira(text: str) -> str:
    return text.translate(_KATA_TO_HIRA)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_benchmark_shingles(paths: list[Path], shingle_len: int = 10) -> tuple[set[str], set[str]]:
    exact_norm: set[str] = set()
    shingles: set[str] = set()
    for p in paths:
        if not p.is_file():
            continue
        with p.open(encoding="utf-8") as fh:
            for line in fh:
                s = line.strip()
                if not s:
                    continue
                if p.suffix == ".jsonl":
                    rec = json.loads(s)
                    left = str(rec.get("left", ""))
                    right = str(rec.get("right", ""))
                    cands: list[str] = []
                    for k in ("expected", "acceptable_answers", "references", "gold", "target", "output"):
                        v = rec.get(k)
                        if isinstance(v, list):
                            cands.extend(str(x) for x in v)
                        elif isinstance(v, str) and v:
                            cands.append(v)
                    for g in cands:
                        full = unicodedata.normalize("NFKC", f"{left}{g}{right}")
                        if len(full) >= 6:
                            exact_norm.add(full)
                        for i in range(0, max(0, len(full) - shingle_len + 1), 2):
                            shingles.add(full[i : i + shingle_len])
                else:
                    full = unicodedata.normalize("NFKC", s)
                    if len(full) >= 6:
                        exact_norm.add(full)
                    for i in range(0, max(0, len(full) - shingle_len + 1), 2):
                        shingles.add(full[i : i + shingle_len])
    return exact_norm, shingles


def _has_leak(text: str, exact_norm: set[str], shingles: set[str], shingle_len: int = 10) -> bool:
    norm = unicodedata.normalize("NFKC", text)
    if norm in exact_norm:
        return True
    if len(norm) >= shingle_len:
        for i in range(0, len(norm) - shingle_len + 1):
            if norm[i : i + shingle_len] in shingles:
                return True
    return False


def _extract_reading_clause(tok: Tokenizer, text: str, min_chars: int = 10, max_chars: int = 24) -> tuple[str, str, str, str] | None:
    """Extract a clean hiragana-only clause (left, target, right, reading) with len(reading) <= 32.

    Avoids 50-60 kana punctuated strings that cause Backward A* heap exhaustion in KotlinBatchConverter.
    """
    # Split on Japanese punctuation to obtain natural IME conversion clauses
    clauses = [c.strip() for c in re.split(r"[。！？、（）「」『』・\s]+", text) if c.strip()]
    for cl in clauses:
        if not (min_chars <= len(cl) <= max_chars) or not _KANJI_RE.search(cl):
            continue
        ms = tok.tokenize(cl, Tokenizer.SplitMode.C)
        parts: list[str] = []
        ok = True
        for m in ms:
            rf = m.reading_form()
            if not rf or rf == "キゴウ":
                ok = False
                break
            parts.append(_kata_to_hira(rf))
        if not ok:
            continue
        rd = "".join(parts)
        if not _VALID_READING_RE.match(rd) or not (4 <= len(rd) <= 32):
            continue
        idx = text.find(cl)
        left = text[:idx][-64:] if idx > 0 else ""
        right = text[idx + len(cl) :][:24] if idx >= 0 else ""
        return left, cl, right, rd
    return None


def _extract_short_bunsetsu(tok: Tokenizer, sentence: str, rng: random.Random) -> dict[str, str] | None:
    ms = list(tok.tokenize(sentence, Tokenizer.SplitMode.C))
    if len(ms) < 4:
        return None
    # Collect candidate content spans (1-2 morphemes, 2..8 chars, >=1 kanji)
    spans: list[tuple[int, int, str, str]] = []
    for i in range(1, len(ms) - 1):
        for span_len in (1, 2):
            j = i + span_len
            if j > len(ms) - 1:
                continue
            surf = "".join(m.surface() for m in ms[i:j])
            if not (2 <= len(surf) <= 8) or not _KANJI_RE.search(surf):
                continue
            rd_parts = []
            ok = True
            for m in ms[i:j]:
                rf = m.reading_form()
                if not rf or rf == "キゴウ":
                    ok = False
                    break
                rd_parts.append(_kata_to_hira(rf))
            if not ok:
                continue
            rd = "".join(rd_parts)
            if not re.match(r"^[ぁ-ゖー]{2,12}$", rd):
                continue
            spans.append((i, j, surf, rd))
    if not spans:
        return None
    i, j, surf, rd = rng.choice(spans)
    left = "".join(m.surface() for m in ms[:i])[-64:]
    right = "".join(m.surface() for m in ms[j:])[:24]
    return {"left": left, "right": right, "reading": rd, "target": surf}


def build_splits(
    corpus_path: Path,
    kotlin_cli: Path,
    benchmark_paths: list[Path],
    output_dir: Path,
    *,
    seed: int = 20260401,
    max_scan_lines: int = 120_000,
) -> dict[str, Any]:
    t_start = time.time()
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    t0 = time.time()
    exact_norm, shingles = _load_benchmark_shingles(benchmark_paths)
    t_leak_load = time.time() - t0

    # Reservoir-sample lines deterministically across the entire corpus for zero positional bias
    t0 = time.time()
    sampled_lines: list[str] = []
    seen_hashes: set[bytes] = set()
    total_scanned = 0
    with corpus_path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if not s or len(s) < 12 or len(s) > 120:
                continue
            if _NSFW_RE.search(s) or not _KANJI_RE.search(s):
                continue
            total_scanned += 1
            if len(sampled_lines) < max_scan_lines:
                sampled_lines.append(s)
            else:
                k = rng.randint(0, total_scanned - 1)
                if k < max_scan_lines:
                    sampled_lines[k] = s
    rng.shuffle(sampled_lines)
    t_sample = time.time() - t0

    # Reading extraction & bucket classification (Sudachi)
    t0 = time.time()
    tok = Dictionary().create()
    # Targets (with 1.35x buffer before candidate-pool sanity check, NO gold force-insertion!)
    # BlindDev: 1000 Long + 1000 Short + 1000 Colloq = 3000
    # StratCalib: 667 Long + 667 Short + 666 Colloq = 2000
    # Holdout_P0: 667 Long + 667 Short + 666 Colloq = 2000
    # Total needed: 2334 Long + 2334 Short + 2332 Colloq = 7000
    need = {"long": 2700, "short": 2700, "colloq": 2700}
    raw_buckets: dict[str, list[dict[str, Any]]] = {"long": [], "short": [], "colloq": []}
    leaked_blocked = 0
    reading_failed = 0

    for sent in sampled_lines:
        if all(len(raw_buckets[b]) >= need[b] for b in need):
            break
        h = hashlib.blake2b(unicodedata.normalize("NFKC", sent).encode("utf-8"), digest_size=8).digest()
        if h in seen_hashes:
            continue
        seen_hashes.add(h)
        if _has_leak(sent, exact_norm, shingles):
            leaked_blocked += 1
            continue

        is_colloq = bool(_COLLOQ_RE.search(sent))
        if is_colloq and len(raw_buckets["colloq"]) < need["colloq"]:
            cl_res = _extract_reading_clause(tok, sent, min_chars=8, max_chars=22)
            if cl_res is not None:
                lft, tgt, rgt, rd = cl_res
                raw_buckets["colloq"].append(
                    {"left": lft, "right": rgt, "reading": rd, "target": tgt, "bucket": "colloquial", "doc_hash": h.hex()}
                )
                continue
            else:
                reading_failed += 1

        if len(raw_buckets["short"]) < need["short"]:
            sb = _extract_short_bunsetsu(tok, sent, rng)
            if sb is not None:
                sb["bucket"] = "short_bunsetsu"
                sb["doc_hash"] = h.hex()
                raw_buckets["short"].append(sb)
                continue

        if len(raw_buckets["long"]) < need["long"]:
            cl_res = _extract_reading_clause(tok, sent, min_chars=14, max_chars=26)
            if cl_res is not None:
                lft, tgt, rgt, rd = cl_res
                raw_buckets["long"].append(
                    {"left": lft, "right": rgt, "reading": rd, "target": tgt, "bucket": "long_prose", "doc_hash": h.hex()}
                )
            else:
                reading_failed += 1
    t_reading = time.time() - t0

    all_items = raw_buckets["long"] + raw_buckets["short"] + raw_buckets["colloq"]

    # Batch candidate generation via KotlinBatchConverter (real Sumire K=16, ZERO gold insertion)
    t0 = time.time()
    unique_readings = sorted({it["reading"] for it in all_items})
    with tempfile.TemporaryDirectory() as td:
        in_txt = Path(td) / "readings.txt"
        out_jsonl = Path(td) / "nbest.jsonl"
        in_txt.write_text("\n".join(unique_readings) + "\n", encoding="utf-8")
        subprocess.run(
            [str(kotlin_cli), "--input", str(in_txt), "--output", str(out_jsonl), "--top-k", "16", "--with-scores"],
            check=True,
            capture_output=True,
            text=True,
        )
        rd_to_pool: dict[str, tuple[list[str], list[float]]] = {}
        with out_jsonl.open(encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                rd = str(obj["reading"])
                raw_cands = obj.get("candidates", [])
                raw_costs = obj.get("costs", [])
                cands: list[str] = []
                costs: list[float] = []
                seen_surf: set[str] = set()
                for idx_c, c in enumerate(raw_cands):
                    if isinstance(c, dict):
                        surf = str(c.get("surface", c.get("string", "")))
                        cost = float(c.get("cost", c.get("score", 0.0)))
                    else:
                        surf = str(c)
                        cost = float(raw_costs[idx_c]) if idx_c < len(raw_costs) else 0.0
                    if surf and surf not in seen_surf:
                        seen_surf.add(surf)
                        cands.append(surf)
                        costs.append(cost)
                if cands:
                    assert any(x != 0.0 for x in costs), f"Zero viterbi_costs detected for reading={rd}"
                    rd_to_pool[rd] = (cands[:16], costs[:16])
    t_candgen = time.time() - t0

    # Assemble clean records (preserving REAL gold_in_nbest / label=-1 when gold missing!)
    t0 = time.time()
    enriched: dict[str, list[dict[str, Any]]] = {"long": [], "short": [], "colloq": []}
    for bkey, items in raw_buckets.items():
        for it in items:
            pool = rd_to_pool.get(it["reading"])
            if not pool or len(pool[0]) < 2:
                continue
            cands, costs = pool
            gold = it["target"]
            label = cands.index(gold) if gold in cands else -1
            enriched[bkey].append(
                {
                    "left": it["left"],
                    "right": it["right"],
                    "reading": it["reading"],
                    "expected": [gold],
                    "target": gold,
                    "candidates": cands,
                    "viterbi_costs": costs,
                    "viterbi_scores": [-c for c in costs],
                    "label": label,
                    "gold_in_nbest": label >= 0,
                    "bucket": it["bucket"],
                    "doc_hash": it["doc_hash"],
                }
            )
        rng.shuffle(enriched[bkey])

    splits_spec = {
        "blind_dev_3k": {"long": 1000, "short": 1000, "colloq": 1000},
        "strat_calib_2k": {"long": 667, "short": 667, "colloq": 666},
        "holdout_p0_2k_isolated": {"long": 667, "short": 667, "colloq": 666},
    }
    offsets = {"long": 0, "short": 0, "colloq": 0}
    manifest: dict[str, Any] = {
        "seed": seed,
        "corpus_source": str(corpus_path),
        "gold_force_inserted": False,
        "leaked_blocked_during_build": leaked_blocked,
        "reading_failed": reading_failed,
        "splits": {},
    }
    split_doc_hashes: dict[str, set[str]] = {}
    for sname, counts in splits_spec.items():
        rows: list[dict[str, Any]] = []
        for bkey, cnt in counts.items():
            st = offsets[bkey]
            chunk = enriched[bkey][st : st + cnt]
            assert len(chunk) == cnt, f"Insufficient {bkey} rows for {sname}: {len(chunk)} < {cnt}"
            offsets[bkey] = st + cnt
            rows.extend(chunk)
        rng.shuffle(rows)
        out_p = output_dir / f"{sname}.jsonl"
        with out_p.open("w", encoding="utf-8") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        split_doc_hashes[sname] = {r["doc_hash"] for r in rows}
        gold_in_5 = sum(1 for r in rows if 0 <= r["label"] < 5)
        gold_in_12 = sum(1 for r in rows if 0 <= r["label"] < 12)
        gold_in_16 = sum(1 for r in rows if r["gold_in_nbest"])
        vit_top1 = sum(1 for r in rows if r["label"] == 0)
        manifest["splits"][sname] = {
            "path": str(out_p),
            "sha256": _sha256_file(out_p),
            "n": len(rows),
            "buckets": dict(Counter(r["bucket"] for r in rows)),
            "oracle_at_5_pct": round(100.0 * gold_in_5 / len(rows), 2),
            "oracle_at_12_pct": round(100.0 * gold_in_12 / len(rows), 2),
            "oracle_at_16_pct": round(100.0 * gold_in_16 / len(rows), 2),
            "gold_missing_rate_pct": round(100.0 * (len(rows) - gold_in_16) / len(rows), 2),
            "viterbi_top1_pct": round(100.0 * vit_top1 / len(rows), 2),
            "post_audit_benchmark_leaks": sum(
                1 for r in rows if _has_leak(f"{r['left']}{r['target']}{r['right']}", exact_norm, shingles)
            ),
        }
    t_serialize = time.time() - t0
    t_total = time.time() - t_start

    # Verify strict pairwise document disjointness across all 3 splits
    names = list(split_doc_hashes.keys())
    overlaps = {}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlaps[f"{names[i]}_x_{names[j]}"] = len(split_doc_hashes[names[i]] & split_doc_hashes[names[j]])
    assert all(v == 0 for v in overlaps.values()), f"Split overlap detected: {overlaps}"

    n_built = len(all_items)
    manifest["cross_split_doc_overlaps"] = overlaps
    manifest["e2e_pipeline_throughput"] = {
        "records_built": n_built,
        "unique_readings_converted": len(unique_readings),
        "leak_index_load_s": round(t_leak_load, 2),
        "corpus_sample_s": round(t_sample, 2),
        "sudachi_reading_extract_s": round(t_reading, 2),
        "kotlin_candgen_s": round(t_candgen, 2),
        "filter_dedup_serialize_s": round(t_serialize, 2),
        "total_wall_s": round(t_total, 2),
        "reading_rec_per_s": round(n_built / max(t_reading, 0.01), 1),
        "candgen_rec_per_s": round(len(unique_readings) / max(t_candgen, 0.01), 1),
        "e2e_excl_corpus_scan_rec_per_s": round(n_built / max(t_reading + t_candgen + t_serialize, 0.01), 1),
        "projected_1_2M_minutes_local_cpu": round(1_200_000 / max(n_built / max(t_reading + t_candgen + t_serialize, 0.01), 1.0) / 60.0, 1),
        "projected_4_8M_minutes_local_cpu": round(4_800_000 / max(n_built / max(t_reading + t_candgen + t_serialize, 0.01), 1.0) / 60.0, 1),
    }
    man_path = output_dir / "phase_p0_splits_manifest.json"
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--kotlin-cli", type=Path, required=True)
    parser.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260401)
    args = parser.parse_args()
    res = build_splits(args.corpus, args.kotlin_cli, list(args.benchmarks), args.output_dir, seed=args.seed)
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
