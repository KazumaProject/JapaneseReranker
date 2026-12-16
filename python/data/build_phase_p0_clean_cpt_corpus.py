"""Build and independently audit physically leak-free Phase P0 CPT, Vocab, and Stage-2 files.

Fixes silent schema-mismatch exclusion bugs by:
  1. Extracting targets from ALL schemas:
       - ``expected`` / ``expected_output`` / ``acceptable_answers`` / ``references`` / ``gold`` /
         ``target`` / ``output``
       - ``candidates[label]`` (when ``0 <= label < len(candidates)``) and ``style_alt_indices``
       - Original full-sentence fields: ``original_text``, ``sentence``, ``text``, ``full_text``
       - Supports JSONL, JSON list files (e.g. raw AJIMEE ``v1/v2_evaluation_items.json``), and TXT.
  2. Recording per-file SHA-256, record count, extracted text count, 10-gram count, and asserting
     100% record extraction coverage (never settling for a bare ``> 0`` check).
  3. Rebuilding ``phase_p0_cpt_train_clean.txt`` from untouched ``phase08_lm_train_clean.txt`` and
     running an independent read-back audit verifying 0 leaks across ALL categories (including
     explicit verification that all Style-val >=10-char full sentences drop to 0 exact & 0 10-gram
     matches).
  4. Auditing every Stage-2 JSONL file separately, emitting physically cleaned copies into
     ``stage2_clean/`` whenever any overlap exists, and re-auditing every output to 0 leaks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import unicodedata
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def doc_hash_nfkc(norm_line: str) -> str:
    return hashlib.blake2b(norm_line.encode("utf-8"), digest_size=8).hexdigest()


def _extract_record_texts(rec: dict[str, Any]) -> tuple[str | None, bool, set[str], set[str], set[str]]:
    """Extract (doc_hash, parsed_any, exact_nfkc, full_ge10_nfkc, shingle_sources) from one eval record."""
    dh = rec.get("doc_hash")
    doc_h = dh if isinstance(dh, str) and dh else None

    left = str(rec.get("left", rec.get("context_text", "")) or "")
    right = str(rec.get("right", rec.get("right_context_text", "")) or "")

    targets: list[str] = []
    for key in (
        "expected",
        "expected_output",
        "acceptable_answers",
        "references",
        "gold",
        "target",
        "output",
    ):
        val = rec.get(key)
        if isinstance(val, list):
            targets.extend(str(x) for x in val if x)
        elif isinstance(val, str) and val:
            targets.append(val)

    cands = rec.get("candidates")
    if isinstance(cands, list):
        label = rec.get("label")
        if isinstance(label, int) and 0 <= label < len(cands) and cands[label]:
            targets.append(str(cands[label]))
        alt_indices = rec.get("style_alt_indices")
        if isinstance(alt_indices, list):
            for idx in alt_indices:
                if isinstance(idx, int) and 0 <= idx < len(cands) and cands[idx]:
                    targets.append(str(cands[idx]))

    raw_sentences: list[str] = []
    for skey in ("original_text", "sentence", "text", "full_text"):
        sval = rec.get(skey)
        if isinstance(sval, str) and sval.strip():
            raw_sentences.append(sval.strip())

    parsed_any = bool(targets or raw_sentences)
    exact_texts: set[str] = set()
    full_ge10: set[str] = set()
    shingle_sources: set[str] = set()

    for tgt in targets:
        full_norm = unicodedata.normalize("NFKC", f"{left}{tgt}{right}").strip()
        tgt_norm = unicodedata.normalize("NFKC", tgt).strip()
        if len(full_norm) >= 6:
            exact_texts.add(full_norm)
            shingle_sources.add(full_norm)
        if len(full_norm) >= 10:
            full_ge10.add(full_norm)
        if len(tgt_norm) >= 10:
            exact_texts.add(tgt_norm)
            shingle_sources.add(tgt_norm)

    for rs in raw_sentences:
        rs_norm = unicodedata.normalize("NFKC", rs).strip()
        if len(rs_norm) >= 6:
            exact_texts.add(rs_norm)
            shingle_sources.add(rs_norm)
        if len(rs_norm) >= 10:
            full_ge10.add(rs_norm)

    return doc_h, parsed_any, exact_texts, full_ge10, shingle_sources


def extract_eval_file(path: Path, shingle_len: int = 10) -> dict[str, Any]:
    """Extract all exclusion strings from a JSONL, JSON array, or plain-text file with strict assertions."""
    if not path.is_file():
        raise FileNotFoundError(f"Exclusion file not found: {path}")

    doc_hashes: set[str] = set()
    exact_texts: set[str] = set()
    full_ge10: set[str] = set()
    shingle_sources: set[str] = set()
    total_records = 0
    parsed_records = 0
    indexed_ge6_records = 0

    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, list):
            raise ValueError(f"Expected JSON list in {path}, got {type(data).__name__}")
        for rec in data:
            total_records += 1
            dh, parsed_any, ex, fg10, sh = _extract_record_texts(rec)
            if dh:
                doc_hashes.add(dh)
            if parsed_any:
                parsed_records += 1
            if ex or sh:
                indexed_ge6_records += 1
            exact_texts |= ex
            full_ge10 |= fg10
            shingle_sources |= sh
    elif path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                total_records += 1
                rec = json.loads(s)
                dh, parsed_any, ex, fg10, sh = _extract_record_texts(rec)
                if dh:
                    doc_hashes.add(dh)
                if parsed_any:
                    parsed_records += 1
                if ex or sh:
                    indexed_ge6_records += 1
                exact_texts |= ex
                full_ge10 |= fg10
                shingle_sources |= sh
    else:
        with path.open(encoding="utf-8", errors="replace") as fh:
            for raw in fh:
                norm = unicodedata.normalize("NFKC", raw.strip())
                if not norm:
                    continue
                total_records += 1
                parsed_records += 1
                indexed_ge6_records += 1
                exact_texts.add(norm)
                doc_hashes.add(doc_hash_nfkc(norm))
                if len(norm) >= 10:
                    full_ge10.add(norm)

    shingles = build_shingles(shingle_sources, k=shingle_len)
    parsed_pct = round(100.0 * parsed_records / max(total_records, 1), 2)
    indexed_ge6_pct = round(100.0 * indexed_ge6_records / max(total_records, 1), 2)

    # Strict schema extraction contract: EVERY record must successfully parse a target/sentence (100%)
    if total_records == 0 or parsed_records < total_records or len(exact_texts) == 0:
        raise ValueError(
            f"Extraction coverage failure on {path}: parsed {parsed_records}/{total_records} ({parsed_pct}%), "
            f"indexed_ge6={indexed_ge6_records} ({indexed_ge6_pct}%), unique_exact={len(exact_texts)}"
        )

    return {
        "meta": {
            "path": str(path),
            "sha256": sha256_file(path),
            "total_records": total_records,
            "parsed_records": parsed_records,
            "parsed_coverage_pct": parsed_pct,
            "indexed_ge6_records": indexed_ge6_records,
            "indexed_ge6_pct": indexed_ge6_pct,
            "unique_doc_hashes": len(doc_hashes),
            "unique_exact_nfkc": len(exact_texts),
            "unique_full_ge10": len(full_ge10),
            "unique_10gram_shingles": len(shingles),
        },
        "doc_hashes": doc_hashes,
        "exact_texts": exact_texts,
        "full_ge10": full_ge10,
        "shingles": shingles,
    }


def build_shingles(texts: set[str], k: int = 10) -> set[str]:
    shingles: set[str] = set()
    for t in texts:
        n = len(t)
        if n >= k:
            for i in range(n - k + 1):
                shingles.add(t[i : i + k])
    return shingles


def has_shingle_hit(norm_line: str, shingles: set[str], k: int = 10) -> bool:
    n = len(norm_line)
    if n < k or not shingles:
        return False
    for i in range(n - k + 1):
        if norm_line[i : i + k] in shingles:
            return True
    return False


def _merge_category(paths: list[Path], shingle_len: int) -> dict[str, Any]:
    doc_hashes: set[str] = set()
    exact_texts: set[str] = set()
    full_ge10: set[str] = set()
    shingles: set[str] = set()
    files_meta: list[dict[str, Any]] = []
    for p in paths:
        res = extract_eval_file(p, shingle_len=shingle_len)
        files_meta.append(res["meta"])
        doc_hashes |= res["doc_hashes"]
        exact_texts |= res["exact_texts"]
        full_ge10 |= res["full_ge10"]
        shingles |= res["shingles"]
    return {
        "files": files_meta,
        "doc_hashes": doc_hashes,
        "exact_texts": exact_texts,
        "full_ge10": full_ge10,
        "shingles": shingles,
    }


def audit_text_corpus(
    corpus_path: Path,
    *,
    p0_cat: dict[str, Any],
    style_cat: dict[str, Any],
    bench_cat: dict[str, Any],
    lm_val_cat: dict[str, Any],
    shingle_len: int = 10,
) -> dict[str, Any]:
    hits = {
        "p0_doc_hash": 0,
        "p0_exact_nfkc": 0,
        "p0_10gram": 0,
        "style_full_ge10_exact": 0,
        "style_exact_nfkc": 0,
        "style_10gram": 0,
        "bench_exact_nfkc": 0,
        "bench_10gram": 0,
        "lm_val_exact_or_hash": 0,
    }
    matched_style_ge10: set[str] = set()
    lines = 0
    with corpus_path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw in fh:
            s = raw.strip()
            if not s:
                continue
            lines += 1
            norm = unicodedata.normalize("NFKC", s)
            dh = doc_hash_nfkc(norm)
            if dh in p0_cat["doc_hashes"]:
                hits["p0_doc_hash"] += 1
            if norm in p0_cat["exact_texts"]:
                hits["p0_exact_nfkc"] += 1
            if has_shingle_hit(norm, p0_cat["shingles"], k=shingle_len):
                hits["p0_10gram"] += 1
            if norm in style_cat["full_ge10"]:
                hits["style_full_ge10_exact"] += 1
                matched_style_ge10.add(norm)
            if norm in style_cat["exact_texts"]:
                hits["style_exact_nfkc"] += 1
            if has_shingle_hit(norm, style_cat["shingles"], k=shingle_len):
                hits["style_10gram"] += 1
            if norm in bench_cat["exact_texts"]:
                hits["bench_exact_nfkc"] += 1
            if has_shingle_hit(norm, bench_cat["shingles"], k=shingle_len):
                hits["bench_10gram"] += 1
            if dh in lm_val_cat["doc_hashes"] or norm in lm_val_cat["exact_texts"]:
                hits["lm_val_exact_or_hash"] += 1

    total_leaks = sum(hits.values())
    return {
        "path": str(corpus_path),
        "sha256": sha256_file(corpus_path),
        "audited_lines": lines,
        "hits": hits,
        "unique_style_full_ge10_matched": len(matched_style_ge10),
        "total_leaks": total_leaks,
        "passed": total_leaks == 0,
    }


def audit_and_optionally_clean_stage2_jsonl(
    input_path: Path,
    clean_output_path: Path | None,
    *,
    p0_cat: dict[str, Any],
    style_cat: dict[str, Any],
    bench_cat: dict[str, Any],
    lm_val_cat: dict[str, Any],
    shingle_len: int = 10,
) -> dict[str, Any]:
    """Audit a Stage-2 JSONL file against all exclusion sets; if leaks exist and clean_output_path is
    given, write a physically cleaned copy and independently re-audit it to 0 leaks."""
    if not input_path.is_file():
        raise FileNotFoundError(f"Stage-2 file not found: {input_path}")

    def _check_rec(rec: dict[str, Any]) -> list[str]:
        reasons: list[str] = []
        dh, _, ex, fg10, sh = _extract_record_texts(rec)
        if dh and dh in p0_cat["doc_hashes"]:
            reasons.append("p0_doc_hash")
        all_norms = ex | sh
        for norm in all_norms:
            ndh = doc_hash_nfkc(norm)
            if ndh in p0_cat["doc_hashes"]:
                reasons.append("p0_doc_hash")
            if norm in p0_cat["exact_texts"]:
                reasons.append("p0_exact_nfkc")
            if has_shingle_hit(norm, p0_cat["shingles"], k=shingle_len):
                reasons.append("p0_10gram")
            if norm in style_cat["exact_texts"] or norm in style_cat["full_ge10"]:
                reasons.append("style_exact_nfkc")
            if has_shingle_hit(norm, style_cat["shingles"], k=shingle_len):
                reasons.append("style_10gram")
            if norm in bench_cat["exact_texts"]:
                reasons.append("bench_exact_nfkc")
            if has_shingle_hit(norm, bench_cat["shingles"], k=shingle_len):
                reasons.append("bench_10gram")
            if ndh in lm_val_cat["doc_hashes"] or norm in lm_val_cat["exact_texts"]:
                reasons.append("lm_val_exact_or_hash")
        return sorted(set(reasons))

    def _scan(path: Path, writer=None) -> tuple[int, int, dict[str, int]]:
        total = 0
        kept = 0
        reason_counts = {
            "p0_doc_hash": 0,
            "p0_exact_nfkc": 0,
            "p0_10gram": 0,
            "style_exact_nfkc": 0,
            "style_10gram": 0,
            "bench_exact_nfkc": 0,
            "bench_10gram": 0,
            "lm_val_exact_or_hash": 0,
        }
        with path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                s = raw.strip()
                if not s:
                    continue
                total += 1
                rec = json.loads(s)
                reasons = _check_rec(rec)
                if reasons:
                    for r in reasons:
                        reason_counts[r] += 1
                else:
                    kept += 1
                    if writer is not None:
                        writer.write(s + "\n")
        return total, kept, reason_counts

    raw_sha = sha256_file(input_path)
    if clean_output_path is not None:
        clean_output_path.parent.mkdir(parents=True, exist_ok=True)
        with clean_output_path.open("w", encoding="utf-8") as fout:
            total, kept, raw_hits = _scan(input_path, writer=fout)
        dropped = total - kept
        # Independent read-back audit on cleaned file
        cl_total, cl_kept, cl_hits = _scan(clean_output_path, writer=None)
        assert cl_total == kept and cl_kept == kept and sum(cl_hits.values()) == 0, (
            f"Cleaned Stage-2 audit failed on {clean_output_path}: {cl_hits}"
        )
        return {
            "raw_input": {
                "path": str(input_path),
                "sha256": raw_sha,
                "records": total,
                "leaked_records": dropped,
                "hit_reasons": raw_hits,
                "raw_passed_zero_leak": dropped == 0,
            },
            "clean_output": {
                "path": str(clean_output_path),
                "sha256": sha256_file(clean_output_path),
                "records": cl_total,
                "independent_post_audit_hits": cl_hits,
                "passed": True,
            },
        }
    else:
        total, kept, raw_hits = _scan(input_path, writer=None)
        dropped = total - kept
        return {
            "raw_input": {
                "path": str(input_path),
                "sha256": raw_sha,
                "records": total,
                "leaked_records": dropped,
                "hit_reasons": raw_hits,
                "raw_passed_zero_leak": dropped == 0,
            }
        }


def build_and_audit_all(
    *,
    input_corpus: Path,
    output_corpus: Path,
    manifest_path: Path,
    p0_split_paths: list[Path],
    style_val_paths: list[Path],
    benchmark_paths: list[Path],
    lm_val_paths: list[Path],
    stage2_paths: list[Path],
    stage2_clean_dir: Path | None,
    shingle_len: int = 10,
) -> dict[str, Any]:
    if input_corpus.resolve() == output_corpus.resolve():
        raise ValueError("Refusing to overwrite input_corpus in place.")

    t0 = time.perf_counter()
    p0_cat = _merge_category(p0_split_paths, shingle_len)
    style_cat = _merge_category(style_val_paths, shingle_len)
    bench_cat = _merge_category(benchmark_paths, shingle_len)
    lm_val_cat = _merge_category(lm_val_paths, shingle_len)
    t_index = time.perf_counter() - t0

    # Measure BEFORE style full >=10 exact matches on previous output if present
    before_style_audit: dict[str, Any] | None = None
    if output_corpus.is_file():
        matched_before: set[str] = set()
        before_lines = 0
        with output_corpus.open("r", encoding="utf-8", errors="replace") as fprev:
            for raw in fprev:
                s = raw.strip()
                if not s:
                    continue
                before_lines += 1
                norm = unicodedata.normalize("NFKC", s)
                if norm in style_cat["full_ge10"]:
                    matched_before.add(norm)
        before_style_audit = {
            "prev_output_sha256": sha256_file(output_corpus),
            "prev_output_lines": before_lines,
            "style_unique_full_ge10_total": len(style_cat["full_ge10"]),
            "prev_unique_style_full_ge10_matched": len(matched_before),
        }

    # Filter input_corpus -> new output_corpus (atomic temp + replace)
    t1 = time.perf_counter()
    output_corpus.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = output_corpus.with_suffix(".txt.tmp")

    total_in = 0
    kept_lines = 0
    kept_chars = 0
    dropped = {
        "p0_doc_hash": 0,
        "p0_exact_nfkc": 0,
        "p0_10gram": 0,
        "style_exact_nfkc": 0,
        "style_10gram": 0,
        "bench_exact_nfkc": 0,
        "bench_10gram": 0,
        "lm_val_exact_or_hash": 0,
        "empty": 0,
    }

    with (
        input_corpus.open("r", encoding="utf-8", errors="replace") as fin,
        tmp_out.open("w", encoding="utf-8") as fout,
    ):
        for raw in fin:
            total_in += 1
            s = raw.strip()
            if not s:
                dropped["empty"] += 1
                continue
            norm = unicodedata.normalize("NFKC", s)
            dh = doc_hash_nfkc(norm)
            if dh in p0_cat["doc_hashes"]:
                dropped["p0_doc_hash"] += 1
                continue
            if norm in p0_cat["exact_texts"]:
                dropped["p0_exact_nfkc"] += 1
                continue
            if dh in lm_val_cat["doc_hashes"] or norm in lm_val_cat["exact_texts"]:
                dropped["lm_val_exact_or_hash"] += 1
                continue
            if norm in style_cat["exact_texts"] or norm in style_cat["full_ge10"]:
                dropped["style_exact_nfkc"] += 1
                continue
            if norm in bench_cat["exact_texts"]:
                dropped["bench_exact_nfkc"] += 1
                continue
            if has_shingle_hit(norm, p0_cat["shingles"], k=shingle_len):
                dropped["p0_10gram"] += 1
                continue
            if has_shingle_hit(norm, style_cat["shingles"], k=shingle_len):
                dropped["style_10gram"] += 1
                continue
            if has_shingle_hit(norm, bench_cat["shingles"], k=shingle_len):
                dropped["bench_10gram"] += 1
                continue
            fout.write(s + "\n")
            kept_lines += 1
            kept_chars += len(s)

    tmp_out.replace(output_corpus)
    t_filter = time.perf_counter() - t1

    # Independent 2nd-pass read-back audit on rebuilt CPT/Vocab corpus
    t2 = time.perf_counter()
    cpt_post_audit = audit_text_corpus(
        output_corpus,
        p0_cat=p0_cat,
        style_cat=style_cat,
        bench_cat=bench_cat,
        lm_val_cat=lm_val_cat,
        shingle_len=shingle_len,
    )
    t_audit = time.perf_counter() - t2
    assert cpt_post_audit["audited_lines"] == kept_lines
    assert cpt_post_audit["passed"], f"CPT POST-AUDIT FAILED: {cpt_post_audit['hits']}"
    assert cpt_post_audit["unique_style_full_ge10_matched"] == 0

    # Separately audit every Stage-2 training file (and produce physically cleaned copies)
    t3 = time.perf_counter()
    stage2_audits: dict[str, Any] = {}
    for sp in stage2_paths:
        clean_out = (stage2_clean_dir / f"{sp.stem}_p0clean.jsonl") if stage2_clean_dir else None
        stage2_audits[sp.name] = audit_and_optionally_clean_stage2_jsonl(
            sp,
            clean_out,
            p0_cat=p0_cat,
            style_cat=style_cat,
            bench_cat=bench_cat,
            lm_val_cat=lm_val_cat,
            shingle_len=shingle_len,
        )
    t_stage2 = time.perf_counter() - t3

    manifest: dict[str, Any] = {
        "schema_version": "2.0.0",
        "input_corpus": {
            "path": str(input_corpus),
            "sha256": sha256_file(input_corpus),
            "lines": total_in,
        },
        "cpt_and_vocab_clean_corpus": {
            "path": str(output_corpus),
            "sha256": cpt_post_audit["sha256"],
            "lines": kept_lines,
            "chars": kept_chars,
            "est_tokens_16k_at_0_5415": int(round(kept_chars * 0.5415)),
            "est_tokens_32k_at_0_5068": int(round(kept_chars * 0.5068)),
        },
        "exclusion_files_detail": {
            "p0_splits": p0_cat["files"],
            "style_vals": style_cat["files"],
            "benchmarks_and_raw_originals": bench_cat["files"],
            "lm_vals": lm_val_cat["files"],
        },
        "exclusion_totals": {
            "p0_unique_doc_hashes": len(p0_cat["doc_hashes"]),
            "p0_unique_10grams": len(p0_cat["shingles"]),
            "style_unique_full_ge10": len(style_cat["full_ge10"]),
            "style_unique_10grams": len(style_cat["shingles"]),
            "bench_unique_exact": len(bench_cat["exact_texts"]),
            "bench_unique_10grams": len(bench_cat["shingles"]),
            "lm_val_unique_exact": len(lm_val_cat["exact_texts"]),
        },
        "before_fix_style_ge10_check": before_style_audit,
        "dropped_counts": dropped,
        "dropped_total": sum(dropped.values()),
        "dropped_pct": round(100.0 * sum(dropped.values()) / max(total_in, 1), 4),
        "independent_cpt_post_audit": cpt_post_audit,
        "stage2_separate_audits": stage2_audits,
        "timings_s": {
            "index_s": round(t_index, 2),
            "filter_s": round(t_filter, 2),
            "cpt_post_audit_s": round(t_audit, 2),
            "stage2_audit_s": round(t_stage2, 2),
        },
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & audit physically leak-free Phase P0 CPT/Vocab/Stage-2 files.")
    ap.add_argument("--input-corpus", type=Path, required=True)
    ap.add_argument("--output-corpus", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--p0-splits", type=Path, nargs="+", required=True)
    ap.add_argument("--style-vals", type=Path, nargs="+", required=True)
    ap.add_argument("--benchmarks", type=Path, nargs="+", required=True)
    ap.add_argument("--lm-val", type=Path, nargs="*", default=[])
    ap.add_argument("--stage2-files", type=Path, nargs="*", default=[])
    ap.add_argument("--stage2-clean-dir", type=Path, default=None)
    ap.add_argument("--shingle-len", type=int, default=10)
    args = ap.parse_args()

    manifest = build_and_audit_all(
        input_corpus=args.input_corpus,
        output_corpus=args.output_corpus,
        manifest_path=args.manifest,
        p0_split_paths=args.p0_splits,
        style_val_paths=args.style_vals,
        benchmark_paths=args.benchmarks,
        lm_val_paths=args.lm_val,
        stage2_paths=args.stage2_files,
        stage2_clean_dir=args.stage2_clean_dir,
        shingle_len=args.shingle_len,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
