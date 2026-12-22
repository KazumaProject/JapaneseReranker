"""Evaluate Feather SLXB (`lex_bigram_int8.bin`) across all 6 Official Benchmarks + Bilingual Val.

Implements bit-exact SLXB v2 scoring matching Sumire Android's `Int8BilinearLexicalEdgeScorer.kt`
and C++ `NativeLexicalVocab`:
  - `lookupId(surface)`: UTF-16 length `1..8`, 64-bit FNV-1a open-addressing lookup.
  - `scorePpmi(prevId, currId)`: Tier-1 exact packed `(prevId << 15) | currId` uint8 PPMI, falling
    back to Tier-2 INT8 SVD dot * 0.5 when `>= 1.0`.
  - `edgeCost(prevId, currId)`: `(-ppmi * 220.0)` clamped to `[-1400, 0]` Viterbi cost bonus.

Scores candidate conversions by segmenting `(left + candidate + right)` into content words +
`BRIDGE_TOKENS` (preserving compound ASCII tech tokens of length `2..8`) and adding the SLXB
lexical edge bonus across candidate boundaries to `viterbi_costs`.
"""

from __future__ import annotations

import argparse
import json
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from python.eval.eval_official_benchmarks import load_official_benchmark_splits
from python.train.train_lex_bigram import (
    BRIDGE_TOKENS,
    _tokenize_line_with_ascii_spans,
    fnv1a_64_utf16,
    is_valid_content_surface,
    utf16_len,
)


class SlxbRuntimeScorer:
    """Bit-exact Python mirror of Sumire's `Int8BilinearLexicalEdgeScorer`."""

    DEFAULT_COST_SCALE = 220.0
    DEFAULT_MAX_BONUS_COST = 1400
    DEFAULT_SVD_FALLBACK_WEIGHT = 0.5
    DEFAULT_SVD_MIN_SCORE = 1.0

    def __init__(self, path: Path) -> None:
        raw = path.read_bytes()
        magic, ver, v_size, dim, table_size, n_exact, max_ppmi = struct.unpack_from(
            "<4sIIIIIf4x", raw, 0
        )
        if magic != b"SLXB" or ver != 2:
            raise ValueError(f"Invalid SLXB header in {path}: magic={magic!r}, ver={ver}")
        self.path = path
        self.v_size = v_size
        self.dim = dim
        self.table_size = table_size
        self.mask = table_size - 1
        self.max_ppmi = max_ppmi

        off = 32
        self.hash_table = np.frombuffer(raw, dtype="<u8", count=table_size, offset=off)
        off += table_size * 8
        self.id_table = np.frombuffer(raw, dtype="<i2", count=table_size, offset=off)
        off += table_size * 2
        ek = np.frombuffer(raw, dtype="<i4", count=n_exact, offset=off)
        off += n_exact * 4
        ev = np.frombuffer(raw, dtype=np.uint8, count=n_exact, offset=off)
        off += n_exact
        self.exact_map = {int(k): float(v) * (max_ppmi / 255.0) for k, v in zip(ek, ev)}

        uq = np.frombuffer(raw, dtype=np.int8, count=v_size * dim, offset=off).reshape(v_size, dim)
        off += v_size * dim
        us = np.frombuffer(raw, dtype="<f4", count=v_size, offset=off)
        off += v_size * 4
        vq = np.frombuffer(raw, dtype=np.int8, count=v_size * dim, offset=off).reshape(v_size, dim)
        off += v_size * dim
        vs = np.frombuffer(raw, dtype="<f4", count=v_size, offset=off)

        self.u_quant = uq
        self.u_scale = us
        self.v_quant = vq
        self.v_scale = vs

    def lookup_id(self, surface: str) -> int:
        if not surface or utf16_len(surface) > 8:
            return -1
        h = fnv1a_64_utf16(surface)
        slot = h & self.mask
        while True:
            stored = int(self.hash_table[slot])
            if stored == h:
                return int(self.id_table[slot])
            if stored == 0:
                return -1
            slot = (slot + 1) & self.mask

    def edge_cost(self, prev_id: int, curr_id: int) -> int:
        if prev_id < 0 or curr_id < 0:
            return 0
        key = (prev_id << 15) | curr_id
        ppmi = self.exact_map.get(key)
        if ppmi is None:
            acc = int(np.dot(self.u_quant[prev_id].astype(np.int32), self.v_quant[curr_id].astype(np.int32)))
            dot = float(acc) * float(self.u_scale[prev_id] * self.v_scale[curr_id])
            svd_score = dot * self.DEFAULT_SVD_FALLBACK_WEIGHT
            ppmi = svd_score if svd_score >= self.DEFAULT_SVD_MIN_SCORE else 0.0
        if ppmi <= 0.0:
            return 0
        raw_cost = int(-ppmi * self.DEFAULT_COST_SCALE)
        return max(-self.DEFAULT_MAX_BONUS_COST, min(0, raw_cost))


def _create_segmenter():
    from sudachipy import Dictionary, Tokenizer

    d = Dictionary(dict="core")
    tok = d.tokenizer() if hasattr(d, "tokenizer") else d.create()
    return tok, Tokenizer.SplitMode.B


def _score_sentence_lexical_cost(
    text: str,
    slxb: SlxbRuntimeScorer,
    sudachi_tok,
    sudachi_mode,
) -> int:
    tokens = _tokenize_line_with_ascii_spans(text, sudachi_tok, sudachi_mode, None)
    prev_id = -1
    bridges = 0
    total_bonus = 0
    for surf, pos1 in tokens:
        if surf in BRIDGE_TOKENS:
            bridges += 1
            if bridges > 3:
                prev_id = -1
            continue
        if is_valid_content_surface(surf, pos1, allow_ascii=True):
            cid = slxb.lookup_id(surf)
            if cid >= 0:
                if prev_id >= 0 and prev_id != cid:
                    total_bonus += slxb.edge_cost(prev_id, cid)
                prev_id = cid
                bridges = 0
                continue
        if pos1 in ("補助記号", "記号", "空白"):
            prev_id = -1
            bridges = 0
        else:
            bridges += 1
            if bridges > 2:
                prev_id = -1
    return total_bonus


def _extract_expected(rec: Mapping[str, Any]) -> set[str]:
    ans: set[str] = set()
    for key in ("expected", "acceptable_answers", "accepted_surfaces"):
        val = rec.get(key)
        if isinstance(val, list):
            ans.update(str(x) for x in val if x)
        elif isinstance(val, str) and val:
            ans.add(val)
    if not ans and "label" in rec and "candidates" in rec:
        cands = rec["candidates"]
        lbl = int(rec["label"])
        if 0 <= lbl < len(cands):
            ans.add(str(cands[lbl]))
    return ans


def _extract_costs(rec: Mapping[str, Any], n_cands: int) -> list[float]:
    if "viterbi_costs" in rec and isinstance(rec["viterbi_costs"], list):
        return [float(c) for c in rec["viterbi_costs"][:n_cands]]
    if "costs" in rec and isinstance(rec["costs"], list):
        return [float(c) for c in rec["costs"][:n_cands]]
    if "viterbi_scores" in rec and isinstance(rec["viterbi_scores"], list):
        return [-float(s) for s in rec["viterbi_scores"][:n_cands]]
    return [0.0] * n_cands


def evaluate_slxb_models(
    splits: Mapping[str, Sequence[Mapping[str, Any]]],
    baseline_slxb: SlxbRuntimeScorer,
    bilingual_slxb: SlxbRuntimeScorer,
) -> dict[str, dict[str, Any]]:
    sudachi_tok, sudachi_mode = _create_segmenter()
    report: dict[str, dict[str, Any]] = {}
    for split_name, rows in splits.items():
        n = len(rows)
        vit_hits = 0
        base_hits = 0
        bi_hits = 0
        for rec in rows:
            cands = [str(c) for c in rec.get("candidates", []) if c]
            if not cands:
                continue
            expected = _extract_expected(rec)
            costs = _extract_costs(rec, len(cands))
            left = str(rec.get("left", ""))
            right = str(rec.get("right", ""))

            vit_idx = min(range(len(cands)), key=lambda i: (costs[i], i))
            if cands[vit_idx] in expected:
                vit_hits += 1

            base_costs = [
                costs[i]
                + _score_sentence_lexical_cost(
                    f"{left}{cands[i]}{right}", baseline_slxb, sudachi_tok, sudachi_mode
                )
                for i in range(len(cands))
            ]
            bi_costs = [
                costs[i]
                + _score_sentence_lexical_cost(
                    f"{left}{cands[i]}{right}", bilingual_slxb, sudachi_tok, sudachi_mode
                )
                for i in range(len(cands))
            ]
            base_idx = min(range(len(cands)), key=lambda i: (base_costs[i], i))
            bi_idx = min(range(len(cands)), key=lambda i: (bi_costs[i], i))
            if cands[base_idx] in expected:
                base_hits += 1
            if cands[bi_idx] in expected:
                bi_hits += 1

        denom = max(1, n)
        report[split_name] = {
            "count": n,
            "viterbi_top1": round(100.0 * vit_hits / denom, 2),
            "prod_slxb_top1": round(100.0 * base_hits / denom, 2),
            "bilingual_slxb_top1": round(100.0 * bi_hits / denom, 2),
            "delta_vs_prod_pt": round(100.0 * (bi_hits - base_hits) / denom, 2),
            "delta_vs_viterbi_pt": round(100.0 * (bi_hits - vit_hits) / denom, 2),
        }
    return report


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prod-slxb", type=Path, required=True)
    ap.add_argument("--bilingual-slxb", type=Path, required=True)
    ap.add_argument("--ajimee-v1-v2", type=Path, required=True)
    ap.add_argument("--anthy-bidir", type=Path, required=True)
    ap.add_argument("--anthy-left", type=Path, required=True)
    ap.add_argument("--bilingual-val", type=Path, default=None)
    ap.add_argument("--output-json", type=Path, default=None)
    args = ap.parse_args(argv)

    splits = load_official_benchmark_splits(
        ajimee_v1_v2_path=args.ajimee_v1_v2,
        anthy_bidir_path=args.anthy_bidir,
        anthy_left_path=args.anthy_left,
    )
    if args.bilingual_val is not None and args.bilingual_val.is_file():
        splits["heldout_bilingual_val"] = [
            json.loads(line)
            for line in args.bilingual_val.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    prod_s = SlxbRuntimeScorer(args.prod_slxb)
    bi_s = SlxbRuntimeScorer(args.bilingual_slxb)
    results = evaluate_slxb_models(splits, prod_s, bi_s)

    print("### Feather Tier (`SLXB` ~2.9 MiB INT8) Official Benchmark Evaluation\n")
    print("| Split | Items | Viterbi Top-1 | Prod SLXB v2 | Bilingual SLXB v3 | Δ vs Prod | Δ vs Viterbi |")
    print("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for name, m in results.items():
        print(
            f"| `{name}` | {m['count']:,} | {m['viterbi_top1']:.2f}% | {m['prod_slxb_top1']:.2f}% | "
            f"**{m['bilingual_slxb_top1']:.2f}%** | {m['delta_vs_prod_pt']:+.2f} pt | {m['delta_vs_viterbi_pt']:+.2f} pt |"
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
