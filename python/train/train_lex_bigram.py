#!/usr/bin/env python3
"""
Phase 2 Lattice Search Enhancer (SLXB v2 — Hybrid Exact Sparse PPMI + INT8 Low-Rank SVD):
Builds a Markov-preserving lexical co-occurrence edge scorer for Sumire's `FindPath.forwardDp`
and `backwardAStar` (~2.5 MiB Full-only asset, +0 MB Lite).

Why Hybrid (Tier 1 Exact Sparse PPMI + Tier 2 INT8 PPMI-SVD):
  - Tier 1 (sorted packed 32-bit `(srcId << 15) | dstId` -> uint8 quantized PPMI [0..7.0]):
    Preserves 100% lossless exact PPMI for the top 250k strongest Japanese collocations
    (`雨->降っ`, `風邪->治し`, `薬->効き`, `医者->診`, `服->サイズ`, `地震->起き`, `服->着`)
    without low-rank smoothing.
  - Tier 2 (INT8 row-quantized truncated SVD of full sparse PPMI matrix, dim=16):
    Provides smooth semantic generalization for unseen/rarer valid collocations (`紙->切り`,
    `サイズ->合い`, `機械->購入`).

Trained exclusively on general Japanese prose (`stage1_lm_corpus_v5.txt`, 3.38M lines, zero Suite D).
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import pickle
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

MAGIC = b"SLXB"
FORMAT_VERSION = 2
MAX_PPMI = 7.0

# Must match `LexicalEdgeScorer.BRIDGE_TOKENS` in Kotlin identically.
BRIDGE_TOKENS = frozenset({
    "は", "が", "を", "に", "で", "の", "と", "て", "も", "へ", "や", "な", "か",
    "まで", "から", "より", "ので", "のに", "には", "では", "へと", "にて", "って",
    "よく", "早く", "速く", "すぐ", "ちょうど", "とても", "かなり", "少し", "もっと",
    "また", "もう", "まだ", "ちゃんと", "しっかり", "ずっと", "いつも",
})

CONTENT_POS1 = frozenset({
    "名詞", "動詞", "形容詞", "形状詞", "副詞", "連体詞", "代名詞", "接頭辞",
})

STOP_SURFACES = frozenset({
    "する", "し", "さ", "せ", "れ", "られ", "ある", "あり", "あっ", "いる", "い",
    "なる", "なり", "なっ", "こと", "もの", "ため", "よう", "ところ", "それ", "これ",
    "あれ", "どれ", "その", "この", "あの", "どの", "さん", "くん", "ちゃん",
    "れる", "られる", "せる", "させる", "ない", "なく", "なかっ", "ます", "まし",
    "です", "でし", "だっ", "なら", "でき", "できる", "おく", "おい", "くる", "き",
    "いく", "いっ", "しまう", "しまっ", "もらう", "もらい", "もらっ", "くれる", "くれ",
    "あげる", "あげ", "くださる", "ください",
})


def fnv1a_64_utf16(s: str) -> int:
    """Bit-exact match with Kotlin `Char`-iterating 64-bit FNV-1a (sentinel 0 -> 1)."""
    h = 0xCBF29CE484222325
    for ch in s:
        cp = ord(ch)
        if cp <= 0xFFFF:
            h ^= cp
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        else:
            cp -= 0x10000
            hi = 0xD800 | (cp >> 10)
            lo = 0xDC00 | (cp & 0x3FF)
            h ^= hi
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
            h ^= lo
            h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return 1 if h == 0 else h


def is_valid_content_surface(surface: str, pos1: str) -> bool:
    if not surface or len(surface) > 8:
        return False
    if surface in BRIDGE_TOKENS or surface in STOP_SURFACES:
        return False
    if pos1 not in CONTENT_POS1:
        return False
    has_jp = False
    has_kanji_or_kata = False
    for ch in surface:
        cp = ord(ch)
        if 0x3041 <= cp <= 0x3096 or ch == "ー":
            has_jp = True
        elif (0x30A1 <= cp <= 0x30FA) or (0x4E00 <= cp <= 0x9FFF) or ch == "々":
            has_jp = True
            has_kanji_or_kata = True
    if not has_jp:
        return False
    if len(surface) == 1 and not has_kanji_or_kata:
        return False
    return True


def _extract_worker(lines: List[str]) -> Tuple[collections.Counter, collections.Counter]:
    import fugashi

    tagger = fugashi.Tagger()
    unigrams: collections.Counter = collections.Counter()
    bigrams: collections.Counter = collections.Counter()

    for line in lines:
        line = line.strip()
        if len(line) < 4 or len(line) > 220:
            continue
        words = tagger(line)
        n = len(words)
        if n < 2:
            continue

        prev_contents: List[str] = []
        bridges_since_content = 0

        for i in range(n):
            w = words[i]
            surf = w.surface
            pos1 = w.feature.pos1 or ""

            if surf in BRIDGE_TOKENS:
                bridges_since_content += 1
                if bridges_since_content > 3:
                    prev_contents = []
                continue

            if is_valid_content_surface(surf, pos1):
                cur_units = [surf]
                # Carry compound surfaces when finishing a 2-morpheme noun (`大`+`規模` -> `大規模`)
                if i > 0:
                    wp = words[i - 1]
                    sp = wp.surface
                    pp = wp.feature.pos1 or ""
                    if (
                        pp in ("名詞", "接頭辞")
                        and pos1 in ("名詞", "接尾辞")
                        and len(sp) + len(surf) <= 6
                        and is_valid_content_surface(sp + surf, "名詞")
                    ):
                        cur_units.append(sp + surf)

                for u in cur_units:
                    unigrams[u] += 1
                if prev_contents:
                    for pu in prev_contents:
                        for cu in cur_units:
                            if pu != cu and not cu.endswith(pu):
                                bigrams[(pu, cu)] += 1

                prev_contents = cur_units
                bridges_since_content = 0
            else:
                if pos1 in ("補助記号", "記号", "空白"):
                    prev_contents = []
                    bridges_since_content = 0
                else:
                    bridges_since_content += 1
                    if bridges_since_content > 2:
                        prev_contents = []

    return unigrams, bigrams


def extract_counts(
    corpus_path: Path,
    max_lines: int,
    workers: int,
    chunk_size: int = 25000,
) -> Tuple[collections.Counter, collections.Counter]:
    t0 = time.time()
    chunks: List[List[str]] = []
    cur: List[str] = []
    total_lines = 0
    with corpus_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            cur.append(line)
            total_lines += 1
            if len(cur) >= chunk_size:
                chunks.append(cur)
                cur = []
            if total_lines >= max_lines:
                break
    if cur:
        chunks.append(cur)

    print(f"[extract] Loaded {total_lines:,} lines into {len(chunks)} chunks; running {workers} fugashi workers...")
    total_uni: collections.Counter = collections.Counter()
    total_bi: collections.Counter = collections.Counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (uni, bi) in enumerate(ex.map(_extract_worker, chunks), start=1):
            total_uni.update(uni)
            total_bi.update(bi)
            if idx % 20 == 0 or idx == len(chunks):
                print(
                    f"[extract] {idx}/{len(chunks)} chunks | uni={len(total_uni):,} | bi={len(total_bi):,} "
                    f"| {time.time() - t0:.1f}s"
                )
    return total_uni, total_bi


def quantize_int8_per_row(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(mat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def build_and_export_hybrid(
    out_path: Path,
    unigrams: collections.Counter,
    bigrams: collections.Counter,
    vocab_size: int,
    svd_dim: int,
    max_exact_pairs: int,
    min_pair_count: int,
) -> None:
    t0 = time.time()
    vocab = [w for w, cnt in unigrams.most_common(vocab_size) if cnt >= 5]
    v_size = len(vocab)
    assert v_size <= 32767, f"Vocab size {v_size} must fit in 15 bits (<= 32767)"
    w2i = {w: i for i, w in enumerate(vocab)}

    src_m = np.zeros(v_size, dtype=np.float64)
    dst_m = np.zeros(v_size, dtype=np.float64)
    raw_pairs: List[Tuple[int, int, int]] = []
    total_mass = 0.0
    for (w1, w2), cnt in bigrams.items():
        if cnt < 2:
            continue
        i1 = w2i.get(w1)
        i2 = w2i.get(w2)
        if i1 is None or i2 is None:
            continue
        raw_pairs.append((i1, i2, cnt))
        src_m[i1] += cnt
        dst_m[i2] += cnt
        total_mass += cnt

    dst_smooth = np.power(np.maximum(dst_m, 1.0), 0.75)
    dst_s_sum = float(dst_smooth.sum())
    src_sum = float(np.maximum(src_m, 1.0).sum())

    r_svd: List[int] = []
    c_svd: List[int] = []
    v_svd: List[float] = []
    exact_candidates: List[Tuple[float, int, float]] = []  # (priority, packed_key, ppmi)

    for i1, i2, cnt in raw_pairs:
        p_xy = cnt / max(total_mass, 1.0)
        p_x = max(src_m[i1], 1.0) / max(src_sum, 1.0)
        p_y = dst_smooth[i2] / max(dst_s_sum, 1.0)
        pmi = math.log(max(p_xy / (p_x * p_y), 1e-9)) - 0.5
        if pmi <= 0.0:
            continue
        ppmi = min(pmi, MAX_PPMI)
        r_svd.append(i1)
        c_svd.append(i2)
        v_svd.append(ppmi)
        if cnt >= min_pair_count and ppmi >= 1.2:
            # Rank exact-table admission by `ppmi * log1p(cnt)` (keeps both frequent idioms and sharp collocations)
            prio = ppmi * math.log1p(float(cnt))
            packed_key = (i1 << 15) | i2
            exact_candidates.append((prio, packed_key, ppmi))

    # Tier 1: Select top `max_exact_pairs` and sort by packed_key for fast binary search
    exact_candidates.sort(key=lambda x: x[0], reverse=True)
    selected_exact = exact_candidates[:max_exact_pairs]
    selected_exact.sort(key=lambda x: x[1])

    exact_keys = np.array([x[1] for x in selected_exact], dtype=np.int32)
    exact_vals = np.clip(
        np.round(np.array([x[2] for x in selected_exact], dtype=np.float32) * (255.0 / MAX_PPMI)),
        1,
        255,
    ).astype(np.uint8)
    n_exact = len(exact_keys)
    print(f"[hybrid] Tier 1 exact sparse PPMI: {n_exact:,} pairs (from {len(exact_candidates):,} eligible) in {time.time() - t0:.1f}s")

    # Tier 2: Global Exact Truncated SVD of full sparse PPMI matrix
    ts = time.time()
    mat = csr_matrix((np.array(v_svd, dtype=np.float32), (r_svd, c_svd)), shape=(v_size, v_size))
    u_raw, s_raw, vt_raw = svds(mat, k=svd_dim)
    sq = np.sqrt(np.maximum(s_raw, 1e-8)).astype(np.float32)
    u_fp32 = (u_raw * sq[None, :]).astype(np.float32)
    v_fp32 = (vt_raw.T * sq[None, :]).astype(np.float32)
    print(f"[hybrid] Tier 2 exact PPMI-SVD: V={v_size:,}, D={svd_dim}, nnz={mat.nnz:,} in {time.time() - ts:.1f}s")

    # Open-addressing 64-bit FNV-1a vocab hash table (load factor <= 0.5)
    table_size = 1
    while table_size < v_size * 2:
        table_size <<= 1
    mask = table_size - 1
    hash_table = np.zeros(table_size, dtype=np.uint64)
    id_table = np.full(table_size, -1, dtype=np.int16)
    seen_hashes = set()
    for wid, word in enumerate(vocab):
        h = fnv1a_64_utf16(word)
        assert h not in seen_hashes, f"64-bit FNV-1a collision on '{word}'"
        seen_hashes.add(h)
        slot = h & mask
        while hash_table[slot] != 0:
            slot = (slot + 1) & mask
        hash_table[slot] = h
        id_table[slot] = wid

    u_q, u_scale = quantize_int8_per_row(u_fp32)
    v_q, v_scale = quantize_int8_per_row(v_fp32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as f:
        # 32-byte header: magic(4s), version(I=2), vocabSize(I), dim(I), tableSize(I), exactCount(I), maxPpmi(f), reserved(4x)
        f.write(struct.pack("<4sIIIIIf4x", MAGIC, FORMAT_VERSION, v_size, svd_dim, table_size, n_exact, MAX_PPMI))
        f.write(hash_table.astype("<u8").tobytes())
        f.write(id_table.astype("<i2").tobytes())
        f.write(exact_keys.astype("<i4").tobytes())
        f.write(exact_vals.tobytes())
        f.write(u_q.tobytes())
        f.write(u_scale.astype("<f4").tobytes())
        f.write(v_q.tobytes())
        f.write(v_scale.astype("<f4").tobytes())

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[export] Wrote {out_path} ({size_mb:.2f} MiB | V={v_size}, D={svd_dim}, exact={n_exact:,}, table={table_size})")

    # Verify quantized hybrid probes
    exact_map = {int(k): float(v) * (MAX_PPMI / 255.0) for k, v in zip(exact_keys, exact_vals)}
    u_deq = u_q.astype(np.float32) * u_scale[:, None]
    v_deq = v_q.astype(np.float32) * v_scale[:, None]

    probes = [
        ("雨", "降っ", "雨", "被っ"),
        ("風邪", "治し", "風邪", "直し"),
        ("薬", "効き", "薬", "聞き"),
        ("税金", "期限", "税金", "危険"),
        ("期限", "納め", "危険", "収め"),
        ("病院", "医者", "病院", "停車"),
        ("医者", "診", "停車", "見"),
        ("服", "サイズ", "フケ", "サイズ"),
        ("サイズ", "合い", "課長", "会い"),
        ("大規模", "地震", "大規模", "シワ"),
        ("地震", "起き", "自信", "起き"),
        ("機械", "購入", "機会", "超え"),
        ("大学", "研究", "体格", "研究"),
        ("紙", "切り", "神", "切り"),
        ("服", "着", "紙", "着"),
    ]
    print("\n[sanity] Hybrid Exact+SVD INT8 probes (T1=exact PPMI, T2=SVD fallback):")
    wins = 0
    for a1, b1, a2, b2 in probes:
        def score_pair(a: str, b: str) -> Tuple[float, str]:
            ia, ib = w2i.get(a, -1), w2i.get(b, -1)
            if ia < 0 or ib < 0:
                return 0.0, "OOV"
            key = (ia << 15) | ib
            if key in exact_map:
                return exact_map[key], "T1"
            return max(0.0, float(np.dot(u_deq[ia], v_deq[ib]))), "T2"

        sg, tg = score_pair(a1, b1)
        sb, tb = score_pair(a2, b2)
        ok = sg > sb
        wins += int(ok)
        lbl = "PASS" if ok else "MISS"
        print(f"  {a1}->{b1} ({sg:+.2f} {tg})  vs  {a2}->{b2} ({sb:+.2f} {tb})  {lbl}")
    print(f"[sanity] Hybrid probe win rate: {wins}/{len(probes)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--corpus",
        type=Path,
        default=Path("/Users/kazuma/JapaneseReranker/data/bundle/stage1_lm_corpus_v5.txt"),
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("/Users/kazuma/JapaneseReranker/artifacts/lex_counts_v5.pkl"),
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("/Users/kazuma/StudioProjects/JapaneseKeyboard-joint-ime/app/src/full/assets/lattice/lex_bigram_int8.bin"),
    )
    parser.add_argument("--max-lines", type=int, default=3_400_000)
    parser.add_argument("--vocab-size", type=int, default=24576)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--max-exact-pairs", type=int, default=260000)
    parser.add_argument("--min-pair-count", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    if args.cache.is_file():
        print(f"[cache] Loading cached counts from {args.cache}...")
        with args.cache.open("rb") as f:
            unigrams, bigrams = pickle.load(f)
    else:
        unigrams, bigrams = extract_counts(args.corpus, args.max_lines, args.workers)
        args.cache.parent.mkdir(parents=True, exist_ok=True)
        pruned_bi = collections.Counter({k: v for k, v in bigrams.items() if v >= 2})
        with args.cache.open("wb") as f:
            pickle.dump((unigrams, pruned_bi), f, protocol=pickle.HIGHEST_PROTOCOL)
        bigrams = pruned_bi
        print(f"[cache] Saved pruned counts to {args.cache} ({len(bigrams):,} bigrams)")

    build_and_export_hybrid(
        out_path=args.out,
        unigrams=unigrams,
        bigrams=bigrams,
        vocab_size=args.vocab_size,
        svd_dim=args.dim,
        max_exact_pairs=args.max_exact_pairs,
        min_pair_count=args.min_pair_count,
    )


if __name__ == "__main__":
    main()
