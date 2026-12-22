#!/usr/bin/env python3
"""
Phase 2 Lattice Search Enhancer (SLXB v2/v3 Bilingual — Hybrid Exact Sparse PPMI + INT8 Low-Rank SVD):
Builds a Markov-preserving lexical co-occurrence edge scorer for Sumire's `FindPath.forwardDp`,
`backwardAStar`, and C++ `NativeConversionSession` (~2.7 MiB Full-only asset, +0 MB Lite).

Bilingual upgrade (`--include-ascii-bilingual`):
  - Admits ASCII English/tech content surfaces of UTF-16 length `2..8` (matching Kotlin
    `Int8BilinearLexicalEdgeScorer.lookupId` and C++ `NativeLexicalVocab::lookupId` `len <= 8`
    with zero binary format or ABI changes).
  - Reserves `--ascii-vocab-quota` (default 2,048) on top of `--vocab-size` (default 24,576 Japanese
    words -> 26,624 total <= 32,767, keeping `table_size = 65,536` identical and evicting ZERO
    existing top-24,576 Japanese words).
  - Supports `scipy.sparse.linalg.svds` when installed and falls back cleanly to PyTorch
    `torch.svd_lowrank` on sparse COO tensors when `scipy` is absent.
  - Supports `sudachipy` (or `fugashi` when installed) with pre-preserved compound tech tokens
    (`UTF-8`, `Node.js`, `Next.js`, `Wi-Fi`, `macOS`, `iPhone`, `GitHub`, `Python`, `Google`, etc.).
"""

from __future__ import annotations

import argparse
import collections
import math
import os
import pickle
import re
import struct
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np

MAGIC = b"SLXB"
FORMAT_VERSION = 2
MAX_PPMI = 7.0

# Must match `LexicalEdgeScorer.BRIDGE_TOKENS` in Kotlin and C++ identically.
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

ENGLISH_STOPWORDS = frozenset({
    "a", "an", "as", "at", "be", "by", "do", "go", "he", "if", "in", "is", "it",
    "me", "my", "no", "of", "on", "or", "so", "to", "up", "us", "we", "de", "la",
    "en", "et", "al", "vs", "ii", "iii", "iv", "vi", "vii", "viii", "ix", "xi",
    "the", "and", "for", "with", "from", "that", "this", "have", "has", "had",
    "are", "was", "were", "will", "would", "can", "could", "should", "may",
    "not", "but", "you", "your", "our", "they", "them", "their", "his", "her",
    "its", "into", "onto", "over", "under", "about", "after", "before", "than",
    "then", "when", "where", "which", "who", "whom", "what", "how", "why", "all",
    "any", "some", "more", "most", "other", "such", "only", "own", "same", "too",
    "very", "just", "also", "now", "here", "there", "out", "off", "per", "via",
    "etc", "www", "http", "com", "org", "net", "jp", "co",
})

_ASCII_TECH_SPAN_RE = re.compile(r"[A-Za-z][A-Za-z0-9._+-]{1,7}")
_HAS_ASCII_ALPHA_RE = re.compile(r"[A-Za-z]")


def fnv1a_64_utf16(s: str) -> int:
    """Bit-exact match with Kotlin `Char`-iterating and C++ `uint16_t` 64-bit FNV-1a (sentinel 0 -> 1)."""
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


def utf16_len(s: str) -> int:
    return sum(1 if ord(ch) <= 0xFFFF else 2 for ch in s)


def is_ascii_bilingual_surface(surface: str) -> bool:
    if not surface or not (2 <= len(surface) <= 8) or utf16_len(surface) > 8:
        return False
    if not surface.isascii():
        return False
    if surface.lower() in ENGLISH_STOPWORDS:
        return False
    if surface[0] in "._+-" or surface[-1] in "._+-":
        return False
    has_alpha = any("A" <= c <= "Z" or "a" <= c <= "z" for c in surface)
    if not has_alpha:
        return False
    return all(c.isalnum() or c in "._+-" for c in surface)


def is_valid_content_surface(surface: str, pos1: str, *, allow_ascii: bool = False) -> bool:
    if not surface or len(surface) > 8 or utf16_len(surface) > 8:
        return False
    if surface in BRIDGE_TOKENS or surface in STOP_SURFACES:
        return False
    if allow_ascii and is_ascii_bilingual_surface(surface):
        return True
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


def _tokenize_line_with_ascii_spans(
    line: str,
    sudachi_tok,
    sudachi_mode,
    fugashi_tagger,
) -> List[Tuple[str, str]]:
    """Segment ``line`` while preserving compound ASCII tech tokens (``UTF-8``, ``Node.js``, ``Wi-Fi``)."""
    tokens: List[Tuple[str, str]] = []
    pos = 0
    for m in _ASCII_TECH_SPAN_RE.finditer(line):
        start, end = m.span()
        # Only check ASCII neighbors (`str.isalnum()` is True for Japanese kana/kanji!)
        if start > 0 and line[start - 1].isascii() and (line[start - 1].isalnum() or line[start - 1] in "._+-"):
            continue
        if end < len(line) and line[end].isascii() and (line[end].isalnum() or line[end] in "._+-"):
            continue
        if start > pos:
            tokens.extend(_segment_jp_chunk(line[pos:start], sudachi_tok, sudachi_mode, fugashi_tagger))
        span = m.group(0)
        if is_ascii_bilingual_surface(span):
            tokens.append((span, "名詞"))
        pos = end
    if pos < len(line):
        tokens.extend(_segment_jp_chunk(line[pos:], sudachi_tok, sudachi_mode, fugashi_tagger))
    return tokens


def _segment_jp_chunk(
    chunk: str,
    sudachi_tok,
    sudachi_mode,
    fugashi_tagger,
) -> List[Tuple[str, str]]:
    if not chunk.strip():
        return []
    if fugashi_tagger is not None:
        return [(w.surface, w.feature.pos1 or "") for w in fugashi_tagger(chunk)]
    return [(m.surface(), m.part_of_speech()[0]) for m in sudachi_tok.tokenize(chunk, sudachi_mode)]


def _extract_bilingual_worker(lines: List[str]) -> Tuple[collections.Counter, collections.Counter]:
    fugashi_tagger = None
    sudachi_tok = None
    sudachi_mode = None
    try:
        import fugashi  # type: ignore[import-not-found]

        fugashi_tagger = fugashi.Tagger()
    except ImportError:
        from sudachipy import Dictionary, Tokenizer

        dictionary = Dictionary(dict="core")
        sudachi_tok = dictionary.tokenizer() if hasattr(dictionary, "tokenizer") else dictionary.create()
        sudachi_mode = Tokenizer.SplitMode.B

    unigrams: collections.Counter = collections.Counter()
    bigrams: collections.Counter = collections.Counter()

    for line in lines:
        line = line.strip()
        if len(line) < 4 or len(line) > 220 or not _HAS_ASCII_ALPHA_RE.search(line):
            continue
        words = _tokenize_line_with_ascii_spans(line, sudachi_tok, sudachi_mode, fugashi_tagger)
        if len(words) < 2:
            continue

        prev_contents: List[str] = []
        bridges_since_content = 0

        for i, (surf, pos1) in enumerate(words):
            if surf in BRIDGE_TOKENS:
                bridges_since_content += 1
                if bridges_since_content > 3:
                    prev_contents = []
                continue

            if is_valid_content_surface(surf, pos1, allow_ascii=True):
                cur_units = [surf]
                # Emit case-folded variant for uppercase/TitleCase ASCII brands (`Google` -> `google`)
                # only if lowercase is distinct? No: Sumire injects canonical casing (`Google`, `GitHub`,
                # `Python`, `UTF-8`) directly into lattice nodes; keep exact surface!
                if i > 0 and not surf.isascii():
                    sp, pp = words[i - 1]
                    if (
                        not sp.isascii()
                        and pp in ("名詞", "接頭辞")
                        and pos1 in ("名詞", "接尾辞")
                        and len(sp) + len(surf) <= 6
                        and is_valid_content_surface(sp + surf, "名詞", allow_ascii=False)
                    ):
                        cur_units.append(sp + surf)

                for u in cur_units:
                    if is_ascii_bilingual_surface(u):
                        unigrams[u] += 1
                if prev_contents:
                    for pu in prev_contents:
                        for cu in cur_units:
                            # Record only pairs involving at least one ASCII token so pure JP counts
                            # from `lex_counts_v5.pkl` remain 100% untouched.
                            if (is_ascii_bilingual_surface(pu) or is_ascii_bilingual_surface(cu)) and pu != cu:
                                bigrams[(pu, cu)] += 1
                                if not is_ascii_bilingual_surface(pu):
                                    unigrams[pu] += 0  # already counted in JP unigrams
                                if not is_ascii_bilingual_surface(cu):
                                    unigrams[cu] += 0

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


def extract_bilingual_overlay_counts(
    corpus_paths: Sequence[Path],
    max_lines: int,
    workers: int,
    blacklist,
    chunk_size: int = 12000,
) -> Tuple[collections.Counter, collections.Counter]:
    t0 = time.time()
    ascii_lines: List[str] = []
    scanned = 0
    leaked = 0
    for path in corpus_paths:
        if not path.is_file():
            continue
        is_extra = "bilingual_prose_extra" in path.name
        repeat = 6 if is_extra else 1
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                scanned += 1
                if not is_extra and scanned > max_lines:
                    break
                if not _HAS_ASCII_ALPHA_RE.search(line):
                    continue
                s = line.strip()
                if len(s) < 4 or len(s) > 220:
                    continue
                if blacklist is not None and blacklist.is_contaminated(s):
                    leaked += 1
                    continue
                for _ in range(repeat):
                    ascii_lines.append(s)

    chunks = [ascii_lines[i : i + chunk_size] for i in range(0, len(ascii_lines), chunk_size)]
    print(
        f"[bilingual-extract] Filtered {len(ascii_lines):,} clean ASCII-mixed lines "
        f"(excluded {leaked} benchmark-overlapping lines) into {len(chunks)} chunks; workers={workers}..."
    )
    uni: collections.Counter = collections.Counter()
    bi: collections.Counter = collections.Counter()
    if not chunks:
        return uni, bi

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for idx, (u_part, b_part) in enumerate(ex.map(_extract_bilingual_worker, chunks), start=1):
            uni.update(u_part)
            bi.update(b_part)
            if idx % 10 == 0 or idx == len(chunks):
                print(
                    f"[bilingual-extract] {idx}/{len(chunks)} chunks | ascii_uni={len(uni):,} | "
                    f"bilingual_bi={len(bi):,} | {time.time() - t0:.1f}s"
                )
    return uni, bi


def quantize_int8_per_row(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    max_abs = np.max(np.abs(mat), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 1.0).astype(np.float32)
    q = np.clip(np.round(mat / scales[:, None]), -127, 127).astype(np.int8)
    return q, scales


def _compute_truncated_svd(
    rows: List[int],
    cols: List[int],
    vals: List[float],
    v_size: int,
    svd_dim: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute rank-`svd_dim` truncated SVD via `scipy.sparse.linalg.svds` or `torch.svd_lowrank`."""
    try:
        from scipy.sparse import csr_matrix  # type: ignore[import-not-found]
        from scipy.sparse.linalg import svds  # type: ignore[import-not-found]

        mat = csr_matrix((np.array(vals, dtype=np.float32), (rows, cols)), shape=(v_size, v_size))
        u_raw, s_raw, vt_raw = svds(mat, k=svd_dim)
        order = np.argsort(s_raw)[::-1]
        return u_raw[:, order], s_raw[order], vt_raw[order, :]
    except ImportError:
        import torch

        torch.manual_seed(606)
        indices = torch.tensor([rows, cols], dtype=torch.long)
        values = torch.tensor(vals, dtype=torch.float32)
        sp_mat = torch.sparse_coo_tensor(indices, values, size=(v_size, v_size)).coalesce()
        q = min(v_size - 1, max(svd_dim + 24, svd_dim * 2))
        u_t, s_t, v_t = torch.svd_lowrank(sp_mat, q=q, niter=8)
        u_np = u_t[:, :svd_dim].cpu().numpy()
        s_np = s_t[:svd_dim].cpu().numpy()
        vt_np = v_t[:, :svd_dim].T.cpu().numpy()
        return u_np, s_np, vt_np


def build_and_export_hybrid(
    out_path: Path,
    unigrams: collections.Counter,
    bigrams: collections.Counter,
    vocab_size: int,
    svd_dim: int,
    max_exact_pairs: int,
    min_pair_count: int,
    *,
    ascii_unigrams: collections.Counter | None = None,
    ascii_vocab_quota: int = 0,
) -> None:
    t0 = time.time()
    jp_vocab = [w for w, cnt in unigrams.most_common(vocab_size) if cnt >= 5 and not w.isascii()]
    vocab_set = set(jp_vocab)
    ascii_vocab: List[str] = []
    if ascii_unigrams and ascii_vocab_quota > 0:
        for w, cnt in ascii_unigrams.most_common():
            if len(ascii_vocab) >= ascii_vocab_quota:
                break
            if cnt >= 3 and w not in vocab_set and is_ascii_bilingual_surface(w):
                ascii_vocab.append(w)
                vocab_set.add(w)

    vocab = jp_vocab + ascii_vocab
    v_size = len(vocab)
    assert v_size <= 32767, f"Vocab size {v_size} must fit in 15 bits (<= 32767)"
    w2i = {w: i for i, w in enumerate(vocab)}
    print(
        f"[vocab] Total V={v_size:,} (jp={len(jp_vocab):,}, ascii_bilingual={len(ascii_vocab):,})"
    )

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
    exact_candidates: List[Tuple[float, int, float]] = []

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
            prio = ppmi * math.log1p(float(cnt))
            packed_key = (i1 << 15) | i2
            exact_candidates.append((prio, packed_key, ppmi))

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
    print(
        f"[hybrid] Tier 1 exact sparse PPMI: {n_exact:,} pairs (from {len(exact_candidates):,} eligible) in {time.time() - t0:.1f}s"
    )

    ts = time.time()
    u_raw, s_raw, vt_raw = _compute_truncated_svd(r_svd, c_svd, v_svd, v_size, svd_dim)
    sq = np.sqrt(np.maximum(s_raw, 1e-8)).astype(np.float32)
    u_fp32 = (u_raw * sq[None, :]).astype(np.float32)
    v_fp32 = (vt_raw.T * sq[None, :]).astype(np.float32)
    print(
        f"[hybrid] Tier 2 PPMI-SVD: V={v_size:,}, D={svd_dim}, nnz={len(v_svd):,} in {time.time() - ts:.1f}s"
    )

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
        f.write(
            struct.pack(
                "<4sIIIIIf4x",
                MAGIC,
                FORMAT_VERSION,
                v_size,
                svd_dim,
                table_size,
                n_exact,
                MAX_PPMI,
            )
        )
        f.write(hash_table.astype("<u8").tobytes())
        f.write(id_table.astype("<i2").tobytes())
        f.write(exact_keys.astype("<i4").tobytes())
        f.write(exact_vals.tobytes())
        f.write(u_q.tobytes())
        f.write(u_scale.astype("<f4").tobytes())
        f.write(v_q.tobytes())
        f.write(v_scale.astype("<f4").tobytes())

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(
        f"[export] Wrote {out_path} ({size_mb:.2f} MiB | V={v_size}, D={svd_dim}, exact={n_exact:,}, table={table_size})"
    )

    exact_map = {int(k): float(v) * (MAX_PPMI / 255.0) for k, v in zip(exact_keys, exact_vals)}
    u_deq = u_q.astype(np.float32) * u_scale[:, None]
    v_deq = v_q.astype(np.float32) * v_scale[:, None]

    def score_pair(a: str, b: str) -> Tuple[float, str]:
        ia, ib = w2i.get(a, -1), w2i.get(b, -1)
        if ia < 0 or ib < 0:
            return 0.0, "OOV"
        key = (ia << 15) | ib
        if key in exact_map:
            return exact_map[key], "T1"
        return max(0.0, float(np.dot(u_deq[ia], v_deq[ib]))), "T2"

    jp_probes = [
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
    print("\n[sanity] Pure Japanese Hybrid Exact+SVD INT8 probes:")
    jp_wins = 0
    for a1, b1, a2, b2 in jp_probes:
        sg, tg = score_pair(a1, b1)
        sb, tb = score_pair(a2, b2)
        ok = sg > sb
        jp_wins += int(ok)
        print(f"  {a1}->{b1} ({sg:+.2f} {tg})  vs  {a2}->{b2} ({sb:+.2f} {tb})  {'PASS' if ok else 'MISS'}")
    print(f"[sanity] Pure Japanese probe win rate: {jp_wins}/{len(jp_probes)}")

    if ascii_vocab:
        bi_probes = [
            ("Google", "検索", "Google", "研削"),
            ("GitHub", "公開", "GitHub", "航海"),
            ("Python", "実装", "Python", "疾走"),
            ("Docker", "起動", "Docker", "軌道"),
            ("UTF-8", "保存", "UTF-8", "舗装"),
            ("JSON", "整形", "JSON", "生計"),
            ("Slack", "返信", "Slack", "変身"),
            ("CPU", "負荷", "CPU", "孵化"),
            ("README", "記載", "README", "鬼才"),
            ("Wi-Fi", "接続", "Wi-Fi", "拙速"),
            ("API", "連携", "API", "連形"),
            ("HTTPS", "証明書", "HTTPS", "照明書"),
        ]
        print("\n[sanity] Bilingual Mixed English-Japanese Hybrid INT8 probes:")
        bi_wins = 0
        for a1, b1, a2, b2 in bi_probes:
            sg, tg = score_pair(a1, b1)
            sb, tb = score_pair(a2, b2)
            ok = sg > sb
            bi_wins += int(ok)
            print(f"  {a1}->{b1} ({sg:+.2f} {tg})  vs  {a2}->{b2} ({sb:+.2f} {tb})  {'PASS' if ok else 'MISS'}")
        print(f"[sanity] Bilingual probe win rate: {bi_wins}/{len(bi_probes)}")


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
        "--bilingual-cache",
        type=Path,
        default=None,
        help="Optional cache file for extracted ASCII-bilingual overlay counts.",
    )
    parser.add_argument(
        "--extra-bilingual-corpus",
        type=Path,
        default=None,
        help="Optional decontaminated bilingual prose txt file.",
    )
    parser.add_argument(
        "--benchmarks",
        type=Path,
        nargs="*",
        default=(),
        help="Read-only benchmark JSONL files excluded during bilingual count extraction.",
    )
    parser.add_argument("--include-ascii-bilingual", action="store_true")
    parser.add_argument("--ascii-vocab-quota", type=int, default=2048)
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
    )
    parser.add_argument("--max-lines", type=int, default=3_400_000)
    parser.add_argument("--vocab-size", type=int, default=24576)
    parser.add_argument("--dim", type=int, default=16)
    parser.add_argument("--max-exact-pairs", type=int, default=275000)
    parser.add_argument("--min-pair-count", type=int, default=3)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    args = parser.parse_args()

    if not args.cache.is_file():
        raise FileNotFoundError(f"Base Japanese count cache not found: {args.cache}")
    print(f"[cache] Loading base Japanese counts from {args.cache}...")
    with args.cache.open("rb") as f:
        unigrams, bigrams = pickle.load(f)

    ascii_uni: collections.Counter | None = None
    if args.include_ascii_bilingual:
        if args.bilingual_cache is not None and args.bilingual_cache.is_file():
            print(f"[cache] Loading bilingual overlay counts from {args.bilingual_cache}...")
            with args.bilingual_cache.open("rb") as f:
                ascii_uni, bi_overlay = pickle.load(f)
        else:
            blacklist = None
            if args.benchmarks:
                from python.data.generate_bilingual_mixed import StrictBenchmarkBlacklist

                blacklist = StrictBenchmarkBlacklist(shingle_len=10)
                for bp in args.benchmarks:
                    blacklist.load_jsonl(bp)
            corpora = [args.corpus]
            if args.extra_bilingual_corpus is not None:
                corpora.append(args.extra_bilingual_corpus)
            ascii_uni, bi_overlay = extract_bilingual_overlay_counts(
                corpora,
                max_lines=args.max_lines,
                workers=args.workers,
                blacklist=blacklist,
            )
            if args.bilingual_cache is not None:
                args.bilingual_cache.parent.mkdir(parents=True, exist_ok=True)
                pruned_overlay = collections.Counter({k: v for k, v in bi_overlay.items() if v >= 2})
                with args.bilingual_cache.open("wb") as f:
                    pickle.dump((ascii_uni, pruned_overlay), f, protocol=pickle.HIGHEST_PROTOCOL)
                bi_overlay = pruned_overlay
        merged_bi = collections.Counter(bigrams)
        merged_bi.update(bi_overlay)
        bigrams = merged_bi

    build_and_export_hybrid(
        out_path=args.out,
        unigrams=unigrams,
        bigrams=bigrams,
        vocab_size=args.vocab_size,
        svd_dim=args.dim,
        max_exact_pairs=args.max_exact_pairs,
        min_pair_count=args.min_pair_count,
        ascii_unigrams=ascii_uni,
        ascii_vocab_quota=args.ascii_vocab_quota if args.include_ascii_bilingual else 0,
    )


if __name__ == "__main__":
    main()
