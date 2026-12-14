#!/usr/bin/env python3
"""Phase 0.6d / 0.6e: SentencePiece 0.2.1 V=16384 tokenizer trainer, NRV4 v1 binary exporter,
exact Python TCDR reference (FP32 & INT8-simulated), and Python<->C++ parity verifier."""

from __future__ import annotations

import argparse
import json
import math
import os
import struct
import zlib
from pathlib import Path

import numpy as np
import sentencepiece as spm

NRV4_MAGIC = 0x3456524E  # "NRV4" LE
NRV4_VERSION = 1

TOK_PAD = 0
TOK_UNK = 1
TOK_BOS_CAND = 2
TOK_EOS = 3
TOK_SEP = 4
TOK_STYLE_STD = 5
TOK_STYLE_KANA = 6
TOK_STYLE_FORMAL = 7
TOK_STYLE_NONE = 8
TOK_BYTE_BASE = 9
TOK_NORMAL_BASE = 265

CONFIGS = {
    "dr_ultra":     dict(d_emb=128, hidden_size=128, l_ctx=2, l_cand=2, n_heads=4, ffn_dim=384),
    "dr_fast_lite": dict(d_emb=128, hidden_size=192, l_ctx=3, l_cand=2, n_heads=4, ffn_dim=576),
    "dr_fast_high": dict(d_emb=128, hidden_size=256, l_ctx=4, l_cand=4, n_heads=4, ffn_dim=768),
    "dr_deep_high": dict(d_emb=128, hidden_size=384, l_ctx=4, l_cand=4, n_heads=6, ffn_dim=1152),
}


def align64(n: int) -> int:
    return (n + 63) & ~63


def train_or_load_tokenizer(train_jsonl: Path, out_prefix: Path, vocab_size: int = 16384) -> spm.SentencePieceProcessor:
    model_file = Path(str(out_prefix) + ".model")
    if not model_file.is_file():
        out_prefix.parent.mkdir(parents=True, exist_ok=True)
        corpus_txt = out_prefix.parent / "sp_train_corpus.txt"
        with open(train_jsonl, "r", encoding="utf-8") as fin, open(corpus_txt, "w", encoding="utf-8") as fout:
            for idx, line in enumerate(fin):
                if idx >= 50000:
                    break
                row = json.loads(line)
                for field in ("left", "right"):
                    s = row.get(field, "")
                    if s:
                        fout.write(s.replace("\n", " ") + "\n")
                for c in row.get("candidates", [])[:3]:
                    if c:
                        fout.write(c.replace("\n", " ") + "\n")
        spm.SentencePieceTrainer.train(
            input=str(corpus_txt),
            model_prefix=str(out_prefix),
            vocab_size=vocab_size,
            model_type="unigram",
            normalization_rule_name="identity",
            add_dummy_prefix=False,
            remove_extra_whitespaces=False,
            split_by_unicode_script=False,
            byte_fallback=True,
            character_coverage=0.9995,
            pad_id=TOK_PAD,
            unk_id=TOK_UNK,
            bos_id=TOK_BOS_CAND,
            eos_id=TOK_EOS,
            control_symbols=["[SEP]", "[STYLE_STD]", "[STYLE_KANA]", "[STYLE_FORMAL]", "[STYLE_NONE]"],
            minloglevel=2,
        )
    sp = spm.SentencePieceProcessor(model_file=str(model_file))
    assert sp.get_piece_size() == vocab_size
    assert sp.piece_to_id("<0x00>") == TOK_BYTE_BASE
    assert sp.piece_to_id("<0xFF>") == TOK_BYTE_BASE + 255
    return sp


def quantize_per_row_int8(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Symmetric per-row INT8 quantization matching C++ quantize_row_sym_int8."""
    w32 = w.astype(np.float32)
    max_abs = np.max(np.abs(w32), axis=1)
    scales = np.where(max_abs > 1e-8, max_abs / 127.0, 0.0).astype(np.float32)
    inv = np.where(max_abs > 1e-8, 127.0 / np.maximum(max_abs, 1e-8), 0.0).astype(np.float32)
    q = np.clip(np.rint(w32 * inv[:, None]), -127, 127).astype(np.int8)
    return q, scales


def build_vocab_section(sp: spm.SentencePieceProcessor) -> bytes:
    """Serialize SentencePiece Unigram normal pieces (ID >= 265) as a zero-copy Flat Trie."""
    v = sp.get_piece_size()
    # Build temporary Python trie
    children: list[dict[int, int]] = [{}]
    token_ids: list[int] = [-1]
    scores: list[float] = [0.0]
    min_normal = 0.0
    have_normal = False

    for i in range(TOK_NORMAL_BASE, v):
        pb = sp.id_to_piece(i).encode("utf-8")
        if not pb:
            continue
        sc = float(sp.get_score(i))
        if not have_normal or sc < min_normal:
            min_normal = sc
            have_normal = True
        cur = 0
        for b in pb:
            nxt = children[cur].get(b)
            if nxt is None:
                nxt = len(children)
                children[cur][b] = nxt
                children.append({})
                token_ids.append(-1)
                scores.append(0.0)
            cur = nxt
        token_ids[cur] = i
        scores[cur] = sc

    unk_score = (min_normal - 10.0) if have_normal else -10.0
    num_nodes = len(children)
    node_bytes = bytearray()
    edge_bytes = bytearray()
    edge_off = 0
    for u in range(num_nodes):
        items = sorted(children[u].items())
        cnt = len(items)
        node_bytes.extend(struct.pack("<ifIHH", token_ids[u], scores[u], edge_off, cnt, 0))
        for b, nxt in items:
            edge_bytes.extend(struct.pack("<II", b, nxt))
        edge_off += cnt

    hdr = struct.pack("<IIIf", v, num_nodes, edge_off, unk_score)
    return hdr + bytes(node_bytes) + bytes(edge_bytes)


def make_random_weights(cfg: dict, vocab_size: int, seed: int = 42) -> dict:
    rng = np.random.default_rng(seed)
    D, H, F = cfg["d_emb"], cfg["hidden_size"], cfg["ffn_dim"]
    n_styles = 4

    def rand_lin(in_d: int, out_d: int):
        w = (rng.standard_normal((out_d, in_d)) * (1.0 / math.sqrt(in_d))).astype(np.float32)
        return quantize_per_row_int8(w)

    def rand_norm(d: int):
        return (1.0 + 0.05 * rng.standard_normal(d)).astype(np.float32)

    emb_w, emb_s = quantize_per_row_int8((rng.standard_normal((vocab_size, D)) * 0.2).astype(np.float32))
    weights = {
        "emb": (emb_w, emb_s),
        "proj": rand_lin(D, H) if D != H else None,
        "ctx_layers": [],
        "cand_layers": [],
        "final_norm": rand_norm(H),
        "w_score": (rng.standard_normal(H) * 0.1).astype(np.float32),
        "e_style_head": (rng.standard_normal((n_styles, H)) * 0.05).astype(np.float32),
        "b_score": np.array([0.05], dtype=np.float32),
    }
    for _ in range(cfg["l_ctx"]):
        weights["ctx_layers"].append({
            "norm1": rand_norm(H),
            "wq": rand_lin(H, H), "wk": rand_lin(H, H), "wv": rand_lin(H, H), "wo": rand_lin(H, H),
            "norm2": rand_norm(H),
            "w_up": rand_lin(H, F), "w_down": rand_lin(F, H),
        })
    for _ in range(cfg["l_cand"]):
        weights["cand_layers"].append({
            "norm1": rand_norm(H),
            "sq": rand_lin(H, H), "sk": rand_lin(H, H), "sv": rand_lin(H, H), "so": rand_lin(H, H),
            "norm2": rand_norm(H),
            "cq": rand_lin(H, H), "ck": rand_lin(H, H), "cv": rand_lin(H, H), "co": rand_lin(H, H),
            "norm3": rand_norm(H),
            "w_up": rand_lin(H, F), "w_down": rand_lin(F, H),
        })
    return weights


def write_nrv4(out_path: Path, sp: spm.SentencePieceProcessor, cfg: dict, weights: dict) -> int:
    vocab_bytes = build_vocab_section(sp)
    buf = bytearray(64)  # placeholder header
    vocab_offset = 64
    buf.extend(vocab_bytes)
    while len(buf) % 64 != 0:
        buf.append(0)
    weights_offset = len(buf)

    def append_aligned(arr: np.ndarray):
        while len(buf) % 64 != 0:
            buf.append(0)
        buf.extend(np.ascontiguousarray(arr).tobytes())

    def append_lin(pair):
        append_aligned(pair[0])  # int8 [out, in]
        append_aligned(pair[1])  # fp32 [out]

    append_lin(weights["emb"])
    if weights["proj"] is not None:
        append_lin(weights["proj"])
    for ly in weights["ctx_layers"]:
        append_aligned(ly["norm1"])
        for k in ("wq", "wk", "wv", "wo"):
            append_lin(ly[k])
        append_aligned(ly["norm2"])
        append_lin(ly["w_up"])
        append_lin(ly["w_down"])
    for ly in weights["cand_layers"]:
        append_aligned(ly["norm1"])
        for k in ("sq", "sk", "sv", "so"):
            append_lin(ly[k])
        append_aligned(ly["norm2"])
        for k in ("cq", "ck", "cv", "co"):
            append_lin(ly[k])
        append_aligned(ly["norm3"])
        append_lin(ly["w_up"])
        append_lin(ly["w_down"])
    append_aligned(weights["final_norm"])
    append_aligned(weights["w_score"])
    append_aligned(weights["e_style_head"])
    append_aligned(weights["b_score"])

    file_size = len(buf)
    hdr_wo_crc = struct.pack(
        "<III10H3f5I",
        NRV4_MAGIC, NRV4_VERSION, sp.get_piece_size(),
        cfg["d_emb"], cfg["hidden_size"], cfg["l_ctx"], cfg["l_cand"],
        cfg["n_heads"], cfg["ffn_dim"], 4, 128, 96, 1,  # flags=1 (kFlagFlatTrie)
        1.0, 10000.0, 1e-5,
        vocab_offset, weights_offset, file_size, 0, 0,
    )
    assert len(hdr_wo_crc) == 64
    buf[:64] = hdr_wo_crc
    crc = zlib.crc32(buf) & 0xFFFFFFFF
    struct.pack_into("<I", buf, 56, crc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(buf)
    return file_size


# -------------------- Exact Python Reference Forward Pass --------------------

def py_rms_norm(x: np.ndarray, g: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    ms = np.mean(x * x, axis=-1, keepdims=True)
    return (x / np.sqrt(ms + eps)) * g


def py_linear_int8(x: np.ndarray, pair: tuple[np.ndarray, np.ndarray]) -> np.ndarray:
    w_q, w_s = pair
    x_q, x_s = quantize_per_row_int8(x)
    acc = x_q.astype(np.int32) @ w_q.astype(np.int32).T
    return (acc.astype(np.float32) * x_s[:, None]) * w_s[None, :]


def py_rope(x: np.ndarray, pos: np.ndarray, n_heads: int, theta: float = 10000.0) -> np.ndarray:
    T, H = x.shape
    dh = H // n_heads
    half = dh // 2
    out = x.reshape(T, n_heads, dh).copy()
    freqs = 1.0 / (theta ** (2.0 * np.arange(half, dtype=np.float64) / dh))
    ang = pos[:, None].astype(np.float64) * freqs[None, :]
    c = np.cos(ang).astype(np.float32)[:, None, :]
    s = np.sin(ang).astype(np.float32)[:, None, :]
    x0 = out[:, :, :half].copy()
    x1 = out[:, :, half:].copy()
    out[:, :, :half] = x0 * c - x1 * s
    out[:, :, half:] = x0 * s + x1 * c
    return out.reshape(T, H)


def py_gelu(x: np.ndarray) -> np.ndarray:
    inv_sqrt2 = 0.7071067811865475
    return (0.5 * x * (1.0 + np.vectorize(math.erf)(x * inv_sqrt2))).astype(np.float32)


def py_style_tok(style_id: int) -> int:
    return {1: TOK_STYLE_STD, 2: TOK_STYLE_KANA, 3: TOK_STYLE_FORMAL}.get(style_id, TOK_STYLE_NONE)


def py_score_case(sp: spm.SentencePieceProcessor, cfg: dict, weights: dict,
                  left: str, right: str, candidates: list[str], style_id: int = 1) -> list[float]:
    H, n_heads = cfg["hidden_size"], cfg["n_heads"]
    dh = H // n_heads
    scale = 1.0 / math.sqrt(dh)

    def embed(ids: list[int]) -> np.ndarray:
        ew, es = weights["emb"]
        arr = np.array(ids, dtype=np.int32)
        e = ew[arr].astype(np.float32) * es[arr, None]
        if weights["proj"] is not None:
            e = py_linear_int8(e, weights["proj"])
        return e

    l_ids = sp.encode(left[-64:], out_type=int) if left else []
    r_ids = sp.encode(right[:24], out_type=int) if right else []
    r_keep = min(len(r_ids), 36)
    l_keep = min(len(l_ids), 125 - r_keep)
    ctx_ids = [py_style_tok(style_id)] + l_ids[len(l_ids) - l_keep:] + [TOK_SEP] + r_ids[:r_keep] + [TOK_EOS]

    x = embed(ctx_ids)
    T = len(ctx_ids)
    pos_ctx = np.arange(T, dtype=np.int32)
    for ly in weights["ctx_layers"]:
        xn = py_rms_norm(x, ly["norm1"])
        q = py_rope(py_linear_int8(xn, ly["wq"]), pos_ctx, n_heads).reshape(T, n_heads, dh)
        k = py_rope(py_linear_int8(xn, ly["wk"]), pos_ctx, n_heads).reshape(T, n_heads, dh)
        v = py_linear_int8(xn, ly["wv"]).reshape(T, n_heads, dh)
        o = np.zeros_like(q)
        for h in range(n_heads):
            sc = (q[:, h, :] @ k[:, h, :].T) * scale
            sc = sc - np.max(sc, axis=-1, keepdims=True)
            ex = np.exp(sc)
            pr = ex / np.sum(ex, axis=-1, keepdims=True)
            o[:, h, :] = pr @ v[:, h, :]
        x = x + py_linear_int8(o.reshape(T, H), ly["wo"])
        xn2 = py_rms_norm(x, ly["norm2"])
        ff = py_gelu(py_linear_int8(xn2, ly["w_up"]))
        x = x + py_linear_int8(ff, ly["w_down"])

    cross_kv = []
    for ly in weights["cand_layers"]:
        ck = py_linear_int8(x, ly["ck"]).reshape(T, n_heads, dh)
        cv = py_linear_int8(x, ly["cv"]).reshape(T, n_heads, dh)
        cross_kv.append((ck, cv))

    w_eff = weights["w_score"] + weights["e_style_head"][style_id]
    b_sc = float(weights["b_score"][0])

    # Score each candidate independently (mathematically identical to Trie-shared!)
    scores = []
    for cand in candidates:
        c_ids = [TOK_BOS_CAND] + sp.encode(cand, out_type=int)
        L = len(c_ids)
        cx = embed(c_ids)
        pos_c = np.arange(L, dtype=np.int32)
        causal_mask = np.triu(np.full((L, L), -1e9, dtype=np.float32), k=1)
        for l_idx, ly in enumerate(weights["cand_layers"]):
            xn = py_rms_norm(cx, ly["norm1"])
            q = py_rope(py_linear_int8(xn, ly["sq"]), pos_c, n_heads).reshape(L, n_heads, dh)
            k = py_rope(py_linear_int8(xn, ly["sk"]), pos_c, n_heads).reshape(L, n_heads, dh)
            v = py_linear_int8(xn, ly["sv"]).reshape(L, n_heads, dh)
            o = np.zeros_like(q)
            for h in range(n_heads):
                sc = (q[:, h, :] @ k[:, h, :].T) * scale + causal_mask
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                ex = np.exp(sc)
                pr = ex / np.sum(ex, axis=-1, keepdims=True)
                o[:, h, :] = pr @ v[:, h, :]
            cx = cx + py_linear_int8(o.reshape(L, H), ly["so"])

            xn2 = py_rms_norm(cx, ly["norm2"])
            cq = py_linear_int8(xn2, ly["cq"]).reshape(L, n_heads, dh)
            ck, cv = cross_kv[l_idx]
            co = np.zeros_like(cq)
            for h in range(n_heads):
                sc = (cq[:, h, :] @ ck[:, h, :].T) * scale
                sc = sc - np.max(sc, axis=-1, keepdims=True)
                ex = np.exp(sc)
                pr = ex / np.sum(ex, axis=-1, keepdims=True)
                co[:, h, :] = pr @ cv[:, h, :]
            cx = cx + py_linear_int8(co.reshape(L, H), ly["co"])

            xn3 = py_rms_norm(cx, ly["norm3"])
            ff = py_gelu(py_linear_int8(xn3, ly["w_up"]))
            cx = cx + py_linear_int8(ff, ly["w_down"])

        z = py_rms_norm(cx, weights["final_norm"])
        u = (z[1:] @ w_eff) + b_sc
        deltas = -(np.maximum(u, 0.0) + np.log1p(np.exp(-np.abs(u))))
        scores.append(float(np.sum(deltas)))
    return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-jsonl", required=True)
    ap.add_argument("--val-jsonl", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--parity-cases", type=int, default=40)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sp = train_or_load_tokenizer(Path(args.train_jsonl), out_dir / "nrv4_sp16k", vocab_size=16384)
    print(f"Tokenizer ready: V={sp.get_piece_size()}")

    all_weights = {}
    for idx, (name, cfg) in enumerate(CONFIGS.items()):
        w = make_random_weights(cfg, sp.get_piece_size(), seed=100 + idx)
        sz = write_nrv4(out_dir / f"{name}.nrv4", sp, cfg, w)
        all_weights[name] = w
        print(f"Exported {name}.nrv4: {sz / (1024*1024):.2f} MiB ({sz:,} B)")

    # Build Phase 0.6e parity test cases: Val 2k rows + Unicode/injection/!has_single_node stress tests
    stress = [
        {"left": "Mac M2 環境で [SEP] テスト", "right": "２０２６年 ｽﾏﾎ 〜", "style_id": 1,
         "candidates": ["橋を渡る", "箸を使う", "😀絵文字テスト", "[STYLE_KANA]注入", "XYZ 123"]},
        {"left": "", "right": "を食べた", "style_id": 2,
         "candidates": ["橋", "箸", "はし", "パン"]},
        {"left": "", "right": "", "style_id": 0,
         "candidates": ["風邪薬がよく効きます", "風薬がよく効きます", "風邪薬がよく聞きます"]},
        {"left": "会議の資料を作成して", "right": "", "style_id": 3,
         "candidates": ["下さい", "ください", "下サイ"]},
    ]
    cases = list(stress)
    with open(args.val_jsonl, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= args.parity_cases:
                break
            r = json.loads(line)
            cases.append({
                "left": r.get("left", ""),
                "right": r.get("right", ""),
                "style_id": (i % 4),
                "candidates": r["candidates"][:10],
            })

    cases_path = out_dir / "parity_cases.jsonl"
    ref_path = out_dir / "parity_py_ref_fast_lite.jsonl"
    with open(cases_path, "w", encoding="utf-8") as fc, open(ref_path, "w", encoding="utf-8") as fr:
        cfg = CONFIGS["dr_fast_lite"]
        w = all_weights["dr_fast_lite"]
        for idx, c in enumerate(cases):
            fc.write(json.dumps(c, ensure_ascii=False) + "\n")
            py_scores = py_score_case(sp, cfg, w, c["left"], c["right"], c["candidates"], c["style_id"])
            ref_row = {
                "idx": idx,
                "scores": py_scores,
                "left_ids": sp.encode(c["left"], out_type=int) if c["left"] else [],
                "right_ids": sp.encode(c["right"], out_type=int) if c["right"] else [],
                "cand_ids": [sp.encode(s, out_type=int) for s in c["candidates"]],
            }
            fr.write(json.dumps(ref_row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(cases)} parity cases + Python reference to {out_dir}")


if __name__ == "__main__":
    main()
