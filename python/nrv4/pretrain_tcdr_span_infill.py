#!/usr/bin/env python3
"""Stage A: Full-Model Span-Infill Contrastive Pretraining for TCDR (Nazuna v4).

Pretrains BOTH the Context Encoder AND Candidate Cross-Attention Decoder end-to-end on
`stage1_lm_corpus_v5.txt` (benchmark-clean Japanese prose) with structured IME context dropout:
  - 35% zero-context (L="", R="")
  - 40% left-only    (L!="", R="")
  - 25% right-present (R!="", mix of L="" and L!="")

Hard negatives per positive span `c_+`:
  - In-batch positive spans of similar character length (cheap, zero dictionary latency)
  - Random character substitution / 1-char deletion / swap (forces fine-grained 1-char sensitivity!)
  - Optional homophone / confusable-surface table mined from Train pools (NEVER Val/Test!).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F

from python.nrv4.tcdr_ref import CONFIGS, TOK_BOS_CAND, TOK_EOS, TOK_PAD, TOK_SEP, py_style_tok
from python.nrv4.train_tcdr_gold import TCDRModel


def build_train_confusable_table(train_jsonl: Path | None, max_rows: int = 100_000) -> dict[str, list[str]]:
    """Mine confusable surface pairs ONLY from Train pools (never Val/Test)."""
    if train_jsonl is None or not train_jsonl.is_file():
        return {}
    table: dict[str, set[str]] = defaultdict(set)
    with open(train_jsonl, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if idx >= max_rows:
                break
            r = json.loads(line)
            cands = r.get("candidates", [])
            label = int(r.get("label", -1))
            if 0 <= label < len(cands):
                gold = cands[label]
                if 1 <= len(gold) <= 10:
                    for j, c in enumerate(cands[:8]):
                        if j != label and c != gold and 1 <= len(c) <= 12:
                            table[gold].add(c)
    return {k: list(v)[:12] for k, v in table.items() if v}


def corrupt_span(s: str, char_pool: list[str], rng: random.Random) -> str:
    if len(s) <= 1:
        return rng.choice(char_pool)
    op = rng.random()
    if op < 0.50:
        # Substitute 1 character (teaches 1-char kanji/kana discrimination)
        pos = rng.randrange(len(s))
        ch = rng.choice(char_pool)
        if ch == s[pos]:
            ch = rng.choice(char_pool)
        return s[:pos] + ch + s[pos + 1:]
    if op < 0.78 and len(s) >= 2:
        # Swap two adjacent characters
        pos = rng.randrange(len(s) - 1)
        if s[pos] != s[pos + 1]:
            return s[:pos] + s[pos + 1] + s[pos] + s[pos + 2:]
        return s[:pos] + rng.choice(char_pool) + s[pos + 1:]
    # Delete 1 character
    pos = rng.randrange(len(s))
    return s[:pos] + s[pos + 1:]


def load_corpus_lines(corpus_path: Path, max_lines: int = 400_000, seed: int = 42) -> list[str]:
    lines: list[str] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if 10 <= len(s) <= 160:
                lines.append(s)
                if len(lines) >= max_lines:
                    break
    rng = random.Random(seed)
    rng.shuffle(lines)
    return lines


def sample_span_batch(
    lines: list[str],
    cursor: int,
    batch_size: int,
    num_negatives: int,
    sp: spm.SentencePieceProcessor,
    char_pool: list[str],
    confusables: dict[str, list[str]],
    rng: random.Random,
) -> tuple[dict[str, torch.Tensor], int]:
    B = batch_size
    K = 1 + num_negatives
    ctxs: list[list[int]] = []
    pos_spans: list[str] = []
    style_ids: list[int] = []

    for _ in range(B):
        line = lines[cursor % len(lines)]
        cursor += 1
        n = len(line)
        span_len = rng.randint(2, min(14, max(2, n - 2)))
        u_ctx = rng.random()
        if u_ctx < 0.35:
            # 35% zero-context (full/long span for L_cand intra-sentence coherence)
            span_len = rng.randint(min(6, n), min(24, n))
            st = rng.randint(0, n - span_len)
            left, span, right = "", line[st:st + span_len], ""
        elif u_ctx < 0.75:
            # 40% left-only
            st = rng.randint(1, max(1, n - span_len))
            left = line[max(0, st - 64):st]
            span = line[st:st + span_len]
            right = ""
        else:
            # 25% right-present (mix of L="" and L!="")
            st = rng.randint(0, max(0, n - span_len - 1))
            left = "" if rng.random() < 0.30 else line[max(0, st - 64):st]
            span = line[st:st + span_len]
            right = line[st + span_len:st + span_len + 24]

        # Train across all 4 style tokens on general prose
        u_st = rng.random()
        sid = 1 if u_st < 0.55 else (0 if u_st < 0.70 else (2 if u_st < 0.85 else 3))
        l_ids = sp.encode(left, out_type=int) if left else []
        r_ids = sp.encode(right, out_type=int) if right else []
        rk = min(len(r_ids), 36)
        lk = min(len(l_ids), 125 - rk)
        ctx = [py_style_tok(sid)] + l_ids[len(l_ids) - lk:] + [TOK_SEP] + r_ids[:rk] + [TOK_EOS]
        ctxs.append(ctx)
        pos_spans.append(span)
        style_ids.append(sid)

    # Construct 1 positive + num_negatives hard negatives per item
    all_c_seqs: list[list[list[int]]] = []
    for b in range(B):
        gold = pos_spans[b]
        negs: list[str] = []
        seen = {gold}
        # 1. Mined confusable negative if exact match exists
        if gold in confusables:
            for c in rng.sample(confusables[gold], k=min(2, len(confusables[gold]))):
                if c not in seen:
                    negs.append(c)
                    seen.add(c)
        # 2. Fine-grained 1-char/swap/del corruptions (half of remaining negatives)
        n_corrupt = max(2, (num_negatives - len(negs)) // 2)
        for _ in range(n_corrupt * 2):
            if len(negs) >= n_corrupt + 2:
                break
            c = corrupt_span(gold, char_pool, rng)
            if c and c not in seen:
                negs.append(c)
                seen.add(c)
        # 3. In-batch spans from other items
        for _ in range(num_negatives * 2):
            if len(negs) >= num_negatives:
                break
            other = pos_spans[rng.randrange(B)]
            if other not in seen:
                negs.append(other)
                seen.add(other)
        while len(negs) < num_negatives:
            negs.append(corrupt_span(gold, char_pool, rng))

        pool = [gold] + negs[:num_negatives]
        c_seqs = []
        for s in pool:
            t = sp.encode(s, out_type=int)[:96]
            if not t:
                t = [1]
            c_seqs.append([TOK_BOS_CAND] + t)
        all_c_seqs.append(c_seqs)

    max_t = max(len(c) for c in ctxs)
    max_l = max(len(s) for cs in all_c_seqs for s in cs)
    ctx_ids = torch.full((B, max_t), TOK_PAD, dtype=torch.long)
    ctx_mask = torch.zeros((B, max_t), dtype=torch.bool)
    cand_ids = torch.full((B, K, max_l), TOK_PAD, dtype=torch.long)
    cand_mask = torch.zeros((B, K, max_l), dtype=torch.bool)

    for b in range(B):
        ctx_ids[b, :len(ctxs[b])] = torch.tensor(ctxs[b], dtype=torch.long)
        ctx_mask[b, :len(ctxs[b])] = True
        for k, seq in enumerate(all_c_seqs[b]):
            cand_ids[b, k, :len(seq)] = torch.tensor(seq, dtype=torch.long)
            if len(seq) > 1:
                cand_mask[b, k, 1:len(seq)] = True

    return {
        "ctx_ids": ctx_ids,
        "ctx_mask": ctx_mask,
        "cand_ids": cand_ids,
        "cand_mask": cand_mask,
        "style_ids": torch.tensor(style_ids, dtype=torch.long),
        "labels": torch.zeros((B,), dtype=torch.long),  # index 0 is always positive
    }, cursor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", choices=list(CONFIGS.keys()), required=True)
    ap.add_argument("--tokenizer", type=Path, required=True)
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--train-jsonl", type=Path, default=None, help="Optional Train JSONL for confusable table (never Val/Test)")
    ap.add_argument("--out-ckpt", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=4000)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--num-negatives", type=int, default=7)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    sp = spm.SentencePieceProcessor(model_file=str(args.tokenizer))
    lines = load_corpus_lines(args.corpus, max_lines=500_000, seed=args.seed)
    char_pool = list({ch for s in lines[:5000] for ch in s if not ch.isspace()})
    confusables = build_train_confusable_table(args.train_jsonl)
    print(f"Loaded {len(lines):,} corpus lines, char_pool={len(char_pool)}, confusables={len(confusables):,}")

    cfg = CONFIGS[args.arch]
    model = TCDRModel(cfg, vocab_size=sp.get_piece_size()).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95))
    warmup = max(100, int(0.05 * args.steps))

    def lr_fn(s: int) -> float:
        if s < warmup:
            return float(s + 1) / float(warmup)
        p = float(s - warmup) / float(max(1, args.steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, p)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_fn)

    cursor = 0
    t0 = time.time()
    loss_acc = 0.0
    model.train()
    for step in range(1, args.steps + 1):
        batch, cursor = sample_span_batch(
            lines, cursor, args.batch_size, args.num_negatives, sp, char_pool, confusables, rng
        )
        ctx_ids = batch["ctx_ids"].to(device, non_blocking=True)
        ctx_mask = batch["ctx_mask"].to(device, non_blocking=True)
        cand_ids = batch["cand_ids"].to(device, non_blocking=True)
        cand_mask = batch["cand_mask"].to(device, non_blocking=True)
        style_ids = batch["style_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
            scores = model(ctx_ids, ctx_mask, cand_ids, cand_mask, style_ids)
            loss = F.cross_entropy(scores.float(), labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        loss_acc += float(loss.item())

        if step % 500 == 0 or step == args.steps:
            acc = (scores.argmax(dim=-1) == 0).float().mean().item()
            print(f"[SpanInfill {args.arch}] step {step}/{args.steps} ({time.time()-t0:.1f}s) "
                  f"loss={loss_acc/min(500, step):.4f} batch_acc={100*acc:.1f}%", flush=True)
            loss_acc = 0.0

    args.out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": model.state_dict(), "cfg": asdict(cfg), "steps": args.steps}, args.out_ckpt)
    print(f"Saved Span-Infill checkpoint: {args.out_ckpt}")


if __name__ == "__main__":
    main()
