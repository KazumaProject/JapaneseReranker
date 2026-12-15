#!/usr/bin/env python3
"""
Phase 0.9 Track B/C — Fast Batched GPU Teacher Scorer (supports v6_small / v6_xsmall / Qwen2.5 / llm-jp).
Scores candidate pools with Prefix KV Cache on GPU in BF16, producing:
  - `teacher_scores`       : Pure teacher log-likelihoods with (left, right) context (NO Viterbi cost!)
  - `teacher_scores_noctx` : Optional pure teacher log-likelihoods with empty context (for Method 7 Context-Delta KD!)
Zero leakage: ONLY scores training pools (NEVER AJIMEE / Anthy / Holdout)!
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import sentencepiece as spm
import torch
import torch.nn.functional as F

from python.nrv4.phase09_trackC_compress_sn import CompressedSNLM, compress_from_pretrained_hf, encode_nazuna_prompt


def load_jsonl(p: Path, limit: int = 0) -> list[dict]:
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            out.append(json.loads(line))
            if limit > 0 and len(out) >= limit:
                break
    return out


def score_with_snlm_hf(
    hf_dir: Path,
    rows: list[dict],
    device: torch.device,
    include_noctx: bool = True,
) -> tuple[list[list[float]], list[list[float]] | None]:
    cfg = json.loads((hf_dir / "config.json").read_text())
    sp = spm.SentencePieceProcessor(model_file=str(hf_dir / "tokenizer.model"))
    model = compress_from_pretrained_hf(
        hf_dir=hf_dir,
        keep_layers=list(range(int(cfg["num_hidden_layers"]))),
        target_ffn=int(cfg["intermediate_size"]),
        emb_rank=0,
        weight_share_pairs=False,
        device=device,
    ).to(device)
    model.eval()

    sc_ctx: list[list[float]] = []
    sc_noctx: list[list[float]] | None = [] if include_noctx else None
    t0 = time.time()
    with torch.no_grad():
        for i, r in enumerate(rows):
            cands = r.get("candidates") or []
            pref, cids, suff = encode_nazuna_prompt(sp, str(r.get("left") or ""), cands, str(r.get("right") or ""))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                s1, _ = model.score_candidates_batch(pref, cids, suff, mode="exact", device=device)
            sc_ctx.append([round(float(x), 5) for x in s1.float().cpu().tolist()])
            if include_noctx:
                bos = sp.bos_id() if sp.bos_id() >= 0 else 1
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    s0, _ = model.score_candidates_batch([bos], cids, [], mode="exact", device=device)
                sc_noctx.append([round(float(x), 5) for x in s0.float().cpu().tolist()])
            if (i + 1) % 1000 == 0 or i + 1 == len(rows):
                print(f"  [Teacher {hf_dir.name}] {i+1}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
    return sc_ctx, sc_noctx


def score_with_hf_transformers(
    model_id: str,
    rows: list[dict],
    device: torch.device,
    include_noctx: bool = False,
) -> tuple[list[list[float]], list[list[float]] | None]:
    """Score candidate pools using any HuggingFace AutoModelForCausalLM (e.g. Qwen/Qwen2.5-7B or llm-jp)."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
        device_map="auto" if device.type == "cuda" else None,
    )
    if device.type != "cuda":
        model = model.to(device)
    model.eval()
    bos_id = tok.bos_token_id if tok.bos_token_id is not None else tok.eos_token_id

    @torch.no_grad()
    def score_one(left: str, cands: list[str], right: str) -> list[float]:
        K = len(cands)
        if K == 0:
            return []
        l_ids = tok.encode(left, add_special_tokens=False)[-48:] if left else []
        r_ids = tok.encode(right, add_special_tokens=False)[:16] if right else []
        pref = ([bos_id] if bos_id is not None else []) + l_ids
        if not pref:
            pref = [tok.eos_token_id or 0]
        c_ids = [tok.encode(c, add_special_tokens=False) + r_ids for c in cands]
        max_c = max(len(x) for x in c_ids)
        if max_c == 0:
            return [0.0] * K

        # Encode prefix once with HF KV cache (legacy/DynamicCache compatible)
        p_t = torch.tensor([pref], dtype=torch.long, device=model.device)
        out_p = model(input_ids=p_t, use_cache=True)
        last_logits = out_p.logits[:, -1:, :].expand(K, 1, -1)  # predicts c_ids[:, 0]

        # Batch K continuations (re-run full prefix+cont in one padded batch for universal HF cache safety)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        P = len(pref)
        tot_len = P + max_c
        inp = torch.full((K, tot_len), pad_id, dtype=torch.long, device=model.device)
        attn = torch.zeros((K, tot_len), dtype=torch.long, device=model.device)
        for k, seq in enumerate(c_ids):
            full = pref + seq
            inp[k, : len(full)] = torch.tensor(full, dtype=torch.long, device=model.device)
            attn[k, : len(full)] = 1
        logits = model(input_ids=inp, attention_mask=attn, use_cache=False).logits  # [K, P+max_c, V]
        # Logits at pos P-1 .. P+len(seq)-2 predict tokens at P .. P+len(seq)-1
        logp = F.log_softmax(logits[:, P - 1 : tot_len - 1, :].float(), dim=-1)
        scores = []
        for k, seq in enumerate(c_ids):
            if not seq:
                scores.append(0.0)
                continue
            tgt = torch.tensor(seq, dtype=torch.long, device=model.device)
            lp = logp[k, : len(seq), :].gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum()
            scores.append(round(float(lp.item()), 5))
        return scores

    sc_ctx: list[list[float]] = []
    sc_noctx: list[list[float]] | None = [] if include_noctx else None
    t0 = time.time()
    for i, r in enumerate(rows):
        cands = r.get("candidates") or []
        sc_ctx.append(score_one(str(r.get("left") or ""), cands, str(r.get("right") or "")))
        if include_noctx:
            sc_noctx.append(score_one("", cands, ""))
        if (i + 1) % 500 == 0 or i + 1 == len(rows):
            print(f"  [HF Teacher {model_id}] {i+1}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
    return sc_ctx, sc_noctx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-jsonl", required=True)
    ap.add_argument("--out-jsonl", required=True)
    ap.add_argument("--hf-local-dir", default="", help="Fast exact KV-cache scorer for local v6_small / v6_xsmall")
    ap.add_argument("--hf-model-id", default="", help="Optional HuggingFace model ID (e.g. Qwen/Qwen2.5-7B)")
    ap.add_argument("--include-noctx", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = load_jsonl(Path(args.in_jsonl), limit=args.limit)
    if args.hf_local_dir:
        sc_ctx, sc_noctx = score_with_snlm_hf(Path(args.hf_local_dir), rows, device, include_noctx=args.include_noctx)
        t_name = Path(args.hf_local_dir).name
    elif args.hf_model_id:
        sc_ctx, sc_noctx = score_with_hf_transformers(args.hf_model_id, rows, device, include_noctx=args.include_noctx)
        t_name = args.hf_model_id
    else:
        raise ValueError("Specify either --hf-local-dir or --hf-model-id")

    out_p = Path(args.out_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with open(out_p, "w", encoding="utf-8") as fout:
        for i, r in enumerate(rows):
            nr = dict(r)
            nr["teacher_name"] = t_name
            nr["teacher_scores"] = sc_ctx[i]
            if sc_noctx is not None:
                nr["teacher_scores_noctx"] = sc_noctx[i]
            fout.write(json.dumps(nr, ensure_ascii=False) + "\n")
    print(f"Saved {len(rows)} teacher-scored rows -> {out_p}", flush=True)


if __name__ == "__main__":
    main()
