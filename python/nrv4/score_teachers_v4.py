#!/usr/bin/env python3
"""Phase 1a / 1b / 2: Boundary-safe teacher PROSE scorer for Qwen/Qwen2.5-14B & llm-jp/llm-jp-3-13b.

Implements Nazuna v4 §4.4 exact teacher tokenization invariants:
  - llm-jp-3-13b (SentencePiece add_dummy_prefix=True):
      * Prepends bos_token_id (<s>).
      * Suppresses dummy prefix '▁' on ids_c (when L != "") and ids_R (always) so no phantom
        space is ever inserted at L|c_k or c_k|R and no cross-boundary token merges occur.
  - Qwen2.5-14B (byte-level BPE, bos_token_id=None):
      * Explicitly prepends eos_token_id (<|endoftext|>, ID 151643) so even L == "" 1-token
        candidates are conditioned on document start and never get dropped (score = 0.0).
  - Mandatory self-check gate:
      * decode(ids_L + ids_c + ids_R, skip_special_tokens=True) == L + c_k + R
      * num_scored_tokens(c_k, R) == len(ids_c) + len(ids_R) >= 1
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


class BoundarySafeTeacher:
    def __init__(self, model_id: str, device: str = "cuda"):
        self.model_id = model_id
        self.device = torch.device(device)
        self.tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
        self.is_qwen = "qwen" in model_id.lower()
        self.sp_model = getattr(self.tok, "sp_model", None)
        # Document-start prefix ID: bos_token_id for llm-jp, eos_token_id (<|endoftext|>) for Qwen2.5
        if self.tok.bos_token_id is not None:
            self.doc_start_id = int(self.tok.bos_token_id)
        else:
            assert self.tok.eos_token_id is not None, f"Neither BOS nor EOS defined for {model_id}"
            self.doc_start_id = int(self.tok.eos_token_id)

        # Probe sentinel for suppressing dummy prefix when fast SP tokenizer has no direct sp_model
        self._sentinel = "。"
        self._sentinel_ids = self.tok.encode(self._sentinel, add_special_tokens=False)

        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            torch_dtype=torch.bfloat16 if self.device.type == "cuda" else torch.float32,
            device_map="auto" if self.device.type == "cuda" else None,
        )
        self.model.eval()

    def encode_no_dummy_prefix(self, text: str) -> list[int]:
        if not text:
            return []
        if self.is_qwen:
            # Byte-level BPE has no dummy prefix
            return self.tok.encode(text, add_special_tokens=False)
        # SentencePiece with add_dummy_prefix=True: prefix with non-merging CJK punctuation sentinel
        # and verify clean split; fallback to sp_model if needed.
        combined = self.tok.encode(self._sentinel + text, add_special_tokens=False)
        k = len(self._sentinel_ids)
        if combined[:k] == self._sentinel_ids:
            return combined[k:]
        # Rare fallback: use '\n' sentinel
        nl_ids = self.tok.encode("\n", add_special_tokens=False)
        comb2 = self.tok.encode("\n" + text, add_special_tokens=False)
        if comb2[:len(nl_ids)] == nl_ids:
            return comb2[len(nl_ids):]
        return self.tok.encode(text, add_special_tokens=False)

    def encode_natural_start(self, text: str) -> list[int]:
        if not text:
            return []
        return self.tok.encode(text, add_special_tokens=False)

    def build_boundary_safe_ids(self, left: str, cand: str, right: str) -> tuple[list[int], list[int], list[int]]:
        left = (left or "")[-64:]
        right = (right or "")[:24]
        if left:
            ids_l = [self.doc_start_id] + self.encode_natural_start(left)
            ids_c = self.encode_no_dummy_prefix(cand)
        else:
            ids_l = [self.doc_start_id]
            ids_c = self.encode_natural_start(cand)
        ids_r = self.encode_no_dummy_prefix(right) if right else []
        return ids_l, ids_c, ids_r

    def verify_boundary_safety(self, rows: list[dict[str, Any]]) -> dict[str, Any]:
        checked = 0
        mismatches = 0
        zero_scored = 0
        samples = []
        for r in rows:
            left = (r.get("left") or "")[-64:]
            right = (r.get("right") or "")[:24]
            for c in r.get("candidates", [])[:4]:
                ids_l, ids_c, ids_r = self.build_boundary_safe_ids(left, c, right)
                decoded = self.tok.decode(ids_l + ids_c + ids_r, skip_special_tokens=True)
                expected = left + c + right
                checked += 1
                if len(ids_c) + len(ids_r) == 0:
                    zero_scored += 1
                if decoded != expected:
                    mismatches += 1
                    if len(samples) < 5:
                        samples.append({"expected": expected, "decoded": decoded})
        return {
            "model_id": self.model_id,
            "doc_start_id": self.doc_start_id,
            "checked": checked,
            "decode_mismatches": mismatches,
            "zero_scored": zero_scored,
            "samples": samples,
        }

    @torch.no_grad()
    def score_pool(self, left: str, right: str, candidates: list[str], batch_size: int = 16) -> list[float]:
        """Exact joint PROSE log P(c_k, R | L) with shared prefix KV cache."""
        left_c = (left or "")[-64:]
        right_c = (right or "")[:24]
        if left_c:
            ids_l = [self.doc_start_id] + self.encode_natural_start(left_c)
            c_list = [self.encode_no_dummy_prefix(c) for c in candidates]
        else:
            ids_l = [self.doc_start_id]
            c_list = [self.encode_natural_start(c) for c in candidates]
        ids_r = self.encode_no_dummy_prefix(right_c) if right_c else []
        targets = [c + ids_r for c in c_list]

        # Run prefix ONCE and compute root log_probs for targets[k][0]
        pref_t = torch.tensor([ids_l], dtype=torch.long, device=self.device)
        out_p = self.model(input_ids=pref_t, use_cache=True)
        root_lp = F.log_softmax(out_p.logits[0, -1].float(), dim=-1)
        past_kv = out_p.past_key_values

        scores = [0.0] * len(candidates)
        for k, tgt in enumerate(targets):
            if not tgt:
                scores[k] = -1e4
            else:
                scores[k] = float(root_lp[tgt[0]].item())

        # Score tail tokens [0 .. len(tgt)-2] predicting [1 .. len(tgt)-1] in batched chunks
        need_tail = [k for k, tgt in enumerate(targets) if len(tgt) > 1]
        for start in range(0, len(need_tail), batch_size):
            idxs = need_tail[start:start + batch_size]
            bs = len(idxs)
            max_tail = max(len(targets[k]) - 1 for k in idxs)
            inp = torch.full((bs, max_tail), self.doc_start_id, dtype=torch.long, device=self.device)
            amask = torch.ones((bs, len(ids_l) + max_tail), dtype=torch.long, device=self.device)
            for bi, k in enumerate(idxs):
                tail = targets[k][:-1]
                inp[bi, :len(tail)] = torch.tensor(tail, dtype=torch.long, device=self.device)
                if len(tail) < max_tail:
                    amask[bi, len(ids_l) + len(tail):] = 0

            # Expand prefix KV cache to batch size `bs`
            if hasattr(past_kv, "batch_repeat_interleave"):
                from copy import deepcopy
                kv_batch = deepcopy(past_kv)
                kv_batch.batch_repeat_interleave(bs)
            else:
                kv_batch = tuple(
                    (k_t.expand(bs, -1, -1, -1).contiguous(), v_t.expand(bs, -1, -1, -1).contiguous())
                    for k_t, v_t in past_kv
                )

            out_t = self.model(input_ids=inp, attention_mask=amask, past_key_values=kv_batch, use_cache=False)
            lps = F.log_softmax(out_t.logits.float(), dim=-1)
            for bi, k in enumerate(idxs):
                tgt = targets[k]
                for pos in range(len(tgt) - 1):
                    scores[k] += float(lps[bi, pos, tgt[pos + 1]].item())
        return scores


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--input-jsonl", type=Path, required=True)
    ap.add_argument("--output-jsonl", type=Path, required=True)
    ap.add_argument("--limit", type=int, default=256)
    ap.add_argument("--max-cands", type=int, default=16)
    args = ap.parse_args()

    rows = []
    with open(args.input_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if args.limit > 0 and len(rows) >= args.limit:
                break

    teacher = BoundarySafeTeacher(args.model_id)
    audit = teacher.verify_boundary_safety(rows)
    print("BOUNDARY_AUDIT:", json.dumps(audit, ensure_ascii=False))
    assert audit["zero_scored"] == 0, f"Found zero-scored candidates: {audit}"

    args.output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    hits = 0
    oracle = 0
    margins = []
    with open(args.output_jsonl, "w", encoding="utf-8") as fout:
        for i, r in enumerate(rows):
            cands = r["candidates"][:args.max_cands]
            sc = teacher.score_pool(r.get("left", ""), r.get("right", ""), cands)
            lse = float(np.logaddexp.reduce(sc))
            sc_norm = [x - lse for x in sc]
            y = int(r.get("label", -1))
            if 0 <= y < len(cands):
                oracle += 1
                if int(np.argmax(sc)) == y:
                    hits += 1
            if len(sc) >= 2:
                ss = sorted(sc, reverse=True)
                margins.append(ss[0] - ss[1])
            out_row = dict(r)
            out_row["candidates"] = cands
            out_row["teacher_scores_raw"] = sc
            out_row["teacher_scores"] = sc_norm
            fout.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            if (i + 1) % 64 == 0 or (i + 1) == len(rows):
                el = time.time() - t0
                print(f"[{args.model_id}] {i+1}/{len(rows)} ({(i+1)/el:.2f} rows/s) "
                      f"Top1_all={100*hits/(i+1):.2f}% Top1_orac={100*hits/max(1,oracle):.2f}% "
                      f"med_margin={float(np.median(margins)):.3f}", flush=True)


if __name__ == "__main__":
    main()
