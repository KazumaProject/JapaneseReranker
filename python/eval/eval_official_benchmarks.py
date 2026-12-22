"""Official Multi-Benchmark Evaluator for Nazuna Mobile Tiers (Global Rule 2 Compliant).

Evaluates any HuggingFace checkpoint (both ``fim`` and ``prose`` modes auto-detected) across:
  - ``ajimee_v1`` (200 items)
  - ``ajimee_v2_all`` (628 items)
  - ``ajimee_v2_dev`` (298 items)
  - ``ajimee_v2_test`` (130 items)
  - ``anthy_bidir`` (1,747 items — Bidirectional Left+Right)
  - ``anthy_left`` (1,747 items — Left-Only)
  - Optional held-out ``bilingual_val`` (reported strictly separately; never substituted for official benchmarks).

Uses high-throughput batched active-logit scoring (`eval_batch_seqs=256`, projecting `lm_head` ONLY
at candidate token positions) for ~30x speedup on both Apple Silicon MPS and Colab CUDA GPUs, with
zero `sudachipy`, `fugashi`, or `scipy` dependencies.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from python.data.generate_fim import MAX_LEFT_CHARS, MAX_RIGHT_CHARS, format_fim_prefix
from python.eval.scorer import END_TOKEN, MID_TOKEN, PRE_TOKEN, PyTorchFimScorer
from python.train.modeling import autocast_context
from python.train.prose import (
    DEFAULT_PROSE_MAX_RIGHT_CHARS,
    build_prose_candidate_ids,
    build_prose_prefix_ids,
    build_prose_style_prefix_ids,
    resolve_prose_bos_id,
    truncate_prose_prefix_for_candidate,
)
from python.train.style import normalize_style_prefix
from python.utils.device import get_default_dtype, select_device

EXPECTED_OFFICIAL_COUNTS: dict[str, int] = {
    "ajimee_v1": 200,
    "ajimee_v2_all": 628,
    "ajimee_v2_dev": 298,
    "ajimee_v2_test": 130,
    "anthy_bidir": 1747,
    "anthy_left": 1747,
}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(f"Benchmark JSONL not found: {path}")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_official_benchmark_splits(
    *,
    ajimee_v1_v2_path: Path,
    anthy_bidir_path: Path,
    anthy_left_path: Path,
    max_rows_smoke: int = 0,
) -> dict[str, list[dict[str, Any]]]:
    aj_all = _load_jsonl(ajimee_v1_v2_path)
    an_bi = _load_jsonl(anthy_bidir_path)
    an_left = _load_jsonl(anthy_left_path)

    aj_v1 = [r for r in aj_all if str(r.get("split", "")) == "v1"]
    aj_dev = [r for r in aj_all if str(r.get("split", "")) in ("v2_dev", "dev")]
    aj_test = [r for r in aj_all if str(r.get("split", "")) in ("v2_test", "test")]

    if max_rows_smoke > 0:
        per_sp = max(2, max_rows_smoke // 3)
        aj_v1 = aj_v1[:per_sp]
        aj_dev = aj_dev[:per_sp]
        aj_test = aj_test[:per_sp]
        aj_all = aj_v1 + aj_dev + aj_test
        an_bi = an_bi[:max_rows_smoke]
        an_left = an_left[:max_rows_smoke]
    else:
        splits_raw = {
            "ajimee_v1": aj_v1,
            "ajimee_v2_all": aj_all,
            "ajimee_v2_dev": aj_dev,
            "ajimee_v2_test": aj_test,
            "anthy_bidir": an_bi,
            "anthy_left": an_left,
        }
        mismatches = {
            k: (len(v), EXPECTED_OFFICIAL_COUNTS[k])
            for k, v in splits_raw.items()
            if len(v) != EXPECTED_OFFICIAL_COUNTS[k]
        }
        if mismatches:
            raise ValueError(f"Official benchmark count mismatch (actual, expected): {mismatches}")

    splits = {
        "ajimee_v1": aj_v1,
        "ajimee_v2_all": aj_all,
        "ajimee_v2_dev": aj_dev,
        "ajimee_v2_test": aj_test,
        "anthy_bidir": an_bi,
        "anthy_left": an_left,
    }
    for name, items in splits.items():
        if not items:
            raise ValueError(f"Official benchmark split {name!r} is empty!")
    return splits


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


def _encode_row_sequences(
    rec: Mapping[str, Any],
    tokenizer,
    *,
    mode: str,
    seq_len: int,
    bos_id: int | None,
    pre_id: int | None,
) -> tuple[list[list[int]], list[int]]:
    left = str(rec.get("left", ""))
    right = str(rec.get("right", ""))
    reading = str(rec.get("reading", ""))
    style = normalize_style_prefix(rec.get("style", ""))
    cands = [str(c) for c in rec.get("candidates", []) if c]

    seqs: list[list[int]] = []
    pref_lens: list[int] = []
    if mode == "prose":
        assert bos_id is not None
        style_ids = build_prose_style_prefix_ids(tokenizer, style)
        prefix_ids, has_left = build_prose_prefix_ids(
            tokenizer, left, max_left_chars=MAX_LEFT_CHARS, style=style
        )
        pinned = 1 + len(style_ids)
        max_suf = max(1, seq_len - pinned)
        for cand in cands:
            suf = build_prose_candidate_ids(
                tokenizer,
                cand,
                right,
                has_left=has_left,
                max_right_chars=DEFAULT_PROSE_MAX_RIGHT_CHARS,
            )[:max_suf]
            trimmed = truncate_prose_prefix_for_candidate(
                prefix_ids, cand_len=len(suf), seq_len=seq_len, bos_id=bos_id, pinned_prefix_len=pinned
            )
            seqs.append(trimmed + suf)
            pref_lens.append(len(trimmed))
    else:
        eff_left = f"{style} {left}" if (style and left) else (style or left)
        prefix_text = format_fim_prefix(
            eff_left[-MAX_LEFT_CHARS:] if MAX_LEFT_CHARS > 0 else "",
            right[:MAX_RIGHT_CHARS] if MAX_RIGHT_CHARS > 0 else "",
            reading,
        )
        prefix_ids = tokenizer.encode(prefix_text, add_special_tokens=False)
        max_suf = seq_len - 2
        for cand in cands:
            suf = tokenizer.encode(f"{cand}{END_TOKEN}", add_special_tokens=False)
            if len(suf) > max_suf:
                suf = suf[: max_suf - 1] + suf[-1:]
            if len(prefix_ids) + len(suf) <= seq_len:
                trimmed = prefix_ids
            else:
                budget = max(2, seq_len - len(suf))
                if pre_id is not None and prefix_ids and prefix_ids[0] == pre_id:
                    trimmed = [int(pre_id), *prefix_ids[-(budget - 1) :]]
                else:
                    trimmed = prefix_ids[-budget:]
            seqs.append(trimmed + suf)
            pref_lens.append(len(trimmed))
    return seqs, pref_lens


@torch.inference_mode()
def evaluate_split(
    rows: Sequence[Mapping[str, Any]],
    scorer: PyTorchFimScorer,
    *,
    device: torch.device,
    dtype: torch.dtype,
    batch_seqs: int = 256,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    n = len(rows)
    vit_hits_k16 = 0
    pure_hits_k16 = 0
    ctx_adaptive_hits_k16 = 0
    ctx_adaptive_hits_k5 = 0
    oracle_k16 = 0

    tokenizer = scorer.tokenizer
    mode = scorer.mode
    seq_len = scorer.seq_len
    alpha = scorer.alpha
    pad_id = scorer.pad_token_id
    bos_id = resolve_prose_bos_id(tokenizer) if mode == "prose" else None
    pre_id = scorer.pre_token_id
    model = scorer.model

    # Pre-tokenize all rows and group into chunks of <= batch_seqs sequences
    encoded_rows: list[tuple[Mapping[str, Any], list[str], list[list[int]], list[int]]] = []
    for rec in rows:
        cands = [str(c) for c in rec.get("candidates", []) if c]
        if not cands:
            continue
        seqs, pref_lens = _encode_row_sequences(
            rec, tokenizer, mode=mode, seq_len=seq_len, bos_id=bos_id, pre_id=pre_id
        )
        encoded_rows.append((rec, cands, seqs, pref_lens))

    cursor = 0
    with autocast_context(device, dtype):
        while cursor < len(encoded_rows):
            chunk: list[tuple[Mapping[str, Any], list[str], list[list[int]], list[int]]] = []
            total_seqs = 0
            while cursor < len(encoded_rows):
                k = len(encoded_rows[cursor][2])
                if chunk and total_seqs + k > batch_seqs:
                    break
                chunk.append(encoded_rows[cursor])
                total_seqs += k
                cursor += 1

            max_len = max(len(s) for _, _, seqs, _ in chunk for s in seqs)
            input_ids = torch.full((total_seqs, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((total_seqs, max_len), dtype=torch.long)
            cand_mask = torch.zeros((total_seqs, max_len - 1), dtype=torch.bool)

            row_slices: list[tuple[int, int]] = []
            r_off = 0
            for _, _, seqs, pref_lens in chunk:
                start = r_off
                for seq, plen in zip(seqs, pref_lens, strict=True):
                    slen = len(seq)
                    input_ids[r_off, :slen] = torch.tensor(seq, dtype=torch.long)
                    attn_mask[r_off, :slen] = 1
                    c_start = max(0, plen - 1)
                    c_end = max(c_start + 1, slen - 1)
                    cand_mask[r_off, c_start:c_end] = True
                    r_off += 1
                row_slices.append((start, r_off))

            input_ids_d = input_ids.to(device)
            attn_mask_d = attn_mask.to(device)
            cand_mask_d = cand_mask.to(device)

            hidden = model.model(
                input_ids=input_ids_d,
                attention_mask=attn_mask_d,
                use_cache=False,
            ).last_hidden_state[:, :-1, :]
            active_logits = model.lm_head(hidden[cand_mask_d]).float()
            active_targets = input_ids_d[:, 1:][cand_mask_d]
            neg_logp = F.cross_entropy(active_logits, active_targets, reduction="none")

            tok_logp = torch.zeros_like(cand_mask_d, dtype=torch.float32)
            tok_logp[cand_mask_d] = -neg_logp
            sum_logp = tok_logp.sum(dim=-1)
            if alpha != 0.0:
                lengths = cand_mask_d.float().sum(dim=-1).clamp(min=1.0)
                seq_scores = (sum_logp / torch.pow(lengths, alpha)).cpu().tolist()
            else:
                seq_scores = sum_logp.cpu().tolist()

            for (rec, cands, _, _), (s_idx, e_idx) in zip(chunk, row_slices, strict=True):
                expected = _extract_expected(rec)
                costs = _extract_costs(rec, len(cands))
                left = str(rec.get("left", ""))
                right = str(rec.get("right", ""))
                lm_scores = seq_scores[s_idx:e_idx]

                if any(c in expected for c in cands):
                    oracle_k16 += 1

                vit_top1 = min(range(len(cands)), key=lambda i: (costs[i], i))
                if cands[vit_top1] in expected:
                    vit_hits_k16 += 1

                pure_top1 = max(range(len(cands)), key=lambda i: (lm_scores[i], -i))
                if cands[pure_top1] in expected:
                    pure_hits_k16 += 1

                min_cost = min(costs)
                beta = 0.25 if (left or right) else 0.50
                fused = [
                    lm_scores[i] - beta * ((costs[i] - min_cost) / 1000.0)
                    for i in range(len(cands))
                ]
                fused_top1 = max(range(len(cands)), key=lambda i: (fused[i], -i))
                if cands[fused_top1] in expected:
                    ctx_adaptive_hits_k16 += 1

                k5 = min(5, len(cands))
                min_cost_k5 = min(costs[:k5])
                fused_k5 = [
                    lm_scores[i] - beta * ((costs[i] - min_cost_k5) / 1000.0)
                    for i in range(k5)
                ]
                top1_k5 = max(range(k5), key=lambda i: (fused_k5[i], -i))
                if cands[top1_k5] in expected:
                    ctx_adaptive_hits_k5 += 1

    dt = time.perf_counter() - t0
    denom = max(1, n)
    return {
        "count": n,
        "oracle_k16": round(100.0 * oracle_k16 / denom, 2),
        "viterbi_top1": round(100.0 * vit_hits_k16 / denom, 2),
        "pure_lm_top1_k16": round(100.0 * pure_hits_k16 / denom, 2),
        "fused_top1_k16": round(100.0 * ctx_adaptive_hits_k16 / denom, 2),
        "fused_top1_k5": round(100.0 * ctx_adaptive_hits_k5 / denom, 2),
        "elapsed_s": round(dt, 2),
    }


def format_markdown_report(model_label: str, mode: str, results: Mapping[str, Mapping[str, Any]]) -> str:
    lines = [
        f"### Official Benchmark Report — `{model_label}` (`mode={mode}`)",
        "",
        "| Benchmark Split | Items | Oracle@16 | Viterbi Top-1 | Pure LM Top-1 (K=16) | Fused Top-1 (K=16) | Fused Top-1 (K=5) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in results.items():
        lines.append(
            f"| `{name}` | {m['count']:,} | {m['oracle_k16']:.2f}% | {m['viterbi_top1']:.2f}% | "
            f"{m['pure_lm_top1_k16']:.2f}% | **{m['fused_top1_k16']:.2f}%** | {m['fused_top1_k5']:.2f}% |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Evaluate HF reranker checkpoint on all 6 official benchmarks.")
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--label", type=str, default=None)
    ap.add_argument("--ajimee-v1-v2", type=Path, required=True)
    ap.add_argument("--anthy-bidir", type=Path, required=True)
    ap.add_argument("--anthy-left", type=Path, required=True)
    ap.add_argument("--bilingual-val", type=Path, default=None)
    ap.add_argument("--device", type=str, default=None)
    ap.add_argument("--dtype", choices=("auto", "bf16", "fp16", "fp32"), default="auto")
    ap.add_argument("--batch-seqs", type=int, default=256)
    ap.add_argument("--max-rows-smoke", type=int, default=0)
    ap.add_argument("--output-json", type=Path, default=None)
    return ap.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = select_device(args.device)
    if args.dtype == "bf16":
        dtype = torch.bfloat16 if device.type in ("cuda", "mps") else torch.float32
    elif args.dtype == "fp16":
        dtype = torch.float16 if device.type in ("cuda", "mps") else torch.float32
    elif args.dtype == "fp32":
        dtype = torch.float32
    else:
        dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)

    splits = load_official_benchmark_splits(
        ajimee_v1_v2_path=args.ajimee_v1_v2,
        anthy_bidir_path=args.anthy_bidir,
        anthy_left_path=args.anthy_left,
        max_rows_smoke=args.max_rows_smoke,
    )
    if args.bilingual_val is not None and args.bilingual_val.is_file():
        bval = _load_jsonl(args.bilingual_val)
        splits["heldout_bilingual_val"] = bval[: args.max_rows_smoke] if args.max_rows_smoke > 0 else bval

    label = args.label or args.model_dir.name
    with PyTorchFimScorer.from_pretrained(
        model_dir=args.model_dir,
        device=device,
        alpha=0.0,
        seq_len=192,
    ) as scorer:
        results: dict[str, dict[str, Any]] = {}
        for split_name, rows in splits.items():
            results[split_name] = evaluate_split(
                rows, scorer, device=device, dtype=dtype, batch_seqs=args.batch_seqs
            )
        md = format_markdown_report(label, scorer.mode, results)
        print(md, flush=True)

        payload = {
            "model_dir": str(args.model_dir),
            "label": label,
            "mode": scorer.mode,
            "device": str(device),
            "dtype": str(dtype),
            "results": results,
            "markdown": md,
        }
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )


if __name__ == "__main__":
    main()
