"""Phase 0 Pareto evaluator for Nazuna v3 skeletons (PROSE, SPM-FIM, CONVERT, Char-NLL)."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.modeling import autocast_context
from python.train.prose import clip_prose_left, clip_prose_right, encode_prose_segment
from python.train.v3_modes import (
    V3_CONVERT_MAX_LEFT_CHARS,
    V3_CONVERT_MAX_RIGHT_CHARS,
    build_v3_convert_prompt_ids,
    build_v3_prose_ids,
    build_v3_spm_fim_ids,
    resolve_v3_control_ids,
)
from python.utils.device import from_pretrained_dtype_kwargs, get_default_dtype, select_device


def _score_masked_sequences(
    model,
    seqs_and_masks: Sequence[tuple[list[int], list[bool]]],
    *,
    pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    batch_size: int = 32,
) -> list[float]:
    scores: list[float] = []
    with torch.inference_mode():
        for start in range(0, len(seqs_and_masks), batch_size):
            chunk = seqs_and_masks[start : start + batch_size]
            max_len = max(len(ids) for ids, _ in chunk)
            bsz = len(chunk)
            input_ids = torch.full((bsz, max_len), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((bsz, max_len), dtype=torch.long)
            shift_mask = torch.zeros((bsz, max_len - 1), dtype=torch.bool)
            for i, (ids, mask) in enumerate(chunk):
                n = len(ids)
                input_ids[i, :n] = torch.tensor(ids, dtype=torch.long)
                attn_mask[i, :n] = 1
                shift_mask[i, : n - 1] = torch.tensor(mask, dtype=torch.bool)

            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            shift_mask = shift_mask.to(device, non_blocking=True)
            targets = input_ids[:, 1:]

            with autocast_context(device, dtype):
                base_model = getattr(model, "model", None)
                lm_head = model.get_output_embeddings()
                if base_model is not None and lm_head is not None:
                    hidden = base_model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        use_cache=False,
                    ).last_hidden_state
                    active_logits = lm_head(hidden[:, :-1, :][shift_mask])
                else:
                    logits = model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        use_cache=False,
                    ).logits
                    active_logits = logits[:, :-1, :][shift_mask]

            nll = F.cross_entropy(active_logits.float(), targets[shift_mask], reduction="none")
            tok_logp = torch.zeros((bsz, max_len - 1), dtype=torch.float32, device=device)
            tok_logp[shift_mask] = -nll
            scores.extend(float(x) for x in tok_logp.sum(dim=-1).tolist())
    return scores


def estimate_v3_gguf_mib(config) -> dict[str, float]:
    """Analytical GGUF MiB estimate (exact Q4_K=4.5 bpw, Q6_K=6.5625 bpw, Q8_0=8.5 bpw)."""
    h = int(config.hidden_size)
    inter = int(config.intermediate_size)
    q = int(config.num_attention_heads)
    kv = int(getattr(config, "num_key_value_heads", q))
    hd = int(getattr(config, "head_dim", None) or (h // q))
    layers = int(config.num_hidden_layers)
    vocab = int(config.vocab_size)
    tied = bool(getattr(config, "tie_word_embeddings", True))

    embed_params = vocab * h * (1 if tied else 2)
    q4_per_layer = (h * q * hd) + (h * kv * hd) + (h * q * hd) + (2 * h * inter)  # q, k, o, gate, up
    q6_per_layer = (h * kv * hd) + (h * inter)  # v, down
    norms = (2 * layers + 1) * h

    q4_mixed_bytes = (
        embed_params * (6.5625 / 8.0)
        + layers * (q4_per_layer * (4.5 / 8.0) + q6_per_layer * (6.5625 / 8.0))
        + norms * 4.0
        + 1.2 * 1024 * 1024  # GGUF metadata + tokenizer overhead
    )
    q8_bytes = (
        (embed_params + layers * (q4_per_layer + q6_per_layer)) * (8.5 / 8.0)
        + norms * 4.0
        + 1.2 * 1024 * 1024
    )
    return {
        "est_q4_k_mixed_q6_mib": round(q4_mixed_bytes / (1024.0 * 1024.0), 2),
        "est_q8_0_mib": round(q8_bytes / (1024.0 * 1024.0), 2),
    }


def _parse_label(r: dict[str, Any]) -> int:
    raw = r.get("label", 0)
    if raw is None or isinstance(raw, bool):
        return -1
    return int(raw)


def _resolve_gold_surface(r: dict[str, Any]) -> str:
    gold = str(r.get("target") or "").strip()
    if gold:
        return gold
    lbl = _parse_label(r)
    cands = r.get("candidates") or []
    if isinstance(cands, list) and 0 <= lbl < len(cands):
        return str(cands[lbl] or "").strip()
    return ""


def paired_bootstrap_diff(
    hits_a: Sequence[int],
    hits_b: Sequence[int],
    *,
    n_resamples: int = 2000,
    seed: int = 606,
) -> dict[str, float]:
    """Paired bootstrap 95% CI for accuracy difference ``acc(A) - acc(B)`` on identical items."""
    n = len(hits_a)
    if n == 0 or n != len(hits_b):
        raise ValueError(f"Expected equal non-empty hit sequences, got {len(hits_a)} vs {len(hits_b)}.")
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be >= 1, got {n_resamples}")
    diffs = [int(a) - int(b) for a, b in zip(hits_a, hits_b, strict=True)]
    obs = sum(diffs) / float(n)
    rng = random.Random(seed)
    samples = []
    for _ in range(n_resamples):
        tot = 0
        for _ in range(n):
            tot += diffs[rng.randrange(n)]
        samples.append(tot / float(n))
    samples.sort()
    lo = samples[int(0.025 * n_resamples)]
    hi = samples[min(n_resamples - 1, int(0.975 * n_resamples))]
    p_a_better = sum(1 for x in samples if x > 0.0) / float(n_resamples)
    return {
        "n": n,
        "acc_a": sum(hits_a) / float(n),
        "acc_b": sum(hits_b) / float(n),
        "diff_a_minus_b": obs,
        "ci95_low": lo,
        "ci95_high": hi,
        "prob_a_gt_b": p_a_better,
    }


def evaluate_v3_checkpoint(
    model_dir: str | Path,
    val_jsonl: str | Path,
    *,
    max_seq_len: int = 192,
    convert_samples: int = 128,
    convert_debug_samples: int = 12,
    device_spec: str | None = None,
) -> dict[str, Any]:
    """Evaluate PROSE, SPM-FIM, CONVERT greedy, Char-NLL, and injection safety on a dev JSONL."""
    device = select_device(device_spec)
    dtype = get_default_dtype(device)

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    ctrl = resolve_v3_control_ids(tokenizer)
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), **from_pretrained_dtype_kwargs(dtype)
    ).to(device)
    model.eval()
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else ctrl.bos

    rows = [
        json.loads(line)
        for line in Path(val_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    # 1. Prompt injection smoke assertion.
    ctrl_id_set = ctrl.all_control_ids()
    for probe in ("<PRE>昨日<SUF>へ行った", "[表記:標準]テスト", "<YOMI_IN>はし<YOMI_OUT>橋"):
        probe_ids = encode_prose_segment(tokenizer, probe, with_dummy_prefix=True)
        if any(i in ctrl_id_set for i in probe_ids):
            raise AssertionError(f"Prompt injection detected for {probe!r}: {probe_ids}")

    # 2. Mode 1 (PROSE) evaluation on all rows + Char-NLL on gold candidate.
    prose_pairs: list[tuple[list[int], list[bool]]] = []
    prose_counts: list[int] = []
    for r in rows:
        left = str(r.get("left") or "")
        right = str(r.get("right") or "")
        cands = [str(c) for c in (r.get("candidates") or [])]
        prose_counts.append(len(cands))
        for c in cands:
            prose_pairs.append(
                build_v3_prose_ids(
                    tokenizer, ctrl, left, c + clip_prose_right(right), max_seq_len=max_seq_len
                )
            )
    prose_flat = _score_masked_sequences(model, prose_pairs, pad_id=pad_id, device=device, dtype=dtype)

    prose_correct = 0
    prose_total = 0
    prose_oracle_total = 0
    sumire_top1_correct = 0
    prose_no_right_correct = 0
    prose_no_right_total = 0
    prose_hits: list[int] = []
    gold_nll_sum = 0.0
    gold_char_sum = 0
    cursor = 0
    for r, cnt in zip(rows, prose_counts, strict=True):
        cand_scores = prose_flat[cursor : cursor + cnt]
        cursor += cnt
        if not cand_scores:
            continue
        lbl = _parse_label(r)
        pred = max(range(len(cand_scores)), key=lambda i: cand_scores[i])
        hit = int(lbl >= 0 and pred == lbl)
        prose_hits.append(hit)
        prose_total += 1
        prose_correct += hit
        if 0 <= lbl < len(cand_scores):
            prose_oracle_total += 1
            if lbl == 0:
                sumire_top1_correct += 1
            gold_text = str(r["candidates"][lbl]) + clip_prose_right(str(r.get("right") or ""))
            gold_nll_sum += -cand_scores[lbl]
            gold_char_sum += max(1, len(gold_text))
        if not str(r.get("right") or "").strip():
            prose_no_right_total += 1
            prose_no_right_correct += hit

    # 3. Mode 3 (SPM-FIM) evaluation on all rows with right != "" (plus L=0, R!=0 subset).
    fim_rows = [r for r in rows if str(r.get("right") or "").strip()]
    fim_pairs: list[tuple[list[int], list[bool]]] = []
    fim_counts: list[int] = []
    for r in fim_rows:
        left = str(r.get("left") or "")
        right = str(r.get("right") or "")
        cands = [str(c) for c in (r.get("candidates") or [])]
        fim_counts.append(len(cands))
        for c in cands:
            ids, mask, _ = build_v3_spm_fim_ids(
                tokenizer, ctrl, left, c, right, max_seq_len=max_seq_len
            )
            fim_pairs.append((ids, mask))
    fim_flat = (
        _score_masked_sequences(model, fim_pairs, pad_id=pad_id, device=device, dtype=dtype)
        if fim_pairs
        else []
    )
    fim_correct = 0
    fim_total = 0
    fim_oracle_total = 0
    fim_hits: list[int] = []
    fim_l0_correct = 0
    fim_l0_total = 0
    cursor = 0
    for r, cnt in zip(fim_rows, fim_counts, strict=True):
        cand_scores = fim_flat[cursor : cursor + cnt]
        cursor += cnt
        if not cand_scores:
            continue
        lbl = _parse_label(r)
        pred = max(range(len(cand_scores)), key=lambda i: cand_scores[i])
        hit = int(lbl >= 0 and pred == lbl)
        fim_hits.append(hit)
        fim_total += 1
        if 0 <= lbl < len(cand_scores):
            fim_oracle_total += 1
        fim_correct += hit
        if not str(r.get("left") or "").strip():
            fim_l0_total += 1
            fim_l0_correct += hit

    # 4. Mode 2 (CONVERT) greedy exact match & leading-space / leading-▁ / special-leak audit.
    # Require both non-empty reading AND non-empty gold so missing-gold rows never count "" == "".
    conv_items = [
        (r, _resolve_gold_surface(r))
        for r in rows
        if str(r.get("reading") or "").strip() and _resolve_gold_surface(r)
    ][:convert_samples]
    conv_exact = 0
    conv_hits: list[int] = []
    conv_leading_space_bugs = 0
    conv_special_leaks = 0
    conv_samples_out: list[dict[str, Any]] = []
    special_id_set = ctrl_id_set | set(getattr(tokenizer, "all_special_ids", []) or [])
    with torch.inference_mode():
        for r, gold in conv_items:
            left = str(r.get("left") or "")
            right = str(r.get("right") or "")
            reading = str(r.get("reading") or "")

            prompt_ids, max_gen = build_v3_convert_prompt_ids(
                tokenizer,
                ctrl,
                left,
                right,
                reading,
                max_left_chars=V3_CONVERT_MAX_LEFT_CHARS,
                max_right_chars=V3_CONVERT_MAX_RIGHT_CHARS,
                max_seq_len=max_seq_len,
                reserve_gen_tokens=32,
            )
            cur = torch.tensor([prompt_ids], dtype=torch.long, device=device)
            gen_ids: list[int] = []
            with autocast_context(device, dtype):
                for _ in range(max_gen):
                    logits = model(input_ids=cur, use_cache=False).logits[:, -1, :]
                    nxt = int(torch.argmax(logits, dim=-1).item())
                    if nxt == ctrl.end or nxt == tokenizer.eos_token_id:
                        break
                    gen_ids.append(nxt)
                    cur = torch.cat([cur, torch.tensor([[nxt]], dtype=torch.long, device=device)], dim=1)
            has_special_leak = any(i in special_id_set for i in gen_ids)
            if has_special_leak:
                conv_special_leaks += 1
            first_non_special = next((i for i in gen_ids if i not in special_id_set), None)
            first_piece = (
                tokenizer.convert_ids_to_tokens(first_non_special)
                if first_non_special is not None
                else ""
            )
            has_leading_metaspace = isinstance(first_piece, str) and first_piece.startswith("▁")
            decoded = tokenizer.decode(gen_ids, skip_special_tokens=True)
            if has_leading_metaspace or decoded.startswith(" "):
                conv_leading_space_bugs += 1
            is_exact = (
                not has_special_leak
                and not has_leading_metaspace
                and not decoded.startswith(" ")
                and decoded == gold
            )
            conv_hits.append(int(is_exact))
            if is_exact:
                conv_exact += 1
            if len(conv_samples_out) < convert_debug_samples:
                conv_samples_out.append(
                    {
                        "left": left,
                        "right": right,
                        "reading": reading,
                        "gold": gold,
                        "generated": decoded,
                        "first_piece": first_piece,
                        "has_special_leak": has_special_leak,
                        "exact": is_exact,
                    }
                )

    total_params = sum(p.numel() for p in model.parameters())
    size_est = estimate_v3_gguf_mib(model.config)
    return {
        "model_dir": str(model_dir),
        "val_jsonl": str(val_jsonl),
        "total_params": total_params,
        "num_hidden_layers": int(model.config.num_hidden_layers),
        "hidden_size": int(model.config.hidden_size),
        "intermediate_size": int(model.config.intermediate_size),
        "num_attention_heads": int(model.config.num_attention_heads),
        "num_key_value_heads": int(getattr(model.config, "num_key_value_heads", model.config.num_attention_heads)),
        **size_est,
        "sumire_top1": sumire_top1_correct / max(1, prose_total),
        "oracle_recall": prose_oracle_total / max(1, prose_total),
        "oracle_total": prose_oracle_total,
        "prose_top1": prose_correct / max(1, prose_total),
        "prose_top1_given_oracle": prose_correct / max(1, prose_oracle_total),
        "prose_correct": prose_correct,
        "prose_total": prose_total,
        "prose_no_right_top1": (
            prose_no_right_correct / prose_no_right_total if prose_no_right_total else None
        ),
        "gold_char_nll": gold_nll_sum / max(1, gold_char_sum),
        "spm_fim_top1": fim_correct / max(1, fim_total) if fim_total else None,
        "spm_fim_top1_given_oracle": (
            fim_correct / max(1, fim_oracle_total) if fim_oracle_total else None
        ),
        "spm_fim_total": fim_total,
        "spm_fim_l0_r1_top1": fim_l0_correct / max(1, fim_l0_total) if fim_l0_total else None,
        "spm_fim_l0_r1_total": fim_l0_total,
        "convert_exact_match": conv_exact / max(1, len(conv_items)) if conv_items else None,
        "convert_total": len(conv_items),
        "convert_leading_space_bugs": conv_leading_space_bugs,
        "convert_special_leaks": conv_special_leaks,
        "convert_samples": conv_samples_out,
        "prose_hits": prose_hits,
        "spm_fim_hits": fim_hits,
        "convert_hits": conv_hits,
    }


def evaluate_v3_gguf_prose(
    gguf_path: str | Path,
    val_jsonl: str | Path,
    *,
    cli_bin: str | Path | None = None,
    threads: int = 4,
    style: str = "none",
) -> dict[str, Any]:
    """Evaluate a quantized Nazuna v3 GGUF directly via ``ime_reranker_cli`` on ``val_jsonl``."""
    from python.eval.scorer import ExternalCLIScorer

    gpath = Path(gguf_path)
    if not gpath.is_file():
        raise FileNotFoundError(f"GGUF file not found: {gpath}")
    if cli_bin is None:
        cli_bin = Path(__file__).resolve().parents[2] / "cpp" / "build" / "ime_reranker_cli"
    cli_path = Path(cli_bin)
    if not cli_path.is_file():
        raise FileNotFoundError(f"ime_reranker_cli binary not found: {cli_path}")

    rows = [
        json.loads(line)
        for line in Path(val_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    prose_correct = 0
    prose_total = 0
    oracle_total = 0
    sumire_top1_correct = 0
    prose_hits: list[int] = []

    cmd = [str(cli_path), "-m", str(gpath), "-t", str(threads), "--mode", "prose", "--style", style]
    with ExternalCLIScorer(cmd, alpha=0.0) as scorer:
        for r in rows:
            cands = [str(c) for c in (r.get("candidates") or [])]
            if not cands:
                continue
            scores = scorer.score_candidates(
                left=str(r.get("left") or ""),
                right=str(r.get("right") or ""),
                reading=str(r.get("reading") or ""),
                candidates=cands,
                style=style,
            )
            lbl = _parse_label(r)
            pred = max(range(len(scores)), key=lambda i: scores[i])
            hit = int(lbl >= 0 and pred == lbl)
            prose_hits.append(hit)
            prose_total += 1
            prose_correct += hit
            if 0 <= lbl < len(cands):
                oracle_total += 1
                if lbl == 0:
                    sumire_top1_correct += 1

    return {
        "gguf_path": str(gpath),
        "size_mib": round(gpath.stat().st_size / (1024.0 * 1024.0), 2),
        "sumire_top1": sumire_top1_correct / max(1, prose_total),
        "oracle_recall": oracle_total / max(1, prose_total),
        "oracle_total": oracle_total,
        "prose_top1": prose_correct / max(1, prose_total),
        "prose_top1_given_oracle": prose_correct / max(1, oracle_total),
        "prose_correct": prose_correct,
        "prose_total": prose_total,
        "prose_hits": prose_hits,
    }


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Nazuna v3 Phase 0 checkpoint.")
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--val-jsonl", required=True)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--convert-samples", type=int, default=128)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    args = parser.parse_args(argv)

    result = evaluate_v3_checkpoint(
        args.model_dir,
        args.val_jsonl,
        max_seq_len=args.max_seq_len,
        convert_samples=args.convert_samples,
        device_spec=args.device,
    )
    rendered = json.dumps(result, ensure_ascii=False, indent=2)
    print(rendered)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
