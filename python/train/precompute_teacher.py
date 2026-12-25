"""Precompute bidirectional teacher candidate log-likelihoods for Stage 2 distillation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import tempfile
import time
from collections.abc import Iterable, Mapping, Sequence
from contextlib import ExitStack
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    PreTrainedTokenizerBase,
)

from python.train.modeling import autocast_context
from python.utils.device import get_default_dtype, select_device

DEFAULT_TEACHER_MODEL = "llm-jp/llm-jp-3-1.8b"
RECOMMENDED_V6_TEACHER_MODEL = "Qwen/Qwen2.5-7B"


def _resolve_anchor_id(tokenizer: PreTrainedTokenizerBase) -> int:
    if tokenizer.bos_token_id is not None:
        return int(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        return int(tokenizer.eos_token_id)
    if tokenizer.pad_token_id is not None:
        return int(tokenizer.pad_token_id)
    encoded = tokenizer.encode("\n", add_special_tokens=False)
    if encoded:
        return int(encoded[0])
    raise ValueError("Teacher tokenizer provides neither bos/eos/pad token nor newline id.")


def encode_teacher_sequence(tokenizer, left, candidate, right, max_seq_len):
    """Return token ids and a shifted mask (position i predicts token i+1)."""
    if max_seq_len < 2:
        raise ValueError("max_seq_len must leave space for an anchor and a target")
    anchor = _resolve_anchor_id(tokenizer)
    if not getattr(tokenizer, "is_fast", False):
        prefix = tokenizer.encode(left, add_special_tokens=False) if left else []
        if not prefix or (tokenizer.bos_token_id is not None and prefix[0] != anchor):
            prefix = [anchor, *prefix]
        suffix = tokenizer.encode(candidate, add_special_tokens=False) or [anchor]
        if right:
            suffix += tokenizer.encode(right, add_special_tokens=False)
        suffix = suffix[: max_seq_len - 1]
        prefix = prefix[-(max_seq_len - len(suffix)) :]
        return prefix + suffix, [False] * (len(prefix) - 1) + [True] * len(suffix)

    suffix = candidate + right
    while True:
        text = left + suffix
        encoded = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
        ids = list(encoded["input_ids"])
        overlap = [
            start < len(text) and end > len(left) and end > start
            for start, end in encoded["offset_mapping"]
        ]
        if len(overlap) != len(ids) or not any(overlap):
            raise ValueError("Fast tokenizer produced no valid candidate span")
        # A token may straddle the left boundary, even at position zero.
        if overlap[0] or (tokenizer.bos_token_id is not None and ids[0] != anchor):
            ids.insert(0, anchor)
            overlap.insert(0, False)
        if len(ids) <= max_seq_len or not left:
            return ids[:max_seq_len], overlap[1:max_seq_len]
        left = left[1:]


_LM_HEAD_CHUNK_TOKENS = 1024
_TOKENIZE_BATCH_SIZE = 8192


def _encode_teacher_sequences_batch(
    tokenizer: PreTrainedTokenizerBase,
    items: Sequence[tuple[str, str, str]],
    max_seq_len: int,
) -> list[tuple[list[int], list[bool]]]:
    """Batch-tokenize ``(left, candidate, right)`` tuples with bit-for-bit parity to ``encode_teacher_sequence``."""
    if max_seq_len < 2:
        raise ValueError("max_seq_len must leave space for an anchor and a target")
    if not items:
        return []
    if not (isinstance(tokenizer, PreTrainedTokenizerBase) and getattr(tokenizer, "is_fast", False)):
        return [encode_teacher_sequence(tokenizer, l, c, r, max_seq_len) for l, c, r in items]

    anchor = _resolve_anchor_id(tokenizer)
    has_bos = tokenizer.bos_token_id is not None
    out: list[tuple[list[int], list[bool]]] = []
    for off in range(0, len(items), _TOKENIZE_BATCH_SIZE):
        chunk = items[off : off + _TOKENIZE_BATCH_SIZE]
        texts = [l + c + r for l, c, r in chunk]
        benc = tokenizer(texts, return_offsets_mapping=True, add_special_tokens=False)
        all_ids = benc["input_ids"]
        all_offsets = benc["offset_mapping"]
        for (left, cand, right), text, raw_ids, offsets in zip(chunk, texts, all_ids, all_offsets, strict=True):
            ids = list(raw_ids)
            tlen = len(text)
            llen = len(left)
            overlap = [start < tlen and end > llen and end > start for start, end in offsets]
            if len(overlap) != len(ids) or not any(overlap):
                raise ValueError("Fast tokenizer produced no valid candidate span")
            if overlap[0] or (has_bos and ids[0] != anchor):
                ids.insert(0, anchor)
                overlap.insert(0, False)
            if len(ids) <= max_seq_len or not left:
                out.append((ids[:max_seq_len], overlap[1:max_seq_len]))
            else:
                out.append(encode_teacher_sequence(tokenizer, left[1:], cand, right, max_seq_len))
    return out


def _compute_active_nll_chunked(
    lm_head: torch.nn.Module,
    active_hidden: torch.Tensor,
    active_targets: torch.Tensor,
    *,
    device: torch.device,
    dtype: torch.dtype,
    chunk_tokens: int = _LM_HEAD_CHUNK_TOKENS,
) -> torch.Tensor:
    """Apply ``lm_head`` + fp32 ``cross_entropy`` in bounded token slices to prevent vocab-logit OOM spikes."""
    n_active = int(active_hidden.shape[0])
    if n_active == 0:
        return torch.empty((0,), dtype=torch.float32, device=device)
    out = torch.empty((n_active,), dtype=torch.float32, device=device)
    step = max(1, int(chunk_tokens))
    for off in range(0, n_active, step):
        end = min(off + step, n_active)
        with autocast_context(device, dtype):
            logits = lm_head(active_hidden[off:end])
        out[off:end] = F.cross_entropy(logits.float(), active_targets[off:end], reduction="none")
        del logits
    return out


def _estimate_kv_bytes_per_token(model: PreTrainedModel, dtype: torch.dtype) -> int:
    """Exact per-token KV-cache bytes across all layers (handles GQA like Qwen2.5 and MHA like llm-jp-3-13b)."""
    cfg = getattr(model, "config", None)
    num_layers = int(getattr(cfg, "num_hidden_layers", 32) or 32)
    num_heads = int(getattr(cfg, "num_attention_heads", 32) or 32)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads) or num_heads)
    hidden_size = int(getattr(cfg, "hidden_size", 4096) or 4096)
    head_dim = int(getattr(cfg, "head_dim", None) or max(1, hidden_size // max(1, num_heads)))
    elem_bytes = 2 if dtype in (torch.bfloat16, torch.float16) else 4
    return max(1, 2 * num_layers * num_kv_heads * head_dim * elem_bytes)


def _compute_vram_budgets(
    model: PreTrainedModel,
    device: torch.device,
    dtype: torch.dtype,
    max_suffix_batch: int | None,
) -> tuple[int, int, int, int, int]:
    """Return ``(kv_bytes_per_token, pref_kv_budget, suf_kv_budget, max_forward_tokens, max_cands_cap)``."""
    kv_bpt = _estimate_kv_bytes_per_token(model, dtype)
    if device.type == "cuda" and torch.cuda.is_available():
        idx = device.index if device.index is not None else 0
        driver_free, _total_mem = torch.cuda.mem_get_info(idx)
        cached_free = max(0, torch.cuda.memory_reserved(idx) - torch.cuda.memory_allocated(idx))
        usable_free = max(driver_free + cached_free, 512 * 1024 * 1024)
        pref_kv_budget = max(128 * 1024 * 1024, int(0.12 * usable_free))
        suf_kv_budget = max(256 * 1024 * 1024, int(0.40 * usable_free))
        max_forward_tokens = 16384
        max_cands_cap = int(max_suffix_batch) if max_suffix_batch is not None else 2048
    else:
        pref_kv_budget = 256 * 1024 * 1024
        suf_kv_budget = 512 * 1024 * 1024
        max_forward_tokens = 4096
        max_cands_cap = int(max_suffix_batch) if max_suffix_batch is not None else 256
    return kv_bpt, pref_kv_budget, suf_kv_budget, max_forward_tokens, max(1, max_cands_cap)


def _is_cuda_oom(exc: BaseException) -> bool:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()


def _score_pretokenized_full_forward(
    model: PreTrainedModel,
    flat_seqs: Sequence[list[int]],
    flat_masks: Sequence[list[bool]],
    *,
    pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    max_cands_cap: int,
    max_forward_tokens: int,
) -> list[float]:
    """Length-sorted full-forward scoring over already-tokenized sequences (zero re-tokenization,
    chunked ``lm_head``, causal right-padding fast path, and automatic CUDA OOM backoff)."""
    n_total = len(flat_seqs)
    if n_total == 0:
        return []

    base_model = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    use_fast_causal = base_model is not None and lm_head is not None

    order = sorted(range(n_total), key=lambda i: len(flat_seqs[i]))
    scores_out = [0.0] * n_total
    cur_max_cands = max(1, int(max_cands_cap))
    cur_max_tokens = max(256, int(max_forward_tokens))
    cursor = 0

    while cursor < n_total:
        # Pack length-sorted sequences within both candidate-count and total-token budgets.
        end = cursor
        max_len = 0
        while end < n_total:
            cand_len = len(flat_seqs[order[end]])
            next_max = cand_len if cand_len > max_len else max_len
            next_cnt = end - cursor + 1
            if end > cursor and (next_cnt > cur_max_cands or next_cnt * next_max > cur_max_tokens):
                break
            max_len = next_max
            end += 1

        sub_order = order[cursor:end]
        b_n = len(sub_order)
        input_ids_cpu = torch.full((b_n, max_len), pad_id, dtype=torch.long)
        active_mask_cpu = torch.zeros((b_n, max_len - 1), dtype=torch.bool)
        attention_mask_cpu = None if use_fast_causal else torch.zeros((b_n, max_len), dtype=torch.long)

        for local_i, orig_i in enumerate(sub_order):
            seq = flat_seqs[orig_i]
            mask = flat_masks[orig_i]
            sl = len(seq)
            input_ids_cpu[local_i, :sl] = torch.tensor(seq, dtype=torch.long)
            active_mask_cpu[local_i, : sl - 1] = torch.tensor(mask, dtype=torch.bool)
            if attention_mask_cpu is not None:
                attention_mask_cpu[local_i, :sl] = 1

        oom_hit = False
        try:
            chunk_scores = _run_full_forward_chunk(
                model,
                base_model,
                lm_head,
                use_fast_causal=use_fast_causal,
                input_ids_cpu=input_ids_cpu,
                active_mask_cpu=active_mask_cpu,
                attention_mask_cpu=attention_mask_cpu,
                device=device,
                dtype=dtype,
            )
            for orig_i, sc in zip(sub_order, chunk_scores, strict=True):
                scores_out[orig_i] = float(sc)
            cursor = end
        except Exception as exc:
            if not _is_cuda_oom(exc) or b_n <= 1:
                raise
            oom_hit = True
        if oom_hit:
            # Exception & traceback frame already exited scope; VRAM tensors are free to release.
            gc.collect()
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
            cur_max_cands = max(1, b_n // 2)
            cur_max_tokens = max(256, (b_n * max_len) // 2)
    return scores_out


def _run_full_forward_chunk(
    model: PreTrainedModel,
    base_model: Any,
    lm_head: Any,
    *,
    use_fast_causal: bool,
    input_ids_cpu: torch.Tensor,
    active_mask_cpu: torch.Tensor,
    attention_mask_cpu: torch.Tensor | None,
    device: torch.device,
    dtype: torch.dtype,
) -> list[float]:
    non_block = device.type == "cuda"
    b_n, max_len = int(input_ids_cpu.shape[0]), int(input_ids_cpu.shape[1])
    input_ids = input_ids_cpu.to(device, non_blocking=non_block)
    active_mask = active_mask_cpu.to(device, non_blocking=non_block)
    attention_mask = (
        attention_mask_cpu.to(device, non_blocking=non_block) if attention_mask_cpu is not None else None
    )
    shift_targets = input_ids[:, 1:]

    with torch.inference_mode():
        if use_fast_causal:
            with autocast_context(device, dtype):
                # Causal right-padding: active positions < sl only attend to valid tokens < sl.
                hidden = base_model(
                    input_ids=input_ids,
                    attention_mask=None,
                    use_cache=False,
                ).last_hidden_state
            active_hidden = hidden[:, :-1, :][active_mask]
            del hidden
            active_targets = shift_targets[active_mask]
            active_nll = _compute_active_nll_chunked(
                lm_head,
                active_hidden,
                active_targets,
                device=device,
                dtype=dtype,
            )
            del active_hidden
        else:
            with autocast_context(device, dtype):
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
            active_logits = logits[:, :-1, :][active_mask]
            del logits
            active_targets = shift_targets[active_mask]
            active_nll = F.cross_entropy(active_logits.float(), active_targets, reduction="none")
            del active_logits

        token_logp = torch.zeros((b_n, max_len - 1), dtype=torch.float32, device=device)
        token_logp[active_mask] = -active_nll
        return token_logp.sum(dim=-1).tolist()


def score_candidates_with_teacher_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 192,
) -> list[list[float]]:
    """Score all candidate suffixes ``{candidate}{right}`` conditioned on ``{left}``.

    Uses exact causal chain-rule log-probability:
    ``log P_teacher(c_k + right | left) = log P(c_k | left) + log P(right | left, c_k)``
    with batched fast tokenization and chunked ``lm_head`` to avoid materializing
    ``[N, T, V]`` logits over prefix, padding, or huge active batches.
    """
    if not records:
        return []

    anchor_id = _resolve_anchor_id(tokenizer)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else anchor_id

    flat_items: list[tuple[str, str, str]] = []
    cand_counts: list[int] = []

    for rec in records:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        cand_counts.append(len(candidates))
        for cand in candidates:
            flat_items.append((left, cand, right))

    if not flat_items:
        return [[] for _ in records]

    encoded = _encode_teacher_sequences_batch(tokenizer, flat_items, max_seq_len)
    flat_seqs = [seq for seq, _ in encoded]
    flat_masks = [mask for _, mask in encoded]

    _, _, _, max_forward_tokens, max_cands_cap = _compute_vram_budgets(
        model, device, dtype, max_suffix_batch=None
    )
    flat_scores = _score_pretokenized_full_forward(
        model,
        flat_seqs,
        flat_masks,
        pad_id=pad_id,
        device=device,
        dtype=dtype,
        max_cands_cap=max_cands_cap,
        max_forward_tokens=max_forward_tokens,
    )

    grouped: list[list[float]] = []
    cursor = 0
    for count in cand_counts:
        grouped.append([float(x) for x in flat_scores[cursor : cursor + count]])
        cursor += count
    return grouped


def _select_past_key_values_batch(past_key_values: Any, batch_indices: torch.Tensor) -> Any:
    """Version-safe batch index selection across transformers 4.x and 5.x DynamicCache / tuples."""
    from transformers.cache_utils import DynamicCache

    if isinstance(past_key_values, DynamicCache):
        new_cache = DynamicCache()
        # transformers 5.x stores layers in `.layers`; 4.x uses `.key_cache`/`.value_cache`.
        if hasattr(past_key_values, "layers") and past_key_values.layers:
            for layer_idx, layer in enumerate(past_key_values.layers):
                k = layer.keys.index_select(0, batch_indices)
                v = layer.values.index_select(0, batch_indices)
                new_cache.update(k, v, layer_idx)
            return new_cache
        if hasattr(past_key_values, "key_cache"):
            for layer_idx, (k_t, v_t) in enumerate(
                zip(past_key_values.key_cache, past_key_values.value_cache, strict=True)
            ):
                new_cache.update(
                    k_t.index_select(0, batch_indices),
                    v_t.index_select(0, batch_indices),
                    layer_idx,
                )
            return new_cache
    return tuple(
        (k.index_select(0, batch_indices), v.index_select(0, batch_indices))
        for k, v in past_key_values
    )


def _run_lcp_prefix_chunk(
    base_model: Any,
    pref_ids_cpu: torch.Tensor,
    *,
    plen: int,
    device: torch.device,
    dtype: torch.dtype,
) -> Any:
    non_block = device.type == "cuda"
    b_rec = int(pref_ids_cpu.shape[0])
    pref_ids = pref_ids_cpu.to(device, non_blocking=non_block)
    pref_pos = torch.arange(plen, dtype=torch.long, device=device).unsqueeze(0).expand(b_rec, -1)
    with torch.inference_mode():
        with autocast_context(device, dtype):
            # Uniform exact length `plen` (zero padding) -> attention_mask=None fast causal SDPA.
            pref_out = base_model(
                input_ids=pref_ids,
                attention_mask=None,
                position_ids=pref_pos,
                use_cache=True,
            )
            return pref_out.past_key_values


def _run_lcp_suffix_chunk(
    base_model: Any,
    lm_head: Any,
    pref_pkv: Any,
    suf_ids_cpu: torch.Tensor,
    suf_active_cpu: torch.Tensor,
    rec_map_list: Sequence[int],
    *,
    plen: int,
    device: torch.device,
    dtype: torch.dtype,
) -> list[float]:
    non_block = device.type == "cuda"
    n_sub, max_suf = int(suf_ids_cpu.shape[0]), int(suf_ids_cpu.shape[1])
    suf_ids = suf_ids_cpu.to(device, non_blocking=non_block)
    suf_active = suf_active_cpu.to(device, non_blocking=non_block)
    rec_map_t = torch.tensor(rec_map_list, dtype=torch.long, device=device)
    suf_pos = (
        torch.arange(plen, plen + max_suf, dtype=torch.long, device=device)
        .unsqueeze(0)
        .expand(n_sub, -1)
    )
    cache_pos = torch.arange(plen, plen + max_suf, dtype=torch.long, device=device)
    cand_pkv: Any = None
    try:
        with torch.inference_mode():
            cand_pkv = _select_past_key_values_batch(pref_pkv, rec_map_t)
            with autocast_context(device, dtype):
                # Strict causal right-padding: active positions < sl never attend to padding >= sl.
                suf_hidden = base_model(
                    input_ids=suf_ids,
                    attention_mask=None,
                    position_ids=suf_pos,
                    past_key_values=cand_pkv,
                    cache_position=cache_pos,
                    use_cache=False,
                ).last_hidden_state
            # Release expanded KV cache BEFORE chunked lm_head to keep peak VRAM low.
            cand_pkv = None
            active_hidden = suf_hidden[:, :-1, :][suf_active]
            del suf_hidden
            active_targets = suf_ids[:, 1:][suf_active]
            active_nll = _compute_active_nll_chunked(
                lm_head,
                active_hidden,
                active_targets,
                device=device,
                dtype=dtype,
            )
            del active_hidden
            tok_logp = torch.zeros((n_sub, max_suf - 1), dtype=torch.float32, device=device)
            tok_logp[suf_active] = -active_nll
            return tok_logp.sum(dim=-1).tolist()
    finally:
        cand_pkv = None


def _has_active_sliding_window(model: PreTrainedModel) -> bool:
    """Return True if model actively uses sliding-window attention (incompatible with DynamicCache slice copy)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return False
    use_sw = getattr(cfg, "use_sliding_window", None)
    if use_sw is True:
        return True
    if any(t == "sliding_attention" for t in (getattr(cfg, "layer_types", None) or ())):
        return True
    # Mistral-family configs omit `use_sliding_window` and activate SWA via non-null `sliding_window`.
    if use_sw is None and getattr(cfg, "sliding_window", None) is not None:
        return True
    return False


def score_candidates_lcp_prefix_shared(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 192,
    min_shared_prefix: int = 6,
    max_suffix_batch: int | None = None,
) -> list[list[float]]:
    """LCP-Exact 2-Level Prefix-Shared Teacher Scoring (v4.8 high-throughput, dynamic VRAM-safe).

    1. Batch-tokenizes all candidates in one fast Rust call via ``_encode_teacher_sequences_batch``
       (bit-for-bit identical to ``encode_teacher_sequence``, preserving cross-boundary merges).
    2. Clamps shared prefix length to ``min(len(lcp), min_first_active, min_seq_len - 2)`` so
       zero active target tokens fall inside the prefix and every candidate has >= 2 suffix tokens.
    3. Records with ``prefix_len < min_shared_prefix`` score via length-sorted full-forward
       WITHOUT re-tokenizing (``_score_pretokenized_full_forward``).
    4. Records with ``prefix_len >= min_shared_prefix`` are grouped by exact ``prefix_len`` (zero
       left-padding). Prefixes are prefilled ONCE per large prefix batch (bounded by dynamic GPU
       KV-cache VRAM budget), then length-sorted suffixes decode in VRAM-safe chunks with
       ``attention_mask=None`` (strict causal right-padding fast path -> Flash SDPA), chunked
       ``lm_head`` (zero logit OOM spike), and automatic CUDA OOM backoff.
    """
    if not records:
        return []

    base_model = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    if base_model is None or lm_head is None or _has_active_sliding_window(model):
        return score_candidates_with_teacher_model(
            model, tokenizer, records, device=device, dtype=dtype, max_seq_len=max_seq_len
        )

    anchor_id = _resolve_anchor_id(tokenizer)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else anchor_id

    n_rec = len(records)
    results: list[list[float]] = [[] for _ in range(n_rec)]

    # 1. Single batched fast-tokenizer pass across the entire super-batch
    flat_items: list[tuple[str, str, str]] = []
    rec_cand_spans: list[tuple[int, int, int]] = []
    for rec_idx, rec in enumerate(records):
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        if not candidates:
            continue
        start = len(flat_items)
        for cand in candidates:
            flat_items.append((left, cand, right))
        rec_cand_spans.append((rec_idx, start, len(candidates)))

    if not flat_items:
        return results

    encoded_all = _encode_teacher_sequences_batch(tokenizer, flat_items, max_seq_len)

    fallback_seqs: list[list[int]] = []
    fallback_masks: list[list[bool]] = []
    fallback_spans: list[tuple[int, int, int]] = []
    # prefix_len -> list of (rec_idx, prefix_ids, suffix_seqs, suffix_active_masks)
    by_plen: dict[int, list[tuple[int, list[int], list[list[int]], list[list[bool]]]]] = {}

    for rec_idx, start, count in rec_cand_spans:
        seqs = [encoded_all[i][0] for i in range(start, start + count)]
        masks = [encoded_all[i][1] for i in range(start, start + count)]

        min_seq_len = min(len(s) for s in seqs)
        min_first_active = min(m.index(True) for m in masks)
        lcp_len = 0
        lim = max(0, min(min_seq_len - 2, min_first_active))
        while lcp_len < lim:
            tok0 = seqs[0][lcp_len]
            if all(s[lcp_len] == tok0 for s in seqs[1:]):
                lcp_len += 1
            else:
                break

        if lcp_len < min_shared_prefix or count < 2:
            fb_start = len(fallback_seqs)
            fallback_seqs.extend(seqs)
            fallback_masks.extend(masks)
            fallback_spans.append((rec_idx, fb_start, count))
        else:
            prefix_ids = seqs[0][:lcp_len]
            suf_seqs = [s[lcp_len:] for s in seqs]
            suf_masks = [m[lcp_len:] for m in masks]
            by_plen.setdefault(lcp_len, []).append((rec_idx, prefix_ids, suf_seqs, suf_masks))

    kv_bpt, pref_kv_budget, suf_kv_budget, max_forward_tokens, max_cands_cap = _compute_vram_budgets(
        model, device, dtype, max_suffix_batch
    )

    # 2. Pre-tokenized fallback path (length-sorted full forward, zero re-tokenization & zero KV overhead)
    if fallback_seqs:
        fb_scores = _score_pretokenized_full_forward(
            model,
            fallback_seqs,
            fallback_masks,
            pad_id=pad_id,
            device=device,
            dtype=dtype,
            max_cands_cap=max_cands_cap,
            max_forward_tokens=max_forward_tokens,
        )
        for rec_idx, fb_start, count in fallback_spans:
            results[rec_idx] = [float(x) for x in fb_scores[fb_start : fb_start + count]]

    # 3. Exact prefix-length groups with 2-level prefix prefill + length-sorted VRAM-safe suffix decode
    cur_pref_kv_budget = pref_kv_budget
    cur_suf_kv_budget = suf_kv_budget
    cur_max_tokens = max_forward_tokens
    cur_max_cands = max_cands_cap

    for plen, group in by_plen.items():
        # Sort records by max suffix length so records in the same prefix batch have tight suffix lengths.
        group.sort(key=lambda item: max(len(s) for s in item[2]))
        g_cursor = 0
        while g_cursor < len(group):
            max_pref_recs = max(
                1,
                min(
                    512,
                    int(cur_pref_kv_budget // max(1, plen * kv_bpt)),
                    int(cur_max_tokens // max(1, plen)),
                ),
            )
            pref_chunk = group[g_cursor : g_cursor + max_pref_recs]
            b_rec = len(pref_chunk)

            pref_pkv: Any = None
            retry_smaller_pref = False
            try:
                pref_ids_cpu = torch.tensor([item[1] for item in pref_chunk], dtype=torch.long)
                pref_oom = False
                try:
                    pref_pkv = _run_lcp_prefix_chunk(
                        base_model,
                        pref_ids_cpu,
                        plen=plen,
                        device=device,
                        dtype=dtype,
                    )
                except Exception as exc:
                    if not _is_cuda_oom(exc) or b_rec <= 1:
                        raise
                    pref_pkv = None
                    pref_oom = True
                if pref_oom:
                    gc.collect()
                    if device.type == "cuda" and torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    cur_pref_kv_budget = max(1, (b_rec // 2) * plen * kv_bpt)
                    continue

                # Flatten and sort individual suffixes by length to eliminate even intra-record padding waste.
                flat_entries: list[tuple[int, int, int, list[int], list[bool]]] = []
                for local_r, (rec_idx, _, s_seqs, s_masks) in enumerate(pref_chunk):
                    results[rec_idx] = [0.0] * len(s_seqs)
                    for slot, (ss, sm) in enumerate(zip(s_seqs, s_masks, strict=True)):
                        flat_entries.append((local_r, rec_idx, slot, ss, sm))
                flat_entries.sort(key=lambda e: len(e[3]))

                n_entries = len(flat_entries)
                s_cursor = 0
                while s_cursor < n_entries:
                    # Dynamically pack length-sorted suffixes within KV VRAM, token, and candidate limits.
                    s_end = s_cursor
                    max_suf = 0
                    while s_end < n_entries:
                        slen = len(flat_entries[s_end][3])
                        next_max = slen if slen > max_suf else max_suf
                        next_cnt = s_end - s_cursor + 1
                        kv_need = next_cnt * (plen + next_max) * kv_bpt
                        if s_end > s_cursor and (
                            next_cnt > cur_max_cands
                            or kv_need > cur_suf_kv_budget
                            or next_cnt * next_max > cur_max_tokens
                        ):
                            break
                        max_suf = next_max
                        s_end += 1

                    sub_entries = flat_entries[s_cursor:s_end]
                    n_sub = len(sub_entries)

                    suf_ids_cpu = torch.full((n_sub, max_suf), pad_id, dtype=torch.long)
                    suf_active_cpu = torch.zeros((n_sub, max_suf - 1), dtype=torch.bool)
                    rec_map_list: list[int] = []
                    for row_i, (local_r, _, _, ss, sm) in enumerate(sub_entries):
                        sl = len(ss)
                        suf_ids_cpu[row_i, :sl] = torch.tensor(ss, dtype=torch.long)
                        suf_active_cpu[row_i, : sl - 1] = torch.tensor(sm, dtype=torch.bool)
                        rec_map_list.append(local_r)

                    suf_oom = False
                    try:
                        sub_scores = _run_lcp_suffix_chunk(
                            base_model,
                            lm_head,
                            pref_pkv,
                            suf_ids_cpu,
                            suf_active_cpu,
                            rec_map_list,
                            plen=plen,
                            device=device,
                            dtype=dtype,
                        )
                        for (_, orig_r, orig_slot, _, _), sc in zip(sub_entries, sub_scores, strict=True):
                            results[orig_r][orig_slot] = float(sc)
                        s_cursor = s_end
                    except Exception as exc:
                        if not _is_cuda_oom(exc):
                            raise
                        if n_sub <= 1 and b_rec <= 1:
                            raise
                        suf_oom = True
                    if suf_oom:
                        if n_sub > 1:
                            gc.collect()
                            if device.type == "cuda" and torch.cuda.is_available():
                                torch.cuda.empty_cache()
                            cur_max_cands = max(1, n_sub // 2)
                            cur_suf_kv_budget = max(1, (n_sub * (plen + max_suf) * kv_bpt) // 2)
                            cur_max_tokens = max(256, (n_sub * max_suf) // 2)
                            continue
                        cur_pref_kv_budget = max(1, (b_rec // 2) * plen * kv_bpt)
                        retry_smaller_pref = True
                        break
            finally:
                pref_pkv = None

            if retry_smaller_pref:
                # Reclaim freed pref_pkv blocks AFTER `finally: pref_pkv = None` and restore suffix batch headroom.
                gc.collect()
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                cur_max_cands = max(cur_max_cands, min(max_cands_cap, 32))
                cur_suf_kv_budget = max(cur_suf_kv_budget, suf_kv_budget // 4)
                cur_max_tokens = max(cur_max_tokens, min(max_forward_tokens, 4096))
            else:
                g_cursor += b_rec

    return results


def _count_existing_lines(path: Path) -> int:
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def _iter_jsonl_batches(
    input_path: Path, batch_size: int, skip_records: int = 0
) -> Iterable[list[dict[str, Any]]]:
    batch: list[dict[str, Any]] = []
    seen = 0
    with input_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            seen += 1
            if seen <= skip_records:
                continue
            batch.append(json.loads(line))
            if len(batch) >= batch_size:
                yield batch
                batch = []
    if batch:
        yield batch


def _load_teacher_model(
    teacher_model_name: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    device_map: str | None = None,
) -> tuple[PreTrainedModel, torch.device]:
    """Load a causal LM teacher (1.8B–9B) in bf16/fp16 or bitsandbytes 4-bit/8-bit."""
    if load_in_4bit and load_in_8bit:
        raise ValueError("Cannot specify both load_in_4bit and load_in_8bit.")

    kwargs: dict[str, Any] = {"torch_dtype": dtype}
    if load_in_4bit or load_in_8bit:
        from transformers import BitsAndBytesConfig

        if load_in_4bit:
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=dtype,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)
        kwargs["device_map"] = device_map or "auto"
    elif device_map is not None:
        kwargs["device_map"] = device_map

    model = AutoModelForCausalLM.from_pretrained(teacher_model_name, **kwargs)
    if "device_map" not in kwargs:
        model = model.to(device)
        effective_device = device
    else:
        effective_device = next(model.parameters()).device
    model.eval()
    return model, effective_device


def combine_teacher_scores(per_model, weights, temperatures):
    """Weighted sum of per-row log probabilities, in teacher order."""
    if not per_model or any(len(s) != len(per_model[0]) for s in per_model):
        raise ValueError("Teacher candidate counts differ")
    combined = torch.zeros(len(per_model[0]), dtype=torch.float64)
    for scores, weight, temp in zip(per_model, weights, temperatures, strict=True):
        vector = torch.tensor(scores, dtype=torch.float64)
        combined += weight * F.log_softmax(vector / temp, dim=0)
    if not torch.isfinite(combined).all():
        raise ValueError("Non-finite teacher scores")
    return combined.tolist()


def _score_pass(
    input_path,
    name,
    device,
    dtype,
    *,
    already_done,
    target_total,
    batch_size,
    max_seq_len,
    load_in_4bit,
    load_in_8bit,
    device_map,
):
    print(f"[teacher] Loading {name} on {device}, resume={already_done}/{target_total}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(name)
    model, effective_device = _load_teacher_model(
        name,
        device=device,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        device_map=device_map,
    )
    written = already_done
    start = time.monotonic()
    try:
        for batch in _iter_jsonl_batches(input_path, batch_size * 8, skip_records=already_done):
            batch = batch[: target_total - written]
            # Sort by length within each super-batch, then restore the input order.
            order = sorted(
                range(len(batch)),
                key=lambda i: (
                    len(batch[i].get("left", ""))
                    + len(batch[i].get("right", ""))
                    + max(map(len, batch[i].get("candidates", [])), default=0)
                ),
            )
            results = [None] * len(batch)
            for offset in range(0, len(order), batch_size):
                ids = order[offset : offset + batch_size]
                scores = score_candidates_with_teacher_model(
                    model,
                    tokenizer,
                    [batch[i] for i in ids],
                    device=effective_device,
                    dtype=dtype,
                    max_seq_len=max_seq_len,
                )
                for idx, values in zip(ids, scores, strict=True):
                    results[idx] = values
            yield from zip(batch, results, strict=True)
            written += len(batch)
            rate = (written - already_done) / max(time.monotonic() - start, 1e-6)
            print(f"[teacher] {written:,}/{target_total:,} | {rate:.1f} rec/s", flush=True)
            if written >= target_total:
                break
        if written != target_total:
            raise ValueError("Teacher input changed during scoring")
    finally:
        del model, tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if device.type == "mps":
            torch.mps.empty_cache()


def precompute_teacher_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    teacher_model_name: str = DEFAULT_TEACHER_MODEL,
    teacher_models: Sequence[str] | None = None,
    teacher_weights: Sequence[float] | None = None,
    teacher_temps: Sequence[float] | None = None,
    seed: int = 606,
    batch_size: int = 32,
    max_seq_len: int = 192,
    device_spec: str | None = None,
    resume: bool = True,
    max_records: int | None = None,
    load_in_4bit: bool = False,
    load_in_8bit: bool = False,
    device_map: str | None = None,
) -> int:
    """Annotate every record in ``input_path`` with ``teacher_scores`` and write JSONL."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if in_path.resolve() == out_path.resolve() or batch_size < 1 or max_seq_len < 2:
        raise ValueError("Use distinct input/output, positive batch_size and max_seq_len >= 2")
    if max_records is not None and max_records < 0:
        raise ValueError("max_records must be nonnegative")

    ensemble = teacher_models is not None
    names = list(teacher_models) if ensemble else [teacher_model_name]
    if not names or (not ensemble and (teacher_weights is not None or teacher_temps is not None)):
        raise ValueError("Specify --teacher-models when providing ensemble parameters")
    weights = (
        list(teacher_weights) if teacher_weights is not None else [1 / len(names)] * len(names)
    )
    temps = list(teacher_temps) if teacher_temps is not None else [1.0] * len(names)
    if (
        len(weights) != len(names)
        or len(temps) != len(names)
        or not all(math.isfinite(w) and w >= 0 for w in weights)
        or not any(weights)
        or not all(math.isfinite(t) and t > 0 for t in temps)
    ):
        raise ValueError("Provide one nonnegative weight and one positive temperature per teacher")
    metadata = (
        {"teacher_models": names, "teacher_weights": weights, "teacher_temps": temps}
        if ensemble
        else {"teacher_model": names[0]}
    )
    total_input = _count_existing_lines(in_path)
    target_total = min(total_input, max_records) if max_records is not None else total_input
    already_done = _count_existing_lines(out_path) if resume else 0
    if already_done:
        source = _iter_jsonl_batches(in_path, 1)
        for (saved,) in _iter_jsonl_batches(out_path, 1):
            batch = next(source, None)
            if (
                not batch
                or any(saved.get(k) != v for k, v in metadata.items())
                or any(
                    saved.get(k) != batch[0].get(k)
                    for k in ("candidates", "left", "right", "reading", "label")
                )
            ):
                raise ValueError("Resume input or teacher settings differ. Use a new output file.")
        if already_done >= target_total:
            return already_done

    torch.manual_seed(seed)
    device = select_device(device_spec)
    dtype = get_default_dtype(device)
    # Keep only score vectors for earlier models on disk, never multiple models in memory.
    with ExitStack() as stack:
        passes = []
        for i, name in enumerate(names):
            scored = _score_pass(
                in_path,
                name,
                device,
                dtype,
                already_done=already_done,
                target_total=target_total,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
                device_map=device_map,
            )
            if i < len(names) - 1:
                stream = stack.enter_context(tempfile.TemporaryFile(mode="w+t", encoding="utf-8"))
                for _, scores in scored:
                    stream.write(json.dumps(scores, allow_nan=False) + "\n")
                stream.seek(0)
                passes.append(stream)
                continue
            with out_path.open("a" if already_done else "w", encoding="utf-8") as out:
                for record, scores in scored:
                    updated = {k: v for k, v in record.items() if not k.startswith("teacher_")}
                    updated.update(metadata)
                    if ensemble:
                        vectors = [json.loads(f.readline()) for f in passes] + [scores]
                        updated["teacher_scores_per_model"] = vectors
                        scores = combine_teacher_scores(vectors, weights, temps)
                    updated["teacher_scores"] = scores
                    out.write(json.dumps(updated, ensure_ascii=False, allow_nan=False) + "\n")
    return target_total


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute teacher candidate scores for Stage 2 listwise distillation."
    )
    parser.add_argument("--input", "-i", required=True, help="Input stage2_nbest.jsonl")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL with teacher_scores")
    teachers = parser.add_mutually_exclusive_group()
    teachers.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    teachers.add_argument("--teacher-models", nargs="+")
    parser.add_argument("--teacher-weights", nargs="+", type=float)
    parser.add_argument("--teacher-temps", nargs="+", type=float)
    parser.add_argument("--seed", type=int, default=606)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load 7B-9B teacher with bitsandbytes 4-bit NF4 quantization (for 16-24GB GPUs).",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Load 7B-9B teacher with bitsandbytes 8-bit quantization.",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional HuggingFace device_map (e.g. 'auto' for large 7B-9B models).",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    total = precompute_teacher_jsonl(
        input_path=args.input,
        output_path=args.output,
        teacher_model_name=args.teacher_model,
        teacher_models=args.teacher_models,
        teacher_weights=args.teacher_weights,
        teacher_temps=args.teacher_temps,
        seed=args.seed,
        batch_size=args.batch_size,
        max_seq_len=args.max_seq_len,
        device_spec=args.device,
        resume=not args.no_resume,
        max_records=args.max_records,
        load_in_4bit=args.load_in_4bit,
        load_in_8bit=args.load_in_8bit,
        device_map=args.device_map,
    )
    print(f"Teacher annotation complete: {total:,} records -> {args.output}")


if __name__ == "__main__":
    main()
