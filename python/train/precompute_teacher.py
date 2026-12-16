"""Precompute bidirectional teacher candidate log-likelihoods for Stage 2 distillation."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from collections.abc import Iterable, Mapping, Sequence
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
from python.utils.device import from_pretrained_dtype_kwargs, get_default_dtype, select_device

DEFAULT_TEACHER_MODEL = "llm-jp/llm-jp-3-1.8b"
RECOMMENDED_V6_TEACHER_MODEL = "Qwen/Qwen2.5-7B"
RECOMMENDED_V3_TEACHER_MODELS = ("Qwen/Qwen2.5-14B", "llm-jp/llm-jp-3-13b")
DEFAULT_LM_HEAD_CHUNK_SIZE = 1024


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


def _chunked_lm_head_nll(
    lm_head: torch.nn.Module,
    active_hidden: torch.Tensor,
    active_targets: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Compute per-token NLL via chunked ``lm_head`` to cap peak logits VRAM for 152k+ vocabs."""
    n_active = int(active_hidden.shape[0])
    if n_active == 0:
        return torch.empty(0, dtype=torch.float32, device=active_hidden.device)
    if chunk_size <= 0 or n_active <= chunk_size:
        logits = lm_head(active_hidden)
        return F.cross_entropy(logits.float(), active_targets, reduction="none")

    out = torch.empty(n_active, dtype=torch.float32, device=active_hidden.device)
    for start in range(0, n_active, chunk_size):
        end = min(start + chunk_size, n_active)
        chunk_logits = lm_head(active_hidden[start:end])
        out[start:end] = F.cross_entropy(
            chunk_logits.float(), active_targets[start:end], reduction="none"
        )
    return out


def encode_teacher_pool(
    tokenizer: PreTrainedTokenizerBase,
    left: str,
    candidates: Sequence[str],
    right: str,
    max_seq_len: int,
) -> tuple[list[list[int]], list[list[bool]]]:
    """Encode all ``K`` candidates of a pool with boundary-merge-invariant ``token_lcp`` masking.

    Guarantees:
      1. Uniform pool-level ``left`` trimming using the longest candidate so all ``K`` candidates
         condition on the exact same left context.
      2. Exact pairwise log-likelihood deltas even when a BPE/Unigram token merges across the
         ``left | candidate`` boundary (e.g. ``"日本" + "語" -> "日本語"``):
         every candidate scores ``log P(t[lcp:] | t[:lcp]) = log P(L + c_k + R) - log P(t[:lcp])``,
         so the shared prefix constant cancels identically in ``s_i - s_j``.
    """
    if max_seq_len < 2:
        raise ValueError("max_seq_len must leave space for an anchor and a target")
    if not candidates:
        return [], []
    if len(candidates) == 1:
        seq, mask = encode_teacher_sequence(tokenizer, left, candidates[0], right, max_seq_len)
        return [seq], [mask]

    anchor = _resolve_anchor_id(tokenizer)
    cur_left = left

    def _encode_all(left_str: str) -> tuple[list[list[int]], list[int]]:
        out_seqs: list[list[int]] = []
        first_cand_positions: list[int] = []
        is_fast = bool(getattr(tokenizer, "is_fast", False))
        for cand in candidates:
            text = f"{left_str}{cand}{right}"
            if is_fast:
                enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
                ids = [int(i) for i in enc["input_ids"]]
                offsets = enc["offset_mapping"]
                first_pos = len(ids)
                for idx_o, (st, ed) in enumerate(offsets):
                    if st < len(text) and ed > len(left_str) and ed > st:
                        first_pos = idx_o
                        break
            else:
                ids = [int(i) for i in tokenizer.encode(text, add_special_tokens=False)]
                first_pos = len(ids)
            if not ids:
                ids = [anchor]
                first_pos = 1
            if ids[0] != anchor or len(ids) == 1 or first_pos == 0:
                ids = [anchor, *ids]
                first_pos += 1
            out_seqs.append(ids)
            first_cand_positions.append(first_pos)
        return out_seqs, first_cand_positions

    seqs, first_cand_positions = _encode_all(cur_left)
    while cur_left and max(len(s) for s in seqs) > max_seq_len:
        excess = max(len(s) for s in seqs) - max_seq_len
        step = max(1, min(len(cur_left), excess))
        cur_left = cur_left[step:]
        seqs, first_cand_positions = _encode_all(cur_left)

    seqs = [s[:max_seq_len] if len(s) > max_seq_len else s for s in seqs]
    min_len = min(len(s) for s in seqs)
    if min_len < 2:
        seqs = [s if len(s) >= 2 else [anchor, anchor] for s in seqs]
        min_len = min(len(s) for s in seqs)

    token_lcp = 0
    for pos in range(min_len - 1):
        tok0 = seqs[0][pos]
        if all(s[pos] == tok0 for s in seqs[1:]):
            token_lcp += 1
        else:
            break
    # Anchor at min(token_lcp, min_first_cand_pos) so:
    #  - without boundary merges, every candidate scores exact log P(c_k + R | L),
    #  - with a left|cand merge, all K candidates back up to the same pre-merge token prefix.
    min_first_cand = min(first_cand_positions) if first_cand_positions else token_lcp
    shared_prefix_len = max(1, min(token_lcp, min_first_cand))

    masks: list[list[bool]] = []
    first_active = shared_prefix_len - 1
    for s in seqs:
        m_len = len(s) - 1
        masks.append([pos >= first_active for pos in range(m_len)])
    return seqs, masks


def compute_teacher_record_hash(
    left: str,
    reading: str,
    right: str,
    candidates: Sequence[str],
) -> str:
    """Content-addressed SHA-256 key for persistent reusable teacher score caching."""
    import hashlib

    payload = json.dumps(
        {"l": left, "r": reading, "rt": right, "c": list(candidates)},
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _compute_safe_prefix_lcp(
    seqs: Sequence[Sequence[int]],
    masks: Sequence[Sequence[bool]],
) -> int:
    """Return ``min(token_lcp, min_first_active_pos)`` safe for shared-KV prefix caching.

    Caching ``seq[:lcp]`` guarantees that every candidate's first active prediction position
    (whose hidden state predicts the first candidate token) lies inside the suffix pass
    ``seq[lcp:]``, preserving exact parity even when BPE/Unigram merges cross the left boundary.
    """
    if len(seqs) < 2:
        return 0
    min_len = min(len(s) for s in seqs)
    token_lcp = 0
    for pos in range(min_len):
        tok0 = seqs[0][pos]
        if all(s[pos] == tok0 for s in seqs[1:]):
            token_lcp += 1
        else:
            break
    min_first_active = min(
        (mask.index(True) if True in mask else len(mask)) for mask in masks
    )
    return min(token_lcp, min_first_active)


def _expand_past_key_values(past_key_values: Any, repeats: int) -> Any:
    if hasattr(past_key_values, "batch_repeat_interleave"):
        past_key_values.batch_repeat_interleave(repeats)
        return past_key_values
    if isinstance(past_key_values, tuple):
        return tuple(
            tuple(t.repeat_interleave(repeats, dim=0) for t in layer_kv)
            for layer_kv in past_key_values
        )
    raise TypeError(f"Unsupported past_key_values type: {type(past_key_values).__name__}")


def _score_flat_sequences(
    model: PreTrainedModel,
    flat_seqs: Sequence[Sequence[int]],
    flat_masks: Sequence[Sequence[bool]],
    *,
    pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    lm_head_chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> list[float]:
    if not flat_seqs:
        return []
    max_len = max(len(s) for s in flat_seqs)
    n_total = len(flat_seqs)

    input_ids_cpu = torch.full((n_total, max_len), pad_id, dtype=torch.long)
    attention_mask_cpu = torch.zeros((n_total, max_len), dtype=torch.long)
    active_mask_cpu = torch.zeros((n_total, max_len - 1), dtype=torch.bool)

    for idx, (seq, mask) in enumerate(zip(flat_seqs, flat_masks, strict=True)):
        seq_len_i = len(seq)
        input_ids_cpu[idx, :seq_len_i] = torch.tensor(seq, dtype=torch.long)
        attention_mask_cpu[idx, :seq_len_i] = 1
        active_mask_cpu[idx, : seq_len_i - 1] = torch.tensor(mask, dtype=torch.bool)

    input_ids = input_ids_cpu.to(device, non_blocking=True)
    attention_mask = attention_mask_cpu.to(device, non_blocking=True)
    active_mask = active_mask_cpu.to(device, non_blocking=True)
    shift_targets = input_ids[:, 1:]

    lm_head = model.get_output_embeddings()
    base_model = getattr(model, "model", None)

    with torch.inference_mode():
        with autocast_context(device, dtype):
            if base_model is not None and lm_head is not None:
                hidden = base_model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).last_hidden_state
                active_hidden = hidden[:, :-1, :][active_mask]
                active_targets = shift_targets[active_mask]
                active_nll = _chunked_lm_head_nll(
                    lm_head, active_hidden, active_targets, lm_head_chunk_size
                )
            else:
                logits = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                ).logits
                active_logits = logits[:, :-1, :][active_mask]
                active_targets = shift_targets[active_mask]
                active_nll = F.cross_entropy(
                    active_logits.float(),
                    active_targets,
                    reduction="none",
                )

        token_logp = torch.zeros(
            (n_total, max_len - 1),
            dtype=torch.float32,
            device=device,
        )
        token_logp[active_mask] = -active_nll
        return [float(x) for x in token_logp.sum(dim=-1).tolist()]


def _score_record_with_prefix_kv(
    model: PreTrainedModel,
    seqs: Sequence[Sequence[int]],
    masks: Sequence[Sequence[bool]],
    prefix_len: int,
    *,
    pad_id: int,
    device: torch.device,
    dtype: torch.dtype,
    lm_head_chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
) -> list[float]:
    """Score one record's ``K`` candidates by sharing the KV cache of ``seqs[0][:prefix_len]``."""
    base_model = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    if base_model is None or lm_head is None:
        return _score_flat_sequences(
            model,
            seqs,
            masks,
            pad_id=pad_id,
            device=device,
            dtype=dtype,
            lm_head_chunk_size=lm_head_chunk_size,
        )

    n_cands = len(seqs)
    suf_seqs = [s[prefix_len:] for s in seqs]
    suf_masks = [m[prefix_len:] for m in masks]
    max_suf_len = max(len(s) for s in suf_seqs)

    prefix_ids = torch.tensor([seqs[0][:prefix_len]], dtype=torch.long, device=device)
    prefix_attn = torch.ones((1, prefix_len), dtype=torch.long, device=device)

    suf_ids_cpu = torch.full((n_cands, max_suf_len), pad_id, dtype=torch.long)
    full_attn_cpu = torch.zeros((n_cands, prefix_len + max_suf_len), dtype=torch.long)
    full_attn_cpu[:, :prefix_len] = 1
    suf_active_cpu = torch.zeros((n_cands, max_suf_len - 1), dtype=torch.bool)

    for idx, (s_seq, s_mask) in enumerate(zip(suf_seqs, suf_masks, strict=True)):
        s_len = len(s_seq)
        suf_ids_cpu[idx, :s_len] = torch.tensor(s_seq, dtype=torch.long)
        full_attn_cpu[idx, prefix_len : prefix_len + s_len] = 1
        suf_active_cpu[idx, : s_len - 1] = torch.tensor(s_mask, dtype=torch.bool)

    suf_ids = suf_ids_cpu.to(device, non_blocking=True)
    full_attn = full_attn_cpu.to(device, non_blocking=True)
    suf_active = suf_active_cpu.to(device, non_blocking=True)
    shift_targets = suf_ids[:, 1:]
    cache_position = torch.arange(prefix_len, prefix_len + max_suf_len, dtype=torch.long, device=device)

    with torch.inference_mode():
        with autocast_context(device, dtype):
            prefix_out = base_model(
                input_ids=prefix_ids,
                attention_mask=prefix_attn,
                use_cache=True,
            )
            expanded_pkv = _expand_past_key_values(prefix_out.past_key_values, n_cands)
            del prefix_out

            suf_hidden = base_model(
                input_ids=suf_ids,
                attention_mask=full_attn,
                past_key_values=expanded_pkv,
                cache_position=cache_position,
                use_cache=False,
            ).last_hidden_state
            del expanded_pkv

            active_hidden = suf_hidden[:, :-1, :][suf_active]
            active_targets = shift_targets[suf_active]
            active_nll = _chunked_lm_head_nll(
                lm_head, active_hidden, active_targets, lm_head_chunk_size
            )

        token_logp = torch.zeros(
            (n_cands, max_suf_len - 1),
            dtype=torch.float32,
            device=device,
        )
        token_logp[suf_active] = -active_nll
        return [float(x) for x in token_logp.sum(dim=-1).tolist()]


def score_candidates_with_teacher_model(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 192,
    lm_head_chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
    share_prefix_kv: bool = False,
) -> list[list[float]]:
    """Score all candidate suffixes ``{candidate}{right}`` conditioned on ``{left}``.

    Uses exact causal chain-rule log-probability:
    ``log P_teacher(c_k + right | left) = log P(c_k | left) + log P(right | left, c_k)``
    and applies ``lm_head`` in chunks strictly to active target positions to avoid materializing
    ``[N, T, V]`` logits over prefix and padding tokens.
    """
    if not records:
        return []

    anchor_id = _resolve_anchor_id(tokenizer)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else anchor_id

    per_rec_seqs: list[list[list[int]]] = []
    per_rec_masks: list[list[list[bool]]] = []
    for rec in records:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        seqs, masks = encode_teacher_pool(tokenizer, left, candidates, right, max_seq_len)
        per_rec_seqs.append(seqs)
        per_rec_masks.append(masks)

    grouped: list[list[float] | None] = [None] * len(records)
    fallback_rec_indices: list[int] = []
    flat_seqs: list[list[int]] = []
    flat_masks: list[list[bool]] = []
    fallback_counts: list[int] = []

    for rec_i, (seqs, masks) in enumerate(zip(per_rec_seqs, per_rec_masks, strict=True)):
        if not seqs:
            grouped[rec_i] = []
            continue
        if share_prefix_kv:
            lcp = _compute_safe_prefix_lcp(seqs, masks)
            if lcp >= 2:
                grouped[rec_i] = _score_record_with_prefix_kv(
                    model,
                    seqs,
                    masks,
                    lcp,
                    pad_id=pad_id,
                    device=device,
                    dtype=dtype,
                    lm_head_chunk_size=lm_head_chunk_size,
                )
                continue
        fallback_rec_indices.append(rec_i)
        fallback_counts.append(len(seqs))
        flat_seqs.extend(seqs)
        flat_masks.extend(masks)

    if flat_seqs:
        # Length-sort flat sequences across records to minimize padding waste on GPU.
        order = sorted(range(len(flat_seqs)), key=lambda i: len(flat_seqs[i]))
        sorted_seqs = [flat_seqs[i] for i in order]
        sorted_masks = [flat_masks[i] for i in order]
        # Process in bounded length-homogeneous micro-chunks (<= 256 seqs/chunk).
        sorted_scores: list[float] = []
        chunk_seqs = 256
        for start in range(0, len(sorted_seqs), chunk_seqs):
            sorted_scores.extend(
                _score_flat_sequences(
                    model,
                    sorted_seqs[start : start + chunk_seqs],
                    sorted_masks[start : start + chunk_seqs],
                    pad_id=pad_id,
                    device=device,
                    dtype=dtype,
                    lm_head_chunk_size=lm_head_chunk_size,
                )
            )
        flat_scores = [0.0] * len(flat_seqs)
        for sorted_i, orig_i in enumerate(order):
            flat_scores[orig_i] = sorted_scores[sorted_i]
        cursor = 0
        for rec_i, count in zip(fallback_rec_indices, fallback_counts, strict=True):
            grouped[rec_i] = flat_scores[cursor : cursor + count]
            cursor += count

    return [g if g is not None else [] for g in grouped]


def _sanitize_and_count_jsonl(path: Path) -> int:
    """Stream-validate JSONL in O(1) memory, truncating partial crash writes, and return valid line count."""
    if not path.is_file():
        return 0
    file_size = path.stat().st_size
    if file_size == 0:
        return 0
    valid_end = 0
    valid_count = 0
    needs_newline = False
    with path.open("rb") as fh:
        while True:
            chunk = fh.readline()
            if not chunk:
                break
            next_offset = fh.tell()
            stripped = chunk.strip()
            if not stripped:
                continue
            ends_with_nl = chunk.endswith(b"\n")
            try:
                json.loads(stripped.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                break
            valid_count += 1
            valid_end = next_offset
            if not ends_with_nl:
                needs_newline = True
                break
    if valid_end < file_size:
        with path.open("r+b") as fh:
            fh.truncate(valid_end)
    if needs_newline:
        with path.open("ab") as fh:
            fh.write(b"\n")
    return valid_count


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
    attn_implementation: str | None = "sdpa",
) -> tuple[PreTrainedModel, torch.device]:
    """Load a causal LM teacher (1.8B–14B) in bf16/fp16 or bitsandbytes 4-bit/8-bit."""
    if load_in_4bit and load_in_8bit:
        raise ValueError("Cannot specify both load_in_4bit and load_in_8bit.")

    kwargs: dict[str, Any] = from_pretrained_dtype_kwargs(dtype)
    if attn_implementation:
        kwargs["attn_implementation"] = attn_implementation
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
    lm_head_chunk_size=DEFAULT_LM_HEAD_CHUNK_SIZE,
    share_prefix_kv=False,
    attn_implementation="sdpa",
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
        attn_implementation=attn_implementation,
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
            results: list[Any] = [None] * len(batch)
            for offset in range(0, len(order), batch_size):
                ids = order[offset : offset + batch_size]
                score_kwargs: dict[str, Any] = {
                    "device": effective_device,
                    "dtype": dtype,
                    "max_seq_len": max_seq_len,
                }
                if lm_head_chunk_size != DEFAULT_LM_HEAD_CHUNK_SIZE:
                    score_kwargs["lm_head_chunk_size"] = lm_head_chunk_size
                if share_prefix_kv:
                    score_kwargs["share_prefix_kv"] = True
                scores = score_candidates_with_teacher_model(
                    model,
                    tokenizer,
                    [batch[i] for i in ids],
                    **score_kwargs,
                )
                for idx, values in zip(ids, scores, strict=True):
                    results[idx] = values
            yield list(zip(batch, results, strict=True))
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


def _sidecar_paths(out_path: Path, teacher_idx: int, cache_dir: Path | None) -> tuple[Path, Path]:
    base_dir = cache_dir if cache_dir is not None else out_path.parent / f".{out_path.name}.teachers"
    return base_dir / f"teacher_{teacher_idx}.jsonl", base_dir / f"teacher_{teacher_idx}.meta.json"


def _seed_missing_sidecars_from_existing_output(
    out_path: Path,
    sidecar_files: Sequence[Path],
    meta_files: Sequence[Path],
    expected_metas: Sequence[dict[str, Any]],
    already_done: int,
) -> None:
    """Backfill ONLY missing/shorter per-teacher sidecars after validating metadata and source schema."""
    n_teachers = len(sidecar_files)
    missing_indices: list[int] = []
    for i, sp in enumerate(sidecar_files):
        existing_count = _sanitize_and_count_jsonl(sp) if sp.is_file() else 0
        if existing_count < already_done:
            # Never silently overwrite an existing non-empty sidecar whose metadata disagrees.
            if existing_count > 0:
                mp = meta_files[i]
                if not mp.is_file():
                    raise ValueError(
                        f"Teacher sidecar {sp} exists without metadata file {mp}. "
                        "Use --no-resume or a new output file."
                    )
                saved_meta = json.loads(mp.read_text(encoding="utf-8"))
                if saved_meta != expected_metas[i]:
                    raise ValueError(
                        f"Teacher sidecar metadata mismatch for teacher {i} ({sp}): "
                        f"saved={saved_meta} vs expected={expected_metas[i]}. Use --no-resume or a new output."
                    )
            missing_indices.append(i)
    if not missing_indices:
        return

    # Pre-validate that out_path actually carries teacher_scores_per_model before touching disk.
    with out_path.open("r", encoding="utf-8") as src:
        for line in src:
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            per_model = obj.get("teacher_scores_per_model")
            if not isinstance(per_model, list) or len(per_model) != n_teachers:
                raise ValueError(
                    "Cannot backfill teacher sidecars: existing output lacks teacher_scores_per_model."
                )
            break

    for i in missing_indices:
        sidecar_files[i].parent.mkdir(parents=True, exist_ok=True)
        meta_files[i].write_text(
            json.dumps(expected_metas[i], ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    handles = {i: sidecar_files[i].open("w", encoding="utf-8") for i in missing_indices}
    try:
        with out_path.open("r", encoding="utf-8") as src:
            for line in src:
                s = line.strip()
                if not s:
                    continue
                obj = json.loads(s)
                per_model = obj.get("teacher_scores_per_model")
                if not isinstance(per_model, list) or len(per_model) != n_teachers:
                    raise ValueError(
                        "Cannot backfill teacher sidecars: existing output lacks teacher_scores_per_model."
                    )
                for i, h in handles.items():
                    h.write(json.dumps(per_model[i], allow_nan=False) + "\n")
    finally:
        for h in handles.values():
            h.close()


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
    lm_head_chunk_size: int = DEFAULT_LM_HEAD_CHUNK_SIZE,
    share_prefix_kv: bool = False,
    attn_implementation: str | None = "sdpa",
    teacher_cache_dir: str | Path | None = None,
) -> int:
    """Annotate every record in ``input_path`` with ``teacher_scores`` and write JSONL.

    For multi-teacher ensembles, each teacher writes crash-resilient, flushed scores to its own
    persistent sidecar JSONL (``<cache_dir>/teacher_<i>.jsonl``) before an offline merge pass
    combines them into ``output_path``. If a run is interrupted mid-way through teacher 1,
    completed scores from teacher 0 are preserved and automatically reused on resume.
    """
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cache_dir = Path(teacher_cache_dir) if teacher_cache_dir is not None else None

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
    already_done = _sanitize_and_count_jsonl(out_path) if resume else 0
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
    if target_total == 0:
        if not out_path.exists():
            out_path.touch()
        return 0

    torch.manual_seed(seed)
    device = select_device(device_spec)
    dtype = get_default_dtype(device)

    # Single-teacher direct streaming path (flushed every super-batch).
    if not ensemble:
        with out_path.open("a" if already_done else "w", encoding="utf-8") as out:
            for chunk in _score_pass(
                in_path,
                names[0],
                device,
                dtype,
                already_done=already_done,
                target_total=target_total,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
                device_map=device_map,
                lm_head_chunk_size=lm_head_chunk_size,
                share_prefix_kv=share_prefix_kv,
                attn_implementation=attn_implementation,
            ):
                for record, scores in chunk:
                    updated = {k: v for k, v in record.items() if not k.startswith("teacher_")}
                    updated.update(metadata)
                    updated["teacher_scores"] = scores
                    out.write(json.dumps(updated, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
        return target_total

    # Multi-teacher crash-resilient persistent per-teacher sidecar path + offline merge.
    sidecar_files: list[Path] = []
    meta_files: list[Path] = []
    expected_metas: list[dict[str, Any]] = []
    input_size_bytes = int(in_path.stat().st_size)
    for i, name in enumerate(names):
        sp, mp = _sidecar_paths(out_path, i, cache_dir)
        sidecar_files.append(sp)
        meta_files.append(mp)
        expected_metas.append(
            {
                "teacher_model": name,
                "input_name": in_path.name,
                "input_size_bytes": input_size_bytes,
                "max_seq_len": int(max_seq_len),
                "load_in_4bit": bool(load_in_4bit),
                "load_in_8bit": bool(load_in_8bit),
            }
        )

    if resume and already_done > 0:
        _seed_missing_sidecars_from_existing_output(
            out_path, sidecar_files, meta_files, expected_metas, already_done
        )

    for i, (name, sp, mp, expected_meta) in enumerate(
        zip(names, sidecar_files, meta_files, expected_metas, strict=True)
    ):
        sp.parent.mkdir(parents=True, exist_ok=True)
        teacher_done = 0
        if resume and sp.is_file():
            teacher_done = _sanitize_and_count_jsonl(sp)
            if teacher_done > 0:
                if not mp.is_file():
                    raise ValueError(
                        f"Teacher sidecar {sp} exists without metadata file {mp}. "
                        "Use --no-resume or a new output file."
                    )
                saved_meta = json.loads(mp.read_text(encoding="utf-8"))
                if saved_meta != expected_meta:
                    raise ValueError(
                        f"Teacher sidecar metadata mismatch for teacher {i} ({sp}): "
                        f"saved={saved_meta} vs expected={expected_meta}. Use --no-resume or a new output."
                    )
            else:
                mp.write_text(
                    json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
                )
            if teacher_done < already_done:
                raise ValueError(
                    f"Teacher sidecar {sp} has fewer lines ({teacher_done}) than output ({already_done})."
                )
        else:
            mp.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        if teacher_done >= target_total:
            print(
                f"[teacher] Reusing completed sidecar for {name}: {teacher_done:,}/{target_total:,} ({sp})",
                flush=True,
            )
            continue

        if not mp.is_file():
            mp.write_text(json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

        with sp.open("a" if teacher_done else "w", encoding="utf-8") as sf:
            for chunk in _score_pass(
                in_path,
                name,
                device,
                dtype,
                already_done=teacher_done,
                target_total=target_total,
                batch_size=batch_size,
                max_seq_len=max_seq_len,
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
                device_map=device_map,
                lm_head_chunk_size=lm_head_chunk_size,
                share_prefix_kv=share_prefix_kv,
                attn_implementation=attn_implementation,
            ):
                for _, scores in chunk:
                    sf.write(json.dumps(scores, allow_nan=False) + "\n")
                sf.flush()

    # Offline merge of lines [already_done .. target_total) from all teacher sidecars.
    sidecar_handles = [sp.open("r", encoding="utf-8") for sp in sidecar_files]
    try:
        for h in sidecar_handles:
            skipped = 0
            while skipped < already_done:
                line = h.readline()
                if not line:
                    raise ValueError("Unexpected EOF while seeking teacher sidecar during merge.")
                if line.strip():
                    skipped += 1

        with out_path.open("a" if already_done else "w", encoding="utf-8") as out:
            merged = already_done
            for batch in _iter_jsonl_batches(in_path, 1024, skip_records=already_done):
                batch = batch[: target_total - merged]
                for record in batch:
                    vectors = []
                    for h in sidecar_handles:
                        raw = h.readline()
                        while raw and not raw.strip():
                            raw = h.readline()
                        if not raw:
                            raise ValueError("Teacher sidecar ended prematurely during merge.")
                        vectors.append(json.loads(raw))
                    updated = {k: v for k, v in record.items() if not k.startswith("teacher_")}
                    updated.update(metadata)
                    updated["teacher_scores_per_model"] = vectors
                    updated["teacher_scores"] = combine_teacher_scores(vectors, weights, temps)
                    out.write(json.dumps(updated, ensure_ascii=False, allow_nan=False) + "\n")
                out.flush()
                merged += len(batch)
                if merged >= target_total:
                    break
            if merged != target_total:
                raise ValueError(f"Offline merge wrote {merged} records, expected {target_total}.")
    finally:
        for h in sidecar_handles:
            h.close()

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
        "--lm-head-chunk-size",
        type=int,
        default=DEFAULT_LM_HEAD_CHUNK_SIZE,
        help="Max active tokens projected through lm_head at once (caps VRAM for 152k vocabs).",
    )
    parser.add_argument(
        "--share-prefix-kv",
        action="store_true",
        help="Share prefix KV cache across candidates of the same record (recommended for GQA 14B).",
    )
    parser.add_argument(
        "--attn-implementation",
        default="sdpa",
        help="Attention backend passed to from_pretrained (default: sdpa).",
    )
    parser.add_argument(
        "--teacher-cache-dir",
        default=None,
        help="Optional directory for crash-resilient per-teacher score sidecars.",
    )
    parser.add_argument(
        "--load-in-4bit",
        action="store_true",
        help="Load 7B-14B teacher with bitsandbytes 4-bit NF4 quantization.",
    )
    parser.add_argument(
        "--load-in-8bit",
        action="store_true",
        help="Load 7B-14B teacher with bitsandbytes 8-bit quantization.",
    )
    parser.add_argument(
        "--device-map",
        default=None,
        help="Optional HuggingFace device_map (e.g. 'auto' for large models).",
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
        lm_head_chunk_size=args.lm_head_chunk_size,
        share_prefix_kv=args.share_prefix_kv,
        attn_implementation=args.attn_implementation,
        teacher_cache_dir=args.teacher_cache_dir,
    )
    print(f"Teacher annotation complete: {total:,} records -> {args.output}")


if __name__ == "__main__":
    main()
