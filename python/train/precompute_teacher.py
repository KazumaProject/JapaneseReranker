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
    and applies ``lm_head`` strictly to active target positions to avoid materializing
    ``[N, T, V]`` logits over prefix and padding tokens.
    """
    if not records:
        return []

    anchor_id = _resolve_anchor_id(tokenizer)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else anchor_id

    flat_seqs: list[list[int]] = []
    flat_masks: list[list[bool]] = []
    cand_counts: list[int] = []

    for rec in records:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        cand_counts.append(len(candidates))
        if not candidates:
            continue

        for cand in candidates:
            seq, active = encode_teacher_sequence(tokenizer, left, cand, right, max_seq_len)
            flat_seqs.append(seq)
            flat_masks.append(active)

    if not flat_seqs:
        return [[] for _ in records]

    max_len = max(len(s) for s in flat_seqs)
    n_total = len(flat_seqs)

    # Build contiguous tensors on CPU first, then transfer once to GPU.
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
                active_logits = lm_head(active_hidden)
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
        flat_scores = token_logp.sum(dim=-1).tolist()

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


def score_candidates_lcp_prefix_shared(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    records: Sequence[Mapping[str, Any]],
    *,
    device: torch.device,
    dtype: torch.dtype,
    max_seq_len: int = 192,
    min_shared_prefix: int = 6,
    max_suffix_batch: int = 256,
) -> list[list[float]]:
    """LCP-Exact Prefix-Shared Teacher Scoring (Design Final v3 / R2-H2).

    1. Tokenizes every candidate jointly via ``encode_teacher_sequence`` so cross-boundary merges
       across ``left | candidate`` are 100% preserved.
    2. Clamps shared prefix length to ``min(len(lcp), min_first_active, min_seq_len - 2)`` so
       zero active target tokens fall inside the prefix and every candidate has >= 2 suffix tokens.
    3. Records with ``prefix_len < min_shared_prefix`` bypass KV caching and run batched full forward.
    4. Records with ``prefix_len >= min_shared_prefix`` are grouped by exact ``prefix_len`` (zero
       left-padding!) so prefixes prefill once per group and suffixes decode with explicit
       ``position_ids`` and ``cache_position``.
    """
    if not records:
        return []

    base_model = getattr(model, "model", None)
    lm_head = model.get_output_embeddings()
    if base_model is None or lm_head is None:
        return score_candidates_with_teacher_model(
            model, tokenizer, records, device=device, dtype=dtype, max_seq_len=max_seq_len
        )

    anchor_id = _resolve_anchor_id(tokenizer)
    pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else anchor_id

    n_rec = len(records)
    results: list[list[float]] = [[] for _ in range(n_rec)]
    fallback_indices: list[int] = []
    # prefix_len -> list of (rec_idx, prefix_ids, suffix_seqs, suffix_active_masks)
    by_plen: dict[int, list[tuple[int, list[int], list[list[int]], list[list[bool]]]]] = {}

    for rec_idx, rec in enumerate(records):
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        if not candidates:
            continue
        seqs: list[list[int]] = []
        masks: list[list[bool]] = []
        for cand in candidates:
            seq, active = encode_teacher_sequence(tokenizer, left, cand, right, max_seq_len)
            seqs.append(seq)
            masks.append(active)

        min_seq_len = min(len(s) for s in seqs)
        min_first_active = min(m.index(True) for m in masks)
        # Compute exact longest common prefix across all candidates (V4-M1: non-negative guard)
        lcp_len = 0
        lim = max(0, min(min_seq_len - 2, min_first_active))
        while lcp_len < lim:
            tok0 = seqs[0][lcp_len]
            if all(s[lcp_len] == tok0 for s in seqs[1:]):
                lcp_len += 1
            else:
                break

        if lcp_len < min_shared_prefix or len(candidates) < 2:
            fallback_indices.append(rec_idx)
        else:
            prefix_ids = seqs[0][:lcp_len]
            suf_seqs = [s[lcp_len:] for s in seqs]
            suf_masks = [m[lcp_len:] for m in masks]
            by_plen.setdefault(lcp_len, []).append((rec_idx, prefix_ids, suf_seqs, suf_masks))

    # 1. Fallback path for short/empty prefixes (batched full forward, zero KV overhead)
    if fallback_indices:
        fb_batch_recs = max(1, max_suffix_batch // 16)
        for off in range(0, len(fallback_indices), fb_batch_recs):
            sub_idxs = fallback_indices[off : off + fb_batch_recs]
            sub_scores = score_candidates_with_teacher_model(
                model,
                tokenizer,
                [records[i] for i in sub_idxs],
                device=device,
                dtype=dtype,
                max_seq_len=max_seq_len,
            )
            for idx, sc in zip(sub_idxs, sub_scores, strict=True):
                results[idx] = sc

    # 2. Exact prefix-length groups (zero left-padding, batched prefix prefill + suffix decode)
    for plen, group in by_plen.items():
        # Chunk group so total candidate suffixes per decode <= max_suffix_batch
        cursor = 0
        while cursor < len(group):
            chunk: list[tuple[int, list[int], list[list[int]], list[list[bool]]]] = []
            tot_cands = 0
            while cursor < len(group) and (not chunk or tot_cands + len(group[cursor][2]) <= max_suffix_batch):
                chunk.append(group[cursor])
                tot_cands += len(group[cursor][2])
                cursor += 1

            b_rec = len(chunk)
            pref_ids_cpu = torch.tensor([item[1] for item in chunk], dtype=torch.long)
            pref_ids = pref_ids_cpu.to(device, non_blocking=(device.type == "cuda"))
            pref_attn = torch.ones((b_rec, plen), dtype=torch.long, device=device)
            pref_pos = torch.arange(plen, dtype=torch.long, device=device).unsqueeze(0).expand(b_rec, -1)

            flat_sufs: list[list[int]] = []
            flat_masks: list[list[bool]] = []
            rec_map: list[int] = []
            cand_counts: list[int] = []
            for local_r, (_, _, s_seqs, s_masks) in enumerate(chunk):
                cand_counts.append(len(s_seqs))
                for ss, sm in zip(s_seqs, s_masks, strict=True):
                    flat_sufs.append(ss)
                    flat_masks.append(sm)
                    rec_map.append(local_r)

            n_tot = len(flat_sufs)
            max_suf = max(len(s) for s in flat_sufs)
            suf_ids_cpu = torch.full((n_tot, max_suf), pad_id, dtype=torch.long)
            suf_attn_cpu = torch.zeros((n_tot, max_suf), dtype=torch.long)
            suf_active_cpu = torch.zeros((n_tot, max_suf - 1), dtype=torch.bool)
            for row_i, (ss, sm) in enumerate(zip(flat_sufs, flat_masks, strict=True)):
                sl = len(ss)
                suf_ids_cpu[row_i, :sl] = torch.tensor(ss, dtype=torch.long)
                suf_attn_cpu[row_i, :sl] = 1
                suf_active_cpu[row_i, : sl - 1] = torch.tensor(sm, dtype=torch.bool)

            suf_ids = suf_ids_cpu.to(device, non_blocking=(device.type == "cuda"))
            suf_attn = suf_attn_cpu.to(device, non_blocking=(device.type == "cuda"))
            suf_active = suf_active_cpu.to(device, non_blocking=(device.type == "cuda"))
            rec_map_t = torch.tensor(rec_map, dtype=torch.long, device=device)

            full_attn = torch.cat(
                [torch.ones((n_tot, plen), dtype=torch.long, device=device), suf_attn], dim=1
            )
            suf_pos = torch.arange(plen, plen + max_suf, dtype=torch.long, device=device).unsqueeze(0).expand(n_tot, -1)
            cache_pos = torch.arange(plen, plen + max_suf, dtype=torch.long, device=device)

            with torch.inference_mode():
                with autocast_context(device, dtype):
                    pref_out = base_model(
                        input_ids=pref_ids,
                        attention_mask=pref_attn,
                        position_ids=pref_pos,
                        use_cache=True,
                    )
                    cand_pkv = _select_past_key_values_batch(pref_out.past_key_values, rec_map_t)
                    del pref_out
                    suf_hidden = base_model(
                        input_ids=suf_ids,
                        attention_mask=full_attn,
                        position_ids=suf_pos,
                        past_key_values=cand_pkv,
                        cache_position=cache_pos,
                        use_cache=False,
                    ).last_hidden_state
                    del cand_pkv
                    active_hidden = suf_hidden[:, :-1, :][suf_active]
                    active_logits = lm_head(active_hidden)

                active_targets = suf_ids[:, 1:][suf_active]
                active_nll = F.cross_entropy(active_logits.float(), active_targets, reduction="none")
                tok_logp = torch.zeros((n_tot, max_suf - 1), dtype=torch.float32, device=device)
                tok_logp[suf_active] = -active_nll
                flat_scores = tok_logp.sum(dim=-1).tolist()

            c_cur = 0
            for (rec_idx, _, _, _), cnt in zip(chunk, cand_counts, strict=True):
                results[rec_idx] = [float(x) for x in flat_scores[c_cur : c_cur + cnt]]
                c_cur += cnt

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
