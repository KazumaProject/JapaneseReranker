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
