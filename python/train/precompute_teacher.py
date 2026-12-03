"""Precompute bidirectional teacher candidate log-likelihoods for Stage 2 distillation."""

from __future__ import annotations

import argparse
import json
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
    pad_id = (
        int(tokenizer.pad_token_id)
        if tokenizer.pad_token_id is not None
        else anchor_id
    )

    flat_seqs: list[list[int]] = []
    flat_prefix_lens: list[int] = []
    cand_counts: list[int] = []

    for rec in records:
        left = str(rec.get("left", ""))
        right = str(rec.get("right", ""))
        candidates = [str(c) for c in rec.get("candidates", [])]
        cand_counts.append(len(candidates))
        if not candidates:
            continue

        left_ids = tokenizer.encode(left, add_special_tokens=False) if left else []
        if not left_ids or left_ids[0] != anchor_id:
            if tokenizer.bos_token_id is not None:
                left_ids = [int(tokenizer.bos_token_id), *left_ids]
            elif not left_ids:
                left_ids = [anchor_id]

        right_ids = tokenizer.encode(right, add_special_tokens=False) if right else []

        for cand in candidates:
            cand_ids = tokenizer.encode(cand, add_special_tokens=False)
            if not cand_ids:
                cand_ids = [anchor_id]
            suffix_ids = cand_ids + right_ids
            if len(suffix_ids) >= max_seq_len:
                suffix_ids = suffix_ids[: max_seq_len - 1]
            budget = max_seq_len - len(suffix_ids)
            pref = left_ids[-budget:] if len(left_ids) > budget else left_ids
            flat_seqs.append(pref + suffix_ids)
            flat_prefix_lens.append(len(pref))

    if not flat_seqs:
        return [[] for _ in records]

    max_len = max(len(s) for s in flat_seqs)
    n_total = len(flat_seqs)

    # Build contiguous tensors on CPU first, then transfer once to GPU.
    input_ids_cpu = torch.full((n_total, max_len), pad_id, dtype=torch.long)
    attention_mask_cpu = torch.zeros((n_total, max_len), dtype=torch.long)
    active_mask_cpu = torch.zeros((n_total, max_len - 1), dtype=torch.bool)

    for idx, (seq, pref_len) in enumerate(zip(flat_seqs, flat_prefix_lens, strict=True)):
        seq_len_i = len(seq)
        input_ids_cpu[idx, :seq_len_i] = torch.tensor(seq, dtype=torch.long)
        attention_mask_cpu[idx, :seq_len_i] = 1
        active_mask_cpu[idx, pref_len - 1 : seq_len_i - 1] = True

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


def precompute_teacher_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    teacher_model_name: str = DEFAULT_TEACHER_MODEL,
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

    total_input = _count_existing_lines(in_path)
    target_total = min(total_input, max_records) if max_records is not None else total_input
    already_done = _count_existing_lines(out_path) if resume else 0
    device = select_device(device_spec)
    dtype = get_default_dtype(device)

    quant_tag = "4bit-nf4" if load_in_4bit else ("8bit" if load_in_8bit else str(dtype))
    print(
        f"[teacher] Loading {teacher_model_name} on {device} ({quant_tag}) | "
        f"resume={already_done:,}/{target_total:,}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
    model, effective_device = _load_teacher_model(
        teacher_model_name,
        device=device,
        dtype=dtype,
        load_in_4bit=load_in_4bit,
        load_in_8bit=load_in_8bit,
        device_map=device_map,
    )

    written = already_done
    newly_done = 0
    t_start = time.monotonic()
    super_batch_size = max(batch_size * 8, batch_size)
    open_mode = "a" if (resume and already_done > 0) else "w"
    with out_path.open(open_mode, encoding="utf-8") as f_out:
        for super_batch in _iter_jsonl_batches(
            in_path, batch_size=super_batch_size, skip_records=already_done
        ):
            if max_records is not None:
                remaining = max_records - written
                if remaining <= 0:
                    break
                super_batch = super_batch[:remaining]

            # Length-sort within super-batch to minimize padding waste, then restore original order.
            indexed = list(enumerate(super_batch))
            indexed.sort(
                key=lambda pair: (
                    len(str(pair[1].get("left", "")))
                    + len(str(pair[1].get("right", "")))
                    + max((len(str(c)) for c in pair[1].get("candidates", [])), default=0)
                )
            )
            scores_by_idx: list[list[float] | None] = [None] * len(super_batch)

            for offset in range(0, len(indexed), batch_size):
                chunk = indexed[offset : offset + batch_size]
                chunk_records = [rec for _, rec in chunk]
                chunk_scores = score_candidates_with_teacher_model(
                    model=model,
                    tokenizer=tokenizer,
                    records=chunk_records,
                    device=effective_device,
                    dtype=dtype,
                    max_seq_len=max_seq_len,
                )
                for (orig_idx, _), t_scores in zip(chunk, chunk_scores, strict=True):
                    scores_by_idx[orig_idx] = t_scores

            for rec, t_scores in zip(super_batch, scores_by_idx, strict=True):
                assert t_scores is not None
                updated = dict(rec)
                updated["teacher_scores"] = t_scores
                updated["teacher_model"] = teacher_model_name
                f_out.write(json.dumps(updated, ensure_ascii=False) + "\n")
                written += 1
                newly_done += 1

            f_out.flush()
            elapsed = max(time.monotonic() - t_start, 1e-6)
            rate = newly_done / elapsed
            eta_min = max(0, target_total - written) / max(rate, 1e-6) / 60.0
            print(
                f"[teacher] {written:,}/{target_total:,} ({written / max(1, target_total) * 100:.1f}%) | "
                f"{rate:.1f} rec/s | ETA {eta_min:.1f} min",
                flush=True,
            )

    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute teacher candidate scores for Stage 2 listwise distillation."
    )
    parser.add_argument("--input", "-i", required=True, help="Input stage2_nbest.jsonl")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL with teacher_scores")
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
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
