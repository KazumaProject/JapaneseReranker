"""Precompute bidirectional teacher candidate log-likelihoods for Stage 2 distillation."""

from __future__ import annotations

import argparse
import json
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
    so both left-context plausibility and right-context grammatical/semantic continuity
    contribute to each candidate's teacher score.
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
    input_ids = torch.full((n_total, max_len), pad_id, dtype=torch.long, device=device)
    attention_mask = torch.zeros((n_total, max_len), dtype=torch.long, device=device)
    score_mask = torch.zeros((n_total, max_len - 1), dtype=torch.float32, device=device)

    for idx, (seq, pref_len) in enumerate(zip(flat_seqs, flat_prefix_lens, strict=True)):
        seq_len_i = len(seq)
        input_ids[idx, :seq_len_i] = torch.tensor(seq, dtype=torch.long, device=device)
        attention_mask[idx, :seq_len_i] = 1
        score_mask[idx, pref_len - 1 : seq_len_i - 1] = 1.0

    with torch.no_grad():
        with autocast_context(device, dtype):
            logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                use_cache=False,
            ).logits

        shift_logits = logits[:, :-1, :].float()
        shift_targets = input_ids[:, 1:]
        vocab_size = shift_logits.size(-1)
        token_nll = F.cross_entropy(
            shift_logits.reshape(-1, vocab_size),
            shift_targets.reshape(-1),
            reduction="none",
        ).view_as(shift_targets)
        flat_scores = ((-token_nll) * score_mask).sum(dim=-1).tolist()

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


def precompute_teacher_jsonl(
    input_path: str | Path,
    output_path: str | Path,
    *,
    teacher_model_name: str = DEFAULT_TEACHER_MODEL,
    batch_size: int = 16,
    max_seq_len: int = 192,
    device_spec: str | None = None,
    resume: bool = True,
    max_records: int | None = None,
) -> int:
    """Annotate every record in ``input_path`` with ``teacher_scores`` and write JSONL."""
    in_path = Path(input_path)
    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    already_done = _count_existing_lines(out_path) if resume else 0
    device = select_device(device_spec)
    dtype = get_default_dtype(device)

    tokenizer = AutoTokenizer.from_pretrained(teacher_model_name)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model_name,
        torch_dtype=dtype,
    ).to(device)
    model.eval()

    written = already_done
    open_mode = "a" if (resume and already_done > 0) else "w"
    with out_path.open(open_mode, encoding="utf-8") as f_out:
        for batch in _iter_jsonl_batches(in_path, batch_size=batch_size, skip_records=already_done):
            if max_records is not None:
                remaining = max_records - written
                if remaining <= 0:
                    break
                batch = batch[:remaining]

            scores_list = score_candidates_with_teacher_model(
                model=model,
                tokenizer=tokenizer,
                records=batch,
                device=device,
                dtype=dtype,
                max_seq_len=max_seq_len,
            )
            for rec, t_scores in zip(batch, scores_list, strict=True):
                updated = dict(rec)
                updated["teacher_scores"] = t_scores
                f_out.write(json.dumps(updated, ensure_ascii=False) + "\n")
                written += 1

            if written % (batch_size * 50) == 0:
                f_out.flush()
                print(f"[teacher] processed {written:,} records -> {out_path}", flush=True)

    return written


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute teacher candidate scores for Stage 2 listwise distillation."
    )
    parser.add_argument("--input", "-i", required=True, help="Input stage2_nbest.jsonl")
    parser.add_argument("--output", "-o", required=True, help="Output JSONL with teacher_scores")
    parser.add_argument("--teacher-model", default=DEFAULT_TEACHER_MODEL)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=192)
    parser.add_argument("--device", default=None)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--max-records", type=int, default=None)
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
    )
    print(f"Teacher annotation complete: {total:,} records -> {args.output}")


if __name__ == "__main__":
    main()
