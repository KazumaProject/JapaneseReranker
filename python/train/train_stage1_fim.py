"""Step 1-B: FIM continual pretraining with -100 masking on <MID> and all preceding tokens."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

from python.data.generate_fim import format_fim_prefix
from python.tokenizer.train_tokenizer import load_tokenizer
from python.train.modeling import (
    DEFAULT_MODEL_CONFIG_PATH,
    Stage1TrainResult,
    autocast_context,
    build_cosine_scheduler,
    count_parameters,
    create_optimizer,
    load_or_init_model,
    load_training_state,
    save_hf_checkpoint,
    set_seed,
)
from python.utils.device import get_default_dtype, select_device

IGNORE_INDEX = -100
MID_TOKEN = "<MID>"
END_TOKEN = "<END>"


def load_fim_records(input_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load Stage 1 FIM records from one or more JSONL files."""
    records: list[dict[str, Any]] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"FIM JSONL file not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            for line_no, raw_line in enumerate(f, start=1):
                line = raw_line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                if not isinstance(rec, dict):
                    raise TypeError(f"Expected JSON object at {path}:{line_no}")
                records.append(rec)
    return records


def _resolve_mid_token_id(tokenizer: PreTrainedTokenizerBase) -> int:
    mid_id = tokenizer.convert_tokens_to_ids(MID_TOKEN)
    if mid_id is None or mid_id == tokenizer.unk_token_id:
        raise ValueError(f"Tokenizer does not define special token {MID_TOKEN!r}.")
    return int(mid_id)


def _split_fim_record_to_prefix_suffix(record: Mapping[str, Any]) -> tuple[str, str]:
    if all(k in record for k in ("left", "right", "reading", "target")):
        prefix = format_fim_prefix(
            str(record["left"]),
            str(record["right"]),
            str(record["reading"]),
        )
        suffix = f"{record['target']}{END_TOKEN}"
        return prefix, suffix

    text = record.get("text")
    if isinstance(text, str) and MID_TOKEN in text:
        mid_pos = text.index(MID_TOKEN) + len(MID_TOKEN)
        return text[:mid_pos], text[mid_pos:]

    raise ValueError(
        "FIM record must contain either ('left', 'right', 'reading', 'target') "
        f"or 'text' containing {MID_TOKEN!r}."
    )


class FimDataset(Dataset[dict[str, list[int]]]):
    """Lazy-tokenizing FIM dataset preserving ``<MID>{target}<END>`` within ``seq_len``."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        seq_len: int = 192,
    ) -> None:
        if seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {seq_len}.")

        self.seq_len = seq_len
        self.mid_token_id = _resolve_mid_token_id(tokenizer)
        pre_id = tokenizer.convert_tokens_to_ids("<PRE>")
        self._pre_token_id = int(pre_id) if pre_id is not None else None
        self._tokenizer = tokenizer

        self._pairs: list[tuple[str, str]] = []
        for rec in records:
            prefix_text, suffix_text = _split_fim_record_to_prefix_suffix(rec)
            if suffix_text and MID_TOKEN in prefix_text:
                self._pairs.append((prefix_text, suffix_text))

        if not self._pairs:
            raise ValueError("No valid FIM examples remained after filtering.")

    def __len__(self) -> int:
        return len(self._pairs)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        prefix_text, suffix_text = self._pairs[index]
        prefix_ids = self._tokenizer.encode(prefix_text, add_special_tokens=False)
        suffix_ids = self._tokenizer.encode(suffix_text, add_special_tokens=False)

        if len(suffix_ids) > self.seq_len - 2:
            suffix_ids = suffix_ids[: self.seq_len - 3] + suffix_ids[-1:]

        if len(prefix_ids) + len(suffix_ids) > self.seq_len:
            budget_for_prefix = self.seq_len - len(suffix_ids)
            if self._pre_token_id is not None and prefix_ids and prefix_ids[0] == self._pre_token_id:
                prefix_ids = [self._pre_token_id, *prefix_ids[-(budget_for_prefix - 1) :]]
            else:
                prefix_ids = prefix_ids[-budget_for_prefix:]

        return {"input_ids": prefix_ids + suffix_ids}


class FimDataCollator:
    """Pad FIM sequences and mask ``<MID>`` and all preceding tokens (plus padding) with ``-100``."""

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        seq_len: int = 192,
    ) -> None:
        self.seq_len = seq_len
        self.mid_token_id = _resolve_mid_token_id(tokenizer)
        self.pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def __call__(self, features: Sequence[Mapping[str, Sequence[int]]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("Cannot collate an empty batch.")

        sequences = [list(f["input_ids"])[: self.seq_len] for f in features]
        max_len = max(len(seq) for seq in sequences)

        batch_input_ids: list[list[int]] = []
        batch_attention_mask: list[list[int]] = []
        batch_labels: list[list[int]] = []

        for seq in sequences:
            try:
                mid_idx = seq.index(self.mid_token_id)
            except ValueError as exc:
                raise ValueError(
                    f"FIM sequence is missing {MID_TOKEN!r} (id={self.mid_token_id})."
                ) from exc

            if mid_idx >= len(seq) - 1:
                raise ValueError("FIM sequence has no target tokens after <MID>.")

            pad_len = max_len - len(seq)
            input_ids = seq + [self.pad_token_id] * pad_len
            attention_mask = [1] * len(seq) + [0] * pad_len

            # Mask everything up to and including <MID> so causal shift computes loss ONLY on
            # {target}<END> tokens predicted from <MID> onward.
            labels = [IGNORE_INDEX] * (mid_idx + 1) + seq[mid_idx + 1 :] + [IGNORE_INDEX] * pad_len

            batch_input_ids.append(input_ids)
            batch_attention_mask.append(attention_mask)
            batch_labels.append(labels)

        return {
            "input_ids": torch.tensor(batch_input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_attention_mask, dtype=torch.long),
            "labels": torch.tensor(batch_labels, dtype=torch.long),
        }


@dataclass(frozen=True)
class Stage1FimConfig:
    """Configuration for Step 1-B FIM continual pretraining."""

    input_paths: tuple[Path, ...]
    tokenizer_dir: Path
    output_dir: Path
    model_path_or_config: Path = DEFAULT_MODEL_CONFIG_PATH
    seq_len: int = 192
    batch_size: int = 16
    gradient_accumulation_steps: int = 1
    max_lr: float = 3e-4
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    warmup_steps: int = 50
    max_steps: int | None = None
    epochs: int = 1
    max_grad_norm: float = 1.0
    save_every_steps: int = 0
    resume_from_checkpoint: Path | None = None
    device: str | None = None
    seed: int = 42
    model_overrides: Mapping[str, Any] | None = None


def train_stage1_fim(config: Stage1FimConfig) -> Stage1TrainResult:
    """Run Step 1-B FIM continual pretraining and save the HF checkpoint."""
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    set_seed(config.seed)
    device = select_device(config.device)
    dtype = get_default_dtype(device)

    tokenizer = load_tokenizer(config.tokenizer_dir)
    records = load_fim_records(config.input_paths)
    dataset = FimDataset(records=records, tokenizer=tokenizer, seq_len=config.seq_len)
    collator = FimDataCollator(tokenizer=tokenizer, seq_len=config.seq_len)

    init_source = (
        config.resume_from_checkpoint
        if config.resume_from_checkpoint is not None
        else config.model_path_or_config
    )
    model = load_or_init_model(
        init_source,
        tokenizer=tokenizer,
        overrides=config.model_overrides if config.resume_from_checkpoint is None else None,
    )
    model.to(device)
    model.train()
    num_params = count_parameters(model)

    steps_per_epoch = max(
        1,
        (len(dataset) + config.batch_size - 1) // config.batch_size
        // config.gradient_accumulation_steps,
    )
    total_steps = (
        config.max_steps if config.max_steps is not None else max(1, steps_per_epoch * config.epochs)
    )
    warmup_steps = min(config.warmup_steps, max(0, total_steps // 2))

    optimizer = create_optimizer(
        model,
        lr=config.max_lr,
        weight_decay=config.weight_decay,
    )
    scheduler = build_cosine_scheduler(
        optimizer,
        warmup_steps=warmup_steps,
        total_steps=total_steps,
        min_lr_ratio=config.min_lr_ratio,
    )

    global_step = 0
    loss_history: list[float] = []
    if config.resume_from_checkpoint is not None:
        restored = load_training_state(
            config.resume_from_checkpoint,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        global_step = restored["global_step"]
        loss_history = restored["loss_history"]

    use_grad_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    generator = torch.Generator()
    generator.manual_seed(config.seed)
    dataloader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        collate_fn=collator,
        generator=generator,
    )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0
    t_train_start = time.monotonic()
    start_step = global_step
    print(
        f"[stage1_fim] Start training on {device} ({dtype}) | samples={len(dataset):,} | "
        f"total_steps={total_steps:,} | resume_step={global_step:,}",
        flush=True,
    )

    while global_step < total_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast_context(device, dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite FIM loss encountered at step {global_step}: {loss}")

            scaled_loss = loss / config.gradient_accumulation_steps
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_loss += float(loss.detach().item())
            micro_step += 1

            if micro_step % config.gradient_accumulation_steps == 0:
                if use_grad_scaler:
                    scaler.unscale_(optimizer)
                if config.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)

                if use_grad_scaler:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss / config.gradient_accumulation_steps
                loss_history.append(step_loss)
                accum_loss = 0.0

                if global_step == start_step + 1 or global_step % 100 == 0 or global_step == total_steps:
                    elapsed = max(time.monotonic() - t_train_start, 1e-6)
                    done_now = global_step - start_step
                    sps = done_now / elapsed
                    eta_min = max(0, total_steps - global_step) / max(sps, 1e-6) / 60.0
                    cur_lr = scheduler.get_last_lr()[0]
                    print(
                        f"[stage1_fim] step={global_step:,}/{total_steps:,} "
                        f"({global_step / max(1, total_steps) * 100:.1f}%) | "
                        f"loss={step_loss:.4f} | lr={cur_lr:.2e} | "
                        f"{sps:.2f} step/s | ETA {eta_min:.1f} min",
                        flush=True,
                    )

                if config.save_every_steps > 0 and global_step % config.save_every_steps == 0:
                    ckpt_dir = config.output_dir / f"checkpoint-{global_step}"
                    save_hf_checkpoint(
                        model=model,
                        tokenizer=tokenizer,
                        output_dir=ckpt_dir,
                        source_tokenizer_dir=config.tokenizer_dir,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        loss_history=loss_history,
                    )

                if global_step >= total_steps:
                    break

    save_hf_checkpoint(
        model=model,
        tokenizer=tokenizer,
        output_dir=config.output_dir,
        source_tokenizer_dir=config.tokenizer_dir,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=global_step,
        loss_history=loss_history,
    )

    return Stage1TrainResult(
        global_step=global_step,
        loss_history=loss_history,
        initial_loss=loss_history[0] if loss_history else float("nan"),
        final_loss=loss_history[-1] if loss_history else float("nan"),
        output_dir=config.output_dir,
        device=str(device),
        num_parameters=num_params,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Step 1-B: FIM continual pretraining.")
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Input Stage 1 FIM JSONL file(s).",
    )
    parser.add_argument(
        "--tokenizer-dir",
        required=True,
        help="Directory containing the trained HF tokenizer.",
    )
    parser.add_argument(
        "--output-dir",
        "-o",
        required=True,
        help="Output directory for HF model checkpoint.",
    )
    parser.add_argument(
        "--model-path",
        default=str(DEFAULT_MODEL_CONFIG_PATH),
        help="Step 1-A HF checkpoint directory OR Llama config JSON path.",
    )
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = Stage1FimConfig(
        input_paths=tuple(Path(p) for p in args.input),
        tokenizer_dir=Path(args.tokenizer_dir),
        output_dir=Path(args.output_dir),
        model_path_or_config=Path(args.model_path),
        seq_len=args.seq_len,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_lr=args.max_lr,
        weight_decay=args.weight_decay,
        warmup_steps=args.warmup_steps,
        max_steps=args.max_steps,
        epochs=args.epochs,
        max_grad_norm=args.max_grad_norm,
        save_every_steps=args.save_every_steps,
        resume_from_checkpoint=(
            Path(args.resume_from_checkpoint) if args.resume_from_checkpoint else None
        ),
        device=args.device,
        seed=args.seed,
    )
    result = train_stage1_fim(cfg)
    print(
        f"Stage 1-B FIM complete on {result.device}: steps={result.global_step}, "
        f"params={result.num_parameters:,}, loss {result.initial_loss:.4f} -> {result.final_loss:.4f} "
        f"-> {result.output_dir}"
    )


if __name__ == "__main__":
    main()
