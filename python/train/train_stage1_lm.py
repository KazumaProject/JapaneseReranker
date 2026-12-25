"""Step 1-A: Causal LM pretraining on raw Japanese text corpora."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedTokenizerBase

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


def _iter_raw_texts(input_paths: Sequence[str | Path]) -> list[str]:
    texts: list[str] = []
    expanded: list[Path] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if path.is_dir():
            shards = sorted(
                p
                for p in path.iterdir()
                if p.is_file() and p.suffix.lower() in (".txt", ".jsonl", ".parquet")
            )
            if not shards:
                raise FileNotFoundError(f"No .txt/.jsonl/.parquet files found in directory: {path}")
            expanded.extend(shards)
        else:
            if not path.is_file():
                raise FileNotFoundError(f"Training corpus file not found: {path}")
            expanded.append(path)

    for path in expanded:
        suffix = path.suffix.lower()
        if suffix == ".parquet":
            import pyarrow.parquet as pq

            table = pq.read_table(path)
            col_name = "text" if "text" in table.column_names else (
                "sentence" if "sentence" in table.column_names else None
            )
            if col_name is None:
                raise ValueError(f"Parquet corpus {path} missing 'text'/'sentence' column: {table.column_names}")
            for val in table.column(col_name).to_pylist():
                if isinstance(val, str) and val.strip():
                    texts.append(val.strip())
        elif suffix == ".jsonl":
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if not stripped:
                        continue
                    rec = json.loads(stripped)
                    if isinstance(rec, Mapping):
                        val = rec.get("text") or rec.get("sentence")
                        if isinstance(val, str) and val.strip():
                            texts.append(val.strip())
        else:
            with path.open("r", encoding="utf-8") as f:
                for line in f:
                    stripped = line.strip()
                    if stripped:
                        texts.append(stripped)
    return texts


class PackedCausalLMDataset(Dataset[dict[str, torch.Tensor]]):
    """Packs raw documents separated by EOS into fixed-length ``seq_len`` token blocks."""

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        seq_len: int = 512,
    ) -> None:
        if seq_len < 2:
            raise ValueError(f"seq_len must be >= 2, got {seq_len}.")
        if not texts:
            raise ValueError("Cannot build PackedCausalLMDataset from empty texts.")

        self.seq_len = seq_len
        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

        stream: list[int] = []
        batch_chunk = 8192
        for i in range(0, len(texts), batch_chunk):
            chunk_texts = list(texts[i : i + batch_chunk])
            encoded = tokenizer(chunk_texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                if not ids:
                    continue
                stream.extend(ids)
                if eos_id is not None:
                    stream.append(int(eos_id))

        if len(stream) < 2:
            raise ValueError("Tokenized corpus is too short to form a Causal LM sequence.")

        self._blocks: list[tuple[list[int], list[int], list[int]]] = []
        num_full_blocks = len(stream) // seq_len
        for idx in range(num_full_blocks):
            chunk = stream[idx * seq_len : (idx + 1) * seq_len]
            self._blocks.append((chunk, [1] * seq_len, list(chunk)))

        # Handle small corpora shorter than a single seq_len by padding the remainder.
        if not self._blocks:
            pad_len = seq_len - len(stream)
            input_ids = stream + [int(pad_id)] * pad_len
            attention_mask = [1] * len(stream) + [0] * pad_len
            labels = list(stream) + [-100] * pad_len
            self._blocks.append((input_ids, attention_mask, labels))

    def __len__(self) -> int:
        return len(self._blocks)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        input_ids, attention_mask, labels = self._blocks[index]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@dataclass(frozen=True)
class Stage1LMConfig:
    """Configuration for Step 1-A Causal LM pretraining."""

    input_paths: tuple[Path, ...]
    tokenizer_dir: Path
    output_dir: Path
    model_config_path: Path = DEFAULT_MODEL_CONFIG_PATH
    seq_len: int = 512
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_lr: float = 1e-3
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    warmup_steps: int = 100
    max_steps: int | None = None
    epochs: int = 1
    max_grad_norm: float = 1.0
    save_every_steps: int = 0
    log_every_steps: int = 10
    resume_from_checkpoint: Path | None = None
    device: str | None = None
    seed: int = 42
    model_overrides: Mapping[str, Any] | None = None
    teacher_model_path: Path | None = None
    kd_alpha: float = 0.5
    kd_temp: float = 1.5
    embed_lr_scale: float = 1.0


def compute_stage1_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute token-level Causal LM CE + KL distillation loss in float32."""
    if kd_temp <= 0.0:
        raise ValueError(f"kd_temp must be > 0, got {kd_temp}.")
    shift_s = student_logits[:, :-1, :].float()
    shift_t = teacher_logits[:, :-1, :].float()
    shift_y = labels[:, 1:]
    valid = shift_y != -100
    s_valid = shift_s[valid]
    t_valid = shift_t[valid]
    y_valid = shift_y[valid]
    if s_valid.numel() == 0:
        zero = student_logits.sum() * 0.0
        return zero, zero, zero

    ce_loss = F.cross_entropy(s_valid, y_valid)
    s_logp = F.log_softmax(s_valid / kd_temp, dim=-1)
    t_prob = F.softmax(t_valid / kd_temp, dim=-1)
    kd_loss = F.kl_div(s_logp, t_prob, reduction="batchmean") * (kd_temp * kd_temp)
    total = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss
    return total, ce_loss, kd_loss


def train_stage1_lm(config: Stage1LMConfig) -> Stage1TrainResult:
    """Run Step 1-A Causal LM pretraining and save the final HF checkpoint."""
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    set_seed(config.seed)
    device = select_device(config.device)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)

    tokenizer = load_tokenizer(config.tokenizer_dir)
    texts = _iter_raw_texts(config.input_paths)
    dataset = PackedCausalLMDataset(texts=texts, tokenizer=tokenizer, seq_len=config.seq_len)

    init_source: Path = (
        config.resume_from_checkpoint
        if config.resume_from_checkpoint is not None
        else config.model_config_path
    )
    model = load_or_init_model(
        init_source,
        tokenizer=tokenizer,
        overrides=config.model_overrides if config.resume_from_checkpoint is None else None,
    )
    # Keep trainable master weights in FP32 so small AdamW updates (~1e-5)
    # do not underflow when resuming from BF16 checkpoints; forward/backward run in autocast.
    model.to(device=device, dtype=torch.float32)
    model.train()
    num_params = count_parameters(model)

    teacher_model: torch.nn.Module | None = None
    if config.teacher_model_path is not None and config.kd_alpha > 0.0:
        teacher_model = load_or_init_model(config.teacher_model_path, tokenizer=tokenizer)
        if dtype in (torch.float16, torch.bfloat16):
            teacher_model.to(device=device, dtype=dtype)
        else:
            teacher_model.to(device)
        teacher_model.eval()
        for param in teacher_model.parameters():
            param.requires_grad_(False)
        if int(teacher_model.config.vocab_size) != int(model.config.vocab_size):
            raise ValueError(
                f"Teacher vocab_size ({teacher_model.config.vocab_size}) must match "
                f"student vocab_size ({model.config.vocab_size}) for Stage 1 token-level KD."
            )
        print(
            f"[stage1_lm] Online Token-Level KD enabled: teacher={config.teacher_model_path} "
            f"({count_parameters(teacher_model):,} params) | alpha={config.kd_alpha} | T={config.kd_temp}",
            flush=True,
        )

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
        embed_lr_scale=config.embed_lr_scale,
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
        generator=generator,
    )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0
    t_train_start = time.monotonic()
    start_step = global_step
    print(
        f"[stage1_lm] Start training on {device} ({dtype}) | blocks={len(dataset):,} | "
        f"total_steps={total_steps:,} | resume_step={global_step:,}",
        flush=True,
    )

    while global_step < total_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            if teacher_model is not None:
                with torch.no_grad(), autocast_context(device, dtype):
                    t_logits = teacher_model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).logits
                with autocast_context(device, dtype):
                    s_logits = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).logits
                    loss, _, _ = compute_stage1_kd_loss(
                        s_logits,
                        t_logits,
                        labels,
                        kd_alpha=config.kd_alpha,
                        kd_temp=config.kd_temp,
                    )
            else:
                with autocast_context(device, dtype):
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    loss = outputs.loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss encountered at step {global_step}: {loss}")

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
                        f"[stage1_lm] step={global_step:,}/{total_steps:,} "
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
    parser = argparse.ArgumentParser(description="Step 1-A: Causal LM pretraining.")
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Input raw text (.txt) or JSONL (.jsonl) corpus file(s).",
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
        "--model-config",
        default=str(DEFAULT_MODEL_CONFIG_PATH),
        help="Path to Llama model config JSON (default: configs/model_35m.json).",
    )
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--max-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--save-every-steps", type=int, default=0)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument(
        "--teacher-model",
        default=None,
        help="Optional same-vocab teacher checkpoint for online token-level KL distillation.",
    )
    parser.add_argument("--kd-alpha", type=float, default=0.5)
    parser.add_argument("--kd-temp", type=float, default=1.5)
    parser.add_argument("--embed-lr-scale", type=float, default=1.0)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = Stage1LMConfig(
        input_paths=tuple(Path(p) for p in args.input),
        tokenizer_dir=Path(args.tokenizer_dir),
        output_dir=Path(args.output_dir),
        model_config_path=Path(args.model_config),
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
        teacher_model_path=Path(args.teacher_model) if args.teacher_model else None,
        kd_alpha=args.kd_alpha,
        kd_temp=args.kd_temp,
        embed_lr_scale=args.embed_lr_scale,
        device=args.device,
        seed=args.seed,
    )
    result = train_stage1_lm(cfg)
    print(
        f"Stage 1-A LM complete on {result.device}: steps={result.global_step}, "
        f"params={result.num_parameters:,}, loss {result.initial_loss:.4f} -> {result.final_loss:.4f} "
        f"-> {result.output_dir}"
    )


if __name__ == "__main__":
    main()
