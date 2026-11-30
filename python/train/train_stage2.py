"""Stage 2: Listwise fine-tuning (length-normalized log-likelihood CE + positive LM loss)."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaForCausalLM, PreTrainedTokenizerBase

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

DEFAULT_STAGE2_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "train_stage2.yaml"
MID_TOKEN = "<MID>"
PRE_TOKEN = "<PRE>"
END_TOKEN = "<END>"
PAD_SCORE_MASK = -1e9


@dataclass(frozen=True)
class Stage2TrainResult(Stage1TrainResult):
    """Summary returned by Stage 2 Listwise training."""

    listwise_loss_history: list[float] = ()  # type: ignore[assignment]
    lm_loss_history: list[float] = ()  # type: ignore[assignment]


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for Stage 2 Listwise fine-tuning."""

    input_paths: tuple[Path, ...]
    tokenizer_dir: Path
    output_dir: Path
    model_path_or_config: Path = DEFAULT_MODEL_CONFIG_PATH
    seq_len: int = 192
    max_candidates: int = 10
    length_penalty_alpha: float = 0.7
    temperature_tau: float = 1.0
    lm_loss_lambda: float = 0.1
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_lr: float = 5e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    warmup_steps: int = 50
    max_steps: int | None = None
    epochs: int = 2
    max_grad_norm: float = 1.0
    save_every_steps: int = 0
    resume_from_checkpoint: Path | None = None
    device: str | None = None
    seed: int = 42
    model_overrides: Mapping[str, Any] | None = None

    @classmethod
    def from_yaml(
        cls,
        yaml_path: str | Path,
        *,
        input_paths: Sequence[str | Path],
        tokenizer_dir: str | Path,
        output_dir: str | Path,
        model_path_or_config: str | Path = DEFAULT_MODEL_CONFIG_PATH,
    ) -> Stage2Config:
        raw = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
        max_steps_val = raw.get("max_steps")
        return cls(
            input_paths=tuple(Path(p) for p in input_paths),
            tokenizer_dir=Path(tokenizer_dir),
            output_dir=Path(output_dir),
            model_path_or_config=Path(model_path_or_config),
            seq_len=int(raw.get("seq_len", cls.seq_len)),
            max_candidates=int(raw.get("max_candidates", cls.max_candidates)),
            length_penalty_alpha=float(raw.get("length_penalty_alpha", cls.length_penalty_alpha)),
            temperature_tau=float(raw.get("temperature_tau", cls.temperature_tau)),
            lm_loss_lambda=float(raw.get("lm_loss_lambda", cls.lm_loss_lambda)),
            batch_size=int(raw.get("batch_size", cls.batch_size)),
            gradient_accumulation_steps=int(
                raw.get("gradient_accumulation_steps", cls.gradient_accumulation_steps)
            ),
            max_lr=float(raw.get("max_lr", cls.max_lr)),
            min_lr_ratio=float(raw.get("min_lr_ratio", cls.min_lr_ratio)),
            weight_decay=float(raw.get("weight_decay", cls.weight_decay)),
            warmup_steps=int(raw.get("warmup_steps", cls.warmup_steps)),
            max_steps=int(max_steps_val) if max_steps_val is not None else None,
            epochs=int(raw.get("epochs", cls.epochs)),
            max_grad_norm=float(raw.get("max_grad_norm", cls.max_grad_norm)),
            save_every_steps=int(raw.get("save_every_steps", cls.save_every_steps)),
            seed=int(raw.get("seed", cls.seed)),
        )


def load_stage2_records(input_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load Stage 2 N-best JSONL records (``{left, right, reading, candidates, label}``)."""
    records: list[dict[str, Any]] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(f"Stage 2 JSONL file not found: {path}")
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


def _truncate_prefix_for_candidate(
    prefix_ids: list[int],
    cand_len: int,
    seq_len: int,
    pre_id: int | None,
) -> list[int]:
    if len(prefix_ids) + cand_len <= seq_len:
        return prefix_ids
    budget = seq_len - cand_len
    if budget < 2:
        raise ValueError(
            f"Candidate token length {cand_len} leaves insufficient room within seq_len={seq_len}."
        )
    if pre_id is not None and prefix_ids and prefix_ids[0] == pre_id:
        return [int(pre_id), *prefix_ids[-(budget - 1) :]]
    return prefix_ids[-budget:]


class Stage2ListwiseDataset(Dataset[dict[str, Any]]):
    """Lazy-tokenizing Stage 2 dataset storing compact candidate records and gold index."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        *,
        seq_len: int = 192,
        max_candidates: int = 10,
    ) -> None:
        if seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {seq_len}.")
        if max_candidates < 2:
            raise ValueError(f"max_candidates must be >= 2, got {max_candidates}.")

        mid_id = tokenizer.convert_tokens_to_ids(MID_TOKEN)
        if mid_id is None or mid_id == tokenizer.unk_token_id:
            raise ValueError(f"Tokenizer is missing special token {MID_TOKEN!r}.")
        pre_id = tokenizer.convert_tokens_to_ids(PRE_TOKEN)

        self._tokenizer = tokenizer
        self._seq_len = seq_len
        self._mid_id = int(mid_id)
        self._pre_id = int(pre_id) if pre_id is not None else None

        self._records: list[tuple[str, str, str, tuple[str, ...], int]] = []
        for rec in records:
            candidates = [str(c) for c in rec.get("candidates", []) if str(c)]
            label = int(rec.get("label", -1))
            if not candidates or not (0 <= label < len(candidates)):
                continue

            # Ensure gold candidate is preserved if slicing to max_candidates.
            if len(candidates) > max_candidates:
                if label >= max_candidates:
                    continue
                candidates = candidates[:max_candidates]
            if len(candidates) < 2:
                continue

            self._records.append(
                (
                    str(rec.get("left", "")),
                    str(rec.get("right", "")),
                    str(rec.get("reading", "")),
                    tuple(candidates),
                    label,
                )
            )

        if not self._records:
            raise ValueError("No valid Stage 2 N-best examples remained after filtering.")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        left, right, reading, candidates, label = self._records[index]
        prefix_text = format_fim_prefix(left, right, reading)
        prefix_ids = self._tokenizer.encode(prefix_text, add_special_tokens=False)

        cand_sequences: list[list[int]] = []
        cand_prefix_lens: list[int] = []
        max_suffix_len = self._seq_len - 2
        for cand in candidates:
            suffix_ids = self._tokenizer.encode(f"{cand}{END_TOKEN}", add_special_tokens=False)
            if len(suffix_ids) > max_suffix_len:
                suffix_ids = suffix_ids[: max_suffix_len - 1] + suffix_ids[-1:]
            trimmed_prefix = _truncate_prefix_for_candidate(
                prefix_ids,
                cand_len=len(suffix_ids),
                seq_len=self._seq_len,
                pre_id=self._pre_id,
            )
            cand_sequences.append(trimmed_prefix + suffix_ids)
            cand_prefix_lens.append(len(trimmed_prefix))

        return {
            "sequences": cand_sequences,
            "prefix_lens": cand_prefix_lens,
            "label": label,
        }


class Stage2ListwiseCollator:
    """Flattens variable-candidate examples into one padded batch + candidate mapping indices."""

    def __init__(self, tokenizer: PreTrainedTokenizerBase, seq_len: int = 192) -> None:
        self.seq_len = seq_len
        self.pad_token_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)

    def __call__(self, features: Sequence[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        if not features:
            raise ValueError("Cannot collate an empty Stage 2 batch.")

        flat_seqs: list[list[int]] = []
        flat_prefix_lens: list[int] = []
        sample_indices: list[int] = []
        cand_indices: list[int] = []
        labels: list[int] = []
        num_candidates: list[int] = []

        for sample_idx, feat in enumerate(features):
            seqs: list[list[int]] = feat["sequences"]
            pref_lens: list[int] = feat["prefix_lens"]
            labels.append(int(feat["label"]))
            num_candidates.append(len(seqs))
            for cand_idx, (seq, pref_len) in enumerate(zip(seqs, pref_lens, strict=True)):
                flat_seqs.append(seq[: self.seq_len])
                flat_prefix_lens.append(pref_len)
                sample_indices.append(sample_idx)
                cand_indices.append(cand_idx)

        max_len = max(len(s) for s in flat_seqs)
        n_total = len(flat_seqs)

        input_ids = torch.full((n_total, max_len), self.pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((n_total, max_len), dtype=torch.long)
        # Candidate mask over shifted positions [0 .. max_len - 2], where position t predicts seq[t+1].
        cand_mask = torch.zeros((n_total, max_len - 1), dtype=torch.float32)

        for row_idx, (seq, pref_len) in enumerate(zip(flat_seqs, flat_prefix_lens, strict=True)):
            seq_len_i = len(seq)
            input_ids[row_idx, :seq_len_i] = torch.tensor(seq, dtype=torch.long)
            attention_mask[row_idx, :seq_len_i] = 1
            # Shifted index (pref_len - 1) predicts seq[pref_len] (first token after <MID>),
            # up to shifted index (seq_len_i - 2) which predicts seq[seq_len_i - 1] (<END>).
            cand_start = pref_len - 1
            cand_end = seq_len_i - 1
            if cand_end <= cand_start:
                raise ValueError("Candidate suffix must contain at least one token.")
            cand_mask[row_idx, cand_start:cand_end] = 1.0

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cand_mask": cand_mask,
            "sample_indices": torch.tensor(sample_indices, dtype=torch.long),
            "cand_indices": torch.tensor(cand_indices, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "num_candidates": torch.tensor(num_candidates, dtype=torch.long),
        }


def compute_stage2_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    cand_mask: torch.Tensor,
    sample_indices: torch.Tensor,
    cand_indices: torch.Tensor,
    labels: torch.Tensor,
    *,
    alpha: float = 0.7,
    tau: float = 1.0,
    lm_lambda: float = 0.1,
    pad_mask_value: float = PAD_SCORE_MASK,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Stage 2 Listwise CE + auxiliary positive-candidate LM loss.

    Args:
        logits: Model logits ``[N_total, T, V]`` across flattened candidates.
        input_ids: Token IDs ``[N_total, T]``.
        cand_mask: Binary float mask ``[N_total, T - 1]`` selecting shifted ``{candidate}<END>`` tokens.
        sample_indices: Batch item index ``[N_total]`` in ``[0, B)``.
        cand_indices: Candidate slot index ``[N_total]`` in ``[0, K_max)``.
        labels: Gold candidate index per batch item ``[B]``.
        alpha: Length normalization exponent ``|c_i|^alpha`` (default ``0.7``).
        tau: Softmax temperature (default ``1.0``).
        lm_lambda: Weight on positive candidate LM loss ``lambda`` (default ``0.1``).
        pad_mask_value: Mask value for padded candidate slots (default ``-1e9``).

    Returns:
        Tuple of ``(total_loss, listwise_loss, lm_loss, score_matrix)`` where ``score_matrix``
        has shape ``[B, K_max]`` with ``pad_mask_value`` in invalid candidate slots.
    """
    if tau <= 0.0:
        raise ValueError(f"temperature_tau must be > 0, got {tau}.")

    # Compute token log-probs in float32 for numerical stability under bf16/fp16 autocast.
    shift_logits = logits[:, :-1, :].float()
    shift_targets = input_ids[:, 1:]
    vocab_size = shift_logits.size(-1)

    neg_logp = F.cross_entropy(
        shift_logits.reshape(-1, vocab_size),
        shift_targets.reshape(-1),
        reduction="none",
    ).view_as(shift_targets)
    token_logp = -neg_logp

    mask_f = cand_mask.float()
    cand_sum_logp = (token_logp * mask_f).sum(dim=-1)  # [N_total]
    cand_lengths = mask_f.sum(dim=-1).clamp(min=1.0)  # [N_total]

    # Length-normalized log-likelihood: s_i = (1 / |c_i|^alpha) * sum log P
    flat_scores = cand_sum_logp / torch.pow(cand_lengths, alpha)

    batch_size = labels.size(0)
    k_max = int(cand_indices.max().item()) + 1
    score_matrix = torch.full(
        (batch_size, k_max),
        pad_mask_value,
        dtype=torch.float32,
        device=logits.device,
    )
    score_matrix[sample_indices, cand_indices] = flat_scores

    listwise_loss = F.cross_entropy(score_matrix / tau, labels)

    # Auxiliary mean NLL LM loss strictly over positive candidates c^+:
    # L_LM(c^+) = - (1 / |c^+|) * sum log P(c^+)
    is_positive = cand_indices == labels[sample_indices]
    pos_nll = (-cand_sum_logp[is_positive]) / cand_lengths[is_positive]
    lm_loss = pos_nll.mean()

    total_loss = listwise_loss + lm_lambda * lm_loss
    return total_loss, listwise_loss, lm_loss, score_matrix


def train_stage2(config: Stage2Config) -> Stage2TrainResult:
    """Run Stage 2 Listwise fine-tuning and save the final HF checkpoint."""
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    set_seed(config.seed)
    device = select_device(config.device)
    dtype = get_default_dtype(device)

    tokenizer = load_tokenizer(config.tokenizer_dir)
    records = load_stage2_records(config.input_paths)
    dataset = Stage2ListwiseDataset(
        records=records,
        tokenizer=tokenizer,
        seq_len=config.seq_len,
        max_candidates=config.max_candidates,
    )
    collator = Stage2ListwiseCollator(tokenizer=tokenizer, seq_len=config.seq_len)

    init_source = (
        config.resume_from_checkpoint
        if config.resume_from_checkpoint is not None
        else config.model_path_or_config
    )
    model: LlamaForCausalLM = load_or_init_model(
        init_source,
        tokenizer=tokenizer,
        overrides=config.model_overrides if config.resume_from_checkpoint is None else None,
    )
    model.to(device)
    model.train()
    num_params = count_parameters(model)

    steps_per_epoch = max(
        1,
        (len(dataset) + config.batch_size - 1)
        // config.batch_size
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
    listwise_history: list[float] = []
    lm_history: list[float] = []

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
    accum_total = 0.0
    accum_list = 0.0
    accum_lm = 0.0

    while global_step < total_steps:
        for batch in dataloader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            cand_mask = batch["cand_mask"].to(device)
            sample_indices = batch["sample_indices"].to(device)
            cand_indices = batch["cand_indices"].to(device)
            labels = batch["labels"].to(device)

            with autocast_context(device, dtype):
                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                total_loss, listwise_loss, lm_loss, _ = compute_stage2_loss(
                    logits=outputs.logits,
                    input_ids=input_ids,
                    cand_mask=cand_mask,
                    sample_indices=sample_indices,
                    cand_indices=cand_indices,
                    labels=labels,
                    alpha=config.length_penalty_alpha,
                    tau=config.temperature_tau,
                    lm_lambda=config.lm_loss_lambda,
                )

            if not torch.isfinite(total_loss):
                raise RuntimeError(
                    f"Non-finite Stage 2 loss encountered at step {global_step}: {total_loss}"
                )

            scaled_loss = total_loss / config.gradient_accumulation_steps
            if use_grad_scaler:
                scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()

            accum_total += float(total_loss.detach().item())
            accum_list += float(listwise_loss.detach().item())
            accum_lm += float(lm_loss.detach().item())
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
                denom = float(config.gradient_accumulation_steps)
                loss_history.append(accum_total / denom)
                listwise_history.append(accum_list / denom)
                lm_history.append(accum_lm / denom)
                accum_total = 0.0
                accum_list = 0.0
                accum_lm = 0.0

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

    return Stage2TrainResult(
        global_step=global_step,
        loss_history=loss_history,
        initial_loss=loss_history[0] if loss_history else float("nan"),
        final_loss=loss_history[-1] if loss_history else float("nan"),
        output_dir=config.output_dir,
        device=str(device),
        num_parameters=num_params,
        listwise_loss_history=listwise_history,
        lm_loss_history=lm_history,
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 2: Listwise fine-tuning.")
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="Input Stage 2 N-best JSONL file(s).",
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
        help="Stage 1-B HF checkpoint directory OR Llama config JSON path.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=str(DEFAULT_STAGE2_CONFIG_PATH),
        help="YAML config file (default: configs/train_stage2.yaml).",
    )
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--lm-lambda", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--grad-accum", type=int, default=None)
    parser.add_argument("--max-lr", type=float, default=None)
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--save-every-steps", type=int, default=None)
    parser.add_argument("--resume-from-checkpoint", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    cfg = Stage2Config.from_yaml(
        args.config,
        input_paths=args.input,
        tokenizer_dir=args.tokenizer_dir,
        output_dir=args.output_dir,
        model_path_or_config=args.model_path,
    )
    overrides: dict[str, Any] = {}
    if args.seq_len is not None:
        overrides["seq_len"] = args.seq_len
    if args.max_candidates is not None:
        overrides["max_candidates"] = args.max_candidates
    if args.alpha is not None:
        overrides["length_penalty_alpha"] = args.alpha
    if args.tau is not None:
        overrides["temperature_tau"] = args.tau
    if args.lm_lambda is not None:
        overrides["lm_loss_lambda"] = args.lm_lambda
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.grad_accum is not None:
        overrides["gradient_accumulation_steps"] = args.grad_accum
    if args.max_lr is not None:
        overrides["max_lr"] = args.max_lr
    if args.warmup_steps is not None:
        overrides["warmup_steps"] = args.warmup_steps
    if args.max_steps is not None:
        overrides["max_steps"] = args.max_steps
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.save_every_steps is not None:
        overrides["save_every_steps"] = args.save_every_steps
    if args.resume_from_checkpoint is not None:
        overrides["resume_from_checkpoint"] = Path(args.resume_from_checkpoint)
    if args.device is not None:
        overrides["device"] = args.device
    if args.seed is not None:
        overrides["seed"] = args.seed

    if overrides:
        cfg = replace(cfg, **overrides)

    result = train_stage2(cfg)
    print(
        f"Stage 2 Listwise complete on {result.device}: steps={result.global_step}, "
        f"params={result.num_parameters:,}, loss {result.initial_loss:.4f} -> {result.final_loss:.4f} "
        f"-> {result.output_dir}"
    )


if __name__ == "__main__":
    main()
