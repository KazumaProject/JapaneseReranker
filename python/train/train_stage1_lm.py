"""Step 1-A: Causal LM pretraining on raw Japanese text corpora."""

from __future__ import annotations

import argparse
import json
import shutil
import time
from collections.abc import Callable, Mapping, Sequence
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
from python.utils.checkpoint_integrity import (
    atomic_publish_final_files,
    atomic_replace_dir,
    atomic_write_text,
    compute_files_content_fingerprint,
    parse_canonical_checkpoint_step,
    verify_checkpoint_lineage,
    write_checkpoint_lineage,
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


class SingleDocCausalLMDataset(Dataset[list[int]]):
    """Memory-compact single-document dataset ([BOS] + doc + [EOS]) with zero cross-doc attention.

    Stores all token IDs in a single contiguous int32 tensor + int64 offset array (~450 MB for
    3.5M Japanese sentences instead of ~8 GB of Python lists).
    """

    def __init__(
        self,
        texts: Sequence[str],
        tokenizer: PreTrainedTokenizerBase,
        seq_len: int = 192,
    ) -> None:
        if seq_len < 3:
            raise ValueError(f"seq_len must be >= 3, got {seq_len}.")
        if not texts:
            raise ValueError("Cannot build SingleDocCausalLMDataset from empty texts.")

        import array

        self.seq_len = seq_len
        bos_id = int(tokenizer.bos_token_id) if tokenizer.bos_token_id is not None else 1
        eos_id = int(tokenizer.eos_token_id) if tokenizer.eos_token_id is not None else 2
        self.pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0

        flat = array.array("i")
        offsets = array.array("q", [0])
        max_body = seq_len - 2
        batch_chunk = 8192
        for i in range(0, len(texts), batch_chunk):
            chunk_texts = list(texts[i : i + batch_chunk])
            encoded = tokenizer(chunk_texts, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                if not ids:
                    continue
                body = ids[:max_body]
                flat.append(bos_id)
                flat.extend(body)
                flat.append(eos_id)
                offsets.append(len(flat))

        if len(offsets) <= 1:
            raise ValueError("Tokenized corpus produced zero non-empty documents.")

        self._flat = torch.frombuffer(memoryview(flat), dtype=torch.int32).clone()
        self._offsets = torch.frombuffer(memoryview(offsets), dtype=torch.int64).clone()

    def __len__(self) -> int:
        return int(self._offsets.numel() - 1)

    def __getitem__(self, index: int) -> list[int]:
        st = int(self._offsets[index].item())
        en = int(self._offsets[index + 1].item())
        return self._flat[st:en].tolist()


class SingleDocPadCollator:
    """Right-pads single-document sequences; masks BOS and pad positions with label -100."""

    def __init__(self, pad_id: int = 0) -> None:
        self.pad_id = int(pad_id)

    def __call__(self, seqs: list[list[int]]) -> dict[str, torch.Tensor]:
        max_len = max(len(s) for s in seqs)
        bs = len(seqs)
        input_ids = torch.full((bs, max_len), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((bs, max_len), dtype=torch.long)
        labels = torch.full((bs, max_len), -100, dtype=torch.long)
        for i, seq in enumerate(seqs):
            n = len(seq)
            t = torch.tensor(seq, dtype=torch.long)
            input_ids[i, :n] = t
            attention_mask[i, :n] = 1
            # Do not predict position 0 (BOS); predict positions 1..n-1.
            if n > 1:
                labels[i, 1:n] = t[1:n]
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


class PreTokenizedMemmapDataset(Dataset[list[int]]):
    """Disk-backed uint16 np.memmap dataset for pre-tokenized Stage 1.5 shards (V4-C2).

    Streams pre-tokenized Parquet shards (column ``ids`` of uint16/int32 token lists, already
    ``[BOS] + body + [EOS]``) once into ``tokens.uint16.bin`` + ``offsets.int64.npy`` under
    ``memmap_dir``. Re-opens memmap lazily inside each DataLoader worker so 4.0B tokens
    consume < 600 MB RAM total with zero fork hazards and zero A100 tokenization time.
    """

    def __init__(
        self,
        parquet_files: Sequence[Path],
        memmap_dir: Path,
        *,
        pad_id: int = 0,
        seq_len: int = 192,
    ) -> None:
        import numpy as np
        import pyarrow.parquet as pq

        self.pad_id = int(pad_id)
        self.seq_len = int(seq_len)
        memmap_dir.mkdir(parents=True, exist_ok=True)
        self._tok_path = memmap_dir / "tokens.uint16.bin"
        self._off_path = memmap_dir / "offsets.int64.npy"
        done_marker = memmap_dir / "MEMMAP_READY"
        expected_sig = f"v4_7_sha256:{compute_files_content_fingerprint(parquet_files, preserve_order=True)}"
        saved_sig: str | None = None
        if done_marker.is_file():
            try:
                saved_sig = done_marker.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                saved_sig = None

        if not (
            saved_sig == expected_sig
            and self._tok_path.is_file()
            and self._off_path.is_file()
        ):
            import array

            offsets = array.array("q", [0])
            total_toks = 0
            tmp_tok = self._tok_path.with_suffix(".bin.tmp")
            tmp_off = self._off_path.with_suffix(".npy.tmp")
            try:
                with tmp_tok.open("wb") as f_out:
                    for pf in parquet_files:
                        tbl = pq.read_table(pf, columns=["ids"])
                        col = tbl.column("ids")
                        for chunk in col.chunks:
                            vals = chunk.values.to_numpy(zero_copy_only=False)
                            arr_off = chunk.offsets.to_numpy(zero_copy_only=False)
                            if len(arr_off) <= 1:
                                continue
                            start_v = int(arr_off[0])
                            end_v = int(arr_off[-1])
                            sub_vals = np.ascontiguousarray(vals[start_v:end_v], dtype=np.uint16)
                            f_out.write(sub_vals.tobytes())
                            for j in range(1, len(arr_off)):
                                seq_n = int(arr_off[j] - arr_off[j - 1])
                                total_toks += seq_n
                                offsets.append(total_toks)
                        del tbl, col
                with tmp_off.open("wb") as f_off:
                    np.save(f_off, np.frombuffer(memoryview(offsets), dtype=np.int64).copy())
                # Invalidate old ready marker BEFORE mutating live cache files so a crash mid-replace
                # can NEVER leave stale marker matching mismatched tokens.uint16.bin / offsets.int64.npy!
                done_marker.unlink(missing_ok=True)
                tmp_tok.replace(self._tok_path)
                tmp_off.replace(self._off_path)
                atomic_write_text(done_marker, expected_sig + "\n")
            except BaseException:
                tmp_tok.unlink(missing_ok=True)
                tmp_off.unlink(missing_ok=True)
                raise

        self._offsets = np.load(str(self._off_path), mmap_mode="r")
        self._n_docs = int(len(self._offsets) - 1)
        if self._n_docs <= 0:
            raise ValueError(f"Pre-tokenized memmap at {memmap_dir} has zero documents.")
        self._tok_mmap: Any = None

    def _ensure_open(self) -> Any:
        if self._tok_mmap is None:
            import numpy as np

            self._tok_mmap = np.memmap(str(self._tok_path), dtype=np.uint16, mode="r")
        return self._tok_mmap

    def __len__(self) -> int:
        return self._n_docs

    def __getitem__(self, index: int) -> list[int]:
        mm = self._ensure_open()
        st = int(self._offsets[index])
        en = int(self._offsets[index + 1])
        if en - st > self.seq_len:
            en = st + self.seq_len
        return mm[st:en].astype("int64").tolist()


def _detect_pretokenized_parquet_files(input_paths: Sequence[Path]) -> list[Path]:
    """Return sorted Parquet files if ALL resolved inputs are pre-tokenized (column 'ids')."""
    import pyarrow.parquet as pq

    files: list[Path] = []
    for raw_path in input_paths:
        p = Path(raw_path)
        if p.is_dir():
            pqs = sorted(p.glob("*.parquet"))
            if not pqs:
                return []
            files.extend(pqs)
        elif p.suffix == ".parquet":
            files.append(p)
        else:
            return []
    if not files:
        return []
    schema = pq.read_schema(files[0])
    if "ids" in schema.names and "text" not in schema.names:
        return files
    return []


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
    eval_every_steps: int = 0
    eval_fn: Callable[[torch.nn.Module, int], None] | None = None
    step_budget_cb: Any = None
    memmap_cache_dir: Path | None = None
    resume_from_checkpoint: Path | None = None
    device: str | None = None
    seed: int = 42
    model_overrides: Mapping[str, Any] | None = None
    teacher_model_path: Path | None = None
    kd_alpha: float = 0.5
    kd_temp: float = 1.5
    kd_chunk_tokens: int = 4096
    embed_lr_scale: float = 1.0
    single_doc_mode: bool = False
    lineage_metadata: Mapping[str, Any] | None = None


def compute_stage1_kd_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    kd_alpha: float = 0.5,
    kd_temp: float = 1.5,
    chunk_tokens: int = 4096,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute token-level Causal LM CE + KL distillation loss in float32 using chunked math (V4-M1)."""
    if kd_temp <= 0.0:
        raise ValueError(f"kd_temp must be > 0, got {kd_temp}.")
    shift_s = student_logits[:, :-1, :]
    shift_t = teacher_logits[:, :-1, :]
    shift_y = labels[:, 1:]
    valid = shift_y != -100
    s_valid = shift_s[valid]
    t_valid = shift_t[valid]
    y_valid = shift_y[valid]
    n_valid = int(y_valid.numel())
    if n_valid == 0:
        zero = student_logits.sum() * 0.0
        return zero, zero, zero

    step = max(1, int(chunk_tokens))
    ce_sum = student_logits.new_zeros((), dtype=torch.float32)
    kd_sum = student_logits.new_zeros((), dtype=torch.float32)
    inv_temp = 1.0 / kd_temp
    for off in range(0, n_valid, step):
        s_c = s_valid[off : off + step].float()
        t_c = t_valid[off : off + step].float()
        y_c = y_valid[off : off + step]
        ce_sum = ce_sum + F.cross_entropy(s_c, y_c, reduction="sum")
        s_logp = F.log_softmax(s_c * inv_temp, dim=-1)
        t_prob = F.softmax(t_c * inv_temp, dim=-1)
        kd_sum = kd_sum + F.kl_div(s_logp, t_prob, reduction="sum")

    ce_loss = ce_sum / n_valid
    kd_loss = (kd_sum / n_valid) * (kd_temp * kd_temp)
    total = (1.0 - kd_alpha) * ce_loss + kd_alpha * kd_loss
    return total, ce_loss, kd_loss


def train_stage1_lm(config: Stage1LMConfig) -> Stage1TrainResult:
    """Run Step 1-A Causal LM pretraining and save the final HF checkpoint."""
    t_fn_start = time.monotonic()
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    set_seed(config.seed)
    device = select_device(config.device)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)

    tokenizer = load_tokenizer(config.tokenizer_dir)
    collate_fn = None
    pretok_files = _detect_pretokenized_parquet_files(config.input_paths)
    if pretok_files:
        pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else 0
        mm_dir = config.memmap_cache_dir or (config.output_dir / "_memmap_cache")
        dataset: Dataset[Any] = PreTokenizedMemmapDataset(
            pretok_files, mm_dir, pad_id=pad_id, seq_len=config.seq_len
        )
        collate_fn = SingleDocPadCollator(pad_id=pad_id)
    else:
        texts = _iter_raw_texts(config.input_paths)
        if config.single_doc_mode:
            dataset = SingleDocCausalLMDataset(
                texts=texts, tokenizer=tokenizer, seq_len=config.seq_len
            )
            collate_fn = SingleDocPadCollator(pad_id=dataset.pad_id)
        else:
            dataset = PackedCausalLMDataset(texts=texts, tokenizer=tokenizer, seq_len=config.seq_len)
        del texts

    steps_per_epoch = max(
        1,
        (len(dataset) + config.batch_size - 1) // config.batch_size
        // config.gradient_accumulation_steps,
    )
    total_steps = (
        config.max_steps if config.max_steps is not None else max(1, steps_per_epoch * config.epochs)
    )
    warmup_steps = min(config.warmup_steps, max(0, total_steps // 2))

    if config.resume_from_checkpoint is not None and config.lineage_metadata is not None:
        exp_step: int | None = None
        if config.resume_from_checkpoint.name.startswith("checkpoint-"):
            exp_step = parse_canonical_checkpoint_step(config.resume_from_checkpoint.name)
            if exp_step is None:
                raise RuntimeError(
                    f"Refusing to resume Stage 1.5 from non-canonical checkpoint dir: {config.resume_from_checkpoint}"
                )
        verify_checkpoint_lineage(
            config.resume_from_checkpoint,
            expected_lineage=config.lineage_metadata,
            expected_step=exp_step,
            max_allowed_step=total_steps,
            require_training_state=True,
        )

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
    consumed_samples = 0
    if config.resume_from_checkpoint is not None:
        restored = load_training_state(
            config.resume_from_checkpoint,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        global_step = restored["global_step"]
        loss_history = restored["loss_history"]
        consumed_samples = int(restored.get("extra_state", {}).get("consumed_samples", 0))

    use_grad_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    n_items = len(dataset)
    epoch_idx = consumed_samples // max(1, n_items)
    offset_in_epoch = consumed_samples % max(1, n_items)

    def _make_loader(ep: int, start_offset: int) -> DataLoader[Any]:
        g = torch.Generator()
        g.manual_seed(config.seed + ep)
        perm = torch.randperm(n_items, generator=g).tolist()
        indices = perm[start_offset:]
        sub = torch.utils.data.Subset(dataset, indices)
        nw = 2 if device.type == "cuda" else 0
        return DataLoader(
            sub,
            batch_size=config.batch_size,
            shuffle=False,
            drop_last=False,
            collate_fn=collate_fn,
            num_workers=nw,
            pin_memory=(device.type == "cuda"),
        )

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_loss = 0.0
    t_train_start = time.monotonic()
    start_step = global_step
    print(
        f"[stage1_lm] Start training on {device} ({dtype}) | mode={'single_doc' if config.single_doc_mode else 'packed'} | "
        f"items={n_items:,} | total_steps={total_steps:,} | resume_step={global_step:,} | consumed={consumed_samples:,}",
        flush=True,
    )

    if config.step_budget_cb is not None:
        setup_s = max(0.0, time.monotonic() - t_fn_start)
        if setup_s > 0.0:
            config.step_budget_cb(global_step, total_steps, setup_s, is_overhead=True)

    last_budget_ts = time.monotonic()
    try:
        while global_step < total_steps:
            t_dl = time.monotonic()
            dataloader = _make_loader(epoch_idx, offset_in_epoch)
            dl_s = max(0.0, time.monotonic() - t_dl)
            if config.step_budget_cb is not None and dl_s > 0.0:
                config.step_budget_cb(global_step, total_steps, dl_s, is_overhead=True)
            last_budget_ts = time.monotonic()
            epoch_idx += 1
            offset_in_epoch = 0
            for batch in dataloader:
                consumed_samples += int(batch["input_ids"].shape[0])
                input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
                attention_mask = batch["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
                labels = batch["labels"].to(device, non_blocking=(device.type == "cuda"))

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
                            chunk_tokens=config.kd_chunk_tokens,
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
                        max_w_abs = max(
                            float(p.detach().abs().max().item())
                            for p in model.parameters()
                            if p.numel() > 0
                        )
                        print(
                            f"[stage1_lm] step={global_step:,}/{total_steps:,} "
                            f"({global_step / max(1, total_steps) * 100:.1f}%) | "
                            f"loss={step_loss:.4f} | lr={cur_lr:.2e} | max|w|={max_w_abs:.3f} | "
                            f"{sps:.2f} step/s | ETA {eta_min:.1f} min",
                            flush=True,
                        )

                    if (
                        config.eval_fn is not None
                        and config.eval_every_steps > 0
                        and global_step % config.eval_every_steps == 0
                    ):
                        config.eval_fn(model, global_step)
                        model.train()

                    def _save_stage1_step_ckpt(step_idx: int) -> None:
                        ckpt_dir = config.output_dir / f"checkpoint-{step_idx}"
                        tmp_dir = config.output_dir / f".checkpoint-{step_idx}.tmp"
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        extra_st: dict[str, Any] = {"consumed_samples": consumed_samples}
                        if config.lineage_metadata is not None:
                            extra_st["lineage"] = dict(config.lineage_metadata)
                        save_hf_checkpoint(
                            model=model,
                            tokenizer=tokenizer,
                            output_dir=tmp_dir,
                            source_tokenizer_dir=config.tokenizer_dir,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            global_step=step_idx,
                            loss_history=loss_history,
                            extra_state=extra_st,
                        )
                        if config.lineage_metadata is not None:
                            write_checkpoint_lineage(
                                tmp_dir,
                                lineage=config.lineage_metadata,
                                global_step=step_idx,
                                checkpoint_kind="checkpoint",
                            )
                        atomic_replace_dir(tmp_dir, ckpt_dir)

                    saved_now = False
                    if config.save_every_steps > 0 and global_step % config.save_every_steps == 0:
                        _save_stage1_step_ckpt(global_step)
                        saved_now = True

                    budget_cadence = config.save_every_steps if config.save_every_steps > 0 else 500
                    now_ts = time.monotonic()
                    is_first_step = global_step == start_step + 1
                    heartbeat_due = (now_ts - last_budget_ts) >= 60.0
                    if config.step_budget_cb is not None and (
                        is_first_step or heartbeat_due or global_step % budget_cadence == 0 or global_step == total_steps
                    ):
                        delta_s = now_ts - last_budget_ts
                        last_budget_ts = now_ts
                        try:
                            config.step_budget_cb(
                                global_step,
                                total_steps,
                                delta_s,
                                is_overhead=is_first_step,
                            )
                        except Exception:
                            if not saved_now and global_step > start_step:
                                _save_stage1_step_ckpt(global_step)
                            raise

                    if global_step >= total_steps:
                        break
    finally:
        if config.step_budget_cb is not None:
            rem_s = max(0.0, time.monotonic() - last_budget_ts)
            if rem_s > 0.0:
                try:
                    config.step_budget_cb(global_step, total_steps, rem_s, record_only=True)
                except Exception:
                    pass

    final_extra: dict[str, Any] = {"consumed_samples": consumed_samples}
    if config.lineage_metadata is not None:
        final_extra["lineage"] = dict(config.lineage_metadata)
    final_tmp = config.output_dir / ".final.tmp"
    shutil.rmtree(final_tmp, ignore_errors=True)
    save_hf_checkpoint(
        model=model,
        tokenizer=tokenizer,
        output_dir=final_tmp,
        source_tokenizer_dir=config.tokenizer_dir,
        optimizer=optimizer,
        scheduler=scheduler,
        global_step=global_step,
        loss_history=loss_history,
        extra_state=final_extra,
    )
    if config.lineage_metadata is not None:
        write_checkpoint_lineage(
            final_tmp,
            lineage=config.lineage_metadata,
            global_step=global_step if global_step >= 1 else None,
            checkpoint_kind="final",
        )
    atomic_publish_final_files(final_tmp, config.output_dir)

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
