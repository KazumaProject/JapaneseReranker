"""Phase-1 adaptation of newly grafted vocabulary rows while keeping existing weights frozen.

Trains ONLY the newly grafted rows of the tied embedding/lm_head matrix (masking gradients
for all original tokens and freezing all Transformer layers) on lines of a clean Japanese
corpus that contain at least one grafted token. This converges the new kanji/token
embeddings directly into the student's frozen Transformer space with zero catastrophic
forgetting of the existing 16k vocabulary, Stage 2 distillation, or Stage 3 style rules.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from python.train.modeling import autocast_context, build_cosine_scheduler, set_seed
from python.utils.device import get_default_dtype, select_device


class GraftedPackedDataset(Dataset[dict[str, torch.Tensor]]):
    """Packs corpus lines containing >= 1 grafted token into fixed ``seq_len`` blocks."""

    def __init__(
        self,
        corpus_path: Path,
        tokenizer,
        grafted_ids: set[int],
        *,
        seq_len: int = 192,
        max_lines_scan: int = 800_000,
        max_blocks: int = 24_000,
    ) -> None:
        eos_id = int(tokenizer.eos_token_id)
        bos_id = int(tokenizer.bos_token_id)
        stream: list[int] = []
        matched_lines = 0
        scanned = 0
        buf: list[str] = []
        target_tokens = max_blocks * seq_len

        def _flush(lines: list[str]) -> None:
            nonlocal matched_lines
            if not lines or len(stream) >= target_tokens:
                return
            encoded = tokenizer(lines, add_special_tokens=False)["input_ids"]
            for ids in encoded:
                if not ids:
                    continue
                if any(tok in grafted_ids for tok in ids):
                    stream.append(bos_id)
                    stream.extend(ids)
                    stream.append(eos_id)
                    matched_lines += 1
                    if len(stream) >= target_tokens:
                        return

        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if scanned >= max_lines_scan or len(stream) >= target_tokens:
                    break
                s = line.strip()
                if not s:
                    continue
                buf.append(s)
                scanned += 1
                if len(buf) >= 4096:
                    _flush(buf)
                    buf.clear()
        _flush(buf)

        n_blocks = len(stream) // seq_len
        if n_blocks < 1:
            raise ValueError("Not enough grafted-token lines found to form even one block.")
        self._blocks = [
            stream[i * seq_len : (i + 1) * seq_len] for i in range(n_blocks)
        ]
        self.matched_lines = matched_lines
        self.scanned_lines = scanned

    def __len__(self) -> int:
        return len(self._blocks)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = self._blocks[idx]
        t = torch.tensor(ids, dtype=torch.long)
        return {"input_ids": t, "attention_mask": torch.ones_like(t), "labels": t.clone()}


def adapt_grafted_rows(
    model_dir: Path,
    corpus_path: Path,
    output_dir: Path,
    *,
    steps: int = 800,
    batch_size: int = 16,
    grad_accum: int = 2,
    seq_len: int = 192,
    lr: float = 1.5e-3,
    weight_decay: float = 0.0,
    warmup_steps: int = 60,
    max_lines_scan: int = 800_000,
    seed: int = 606,
) -> dict[str, float]:
    set_seed(seed)
    device = select_device(None)
    dtype = get_default_dtype(device)

    grafted_ids_list: list[int] = json.loads(
        (model_dir / "grafted_token_ids.json").read_text(encoding="utf-8")
    )
    grafted_set = set(grafted_ids_list)
    if not grafted_set:
        raise ValueError("grafted_token_ids.json is empty.")

    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    dataset = GraftedPackedDataset(
        corpus_path=corpus_path,
        tokenizer=tok,
        grafted_ids=grafted_set,
        seq_len=seq_len,
        max_lines_scan=max_lines_scan,
    )
    print(
        f"[adapt_graft] scanned={dataset.scanned_lines:,} matched={dataset.matched_lines:,} "
        f"blocks={len(dataset):,} grafted_tokens={len(grafted_set):,}",
        flush=True,
    )

    model = AutoModelForCausalLM.from_pretrained(str(model_dir), local_files_only=True, dtype=torch.float32)
    if not model.config.tie_word_embeddings:
        raise ValueError("adapt_grafted_rows currently expects tie_word_embeddings=True.")
    model.to(device)
    model.eval()  # Keep dropout/norms deterministic; only train embedding rows.

    emb_param = model.get_input_embeddings().weight
    for name, p in model.named_parameters():
        p.requires_grad_(p is emb_param)

    # Snapshot original 16k rows to assert bit-for-bit invariance after training.
    vocab_size = emb_param.shape[0]
    row_mask = torch.zeros((vocab_size, 1), dtype=torch.float32, device=device)
    row_mask[torch.tensor(grafted_ids_list, dtype=torch.long, device=device)] = 1.0
    orig_keep_idx = torch.tensor(
        [i for i in range(vocab_size) if i not in grafted_set], dtype=torch.long
    )
    orig_snapshot = emb_param.detach().cpu()[orig_keep_idx].clone()

    optimizer = torch.optim.AdamW([emb_param], lr=lr, weight_decay=weight_decay)
    scheduler = build_cosine_scheduler(
        optimizer, warmup_steps=min(warmup_steps, steps // 3), total_steps=steps, min_lr_ratio=0.05
    )

    gen = torch.Generator().manual_seed(seed)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=True, generator=gen)

    global_step = 0
    micro = 0
    accum_loss = 0.0
    first_loss = float("nan")
    last_loss = float("nan")
    t0 = time.monotonic()
    optimizer.zero_grad(set_to_none=True)

    while global_step < steps:
        for batch in loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with autocast_context(device, dtype):
                loss = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at step {global_step}: {loss}")

            (loss / grad_accum).backward()
            accum_loss += float(loss.detach().item())
            micro += 1

            if micro % grad_accum == 0:
                if emb_param.grad is not None:
                    emb_param.grad.mul_(row_mask)
                torch.nn.utils.clip_grad_norm_([emb_param], 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                global_step += 1
                step_loss = accum_loss / grad_accum
                accum_loss = 0.0
                if math.isnan(first_loss):
                    first_loss = step_loss
                last_loss = step_loss

                if global_step == 1 or global_step % 100 == 0 or global_step == steps:
                    sps = global_step / max(time.monotonic() - t0, 1e-6)
                    print(
                        f"[adapt_graft] step={global_step}/{steps} | loss={step_loss:.4f} | "
                        f"lr={scheduler.get_last_lr()[0]:.2e} | {sps:.2f} step/s",
                        flush=True,
                    )
                if global_step >= steps:
                    break

    # Verify 100% zero drift on all 16,000 existing token rows.
    after_snapshot = emb_param.detach().cpu()[orig_keep_idx]
    max_drift = float((after_snapshot - orig_snapshot).abs().max().item())
    if max_drift != 0.0:
        raise RuntimeError(f"Non-grafted embeddings drifted by {max_drift}!")

    output_dir.mkdir(parents=True, exist_ok=True)
    model.to(torch.bfloat16)
    model.tie_weights()
    model.save_pretrained(output_dir)

    # Copy tokenizer & graft metadata verbatim.
    for fname in (
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "graft_stats.json",
        "grafted_token_ids.json",
    ):
        src = model_dir / fname
        if src.is_file():
            (output_dir / fname).write_bytes(src.read_bytes())

    summary = {
        "steps": global_step,
        "first_loss": first_loss,
        "last_loss": last_loss,
        "non_grafted_max_drift": max_drift,
        "elapsed_sec": time.monotonic() - t0,
    }
    (output_dir / "adapt_graft_stats.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seq-len", type=int, default=192)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--max-lines-scan", type=int, default=800_000)
    parser.add_argument("--seed", type=int, default=606)
    args = parser.parse_args()

    res = adapt_grafted_rows(
        model_dir=args.model_dir,
        corpus_path=args.corpus,
        output_dir=args.output_dir,
        steps=args.steps,
        batch_size=args.batch_size,
        grad_accum=args.grad_accum,
        seq_len=args.seq_len,
        lr=args.lr,
        max_lines_scan=args.max_lines_scan,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
