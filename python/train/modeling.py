"""Shared Llama model construction, optimizer/scheduler, and checkpoint helpers."""

from __future__ import annotations

import contextlib
import json
import math
import random
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerBase

DEFAULT_MODEL_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "model_35m.json"
TRAINING_STATE_FILENAME = "training_state.pt"


@dataclass(frozen=True)
class Stage1TrainResult:
    """Summary returned by Stage 1 LM and FIM training runs."""

    global_step: int
    loss_history: list[float]
    initial_loss: float
    final_loss: float
    output_dir: Path
    device: str
    num_parameters: int


def set_seed(seed: int) -> None:
    """Seed Python and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: torch.nn.Module) -> int:
    """Return the total number of parameters in ``model``."""
    return sum(p.numel() for p in model.parameters())


def _sync_config_with_tokenizer(
    config: LlamaConfig,
    tokenizer: PreTrainedTokenizerBase,
) -> LlamaConfig:
    config.vocab_size = len(tokenizer)
    if tokenizer.bos_token_id is not None:
        config.bos_token_id = int(tokenizer.bos_token_id)
    if tokenizer.eos_token_id is not None:
        config.eos_token_id = int(tokenizer.eos_token_id)
    if tokenizer.pad_token_id is not None:
        config.pad_token_id = int(tokenizer.pad_token_id)
    return config


def build_model_from_config(
    config_path: str | Path | LlamaConfig,
    tokenizer: PreTrainedTokenizerBase,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> LlamaForCausalLM:
    """Initialize a fresh ``LlamaForCausalLM`` synced to ``tokenizer`` vocab and special IDs."""
    if isinstance(config_path, LlamaConfig):
        raw_dict = config_path.to_dict()
    else:
        path = Path(config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Model config JSON not found: {path}")
        with path.open("r", encoding="utf-8") as f:
            raw_dict = json.load(f)

    if overrides:
        raw_dict.update(overrides)

    config = LlamaConfig(**raw_dict)
    _sync_config_with_tokenizer(config, tokenizer)
    model = LlamaForCausalLM(config)

    if getattr(model, "generation_config", None) is not None:
        if config.bos_token_id is not None:
            model.generation_config.bos_token_id = config.bos_token_id
        if config.eos_token_id is not None:
            model.generation_config.eos_token_id = config.eos_token_id
        if config.pad_token_id is not None:
            model.generation_config.pad_token_id = config.pad_token_id

    return model


def _is_saved_hf_model_dir(path: Path) -> bool:
    if not path.is_dir():
        return False
    has_config = (path / "config.json").is_file()
    has_weights = (
        (path / "model.safetensors").is_file()
        or (path / "pytorch_model.bin").is_file()
        or any(path.glob("model-*.safetensors"))
    )
    return has_config and has_weights


def load_or_init_model(
    model_path_or_config: str | Path,
    tokenizer: PreTrainedTokenizerBase,
    *,
    overrides: Mapping[str, Any] | None = None,
) -> LlamaForCausalLM:
    """Load an existing HF ``LlamaForCausalLM`` checkpoint or initialize from a config JSON."""
    path = Path(model_path_or_config)
    if _is_saved_hf_model_dir(path):
        model = LlamaForCausalLM.from_pretrained(str(path))
        if len(tokenizer) != model.config.vocab_size:
            model.resize_token_embeddings(len(tokenizer))
        _sync_config_with_tokenizer(model.config, tokenizer)
        return model
    return build_model_from_config(path, tokenizer=tokenizer, overrides=overrides)


def create_optimizer(
    model: torch.nn.Module,
    *,
    lr: float,
    weight_decay: float = 0.01,
    betas: tuple[float, float] = (0.9, 0.95),
    eps: float = 1e-8,
    embed_lr_scale: float = 1.0,
    freeze_embeddings: bool = False,
) -> AdamW:
    """Create AdamW optimizer excluding biases and 1-D norm weights from weight decay."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    if embed_lr_scale < 0:
        raise ValueError("embed_lr_scale must be nonnegative")
    embeddings = []
    legacy_indices = []
    seen = set()
    for name, param in model.named_parameters():
        if id(param) in seen:
            continue
        seen.add(id(param))
        if "embed_tokens" in name or "lm_head" in name:
            if freeze_embeddings:
                param.requires_grad_(False)
            elif param.requires_grad:
                legacy_indices.append(len(decay_params) + len(embeddings))
                embeddings.append(param)
            continue
        if not param.requires_grad:
            continue
        if param.ndim < 2 or name.endswith(".bias") or "norm" in name.lower():
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if embeddings:
        param_groups.append(
            {
                "params": embeddings,
                "weight_decay": 0.0,
                "lr": lr * embed_lr_scale,
                "embed_lr_scale": embed_lr_scale,
                "legacy_indices": legacy_indices,
            }
        )
    return AdamW(param_groups, lr=lr, betas=betas, eps=eps)


def build_cosine_scheduler(
    optimizer: Optimizer,
    *,
    warmup_steps: int,
    total_steps: int,
    min_lr_ratio: float = 0.1,
) -> LambdaLR:
    """Linear warmup followed by cosine decay down to ``min_lr_ratio * lr``."""
    safe_total = max(1, total_steps)
    safe_warmup = max(0, min(warmup_steps, safe_total))

    def lr_lambda(step: int) -> float:
        if safe_warmup > 0 and step < safe_warmup:
            return float(step + 1) / float(safe_warmup)
        if safe_total <= safe_warmup:
            return 1.0
        progress = float(step - safe_warmup) / float(max(1, safe_total - safe_warmup))
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return LambdaLR(optimizer, lr_lambda)


@contextlib.contextmanager
def autocast_context(device: torch.device, dtype: torch.dtype) -> Iterator[None]:
    """Enable autocast on CUDA/MPS when using bf16/fp16; no-op on CPU or fp32."""
    if device.type in ("cuda", "mps") and dtype in (torch.bfloat16, torch.float16):
        with torch.amp.autocast(device_type=device.type, dtype=dtype):
            yield
    else:
        yield


def save_hf_checkpoint(
    model: LlamaForCausalLM,
    tokenizer: PreTrainedTokenizerBase,
    output_dir: str | Path,
    *,
    source_tokenizer_dir: str | Path | None = None,
    optimizer: Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    global_step: int | None = None,
    loss_history: list[float] | None = None,
    extra_state: Mapping[str, Any] | None = None,
) -> Path:
    """Save HF model + tokenizer (plus optional optimizer/scheduler state for resume)."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    model.save_pretrained(str(out_path))
    tokenizer.save_pretrained(str(out_path))

    # Preserve exact tokenizer artifacts from the source tokenizer directory when the
    # vocabulary was not modified so downstream WiSE-FT byte-equality checks and
    # Phase 5 GGUF conversion always see identical tokenizer files.
    if source_tokenizer_dir is not None:
        src_dir = Path(source_tokenizer_dir)
        if src_dir.is_dir() and src_dir.resolve() != out_path.resolve():
            exact_patterns = (
                "tokenizer.*",
                "tokenizer_config.json",
                "special_tokens_map.json",
                "added_tokens.json",
                "vocab.*",
                "merges.txt",
                "chat_template*.jinja",
                "spiece.model",
                "sentencepiece*.model",
            )
            src_tok_files = {
                p.name: p
                for pattern in exact_patterns
                for p in src_dir.glob(pattern)
                if p.is_file()
            }
            if src_tok_files:
                # Only overwrite with verbatim source tokenizer files if vocab size is unchanged.
                can_mirror = True
                src_tok_json = src_dir / "tokenizer.json"
                saved_tok_json = out_path / "tokenizer.json"
                if src_tok_json.is_file() and saved_tok_json.is_file():
                    try:
                        src_j = json.loads(src_tok_json.read_text(encoding="utf-8"))
                        sav_j = json.loads(saved_tok_json.read_text(encoding="utf-8"))
                        src_v = len(src_j.get("model", {}).get("vocab", [])) + len(
                            src_j.get("added_tokens", [])
                        )
                        sav_v = len(sav_j.get("model", {}).get("vocab", [])) + len(
                            sav_j.get("added_tokens", [])
                        )
                        if src_v != sav_v:
                            can_mirror = False
                    except Exception:
                        can_mirror = False
                if can_mirror:
                    # Remove extra tokenizer files newly generated by save_pretrained that
                    # were not present in source_tokenizer_dir (e.g. special_tokens_map.json).
                    for pattern in exact_patterns:
                        for dst_p in out_path.glob(pattern):
                            if dst_p.is_file() and dst_p.name not in src_tok_files:
                                dst_p.unlink()
                    for name, src_file in src_tok_files.items():
                        shutil.copy2(src_file, out_path / name)
                else:
                    for filename in ("tokenizer.model", "tokenizer.vocab"):
                        src_file = src_dir / filename
                        dst_file = out_path / filename
                        if src_file.is_file() and src_file.resolve() != dst_file.resolve():
                            shutil.copy2(src_file, dst_file)

    if optimizer is not None or scheduler is not None or global_step is not None or extra_state is not None:
        state: dict[str, Any] = {
            "global_step": global_step if global_step is not None else 0,
            "loss_history": list(loss_history) if loss_history is not None else [],
        }
        if optimizer is not None:
            state["optimizer_state_dict"] = optimizer.state_dict()
        if scheduler is not None:
            state["scheduler_state_dict"] = scheduler.state_dict()
        if extra_state is not None:
            state["extra_state"] = dict(extra_state)
        torch.save(state, out_path / TRAINING_STATE_FILENAME)

    return out_path


def load_training_state(
    checkpoint_dir: str | Path,
    *,
    optimizer: Optimizer | None = None,
    scheduler: LambdaLR | None = None,
    device: torch.device | str = "cpu",
) -> dict[str, Any]:
    """Load optimizer/scheduler state and step counter from a checkpoint directory."""
    state_path = Path(checkpoint_dir) / TRAINING_STATE_FILENAME
    if not state_path.is_file():
        return {"global_step": 0, "loss_history": []}

    state: dict[str, Any] = torch.load(state_path, map_location="cpu", weights_only=False)
    if optimizer is not None and "optimizer_state_dict" in state:
        # Checkpoints predating the embedding group kept Llama embeddings in decay.
        groups = state["optimizer_state_dict"]["param_groups"]
        current = optimizer.param_groups
        if len(groups) == 2 and len(current) == 3 and "legacy_indices" in current[2]:
            indices = current[2]["legacy_indices"]
            scale = current[2]["embed_lr_scale"]
            old_ids = groups[0]["params"]
            if len(old_ids) != len(current[0]["params"]) + len(indices):
                raise ValueError("Legacy optimizer parameters do not match this model")
            groups[0]["params"] = [idx for i, idx in enumerate(old_ids) if i not in indices]
            embed = {
                **groups[0],
                "params": [old_ids[i] for i in indices],
                "weight_decay": 0.0,
                "legacy_indices": indices,
                "embed_lr_scale": scale,
            }
            for key in ("lr", "initial_lr"):
                if key in embed:
                    embed[key] *= scale
            groups.append(embed)
            schedule = state.get("scheduler_state_dict", {})
            for key in ("base_lrs", "_last_lr"):
                if key in schedule:
                    schedule[key].append(schedule[key][0] * scale)
            if "lr_lambdas" in schedule:
                schedule["lr_lambdas"].append(schedule["lr_lambdas"][0])
        optimizer.load_state_dict(state["optimizer_state_dict"])
        target_device = torch.device(device)
        for opt_state in optimizer.state.values():
            for key, value in opt_state.items():
                if isinstance(value, torch.Tensor):
                    opt_state[key] = value.to(target_device)

    if scheduler is not None and "scheduler_state_dict" in state:
        scheduler.load_state_dict(state["scheduler_state_dict"])

    return {
        "global_step": int(state.get("global_step", 0)),
        "loss_history": [float(x) for x in state.get("loss_history", [])],
        "extra_state": dict(state.get("extra_state") or {}),
    }
