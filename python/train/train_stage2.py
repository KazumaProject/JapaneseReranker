"""Stage 2: Listwise fine-tuning (length-normalized log-likelihood CE + positive LM loss)."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset
from transformers import LlamaForCausalLM, PreTrainedTokenizerBase

from python.data.generate_fim import format_fim_prefix
from python.eval.scorer import PyTorchFimScorer
from python.eval.validation import Row, check_split, load_rows, paired_metrics, top1
from python.rerank.fusion import FusionConfig, fuse_scores, normalized_entropy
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
from python.train.prose import (
    DEFAULT_PROSE_MAX_LEFT_CHARS,
    DEFAULT_PROSE_MAX_RIGHT_CHARS,
    build_prose_candidate_ids,
    build_prose_prefix_ids,
    build_prose_style_prefix_ids,
    resolve_prose_bos_id,
    truncate_prose_prefix_for_candidate,
)
from python.train.style import normalize_style_prefix
from python.utils.checkpoint_integrity import (
    _is_nonbool_finite_float,
    _is_nonbool_int,
    _reject_json_constant,
    atomic_publish_final_files,
    atomic_replace_dir,
    atomic_write_json,
    atomic_write_text,
    compute_files_content_fingerprint,
    diff_lineage,
    parse_canonical_checkpoint_step,
    verify_checkpoint_lineage,
    write_checkpoint_lineage,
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
    validation_history: list[dict] = field(default_factory=list)
    best_step: int | None = None


@dataclass(frozen=True)
class Stage2Config:
    """Configuration for Stage 2 Listwise fine-tuning."""

    input_paths: tuple[Path, ...]
    tokenizer_dir: Path
    output_dir: Path
    model_path_or_config: Path = DEFAULT_MODEL_CONFIG_PATH
    mode: str = "fim"
    seq_len: int = 192
    max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS
    max_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS
    max_candidates: int = 10
    length_penalty_alpha: float = 0.7
    temperature_tau: float = 1.0
    lm_loss_lambda: float = 0.1
    use_viterbi_fusion: bool = False
    use_context_adaptive_fusion: bool = False
    fusion_cost_weight: float = 0.0
    fusion_cost_weight_with_context: float | None = None
    fusion_cost_weight_noisy: float | None = None
    fusion_cost_scale: float = 1000.0
    fusion_rank_weight: float = 0.0
    teacher_kd_lambda: float = 0.0
    teacher_tau: float = 1.0
    ref_kl_lambda: float = 0.0
    style_margin: float = 0.0
    style_margin_lambda: float = 1.0
    hard_neg_margin: float = 0.0
    hard_neg_margin_lambda: float = 0.0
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

    embed_lr_scale: float = 0.1
    freeze_embeddings: bool = False
    val_input_paths: tuple[Path, ...] = ()
    eval_every_steps: int = 500
    early_stop_patience: int = 3
    stop_teacher_on_confident_mismatch: bool = True
    teacher_mismatch_threshold: float = 0.2
    teacher_entropy_weighting: bool = True
    fusion_config_path: Path | None = None
    ref_model_path: Path | None = None
    eval_baseline_model_path: Path | None = None
    arrow_ipc_cache_dir: Path | None = None
    step_budget_cb: Any = None
    lineage_metadata: Mapping[str, Any] | None = None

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
        fcw_ctx_val = raw.get("fusion_cost_weight_with_context")
        fcw_noisy_val = raw.get("fusion_cost_weight_noisy")
        return cls(
            input_paths=tuple(Path(p) for p in input_paths),
            tokenizer_dir=Path(tokenizer_dir),
            output_dir=Path(output_dir),
            model_path_or_config=Path(model_path_or_config),
            mode=str(raw.get("mode", cls.mode)),
            seq_len=int(raw.get("seq_len", cls.seq_len)),
            max_left_chars=int(raw.get("max_left_chars", cls.max_left_chars)),
            max_right_chars=int(raw.get("max_right_chars", cls.max_right_chars)),
            max_candidates=int(raw.get("max_candidates", cls.max_candidates)),
            length_penalty_alpha=float(raw.get("length_penalty_alpha", cls.length_penalty_alpha)),
            temperature_tau=float(raw.get("temperature_tau", cls.temperature_tau)),
            lm_loss_lambda=float(raw.get("lm_loss_lambda", cls.lm_loss_lambda)),
            use_viterbi_fusion=bool(raw.get("use_viterbi_fusion", cls.use_viterbi_fusion)),
            use_context_adaptive_fusion=bool(
                raw.get("use_context_adaptive_fusion", cls.use_context_adaptive_fusion)
            ),
            fusion_cost_weight=float(raw.get("fusion_cost_weight", cls.fusion_cost_weight)),
            fusion_cost_weight_with_context=(
                float(fcw_ctx_val) if fcw_ctx_val is not None else None
            ),
            fusion_cost_weight_noisy=(
                float(fcw_noisy_val) if fcw_noisy_val is not None else None
            ),
            fusion_cost_scale=float(raw.get("fusion_cost_scale", cls.fusion_cost_scale)),
            fusion_rank_weight=float(raw.get("fusion_rank_weight", cls.fusion_rank_weight)),
            teacher_kd_lambda=float(raw.get("teacher_kd_lambda", cls.teacher_kd_lambda)),
            teacher_tau=float(raw.get("teacher_tau", cls.teacher_tau)),
            ref_kl_lambda=float(raw.get("ref_kl_lambda", cls.ref_kl_lambda)),
            style_margin=float(raw.get("style_margin", cls.style_margin)),
            style_margin_lambda=float(raw.get("style_margin_lambda", cls.style_margin_lambda)),
            hard_neg_margin=float(raw.get("hard_neg_margin", cls.hard_neg_margin)),
            hard_neg_margin_lambda=float(
                raw.get("hard_neg_margin_lambda", cls.hard_neg_margin_lambda)
            ),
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
            embed_lr_scale=float(raw.get("embed_lr_scale", cls.embed_lr_scale)),
            freeze_embeddings=bool(raw.get("freeze_embeddings", cls.freeze_embeddings)),
            val_input_paths=tuple(Path(p) for p in raw.get("val_input_paths", [])),
            eval_every_steps=int(raw.get("eval_every_steps", cls.eval_every_steps)),
            early_stop_patience=int(raw.get("early_stop_patience", cls.early_stop_patience)),
            stop_teacher_on_confident_mismatch=bool(
                raw.get(
                    "stop_teacher_on_confident_mismatch", cls.stop_teacher_on_confident_mismatch
                )
            ),
            teacher_mismatch_threshold=float(
                raw.get("teacher_mismatch_threshold", cls.teacher_mismatch_threshold)
            ),
            teacher_entropy_weighting=bool(
                raw.get("teacher_entropy_weighting", cls.teacher_entropy_weighting)
            ),
            fusion_config_path=Path(raw["fusion_config_path"])
            if raw.get("fusion_config_path")
            else None,
        )


def load_stage2_records(input_paths: Sequence[str | Path]) -> list[dict[str, Any]]:
    """Load Stage 2 N-best JSONL or Parquet records (files or directories of shards)."""
    records: list[dict[str, Any]] = []
    expanded: list[Path] = []
    for raw_path in input_paths:
        path = Path(raw_path)
        if path.is_dir():
            shards = sorted(
                p for p in path.iterdir() if p.is_file() and p.suffix.lower() in (".jsonl", ".parquet")
            )
            if not shards:
                raise FileNotFoundError(f"No Stage 2 .jsonl/.parquet files found in: {path}")
            expanded.extend(shards)
        else:
            if not path.is_file():
                raise FileNotFoundError(f"Stage 2 file not found: {path}")
            expanded.append(path)

    for path in expanded:
        check_split(path, allow_train=True)
        if path.suffix.lower() == ".parquet":
            import pyarrow.parquet as pq

            # C5 RAM fix: skip large unused diagnostic columns such as teacher_scores_per_model.
            pf = pq.ParquetFile(path)
            wanted = [c for c in pf.schema_arrow.names if c != "teacher_scores_per_model"]
            table = pq.read_table(path, columns=wanted)
            for rec in table.to_pylist():
                if not isinstance(rec, dict):
                    raise TypeError(f"Expected dict row in parquet {path}")
                if rec.get("exclude_from_train"):
                    continue
                check_split(path, rec, allow_train=True)
                records.append(rec)
        else:
            with path.open("r", encoding="utf-8") as f:
                for line_no, raw_line in enumerate(f, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if not isinstance(rec, dict):
                        raise TypeError(f"Expected JSON object at {path}:{line_no}")
                    if rec.get("exclude_from_train"):
                        continue
                    check_split(path, rec, allow_train=True)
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


def _stage2_worker_init(_worker_id: int) -> None:
    """Prevent PyArrow thread-pool fork deadlocks inside Linux DataLoader workers (V4-C3)."""
    try:
        import pyarrow as pa

        pa.set_cpu_count(1)
        pa.set_io_thread_count(1)
    except Exception:
        pass


def _resolve_stage2_parquet_files(input_paths: Sequence[str | Path]) -> list[Path]:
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
    return files


class Stage2ArrowMmapDataset(Dataset[dict[str, Any]]):
    """Fork-safe uncompressed Arrow IPC memory-mapped Stage 2 dataset (V4-C3).

    Converts Stage 2 Parquet shards once into an uncompressed Arrow IPC (Feather v2) file on disk
    (excluding bulky ``teacher_scores_per_model``) and stores ONLY the IPC file path + compact
    int32 valid-row indices. Each DataLoader worker lazily opens ``pa.memory_map(path, 'r')`` so
    4.0M K=16 rows share < 4 GB OS page cache across workers with zero fork deadlocks.
    """

    _KEEP_COLS = (
        "left",
        "right",
        "reading",
        "candidates",
        "label",
        "viterbi_costs",
        "costs",
        "viterbi_scores",
        "teacher_scores",
        "style",
        "style_alt_indices",
        "is_noisy",
        "teacher_tier_weight",
        "exclude_from_train",
    )

    def __init__(
        self,
        parquet_files: Sequence[Path],
        ipc_cache_dir: Path,
        tokenizer: PreTrainedTokenizerBase,
        *,
        mode: str = "prose",
        seq_len: int = 192,
        max_candidates: int = 16,
        max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS,
        max_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS,
    ) -> None:
        import numpy as np
        import pyarrow as pa
        import pyarrow.ipc as pa_ipc
        import pyarrow.parquet as pq

        if seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {seq_len}.")
        if max_candidates < 2:
            raise ValueError(f"max_candidates must be >= 2, got {max_candidates}.")
        if mode not in ("fim", "prose"):
            raise ValueError(f"mode must be 'fim' or 'prose', got {mode!r}.")

        self._tokenizer = tokenizer
        self._mode = mode
        self._seq_len = seq_len
        self._max_candidates = max_candidates
        self._max_left_chars = max_left_chars
        self._max_right_chars = max_right_chars
        self._mid_id: int | None = None
        self._pre_id: int | None = None
        self._bos_id: int | None = None
        if mode == "fim":
            mid_id = tokenizer.convert_tokens_to_ids(MID_TOKEN)
            if mid_id is None or mid_id == tokenizer.unk_token_id:
                raise ValueError(f"Tokenizer is missing special token {MID_TOKEN!r}.")
            pre_id = tokenizer.convert_tokens_to_ids(PRE_TOKEN)
            self._mid_id = int(mid_id)
            self._pre_id = int(pre_id) if pre_id is not None else None
        else:
            self._bos_id = resolve_prose_bos_id(tokenizer)

        ipc_cache_dir.mkdir(parents=True, exist_ok=True)
        self._ipc_path = ipc_cache_dir / "stage2_records.arrow"
        self._idx_path = ipc_cache_dir / "valid_row_indices.int32.npy"
        sig_path = ipc_cache_dir / "ARROW_IPC_READY"
        expected_sig = (
            f"v4_7_sha256:max_k={max_candidates}:"
            f"{compute_files_content_fingerprint(parquet_files, preserve_order=True)}"
        )
        saved_sig: str | None = None
        if sig_path.is_file():
            try:
                saved_sig = sig_path.read_text(encoding="utf-8").strip()
            except (OSError, UnicodeDecodeError):
                saved_sig = None

        if not (
            saved_sig == expected_sig
            and self._ipc_path.is_file()
            and self._idx_path.is_file()
        ):
            # Determine unified column set present across first shard
            first_schema = pq.read_schema(parquet_files[0])
            cols = [c for c in self._KEEP_COLS if c in first_schema.names]
            tmp_ipc = self._ipc_path.with_suffix(".arrow.tmp")
            tmp_idx = self._idx_path.with_suffix(".npy.tmp")
            valid_rows: list[int] = []
            row_base = 0
            writer: Any = None
            try:
                try:
                    for pf in parquet_files:
                        pf_schema = pq.read_schema(pf)
                        read_cols = [c for c in cols if c in pf_schema.names]
                        tbl = pq.read_table(pf, columns=read_cols)
                        # Add null columns if any shard lacks optional column
                        for c in cols:
                            if c not in tbl.column_names:
                                tbl = tbl.append_column(c, pa.nulls(tbl.num_rows, type=first_schema.field(c).type))
                        tbl = tbl.select(cols)
                        if writer is None:
                            writer = pa_ipc.new_file(str(tmp_ipc), tbl.schema)
                        # Pre-validate gold index, candidate count, and 1-to-1 B3 exclude_from_train flag
                        cands_col = tbl.column("candidates").to_pylist()
                        labels_col = tbl.column("label").to_pylist()
                        excl_col = (
                            tbl.column("exclude_from_train").to_pylist()
                            if "exclude_from_train" in tbl.column_names
                            else None
                        )
                        for local_i, (rc, rl) in enumerate(zip(cands_col, labels_col, strict=True)):
                            if excl_col is not None and bool(excl_col[local_i]):
                                continue
                            if not rc or rl is None:
                                continue
                            kept = [k for k, c in enumerate(rc) if c]
                            if len(kept) < 2:
                                continue
                            rl_i = int(rl)
                            if rl_i not in kept:
                                continue
                            new_lbl = kept.index(rl_i)
                            if len(kept) > max_candidates and new_lbl >= max_candidates:
                                continue
                            valid_rows.append(row_base + local_i)
                        writer.write_table(tbl)
                        row_base += tbl.num_rows
                        del tbl, cands_col, labels_col, excl_col
                finally:
                    if writer is not None:
                        writer.close()
                with tmp_idx.open("wb") as f_idx:
                    np.save(f_idx, np.asarray(valid_rows, dtype=np.int32))
                # Invalidate old ready marker BEFORE mutating live cache files so a crash mid-replace
                # can NEVER leave stale marker matching mismatched stage2_records.arrow / valid_row_indices.npy!
                sig_path.unlink(missing_ok=True)
                tmp_ipc.replace(self._ipc_path)
                tmp_idx.replace(self._idx_path)
                atomic_write_text(sig_path, expected_sig + "\n")
            except BaseException:
                tmp_ipc.unlink(missing_ok=True)
                tmp_idx.unlink(missing_ok=True)
                raise

        self._valid_indices = np.load(str(self._idx_path), mmap_mode="r")
        if len(self._valid_indices) == 0:
            raise ValueError("No valid Stage 2 Arrow IPC examples remained after filtering.")
        # Lazily opened per worker process (NEVER opened before fork!)
        self._table: Any = None
        self._mmap_src: Any = None

    def _ensure_open(self) -> Any:
        if self._table is None:
            import pyarrow as pa
            import pyarrow.ipc as pa_ipc

            self._mmap_src = pa.memory_map(str(self._ipc_path), "r")
            reader = pa_ipc.open_file(self._mmap_src)
            self._table = reader.read_all()
        return self._table

    def __len__(self) -> int:
        return int(len(self._valid_indices))

    def __getitem__(self, index: int) -> dict[str, Any]:
        tbl = self._ensure_open()
        row_i = int(self._valid_indices[index])
        cols = tbl.column_names

        def _val(name: str, default: Any = None) -> Any:
            if name not in cols:
                return default
            v = tbl.column(name)[row_i].as_py()
            return default if v is None else v

        raw_cands = [str(c) for c in _val("candidates", [])]
        kept_indices = [idx for idx, c in enumerate(raw_cands) if c]
        candidates = [raw_cands[idx] for idx in kept_indices]
        orig_to_new_all = {orig_idx: new_idx for new_idx, orig_idx in enumerate(kept_indices)}
        label = orig_to_new_all[int(_val("label", 0))]
        if len(candidates) > self._max_candidates:
            kept_indices = kept_indices[: self._max_candidates]
            candidates = candidates[: self._max_candidates]

        left = str(_val("left", ""))
        right = str(_val("right", ""))
        style = normalize_style_prefix(_val("style", ""))
        is_noisy = bool(_val("is_noisy", False))
        tier_weight = float(_val("teacher_tier_weight", 1.0))

        raw_vit = _val("viterbi_scores")
        costs = _val("costs")
        if costs is None:
            costs = _val("viterbi_costs")
        if costs is not None:
            raw_vit = [-float(cost) for cost in costs]
        vit_tuple: tuple[float, ...] | None = None
        if isinstance(raw_vit, Sequence) and len(raw_vit) >= len(raw_cands):
            vit_tuple = tuple(float(raw_vit[idx]) for idx in kept_indices)

        raw_tch = _val("teacher_scores")
        tch_tuple: tuple[float, ...] | None = None
        if isinstance(raw_tch, Sequence) and len(raw_tch) >= len(raw_cands):
            tch_tuple = tuple(float(raw_tch[idx]) for idx in kept_indices)

        raw_alts = _val("style_alt_indices")
        alt_tuple: tuple[int, ...] | None = None
        if isinstance(raw_alts, Sequence):
            orig_to_new = {orig_idx: new_idx for new_idx, orig_idx in enumerate(kept_indices)}
            mapped_alts = [
                orig_to_new[int(a)]
                for a in raw_alts
                if int(a) in orig_to_new and orig_to_new[int(a)] != label
            ]
            if mapped_alts:
                alt_tuple = tuple(sorted(set(mapped_alts)))

        cand_sequences: list[list[int]] = []
        cand_prefix_lens: list[int] = []
        if self._mode == "prose":
            assert self._bos_id is not None
            style_ids = build_prose_style_prefix_ids(self._tokenizer, style)
            prefix_ids, has_left = build_prose_prefix_ids(
                self._tokenizer, left, max_left_chars=self._max_left_chars, style=style
            )
            pinned = 1 + len(style_ids)
            max_suffix_len = max(1, self._seq_len - pinned)
            for cand in candidates:
                cand_ids = build_prose_candidate_ids(
                    self._tokenizer, cand, right, has_left=has_left, max_right_chars=self._max_right_chars
                )
                if len(cand_ids) > max_suffix_len:
                    cand_ids = cand_ids[:max_suffix_len]
                truncated_prefix = truncate_prose_prefix_for_candidate(
                    prefix_ids,
                    cand_len=len(cand_ids),
                    seq_len=self._seq_len,
                    bos_id=self._bos_id,
                    pinned_prefix_len=pinned,
                )
                cand_sequences.append(truncated_prefix + cand_ids)
                cand_prefix_lens.append(len(truncated_prefix))
        else:
            assert self._mid_id is not None
            prefix_ids = build_fim_prefix_ids(self._tokenizer, left, right, str(_val("reading", "")))
            for cand in candidates:
                cand_ids = self._tokenizer.encode(cand, add_special_tokens=False)
                if not cand_ids:
                    cand_ids = [self._tokenizer.unk_token_id or 0]
                if len(cand_ids) > self._seq_len - 2:
                    cand_ids = cand_ids[: self._seq_len - 2]
                truncated_prefix = truncate_prefix_for_candidate(
                    prefix_ids,
                    cand_len=len(cand_ids),
                    seq_len=self._seq_len,
                    pre_id=self._pre_id,
                    mid_id=self._mid_id,
                )
                cand_sequences.append(truncated_prefix + cand_ids)
                cand_prefix_lens.append(len(truncated_prefix))

        item: dict[str, Any] = {
            "sequences": cand_sequences,
            "prefix_lens": cand_prefix_lens,
            "label": label,
            "has_context": bool(left or right),
            "is_noisy": is_noisy,
            "teacher_tier_weight": tier_weight,
        }
        if vit_tuple is not None:
            item["viterbi_scores"] = vit_tuple
        if tch_tuple is not None:
            item["teacher_scores"] = tch_tuple
        if alt_tuple is not None:
            item["style_alt_indices"] = alt_tuple
        return item


class Stage2ListwiseDataset(Dataset[dict[str, Any]]):
    """Lazy-tokenizing Stage 2 dataset storing compact candidate records and gold index."""

    def __init__(
        self,
        records: Sequence[Mapping[str, Any]],
        tokenizer: PreTrainedTokenizerBase,
        *,
        mode: str = "fim",
        seq_len: int = 192,
        max_candidates: int = 10,
        max_left_chars: int = DEFAULT_PROSE_MAX_LEFT_CHARS,
        max_right_chars: int = DEFAULT_PROSE_MAX_RIGHT_CHARS,
    ) -> None:
        if seq_len < 4:
            raise ValueError(f"seq_len must be >= 4, got {seq_len}.")
        if max_candidates < 2:
            raise ValueError(f"max_candidates must be >= 2, got {max_candidates}.")
        if mode not in ("fim", "prose"):
            raise ValueError(f"mode must be 'fim' or 'prose', got {mode!r}.")

        self._tokenizer = tokenizer
        self._mode = mode
        self._seq_len = seq_len
        self._max_left_chars = max_left_chars
        self._max_right_chars = max_right_chars
        self._mid_id: int | None = None
        self._pre_id: int | None = None
        self._bos_id: int | None = None

        if mode == "fim":
            mid_id = tokenizer.convert_tokens_to_ids(MID_TOKEN)
            if mid_id is None or mid_id == tokenizer.unk_token_id:
                raise ValueError(f"Tokenizer is missing special token {MID_TOKEN!r}.")
            pre_id = tokenizer.convert_tokens_to_ids(PRE_TOKEN)
            self._mid_id = int(mid_id)
            self._pre_id = int(pre_id) if pre_id is not None else None
        else:
            self._bos_id = resolve_prose_bos_id(tokenizer)

        self._records: list[
            tuple[
                str,
                str,
                str,
                tuple[str, ...],
                int,
                tuple[float, ...] | None,
                tuple[float, ...] | None,
                str,
                tuple[int, ...] | None,
                bool,
                float,
            ]
        ] = []
        for rec in records:
            raw_cands = [str(c) for c in rec.get("candidates", [])]
            kept_indices = [idx for idx, c in enumerate(raw_cands) if c]
            candidates = [raw_cands[idx] for idx in kept_indices]
            raw_label = int(rec.get("label", -1))
            orig_to_new_all = {orig_idx: new_idx for new_idx, orig_idx in enumerate(kept_indices)}
            if raw_label not in orig_to_new_all:
                continue
            label = orig_to_new_all[raw_label]

            # Ensure gold candidate is preserved if slicing to max_candidates.
            if len(candidates) > max_candidates:
                if label >= max_candidates:
                    continue
                kept_indices = kept_indices[:max_candidates]
                candidates = candidates[:max_candidates]
            if len(candidates) < 2:
                continue

            raw_vit = rec.get("viterbi_scores")
            costs = rec.get("costs", rec.get("viterbi_costs"))
            if costs is not None:
                raw_vit = [-float(cost) for cost in costs]
            vit_tuple: tuple[float, ...] | None = None
            if (
                isinstance(raw_vit, Sequence)
                and not isinstance(raw_vit, (str, bytes))
                and len(raw_vit) >= len(raw_cands)
            ):
                vit_tuple = tuple(float(raw_vit[idx]) for idx in kept_indices)

            raw_tch = rec.get("teacher_scores")
            tch_tuple: tuple[float, ...] | None = None
            if (
                isinstance(raw_tch, Sequence)
                and not isinstance(raw_tch, (str, bytes))
                and len(raw_tch) >= len(raw_cands)
            ):
                tch_tuple = tuple(float(raw_tch[idx]) for idx in kept_indices)

            raw_alts = rec.get("style_alt_indices")
            alt_tuple: tuple[int, ...] | None = None
            if isinstance(raw_alts, Sequence) and not isinstance(raw_alts, (str, bytes)):
                orig_to_new = {orig_idx: new_idx for new_idx, orig_idx in enumerate(kept_indices)}
                mapped_alts = [
                    orig_to_new[int(a)]
                    for a in raw_alts
                    if int(a) in orig_to_new and orig_to_new[int(a)] != label
                ]
                if mapped_alts:
                    alt_tuple = tuple(sorted(set(mapped_alts)))

            style_prefix = normalize_style_prefix(rec.get("style"))
            is_noisy = bool(rec.get("is_noisy", False))
            tier_weight = float(rec.get("teacher_tier_weight", 1.0))
            self._records.append(
                (
                    str(rec.get("left", "")),
                    str(rec.get("right", "")),
                    str(rec.get("reading", "")),
                    tuple(candidates),
                    label,
                    vit_tuple,
                    tch_tuple,
                    style_prefix,
                    alt_tuple,
                    is_noisy,
                    tier_weight,
                )
            )

        if not self._records:
            raise ValueError("No valid Stage 2 N-best examples remained after filtering.")

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index: int) -> dict[str, Any]:
        (
            left,
            right,
            reading,
            candidates,
            label,
            vit_tuple,
            tch_tuple,
            style,
            alt_tuple,
            is_noisy,
            tier_weight,
        ) = self._records[index]
        cand_sequences: list[list[int]] = []
        cand_prefix_lens: list[int] = []

        if self._mode == "prose":
            assert self._bos_id is not None
            style_ids = build_prose_style_prefix_ids(self._tokenizer, style)
            prefix_ids, has_left = build_prose_prefix_ids(
                self._tokenizer,
                left,
                max_left_chars=self._max_left_chars,
                style=style,
            )
            pinned_prefix_len = 1 + len(style_ids)
            max_suffix_len = max(1, self._seq_len - pinned_prefix_len)
            for cand in candidates:
                suffix_ids = build_prose_candidate_ids(
                    self._tokenizer,
                    cand,
                    right,
                    has_left=has_left,
                    max_right_chars=self._max_right_chars,
                )
                if len(suffix_ids) > max_suffix_len:
                    suffix_ids = suffix_ids[:max_suffix_len]
                trimmed_prefix = truncate_prose_prefix_for_candidate(
                    prefix_ids,
                    cand_len=len(suffix_ids),
                    seq_len=self._seq_len,
                    bos_id=self._bos_id,
                    pinned_prefix_len=pinned_prefix_len,
                )
                cand_sequences.append(trimmed_prefix + suffix_ids)
                cand_prefix_lens.append(len(trimmed_prefix))
        else:
            effective_left = f"{style} {left}" if (style and left) else (style or left)
            prefix_text = format_fim_prefix(effective_left, right, reading)
            prefix_ids = self._tokenizer.encode(prefix_text, add_special_tokens=False)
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

        item: dict[str, Any] = {
            "sequences": cand_sequences,
            "prefix_lens": cand_prefix_lens,
            "label": label,
            "has_context": bool(left or right),
            "is_noisy": is_noisy,
            "teacher_tier_weight": tier_weight,
        }
        if vit_tuple is not None:
            item["viterbi_scores"] = list(vit_tuple)
        if tch_tuple is not None:
            item["teacher_scores"] = list(tch_tuple)
        if alt_tuple is not None:
            item["style_alt_indices"] = list(alt_tuple)
        return item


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

        batch_dict: dict[str, torch.Tensor] = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "cand_mask": cand_mask,
            "sample_indices": torch.tensor(sample_indices, dtype=torch.long),
            "cand_indices": torch.tensor(cand_indices, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
            "num_candidates": torch.tensor(num_candidates, dtype=torch.long),
        }

        batch_size = len(features)
        k_max = max(num_candidates)
        if any("viterbi_scores" in feat for feat in features):
            vit_mat = torch.zeros((batch_size, k_max), dtype=torch.float32)
            vit_mask = torch.zeros((batch_size,), dtype=torch.bool)
            for s_idx, feat in enumerate(features):
                vs = feat.get("viterbi_scores")
                if isinstance(vs, Sequence) and len(vs) == num_candidates[s_idx]:
                    vit_mat[s_idx, : len(vs)] = torch.tensor(vs, dtype=torch.float32)
                    vit_mask[s_idx] = True
            batch_dict["viterbi_scores"] = vit_mat
            batch_dict["viterbi_mask"] = vit_mask

        if any("teacher_scores" in feat for feat in features):
            tch_mat = torch.full((batch_size, k_max), PAD_SCORE_MASK, dtype=torch.float32)
            tch_mask = torch.zeros((batch_size,), dtype=torch.bool)
            for s_idx, feat in enumerate(features):
                ts = feat.get("teacher_scores")
                if isinstance(ts, Sequence) and len(ts) == num_candidates[s_idx]:
                    tch_mat[s_idx, : len(ts)] = torch.tensor(ts, dtype=torch.float32)
                    tch_mask[s_idx] = True
            batch_dict["teacher_scores"] = tch_mat
            batch_dict["teacher_mask"] = tch_mask

        if any("style_alt_indices" in feat for feat in features):
            alt_mask = torch.zeros((batch_size, k_max), dtype=torch.bool)
            for s_idx, feat in enumerate(features):
                alts = feat.get("style_alt_indices")
                if isinstance(alts, Sequence):
                    for a_idx in alts:
                        if 0 <= int(a_idx) < num_candidates[s_idx]:
                            alt_mask[s_idx, int(a_idx)] = True
            batch_dict["style_alt_mask"] = alt_mask

        batch_dict["has_context"] = torch.tensor(
            [bool(feat.get("has_context", False)) for feat in features],
            dtype=torch.bool,
        )
        batch_dict["is_noisy"] = torch.tensor(
            [bool(feat.get("is_noisy", False)) for feat in features],
            dtype=torch.bool,
        )
        batch_dict["teacher_tier_weight"] = torch.tensor(
            [float(feat.get("teacher_tier_weight", 1.0)) for feat in features],
            dtype=torch.float32,
        )

        return batch_dict


def _masked_row_zscore(values: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
    counts = valid_mask.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
    masked_vals = torch.where(valid_mask, values, 0.0)
    mean = masked_vals.sum(dim=-1, keepdim=True) / counts
    diff = torch.where(valid_mask, values - mean, 0.0)
    var = (diff * diff).sum(dim=-1, keepdim=True) / counts
    std = torch.sqrt(var)
    z = torch.where((std > 1e-6) & valid_mask, diff / std.clamp(min=1e-6), 0.0)
    return z


def _compute_viterbi_prior(
    score_matrix: torch.Tensor,
    valid_slots: torch.Tensor,
    *,
    viterbi_scores: torch.Tensor | None,
    viterbi_mask: torch.Tensor | None,
    fusion_cost_weight: float,
    fusion_cost_scale: float,
    fusion_rank_weight: float,
    use_context_adaptive_fusion: bool = False,
    has_context: torch.Tensor | None = None,
    is_noisy: torch.Tensor | None = None,
    fusion_cost_weight_with_context: float | None = None,
    fusion_cost_weight_noisy: float | None = None,
) -> torch.Tensor:
    """Compute Viterbi prior term for Stage 2 fusion.

    When ``use_context_adaptive_fusion=True`` (v6), mirrors Phase 3A's outlier-invariant
    raw-nat log-linear Bayesian fusion:
      - zero rank z-score bias
      - anchor on best (maximum) valid ``viterbi_scores`` per row (equivalent to ``minCost``)
      - per-row weight: ``noisy -> beta_noisy``, ``has_context -> beta_ctx``, ``else -> beta_clean``.
    """
    batch_size, k_max = score_matrix.shape
    prior = torch.zeros_like(score_matrix)

    if fusion_rank_weight != 0.0 and not use_context_adaptive_fusion:
        ranks = torch.arange(k_max, device=score_matrix.device, dtype=torch.float32).unsqueeze(0)
        inv_rank = 1.0 / (ranks + 1.0)
        prior = prior + fusion_rank_weight * _masked_row_zscore(
            inv_rank.expand(batch_size, k_max), valid_slots
        )

    if viterbi_scores is not None and (
        fusion_cost_weight != 0.0 or use_context_adaptive_fusion
    ):
        scale = max(float(fusion_cost_scale), 1.0)
        if use_context_adaptive_fusion:
            masked_vit = torch.where(valid_slots, viterbi_scores, -1e9)
            anchor_vit = masked_vit.max(dim=-1, keepdim=True).values
            delta_cost = ((viterbi_scores - anchor_vit) / scale).clamp(-20.0, 20.0)
            beta_clean = float(fusion_cost_weight)
            beta_ctx = (
                float(fusion_cost_weight_with_context)
                if fusion_cost_weight_with_context is not None
                else 0.25
            )
            beta_noisy = (
                float(fusion_cost_weight_noisy)
                if fusion_cost_weight_noisy is not None
                else 1.00
            )
            row_beta = torch.full(
                (batch_size,), beta_clean, dtype=torch.float32, device=score_matrix.device
            )
            if has_context is not None:
                row_beta = torch.where(has_context, beta_ctx, row_beta)
            if is_noisy is not None:
                row_beta = torch.where(is_noisy, beta_noisy, row_beta)
            if viterbi_mask is not None:
                delta_cost = delta_cost * viterbi_mask.float().unsqueeze(-1)
            delta_cost = torch.where(valid_slots, delta_cost, 0.0)
            prior = prior + row_beta.unsqueeze(-1) * delta_cost
        else:
            delta_cost = ((viterbi_scores - viterbi_scores[:, :1]) / scale).clamp(-20.0, 20.0)
            if viterbi_mask is not None:
                delta_cost = delta_cost * viterbi_mask.float().unsqueeze(-1)
            delta_cost = torch.where(valid_slots, delta_cost, 0.0)
            prior = prior + fusion_cost_weight * delta_cost
    return prior


def _compute_hard_negative_margin_loss(
    fused_scores: torch.Tensor,
    valid_slots: torch.Tensor,
    labels: torch.Tensor,
    *,
    style_alt_mask: torch.Tensor | None,
    hard_neg_margin: float,
    pad_mask_value: float,
) -> torch.Tensor | None:
    """Pairwise hinge margin loss between gold and hardest semantically wrong candidate."""
    if hard_neg_margin <= 0.0:
        return None
    batch_size, k_max = fused_scores.shape
    neg_mask = valid_slots.clone()
    neg_mask[torch.arange(batch_size, device=fused_scores.device), labels] = False
    if style_alt_mask is not None:
        neg_mask = neg_mask & (~style_alt_mask)
    has_neg = neg_mask.any(dim=-1)
    if not bool(has_neg.any()):
        return None
    neg_scores = torch.where(neg_mask, fused_scores, pad_mask_value)
    hardest_neg = neg_scores.max(dim=-1).values
    pos_scores = fused_scores.gather(1, labels.unsqueeze(1)).squeeze(1)
    hinge = F.relu(hard_neg_margin - (pos_scores - hardest_neg))
    return hinge[has_neg].mean()


def teacher_weights(
    probs: torch.Tensor,
    labels: torch.Tensor,
    valid: torch.Tensor,
    *,
    stop_on_mismatch: bool,
    threshold: float,
    entropy_weighting: bool,
) -> torch.Tensor:
    weights = torch.ones_like(probs[:, 0])
    if entropy_weighting:
        weights = weights - 0.5 * normalized_entropy(probs, valid)
    if stop_on_mismatch:
        best, pred = probs.max(dim=-1)
        gold = probs.gather(1, labels[:, None]).squeeze(1)
        weights = weights.masked_fill((pred != labels) & (best - gold > threshold), 0)
    return weights


def compute_stage2_loss_from_active_logits(
    active_logits: torch.Tensor,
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
    viterbi_scores: torch.Tensor | None = None,
    viterbi_mask: torch.Tensor | None = None,
    fusion_cost_weight: float = 0.0,
    fusion_cost_scale: float = 1000.0,
    fusion_rank_weight: float = 0.0,
    use_context_adaptive_fusion: bool = False,
    has_context: torch.Tensor | None = None,
    is_noisy: torch.Tensor | None = None,
    fusion_cost_weight_with_context: float | None = None,
    fusion_cost_weight_noisy: float | None = None,
    teacher_scores: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    teacher_tier_weight: torch.Tensor | None = None,
    teacher_kd_lambda: float = 0.0,
    teacher_tau: float = 1.0,
    stop_teacher_on_confident_mismatch: bool = True,
    teacher_mismatch_threshold: float = 0.2,
    teacher_entropy_weighting: bool = True,
    fusion_config: FusionConfig | None = None,
    ref_active_logits: torch.Tensor | None = None,
    ref_kl_lambda: float = 0.0,
    style_alt_mask: torch.Tensor | None = None,
    style_margin: float = 0.0,
    style_margin_lambda: float = 1.0,
    hard_neg_margin: float = 0.0,
    hard_neg_margin_lambda: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Memory- and compute-efficient Stage 2 loss operating strictly on active candidate logits."""
    if tau <= 0.0:
        raise ValueError(f"temperature_tau must be > 0, got {tau}.")

    active = cand_mask > 0.5
    shift_targets = input_ids[:, 1:]
    active_targets = shift_targets[active]
    active_logits_f = active_logits.float()

    neg_logp_active = F.cross_entropy(active_logits_f, active_targets, reduction="none")
    token_logp = torch.zeros_like(cand_mask, dtype=torch.float32)
    token_logp[active] = -neg_logp_active

    mask_f = cand_mask.float()
    cand_sum_logp = token_logp.sum(dim=-1)
    cand_lengths = mask_f.sum(dim=-1).clamp(min=1.0)
    flat_scores = cand_sum_logp / torch.pow(cand_lengths, alpha)

    batch_size = labels.size(0)
    k_max = int(cand_indices.max().item()) + 1
    score_matrix = torch.full(
        (batch_size, k_max),
        pad_mask_value,
        dtype=torch.float32,
        device=active_logits.device,
    )
    score_matrix[sample_indices, cand_indices] = flat_scores
    valid_slots = score_matrix > (pad_mask_value * 0.5)

    fused_scores = score_matrix
    if fusion_config is not None:
        raw = torch.zeros_like(score_matrix)
        lengths = torch.zeros_like(score_matrix)
        raw[sample_indices, cand_indices] = cand_sum_logp
        lengths[sample_indices, cand_indices] = cand_lengths
        costs = -viterbi_scores if viterbi_scores is not None else torch.zeros_like(raw)
        if viterbi_mask is not None:
            costs = costs.masked_fill(~viterbi_mask[:, None], 0)
        fused_scores = fuse_scores(
            raw,
            lengths,
            costs,
            fusion_config,
            valid_mask=valid_slots,
            has_context=has_context if has_context is not None else False,
            is_noisy=is_noisy if is_noisy is not None else False,
        ).masked_fill(~valid_slots, pad_mask_value)
    elif fusion_cost_weight != 0.0 or fusion_rank_weight != 0.0 or use_context_adaptive_fusion:
        prior = _compute_viterbi_prior(
            score_matrix,
            valid_slots,
            viterbi_scores=viterbi_scores,
            viterbi_mask=viterbi_mask,
            fusion_cost_weight=fusion_cost_weight,
            fusion_cost_scale=fusion_cost_scale,
            fusion_rank_weight=fusion_rank_weight,
            use_context_adaptive_fusion=use_context_adaptive_fusion,
            has_context=has_context,
            is_noisy=is_noisy,
            fusion_cost_weight_with_context=fusion_cost_weight_with_context,
            fusion_cost_weight_noisy=fusion_cost_weight_noisy,
        )
        fused_scores = torch.where(valid_slots, score_matrix + prior, pad_mask_value)

    use_capped_style = (
        style_margin > 0.0
        and style_alt_mask is not None
        and bool(style_alt_mask.any())
    )
    if use_capped_style:
        assert style_alt_mask is not None
        semantic_scores = torch.where(style_alt_mask, pad_mask_value, fused_scores)
        listwise_loss = F.cross_entropy(semantic_scores / tau, labels)
    else:
        listwise_loss = F.cross_entropy(fused_scores / tau, labels)

    is_positive = cand_indices == labels[sample_indices]
    pos_nll = (-cand_sum_logp[is_positive]) / cand_lengths[is_positive]
    lm_loss = pos_nll.mean()

    total_loss = listwise_loss + lm_lambda * lm_loss

    if hard_neg_margin > 0.0 and hard_neg_margin_lambda > 0.0:
        # R2-M2: gate hard_neg_margin to high-confidence teacher-agreed rows when teacher is present
        # so ambiguous zero-ctx runner-ups are not forced apart artificially.
        hn_valid = valid_slots
        if teacher_scores is not None and teacher_mask is not None and bool(teacher_mask.any()):
            t_full = teacher_scores.float().masked_fill(~valid_slots, -torch.inf)
            t_gold = t_full.gather(1, labels.unsqueeze(1)).squeeze(1)
            t_neg = t_full.scatter(1, labels.unsqueeze(1), -torch.inf).max(dim=-1).values
            t_confident = (t_gold - t_neg) >= 0.5
            # Allow rows without teacher (e.g. style_ortho) or with confident teacher agreement.
            allow_hn = (~teacher_mask) | t_confident
            if not bool(allow_hn.any()):
                hn_valid = None
            else:
                hn_valid = valid_slots & allow_hn.unsqueeze(1)
        if hn_valid is not None:
            margin_loss = _compute_hard_negative_margin_loss(
                fused_scores,
                hn_valid,
                labels,
                style_alt_mask=style_alt_mask if use_capped_style else None,
                hard_neg_margin=hard_neg_margin,
                pad_mask_value=pad_mask_value,
            )
            if margin_loss is not None:
                total_loss = total_loss + hard_neg_margin_lambda * margin_loss

    if use_capped_style:
        assert style_alt_mask is not None
        pos_scores = fused_scores.gather(1, labels.unsqueeze(1))
        hinge = F.relu(style_margin - (pos_scores - fused_scores))
        alt_f = style_alt_mask.float()
        alt_counts = alt_f.sum(dim=-1)
        has_alt = alt_counts > 0.5
        per_row_hinge = (hinge * alt_f).sum(dim=-1) / alt_counts.clamp(min=1.0)
        style_hinge_loss = per_row_hinge[has_alt].mean()
        total_loss = total_loss + style_margin_lambda * style_hinge_loss

    # C3 fix: mask out Teacher KD on style_orthography rows (style_alt_mask active) since
    # teachers are blind to style prefixes; Style-Bait rows have empty style_alt_mask so KD stays active.
    effective_teacher_mask = teacher_mask
    if effective_teacher_mask is not None and style_alt_mask is not None:
        effective_teacher_mask = effective_teacher_mask & (~style_alt_mask.any(dim=-1))

    if (
        teacher_kd_lambda > 0.0
        and teacher_scores is not None
        and effective_teacher_mask is not None
        and bool(effective_teacher_mask.any())
    ):
        valid = valid_slots[effective_teacher_mask]
        t_sel = teacher_scores[effective_teacher_mask].float().masked_fill(~valid, -torch.inf)
        s_sel = score_matrix[effective_teacher_mask]
        t_probs = F.softmax(t_sel / max(float(teacher_tau), 1e-4), dim=-1)
        s_logp = F.log_softmax(s_sel / tau, dim=-1)
        weights = teacher_weights(
            t_probs,
            labels[effective_teacher_mask],
            valid,
            stop_on_mismatch=stop_teacher_on_confident_mismatch,
            threshold=teacher_mismatch_threshold,
            entropy_weighting=teacher_entropy_weighting,
        )
        if teacher_tier_weight is not None:
            weights = weights * teacher_tier_weight[effective_teacher_mask].float()
        per_row_kl = F.kl_div(s_logp, t_probs, reduction="none").sum(-1)
        kd_loss = (weights * per_row_kl).mean()
        total_loss = total_loss + teacher_kd_lambda * kd_loss

    if ref_kl_lambda > 0.0 and ref_active_logits is not None and active_logits_f.numel() > 0:
        s_tok_lp = F.log_softmax(active_logits_f, dim=-1)
        r_tok_lp = F.log_softmax(ref_active_logits.float(), dim=-1)
        ref_kl = F.kl_div(s_tok_lp, r_tok_lp, log_target=True, reduction="batchmean")
        total_loss = total_loss + ref_kl_lambda * ref_kl

    return total_loss, listwise_loss, lm_loss, score_matrix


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
    viterbi_scores: torch.Tensor | None = None,
    viterbi_mask: torch.Tensor | None = None,
    fusion_cost_weight: float = 0.0,
    fusion_cost_scale: float = 1000.0,
    fusion_rank_weight: float = 0.0,
    teacher_scores: torch.Tensor | None = None,
    teacher_mask: torch.Tensor | None = None,
    teacher_tier_weight: torch.Tensor | None = None,
    teacher_kd_lambda: float = 0.0,
    teacher_tau: float = 1.0,
    stop_teacher_on_confident_mismatch: bool = True,
    teacher_mismatch_threshold: float = 0.2,
    teacher_entropy_weighting: bool = True,
    fusion_config: FusionConfig | None = None,
    has_context: torch.Tensor | None = None,
    is_noisy: torch.Tensor | None = None,
    ref_logits: torch.Tensor | None = None,
    ref_kl_lambda: float = 0.0,
    style_alt_mask: torch.Tensor | None = None,
    style_margin: float = 0.0,
    style_margin_lambda: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute Stage 2 Listwise CE (+ optional Viterbi fusion, Teacher KD, Ref KL) + positive LM loss."""
    active = cand_mask > 0.5
    return compute_stage2_loss_from_active_logits(
        logits[:, :-1, :][active],
        input_ids,
        cand_mask,
        sample_indices,
        cand_indices,
        labels,
        alpha=alpha,
        tau=tau,
        lm_lambda=lm_lambda,
        pad_mask_value=pad_mask_value,
        viterbi_scores=viterbi_scores,
        viterbi_mask=viterbi_mask,
        fusion_cost_weight=fusion_cost_weight,
        fusion_cost_scale=fusion_cost_scale,
        fusion_rank_weight=fusion_rank_weight,
        fusion_config=fusion_config,
        has_context=has_context,
        is_noisy=is_noisy,
        teacher_scores=teacher_scores,
        teacher_mask=teacher_mask,
        teacher_kd_lambda=teacher_kd_lambda,
        teacher_tau=teacher_tau,
        stop_teacher_on_confident_mismatch=stop_teacher_on_confident_mismatch,
        teacher_mismatch_threshold=teacher_mismatch_threshold,
        teacher_entropy_weighting=teacher_entropy_weighting,
        ref_active_logits=ref_logits[:, :-1, :][active] if ref_logits is not None else None,
        ref_kl_lambda=ref_kl_lambda,
        style_alt_mask=style_alt_mask,
        style_margin=style_margin,
        style_margin_lambda=style_margin_lambda,
    )


@torch.inference_mode()
def validation_hits_batched(
    model,
    tokenizer,
    rows: list[Row],
    config,
    fusion_config,
    device,
    dtype,
    *,
    eval_batch_size: int = 32,
    accepted_surfaces_per_row: Sequence[frozenset[str]] | None = None,
) -> tuple[list[bool], list[bool]]:
    """H1 fix: Batched GPU validation (<15s for 10.5k rows) returning (fused_hits, pure_lm_hits)."""
    was_training = model.training
    model.eval()
    n_rows = len(rows)
    fused_hits = [False] * n_rows
    pure_hits = [False] * n_rows
    t_val = time.perf_counter()
    try:
        if fusion_config is not None or config.mode != "prose":
            # Fallback to PyTorchFimScorer when custom FusionConfig or FIM mode is requested.
            scorer = PyTorchFimScorer(
                model,
                tokenizer,
                device=device,
                mode=config.mode,
                seq_len=config.seq_len,
                max_left_chars=config.max_left_chars,
                max_prose_right_chars=config.max_right_chars,
                max_right_chars=config.max_right_chars,
                alpha=0.0 if fusion_config else config.length_penalty_alpha,
            )
            with autocast_context(device, dtype):
                for idx, row in enumerate(rows):
                    if row.gold_idx < 0:
                        continue
                    if fusion_config:
                        raw_s, fused_s = scorer.score_with_fusion(
                            row.costs, fusion_config, is_noisy=row.noisy, **row.inputs()
                        )
                        p_idx = top1(raw_s)
                        f_idx = top1(fused_s)
                        if accepted_surfaces_per_row is not None:
                            acc = accepted_surfaces_per_row[idx]
                            pure_hits[idx] = 0 <= p_idx < len(row.candidates) and row.candidates[p_idx] in acc
                            fused_hits[idx] = 0 <= f_idx < len(row.candidates) and row.candidates[f_idx] in acc
                        else:
                            pure_hits[idx] = p_idx == row.gold_idx
                            fused_hits[idx] = f_idx == row.gold_idx
                    else:
                        scores = scorer.score_candidates(**row.inputs())
                        p_idx = top1(scores)
                        if accepted_surfaces_per_row is not None:
                            acc = accepted_surfaces_per_row[idx]
                            pure_hits[idx] = 0 <= p_idx < len(row.candidates) and row.candidates[p_idx] in acc
                        else:
                            pure_hits[idx] = p_idx == row.gold_idx
                        fused_hits[idx] = pure_hits[idx]
            return fused_hits, pure_hits

        bos_id = resolve_prose_bos_id(tokenizer)
        pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0)
        alpha = float(config.length_penalty_alpha)

        valid_indices = [i for i, r in enumerate(rows) if r.gold_idx >= 0 and len(r.candidates) >= 1]
        for b_start in range(0, len(valid_indices), eval_batch_size):
            b_idxs = valid_indices[b_start : b_start + eval_batch_size]
            flat_seqs: list[list[int]] = []
            flat_pref: list[int] = []
            samp_ids: list[int] = []
            cand_ids: list[int] = []
            k_max = 0
            for local_s, orig_i in enumerate(b_idxs):
                row = rows[orig_i]
                style_ids = build_prose_style_prefix_ids(tokenizer, row.style)
                prefix_ids, has_left = build_prose_prefix_ids(
                    tokenizer, row.left, max_left_chars=config.max_left_chars, style=row.style
                )
                pinned = 1 + len(style_ids)
                max_suf = max(1, config.seq_len - pinned)
                k_max = max(k_max, len(row.candidates))
                for c_idx, cand in enumerate(row.candidates):
                    suf = build_prose_candidate_ids(
                        tokenizer, cand, row.right, has_left=has_left, max_right_chars=config.max_right_chars
                    )
                    if len(suf) > max_suf:
                        suf = suf[:max_suf]
                    pref = truncate_prose_prefix_for_candidate(
                        prefix_ids, cand_len=len(suf), seq_len=config.seq_len, bos_id=bos_id, pinned_prefix_len=pinned
                    )
                    flat_seqs.append(pref + suf)
                    flat_pref.append(len(pref))
                    samp_ids.append(local_s)
                    cand_ids.append(c_idx)

            n_tot = len(flat_seqs)
            max_len = max(len(s) for s in flat_seqs)
            inp = torch.full((n_tot, max_len), pad_id, dtype=torch.long)
            attn = torch.zeros((n_tot, max_len), dtype=torch.long)
            cmask = torch.zeros((n_tot, max_len - 1), dtype=torch.float32)
            for r_i, (seq, p_len) in enumerate(zip(flat_seqs, flat_pref, strict=True)):
                sl = len(seq)
                inp[r_i, :sl] = torch.tensor(seq, dtype=torch.long)
                attn[r_i, :sl] = 1
                if sl - 1 > p_len - 1:
                    cmask[r_i, p_len - 1 : sl - 1] = 1.0

            inp_d = inp.to(device)
            attn_d = attn.to(device)
            cmask_d = cmask.to(device)
            active = cmask_d > 0.5
            with autocast_context(device, dtype):
                hidden = model.model(
                    input_ids=inp_d, attention_mask=attn_d, use_cache=False
                ).last_hidden_state[:, :-1, :]
                act_logits = model.lm_head(hidden[active]).float()

            act_targets = inp_d[:, 1:][active]
            neg_lp = F.cross_entropy(act_logits, act_targets, reduction="none")
            tok_lp = torch.zeros_like(cmask_d, dtype=torch.float32)
            tok_lp[active] = -neg_lp
            cand_sum = tok_lp.sum(dim=-1)
            cand_len = cmask_d.sum(dim=-1).clamp(min=1.0)
            cand_score = cand_sum / (cand_len.pow(alpha) if alpha != 0.0 else 1.0)

            bs = len(b_idxs)
            s_mat = torch.full((bs, k_max), PAD_SCORE_MASK, dtype=torch.float32, device=device)
            v_slots = torch.zeros((bs, k_max), dtype=torch.bool, device=device)
            s_idx_t = torch.tensor(samp_ids, dtype=torch.long, device=device)
            c_idx_t = torch.tensor(cand_ids, dtype=torch.long, device=device)
            s_mat[s_idx_t, c_idx_t] = cand_score
            v_slots[s_idx_t, c_idx_t] = True

            pure_preds = s_mat.argmax(dim=-1).cpu().tolist()
            if config.use_viterbi_fusion:
                vit_mat = torch.zeros((bs, k_max), dtype=torch.float32)
                has_ctx = torch.tensor([rows[i].context for i in b_idxs], dtype=torch.bool)
                is_n = torch.tensor([rows[i].noisy for i in b_idxs], dtype=torch.bool)
                for local_s, orig_i in enumerate(b_idxs):
                    cs = rows[orig_i].costs
                    vit_mat[local_s, : len(cs)] = torch.tensor([-c for c in cs], dtype=torch.float32)
                prior = _compute_viterbi_prior(
                    s_mat,
                    v_slots,
                    viterbi_scores=vit_mat.to(device),
                    viterbi_mask=None,
                    fusion_cost_weight=config.fusion_cost_weight,
                    fusion_cost_scale=config.fusion_cost_scale,
                    fusion_rank_weight=config.fusion_rank_weight,
                    use_context_adaptive_fusion=config.use_context_adaptive_fusion,
                    has_context=has_ctx.to(device),
                    is_noisy=is_n.to(device),
                    fusion_cost_weight_with_context=config.fusion_cost_weight_with_context,
                    fusion_cost_weight_noisy=config.fusion_cost_weight_noisy,
                )
                fused_preds = torch.where(v_slots, s_mat + prior, PAD_SCORE_MASK).argmax(dim=-1).cpu().tolist()
            else:
                fused_preds = pure_preds

            for local_s, orig_i in enumerate(b_idxs):
                if accepted_surfaces_per_row is not None:
                    acc = accepted_surfaces_per_row[orig_i]
                    cands_i = rows[orig_i].candidates
                    p_i = pure_preds[local_s]
                    f_i = fused_preds[local_s]
                    pure_hits[orig_i] = 0 <= p_i < len(cands_i) and cands_i[p_i] in acc
                    fused_hits[orig_i] = 0 <= f_i < len(cands_i) and cands_i[f_i] in acc
                else:
                    g = rows[orig_i].gold_idx
                    pure_hits[orig_i] = pure_preds[local_s] == g
                    fused_hits[orig_i] = fused_preds[local_s] == g

        elapsed = max(time.perf_counter() - t_val, 1e-6)
        print(
            f"[val-batched] {n_rows:,} rows in {elapsed:.1f}s ({n_rows / elapsed:.1f} rows/s) | "
            f"pure={sum(pure_hits) / max(1, n_rows) * 100:.2f}% | fused={sum(fused_hits) / max(1, n_rows) * 100:.2f}%",
            flush=True,
        )
    finally:
        model.train(was_training)
    return fused_hits, pure_hits


@torch.inference_mode()
def validation_hits(model, tokenizer, rows: list[Row], config, fusion_config, device, dtype):
    """Backward-compatible wrapper returning fused hits via batched GPU validation."""
    fused_hits, _ = validation_hits_batched(model, tokenizer, rows, config, fusion_config, device, dtype)
    return fused_hits


def validation_metrics(rows, hits, reference):
    metrics = paired_metrics(rows, hits, reference)
    empty_hits = [int(hit) for row, hit in zip(rows, hits, strict=True) if not row.context]
    return {
        "val_fused_top1": metrics["strict"],
        "val_empty_top1": sum(empty_hits) / len(empty_hits) if empty_hits else None,
        "val_harm": metrics["harm"],
    }


def train_stage2(config: Stage2Config) -> Stage2TrainResult:
    """Run Stage 2 Listwise fine-tuning and save the final HF checkpoint."""
    t_fn_start = time.perf_counter()
    if config.gradient_accumulation_steps < 1:
        raise ValueError("gradient_accumulation_steps must be >= 1.")
    if config.batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    if config.val_input_paths and min(config.eval_every_steps, config.early_stop_patience) < 1:
        raise ValueError("Validation interval and patience must be positive")
    fusion = (
        FusionConfig.from_yaml(config.fusion_config_path) if config.fusion_config_path else None
    )
    val_slices: list[tuple[str, int, int]] = []
    val_rows: list[Row] = []
    for path in config.val_input_paths:
        start_i = len(val_rows)
        loaded = load_rows(path)
        val_rows.extend(loaded)
        val_slices.append((path.stem, start_i, len(val_rows)))
    set_seed(config.seed)
    device = select_device(config.device)
    dtype = torch.bfloat16 if device.type == "mps" else get_default_dtype(device)

    tokenizer = load_tokenizer(config.tokenizer_dir)
    pq_files = _resolve_stage2_parquet_files(config.input_paths)
    if pq_files:
        ipc_dir = config.arrow_ipc_cache_dir or (config.output_dir / "_stage2_arrow_ipc")
        dataset: Dataset[dict[str, Any]] = Stage2ArrowMmapDataset(
            parquet_files=pq_files,
            ipc_cache_dir=ipc_dir,
            tokenizer=tokenizer,
            mode=config.mode,
            seq_len=config.seq_len,
            max_candidates=config.max_candidates,
            max_left_chars=config.max_left_chars,
            max_right_chars=config.max_right_chars,
        )
    else:
        records = load_stage2_records(config.input_paths)
        dataset = Stage2ListwiseDataset(
            records=records,
            tokenizer=tokenizer,
            mode=config.mode,
            seq_len=config.seq_len,
            max_candidates=config.max_candidates,
            max_left_chars=config.max_left_chars,
            max_right_chars=config.max_right_chars,
        )
        del records
    collator = Stage2ListwiseCollator(tokenizer=tokenizer, seq_len=config.seq_len)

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

    if config.resume_from_checkpoint is not None and config.lineage_metadata is not None:
        exp_step: int | None = None
        if config.resume_from_checkpoint.name.startswith("checkpoint-"):
            exp_step = parse_canonical_checkpoint_step(config.resume_from_checkpoint.name)
            if exp_step is None:
                raise RuntimeError(
                    f"Refusing to resume Stage 2 from non-canonical checkpoint dir: {config.resume_from_checkpoint}"
                )
        verify_checkpoint_lineage(
            config.resume_from_checkpoint,
            expected_lineage=config.lineage_metadata,
            expected_step=exp_step,
            max_allowed_step=total_steps,
            require_training_state=True,
        )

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
    # Keep trainable master weights in FP32 so small AdamW updates (~1.5e-5)
    # do not underflow when resuming from BF16 checkpoints; forward/backward use autocast.
    model.to(device=device, dtype=torch.float32)
    model.train()
    num_params = count_parameters(model)

    ref_model: LlamaForCausalLM | None = None
    if config.ref_kl_lambda > 0.0 or (val_rows and config.eval_baseline_model_path is None):
        if config.ref_model_path is not None:
            ref_model = load_or_init_model(
                config.ref_model_path,
                tokenizer=tokenizer,
                overrides=config.model_overrides,
            )
        else:
            ref_model = (
                copy.deepcopy(model)
                if not config.resume_from_checkpoint
                else load_or_init_model(
                    config.model_path_or_config,
                    tokenizer=tokenizer,
                    overrides=config.model_overrides,
                )
            )
        ref_model.to(device=device, dtype=dtype)
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

    ref_hits: list[bool] = []
    ref_pure_hits: list[bool] = []
    if val_rows:
        # V4-H1: Allow decoupling --ref-model (e.g. Stage 1.5 for Ref-KL) from
        # --eval-baseline-model (e.g. Base V6 for true W/L/Harm tracking).
        if config.eval_baseline_model_path is not None:
            eval_base = load_or_init_model(
                config.eval_baseline_model_path,
                tokenizer=tokenizer,
                overrides=config.model_overrides,
            ).to(device=device, dtype=dtype).eval()
            ref_hits, ref_pure_hits = validation_hits_batched(
                eval_base, tokenizer, val_rows, config, fusion, device, dtype
            )
            del eval_base
            if device.type == "cuda":
                torch.cuda.empty_cache()
        else:
            ref_hits, ref_pure_hits = validation_hits_batched(
                ref_model, tokenizer, val_rows, config, fusion, device, dtype
            )
        if config.ref_kl_lambda <= 0:
            ref_model = None

    optimizer = create_optimizer(
        model,
        lr=config.max_lr,
        weight_decay=config.weight_decay,
        embed_lr_scale=config.embed_lr_scale,
        freeze_embeddings=config.freeze_embeddings,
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
    consumed_samples = 0
    best_step = None
    best_score = -1.0
    stale = 0

    if config.resume_from_checkpoint is not None:
        restored = load_training_state(
            config.resume_from_checkpoint,
            optimizer=optimizer,
            scheduler=scheduler,
            device=device,
        )
        global_step = restored["global_step"]
        loss_history = restored["loss_history"]
        extra = restored.get("extra_state") or {}
        consumed_samples = int(extra.get("consumed_samples", 0))
        best_score = float(extra.get("best_score", -1.0))
        best_step = extra.get("best_step", None)
        stale = int(extra.get("stale", 0))

    # Reconcile best_score / best_step against on-disk best/best_metric.json so resuming after
    # eval_every_steps < save_every_steps (or a crash between best/ and checkpoint-N) never
    # overwrites a superior on-disk best/ checkpoint with a worse score!
    disk_bm_path = config.output_dir / "best" / "best_metric.json"
    if disk_bm_path.is_file():
        try:
            disk_bm = json.loads(disk_bm_path.read_text(encoding="utf-8"), parse_constant=_reject_json_constant)
        except Exception as exc:
            raise RuntimeError(f"Corrupted Stage 2 best_metric.json ({disk_bm_path}): {exc}") from exc
        if isinstance(disk_bm, Mapping):
            lineage_ok = (
                config.lineage_metadata is None
                or not diff_lineage(disk_bm.get("lineage"), config.lineage_metadata)
            )
            disk_score_raw = disk_bm.get("val_fused_top1")
            disk_step_raw = disk_bm.get("step")
            if lineage_ok and _is_nonbool_finite_float(disk_score_raw):
                disk_score = float(disk_score_raw)
                if disk_score > best_score:
                    best_score = disk_score
                    if _is_nonbool_int(disk_step_raw) and int(disk_step_raw) >= 1:
                        best_step = int(disk_step_raw)

    use_grad_scaler = device.type == "cuda" and dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    n_items = len(dataset)
    epoch_idx = consumed_samples // max(1, n_items)
    offset_in_epoch = consumed_samples % max(1, n_items)

    def _make_stage2_loader(ep: int, start_offset: int) -> DataLoader[Any]:
        g = torch.Generator()
        g.manual_seed(config.seed + ep)
        perm = torch.randperm(n_items, generator=g).tolist()
        indices = perm[start_offset:]
        sub = torch.utils.data.Subset(dataset, indices)
        nw = 2 if device.type == "cuda" else 0
        dl_kwargs: dict[str, Any] = {
            "batch_size": config.batch_size,
            "shuffle": False,
            "drop_last": False,
            "collate_fn": collator,
            "num_workers": nw,
            "pin_memory": (device.type == "cuda"),
        }
        if nw > 0:
            dl_kwargs["worker_init_fn"] = _stage2_worker_init
            dl_kwargs["persistent_workers"] = False
        return DataLoader(sub, **dl_kwargs)

    optimizer.zero_grad(set_to_none=True)
    micro_step = 0
    accum_total = 0.0
    accum_list = 0.0
    accum_lm = 0.0
    train_start_time = time.perf_counter()
    start_step = global_step
    print(
        f"[stage2] starting ({config.mode}) on {device} ({dtype}) | "
        f"records={n_items:,} | params={num_params:,} | "
        f"batch={config.batch_size}x{config.gradient_accumulation_steps} | "
        f"total_steps={total_steps:,} | resume_step={global_step:,} | consumed={consumed_samples:,}",
        flush=True,
    )

    if config.step_budget_cb is not None:
        setup_s = max(0.0, time.perf_counter() - t_fn_start)
        if setup_s > 0.0:
            config.step_budget_cb(global_step, total_steps, setup_s, is_overhead=True)

    validation_history = []
    stopped = False
    last_budget_ts = time.perf_counter()
    try:
        while global_step < total_steps and not stopped:
            t_dl = time.perf_counter()
            dataloader = _make_stage2_loader(epoch_idx, offset_in_epoch)
            dl_s = max(0.0, time.perf_counter() - t_dl)
            if config.step_budget_cb is not None and dl_s > 0.0:
                config.step_budget_cb(global_step, total_steps, dl_s, is_overhead=True)
            last_budget_ts = time.perf_counter()
            epoch_idx += 1
            offset_in_epoch = 0
            for batch in dataloader:
                consumed_samples += int(batch["labels"].shape[0])
                input_ids = batch["input_ids"].to(device, non_blocking=(device.type == "cuda"))
                attention_mask = batch["attention_mask"].to(device, non_blocking=(device.type == "cuda"))
                cand_mask = batch["cand_mask"].to(device, non_blocking=(device.type == "cuda"))
                sample_indices = batch["sample_indices"].to(device, non_blocking=(device.type == "cuda"))
                cand_indices = batch["cand_indices"].to(device, non_blocking=(device.type == "cuda"))
                labels = batch["labels"].to(device, non_blocking=(device.type == "cuda"))
                viterbi_scores = (
                    batch["viterbi_scores"].to(device) if "viterbi_scores" in batch else None
                )
                viterbi_mask = (
                    batch["viterbi_mask"].to(device) if "viterbi_mask" in batch else None
                )
                teacher_scores = (
                    batch["teacher_scores"].to(device) if "teacher_scores" in batch else None
                )
                teacher_mask = (
                    batch["teacher_mask"].to(device) if "teacher_mask" in batch else None
                )
                teacher_tier_weight = (
                    batch["teacher_tier_weight"].to(device) if "teacher_tier_weight" in batch else None
                )
                style_alt_mask = (
                    batch["style_alt_mask"].to(device) if "style_alt_mask" in batch else None
                )
                has_context = (
                    batch["has_context"].to(device) if "has_context" in batch else None
                )
                is_noisy = batch["is_noisy"].to(device) if "is_noisy" in batch else None

                active_mask = cand_mask > 0.5
                ref_active_logits: torch.Tensor | None = None
                if ref_model is not None:
                    with torch.no_grad(), autocast_context(device, dtype):
                        ref_hidden = ref_model.model(
                            input_ids=input_ids,
                            attention_mask=attention_mask,
                            use_cache=False,
                        ).last_hidden_state[:, :-1, :]
                        ref_active_logits = ref_model.lm_head(ref_hidden[active_mask])

                with autocast_context(device, dtype):
                    stu_hidden = model.model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).last_hidden_state[:, :-1, :]
                    stu_active_logits = model.lm_head(stu_hidden[active_mask])
                    total_loss, listwise_loss, lm_loss, _ = compute_stage2_loss_from_active_logits(
                        active_logits=stu_active_logits,
                        input_ids=input_ids,
                        cand_mask=cand_mask,
                        sample_indices=sample_indices,
                        cand_indices=cand_indices,
                        labels=labels,
                        alpha=config.length_penalty_alpha,
                        tau=config.temperature_tau,
                        lm_lambda=config.lm_loss_lambda,
                        viterbi_scores=viterbi_scores,
                        viterbi_mask=viterbi_mask,
                        fusion_cost_weight=(
                            config.fusion_cost_weight if config.use_viterbi_fusion else 0.0
                        ),
                        fusion_cost_scale=config.fusion_cost_scale,
                        fusion_rank_weight=(
                            config.fusion_rank_weight if config.use_viterbi_fusion else 0.0
                        ),
                        use_context_adaptive_fusion=(
                            config.use_context_adaptive_fusion and config.use_viterbi_fusion
                        ),
                        has_context=has_context,
                        is_noisy=is_noisy,
                        fusion_cost_weight_with_context=config.fusion_cost_weight_with_context,
                        fusion_cost_weight_noisy=config.fusion_cost_weight_noisy,
                        teacher_scores=teacher_scores,
                        teacher_mask=teacher_mask,
                        teacher_tier_weight=teacher_tier_weight,
                        teacher_kd_lambda=config.teacher_kd_lambda,
                        teacher_tau=config.teacher_tau,
                        stop_teacher_on_confident_mismatch=config.stop_teacher_on_confident_mismatch,
                        teacher_mismatch_threshold=config.teacher_mismatch_threshold,
                        teacher_entropy_weighting=config.teacher_entropy_weighting,
                        fusion_config=fusion,
                        ref_active_logits=ref_active_logits,
                        ref_kl_lambda=config.ref_kl_lambda,
                        style_alt_mask=style_alt_mask,
                        style_margin=config.style_margin,
                        style_margin_lambda=config.style_margin_lambda,
                        hard_neg_margin=config.hard_neg_margin,
                        hard_neg_margin_lambda=config.hard_neg_margin_lambda,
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

                    if global_step % 100 == 0 or global_step == total_steps:
                        elapsed = max(time.perf_counter() - train_start_time, 1e-6)
                        done_steps = max(global_step - start_step, 1)
                        steps_per_sec = done_steps / elapsed
                        eta_min = max(total_steps - global_step, 0) / max(steps_per_sec, 1e-6) / 60.0
                        cur_lr = scheduler.get_last_lr()[0]
                        print(
                            f"[stage2] step={global_step}/{total_steps} ({global_step/total_steps*100:.1f}%) | "
                            f"loss={loss_history[-1]:.4f} | list={listwise_history[-1]:.4f} | "
                            f"lm={lm_history[-1]:.4f} | lr={cur_lr:.2e} | "
                            f"{steps_per_sec:.2f} step/s | eta={eta_min:.1f}m",
                            flush=True,
                        )

                    # Run validation BEFORE checkpoint save so best_score/best_step/stale are synchronized!
                    if val_rows and (
                        global_step % config.eval_every_steps == 0 or global_step == total_steps
                    ):
                        hits, pure_hits = validation_hits_batched(
                            model, tokenizer, val_rows, config, fusion, device, dtype
                        )
                        metrics = validation_metrics(val_rows, hits, ref_hits)
                        val_pure_top1 = sum(pure_hits) / max(1, len(val_rows))
                        per_slice: dict[str, dict[str, Any]] = {}
                        for sname, s0, s1 in val_slices:
                            if s1 > s0:
                                sm = paired_metrics(val_rows[s0:s1], hits[s0:s1], ref_hits[s0:s1])
                                pm = paired_metrics(val_rows[s0:s1], pure_hits[s0:s1], ref_pure_hits[s0:s1])
                                per_slice[sname] = {
                                    "fused": round(sm["strict"], 4),
                                    "pure": round(pm["strict"], 4),
                                    "w": sm["wins"],
                                    "l": sm["losses"],
                                    "pure_w": pm["wins"],
                                    "pure_l": pm["losses"],
                                }
                        validation_history.append({"step": global_step, **metrics})
                        rich_entry = {
                            "step": global_step,
                            **metrics,
                            "val_pure_top1": val_pure_top1,
                            "slices": per_slice,
                        }
                        print(f"[stage2] {json.dumps(rich_entry, ensure_ascii=False)}", flush=True)
                        config.output_dir.mkdir(parents=True, exist_ok=True)
                        with (config.output_dir / "validation_slices_history.jsonl").open("a", encoding="utf-8") as sf:
                            sf.write(json.dumps(rich_entry, ensure_ascii=False) + "\n")
                        if metrics["val_fused_top1"] > best_score:
                            best_score = metrics["val_fused_top1"]
                            stale = 0
                            best_step = global_step
                            best_tmp = config.output_dir / ".best.tmp"
                            shutil.rmtree(best_tmp, ignore_errors=True)
                            save_hf_checkpoint(
                                model,
                                tokenizer,
                                best_tmp,
                                source_tokenizer_dir=config.tokenizer_dir,
                            )
                            if config.lineage_metadata is not None:
                                write_checkpoint_lineage(
                                    best_tmp,
                                    lineage=config.lineage_metadata,
                                    global_step=global_step,
                                    checkpoint_kind="best",
                                )
                            best_metric_payload: dict[str, Any] = {
                                "step": int(global_step),
                                "val_fused_top1": float(best_score),
                            }
                            if config.lineage_metadata is not None:
                                best_metric_payload["lineage"] = dict(config.lineage_metadata)
                            atomic_write_json(best_tmp / "best_metric.json", best_metric_payload)
                            atomic_replace_dir(best_tmp, config.output_dir / "best")
                        else:
                            stale += 1
                            stopped = stale >= config.early_stop_patience

                    def _save_stage2_step_ckpt(step_idx: int) -> None:
                        ckpt_dir = config.output_dir / f"checkpoint-{step_idx}"
                        tmp_dir = config.output_dir / f".checkpoint-{step_idx}.tmp"
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                        extra_st: dict[str, Any] = {
                            "consumed_samples": consumed_samples,
                            "best_score": best_score,
                            "best_step": best_step,
                            "stale": stale,
                        }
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
                        _save_stage2_step_ckpt(global_step)
                        saved_now = True

                    budget_cadence = config.save_every_steps if config.save_every_steps > 0 else 500
                    now_ts = time.perf_counter()
                    is_first_step = global_step == start_step + 1
                    heartbeat_due = (now_ts - last_budget_ts) >= 60.0
                    if config.step_budget_cb is not None and (
                        is_first_step or heartbeat_due or global_step % budget_cadence == 0 or global_step == total_steps or stopped
                    ):
                        delta_s = now_ts - last_budget_ts
                        last_budget_ts = now_ts
                        try:
                            config.step_budget_cb(
                                global_step,
                                global_step if stopped else total_steps,
                                delta_s,
                                is_overhead=is_first_step,
                            )
                        except Exception:
                            if not saved_now and global_step > start_step:
                                _save_stage2_step_ckpt(global_step)
                            raise

                    if stopped or global_step >= total_steps:
                        break

    finally:
        if config.step_budget_cb is not None:
            rem_s = max(0.0, time.perf_counter() - last_budget_ts)
            if rem_s > 0.0:
                try:
                    config.step_budget_cb(global_step, total_steps, rem_s, record_only=True)
                except Exception:
                    pass

    final_extra: dict[str, Any] = {
        "consumed_samples": consumed_samples,
        "best_score": best_score,
        "best_step": best_step,
        "stale": stale,
    }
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
        best_step=best_step,
        validation_history=validation_history,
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
    parser.add_argument("--val-input", "--val-input-paths", type=Path, nargs="+")
    parser.add_argument("--fusion-config", type=Path, dest="fusion_config_path")
    parser.add_argument("--eval-every-steps", type=int)
    parser.add_argument("--early-stop-patience", type=int)
    parser.add_argument("--embed-lr-scale", type=float)
    parser.add_argument("--freeze-embeddings", action=argparse.BooleanOptionalAction)
    parser.add_argument("--teacher-mismatch-threshold", type=float)
    parser.add_argument(
        "--stop-teacher-on-confident-mismatch", action=argparse.BooleanOptionalAction
    )
    parser.add_argument("--teacher-entropy-weighting", action=argparse.BooleanOptionalAction)
    parser.add_argument("--mode", choices=("fim", "prose"), default=None)
    parser.add_argument("--seq-len", type=int, default=None)
    parser.add_argument("--max-left-chars", type=int, default=None)
    parser.add_argument("--max-right-chars", type=int, default=None)
    parser.add_argument("--max-candidates", type=int, default=None)
    parser.add_argument("--alpha", type=float, default=None)
    parser.add_argument("--tau", type=float, default=None)
    parser.add_argument("--lm-lambda", type=float, default=None)
    parser.add_argument("--teacher-kd-lambda", type=float, default=None)
    parser.add_argument("--ref-kl-lambda", type=float, default=None)
    parser.add_argument("--use-viterbi-fusion", action="store_true", default=None)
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
    if args.val_input:
        overrides["val_input_paths"] = tuple(args.val_input)
    for key in (
        "fusion_config_path",
        "eval_every_steps",
        "early_stop_patience",
        "embed_lr_scale",
        "freeze_embeddings",
        "teacher_mismatch_threshold",
        "stop_teacher_on_confident_mismatch",
        "teacher_entropy_weighting",
    ):
        if getattr(args, key) is not None:
            overrides[key] = getattr(args, key)
    if args.mode is not None:
        overrides["mode"] = args.mode
    if args.seq_len is not None:
        overrides["seq_len"] = args.seq_len
    if args.max_left_chars is not None:
        overrides["max_left_chars"] = args.max_left_chars
    if args.max_right_chars is not None:
        overrides["max_right_chars"] = args.max_right_chars
    if args.max_candidates is not None:
        overrides["max_candidates"] = args.max_candidates
    if args.alpha is not None:
        overrides["length_penalty_alpha"] = args.alpha
    if args.tau is not None:
        overrides["temperature_tau"] = args.tau
    if args.lm_lambda is not None:
        overrides["lm_loss_lambda"] = args.lm_lambda
    if args.teacher_kd_lambda is not None:
        overrides["teacher_kd_lambda"] = args.teacher_kd_lambda
    if args.ref_kl_lambda is not None:
        overrides["ref_kl_lambda"] = args.ref_kl_lambda
    if args.use_viterbi_fusion is not None:
        overrides["use_viterbi_fusion"] = args.use_viterbi_fusion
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
