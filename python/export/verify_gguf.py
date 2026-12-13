"""GGUF tokenizer metadata patching, verification, and Python export helpers."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import gguf

from python.export.prune_vocab import V3_CONTROL_TOKENS
from python.tokenizer.train_tokenizer import (
    DEFAULT_BOS_TOKEN,
    DEFAULT_EOS_TOKEN,
    DEFAULT_PAD_TOKEN,
    DEFAULT_UNK_TOKEN,
    FIM_SPECIAL_TOKENS,
    load_tokenizer,
)
from python.train.prose import encode_prose_segment

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LLAMA_CPP_DIR = REPO_ROOT / "third_party" / "llama.cpp"

NAZUNA_V3_MODES_KEY = "nazuna.v3.modes"
NAZUNA_V3_MODES_VALUE = "prose,spm_fim,convert"

DEFAULT_SMOKE_PROMPTS: tuple[str, ...] = (
    "<PRE>昨日<SUF>へ行った<READ>はし<MID>橋<END>",
    "<PRE><SUF><READ>はし<MID>箸<END>",
    "<PRE>東京駅の近くで<SUF>を食べた。<READ>らーめん<MID>ラーメン<END>",
)

DEFAULT_PROSE_SMOKE_PROMPTS: tuple[str, ...] = (
    "昨日は橋を渡って帰った。",
    "「おはようございます」、と言った。",
    "縦五十メートル、横三十メートルのプール",
)

DEFAULT_V3_INJECTION_PROMPTS: tuple[str, ...] = (
    "<PRE>昨日<SUF>へ行った",
    "[表記:標準]昨日は晴れ",
    "<YOMI_IN>はし<YOMI_OUT>橋<END>",
)


@dataclass(frozen=True)
class LlamaCppPaths:
    """Resolved paths to ``llama.cpp`` conversion and quantization tools."""

    root_dir: Path
    convert_script: Path
    quantize_bin: Path
    tokenize_bin: Path

    @property
    def can_convert(self) -> bool:
        return self.convert_script.is_file()

    @property
    def can_quantize(self) -> bool:
        return self.quantize_bin.is_file()

    @property
    def can_tokenize(self) -> bool:
        return self.tokenize_bin.is_file()

    @property
    def is_ready(self) -> bool:
        return self.can_convert and self.can_quantize


def find_llama_cpp_paths(llama_cpp_dir: str | Path | None = None) -> LlamaCppPaths:
    """Locate ``llama.cpp`` tools using ``llama_cpp_dir``, ``LLAMA_CPP_DIR``, or default vendor path."""
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    root = Path(llama_cpp_dir or env_dir or DEFAULT_LLAMA_CPP_DIR)

    env_build = os.environ.get("LLAMA_CPP_BUILD_DIR")
    build_dir = Path(env_build) if env_build else root / "build"

    bin_candidates = [build_dir / "bin", build_dir]

    def _find_bin(name: str) -> Path:
        for directory in bin_candidates:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        return build_dir / "bin" / name

    return LlamaCppPaths(
        root_dir=root,
        convert_script=root / "convert_hf_to_gguf.py",
        quantize_bin=_find_bin("llama-quantize"),
        tokenize_bin=_find_bin("llama-tokenize"),
    )


def _add_field_to_writer(writer: gguf.GGUFWriter, key: str, field: gguf.ReaderField) -> None:
    val = field.contents()
    ftype = field.types[0]
    if ftype == gguf.GGUFValueType.ARRAY:
        writer.add_array(key, val)
    elif ftype == gguf.GGUFValueType.STRING:
        writer.add_string(key, val)
    elif ftype == gguf.GGUFValueType.BOOL:
        writer.add_bool(key, val)
    elif ftype == gguf.GGUFValueType.UINT8:
        writer.add_uint8(key, val)
    elif ftype == gguf.GGUFValueType.INT8:
        writer.add_int8(key, val)
    elif ftype == gguf.GGUFValueType.UINT16:
        writer.add_uint16(key, val)
    elif ftype == gguf.GGUFValueType.INT16:
        writer.add_int16(key, val)
    elif ftype == gguf.GGUFValueType.UINT32:
        writer.add_uint32(key, val)
    elif ftype == gguf.GGUFValueType.INT32:
        writer.add_int32(key, val)
    elif ftype == gguf.GGUFValueType.FLOAT32:
        writer.add_float32(key, val)
    elif ftype == gguf.GGUFValueType.UINT64:
        writer.add_uint64(key, val)
    elif ftype == gguf.GGUFValueType.INT64:
        writer.add_int64(key, val)
    elif ftype == gguf.GGUFValueType.FLOAT64:
        writer.add_float64(key, val)
    else:
        raise TypeError(f"Unsupported GGUF value type {ftype} for key {key!r}.")


def patch_gguf_tokenizer_metadata(
    src_gguf: str | Path,
    dst_gguf: str | Path | None = None,
    *,
    special_tokens: Sequence[str] | None = FIM_SPECIAL_TOKENS,
) -> Path:
    """Patch GGUF tokenizer metadata for exact SentencePiece/HF parity in ``llama.cpp``.

    Sets ``tokenizer.ggml.model="t5"`` (UGM Viterbi DP) and disables automatic dummy
    space prefixing and BOS/EOS insertion. When ``special_tokens`` is provided (or
    auto-detected for FIM models when ``special_tokens=None``), marks those tokens as
    ``CONTROL``.
    """
    src_path = Path(src_gguf)
    if not src_path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {src_path}")

    in_place = dst_gguf is None or Path(dst_gguf).resolve() == src_path.resolve()
    if in_place:
        fd, tmp_name = tempfile.mkstemp(suffix=".gguf", dir=str(src_path.parent))
        os.close(fd)
        write_path = Path(tmp_name)
    else:
        write_path = Path(dst_gguf)  # type: ignore[arg-type]
        write_path.parent.mkdir(parents=True, exist_ok=True)

    try:
        reader = gguf.GGUFReader(str(src_path))
        arch = str(reader.fields["general.architecture"].contents())
        tokens: list[str] = list(reader.fields["tokenizer.ggml.tokens"].contents())
        token_types: list[int] = [int(x) for x in reader.fields["tokenizer.ggml.token_type"].contents()]

        token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
        is_v3 = all(s in token_to_id for s in V3_CONTROL_TOKENS)
        resolved_specials: Sequence[str]
        if special_tokens is None:
            if is_v3:
                resolved_specials = V3_CONTROL_TOKENS
            elif all(s in token_to_id for s in FIM_SPECIAL_TOKENS):
                resolved_specials = FIM_SPECIAL_TOKENS
            else:
                resolved_specials = ()
        else:
            resolved_specials = special_tokens
        for special in resolved_specials:
            if special not in token_to_id:
                raise ValueError(f"Special token {special!r} not found in GGUF vocabulary: {src_path}")
            token_types[token_to_id[special]] = int(gguf.TokenType.CONTROL)

        override_keys = {
            "GGUF.version",
            "GGUF.tensor_count",
            "GGUF.kv_count",
            "general.architecture",
            "tokenizer.ggml.model",
            "tokenizer.ggml.token_type",
            "tokenizer.ggml.add_space_prefix",
            "tokenizer.ggml.remove_extra_whitespaces",
            "tokenizer.ggml.add_bos_token",
            "tokenizer.ggml.add_eos_token",
        }
        if is_v3:
            override_keys.add(NAZUNA_V3_MODES_KEY)

        writer = gguf.GGUFWriter(str(write_path), arch=arch)
        for key, field in reader.fields.items():
            if key in override_keys:
                continue
            _add_field_to_writer(writer, key, field)

        # Use "t5" (LLAMA_VOCAB_TYPE_UGM) so llama.cpp runs exact SentencePiece Unigram Viterbi DP
        # matching HuggingFace PreTrainedTokenizerFast(Unigram) identically.
        writer.add_tokenizer_model("t5")
        writer.add_token_types(token_types)
        writer.add_add_space_prefix(False)
        writer.add_remove_extra_whitespaces(False)
        writer.add_add_bos_token(False)
        writer.add_add_eos_token(False)
        if is_v3:
            writer.add_string(NAZUNA_V3_MODES_KEY, NAZUNA_V3_MODES_VALUE)

        for tensor in reader.tensors:
            writer.add_tensor(tensor.name, tensor.data, raw_dtype=tensor.tensor_type)

        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()

        # Ensure reader mmap is closed before replacing source file.
        del reader

        if in_place:
            os.replace(write_path, src_path)
            return src_path
        return write_path
    except Exception:
        if in_place and write_path.exists():
            write_path.unlink()
        raise


@dataclass(frozen=True)
class GgufVerificationReport:
    """Verification metadata and parity checks for a GGUF artifact."""

    gguf_path: Path
    file_size_bytes: int
    architecture: str
    vocab_size: int
    tensor_count: int
    special_token_ids: dict[str, int]
    special_token_types: dict[str, int]
    add_space_prefix: bool | None
    add_bos_token: bool | None
    add_eos_token: bool | None
    hf_parity_checked: bool
    tokenize_parity_checked: bool

    @property
    def file_size_mib(self) -> float:
        return self.file_size_bytes / (1024.0 * 1024.0)


def _run_llama_tokenize(
    tokenize_bin: Path, gguf_path: Path, text: str, *, parse_special: bool = True
) -> list[int]:
    cmd = [
        str(tokenize_bin),
        "-m",
        str(gguf_path),
        "--no-bos",
        "--ids",
    ]
    if not parse_special:
        cmd.append("--no-parse-special")
    cmd.extend(["-p", text])
    completed = subprocess.run(
        cmd,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"llama-tokenize failed (rc={completed.returncode}): {completed.stderr.strip()}"
        )
    raw = completed.stdout.strip()
    ids = json.loads(raw)
    if not isinstance(ids, list) or not all(isinstance(x, int) for x in ids):
        raise ValueError(f"Unexpected llama-tokenize output: {raw!r}")
    return ids


def verify_gguf_file(
    gguf_path: str | Path,
    hf_tokenizer_dir: str | Path | None = None,
    *,
    expected_special_tokens: Sequence[str] | None = FIM_SPECIAL_TOKENS,
    llama_tokenize_bin: str | Path | None = None,
    smoke_prompts: Sequence[str] | None = None,
) -> GgufVerificationReport:
    """Verify GGUF header, special token strings/IDs/types, HF parity, and optional llama-tokenize parity."""
    path = Path(gguf_path)
    if not path.is_file():
        raise FileNotFoundError(f"GGUF file not found: {path}")

    file_size = path.stat().st_size
    if file_size == 0:
        raise ValueError(f"GGUF file is empty: {path}")

    reader = gguf.GGUFReader(str(path))
    arch = str(reader.fields["general.architecture"].contents())
    tokens: list[str] = list(reader.fields["tokenizer.ggml.tokens"].contents())
    token_types: list[int] = [int(x) for x in reader.fields["tokenizer.ggml.token_type"].contents()]

    if len(tokens) != len(token_types):
        raise ValueError(
            f"GGUF vocab length mismatch: tokens={len(tokens)}, token_type={len(token_types)}"
        )

    token_to_id = {tok: idx for idx, tok in enumerate(tokens)}
    is_v3 = all(s in token_to_id for s in V3_CONTROL_TOKENS)
    is_fim = (not is_v3) and all(s in token_to_id for s in FIM_SPECIAL_TOKENS)
    resolved_specials: Sequence[str]
    if expected_special_tokens is None:
        if is_v3:
            resolved_specials = V3_CONTROL_TOKENS
        elif is_fim:
            resolved_specials = FIM_SPECIAL_TOKENS
        else:
            resolved_specials = ()
    else:
        resolved_specials = expected_special_tokens

    special_ids: dict[str, int] = {}
    special_types: dict[str, int] = {}
    allowed_special_types = (
        {int(gguf.TokenType.CONTROL)}
        if is_v3
        else {int(gguf.TokenType.USER_DEFINED), int(gguf.TokenType.CONTROL)}
    )

    for special in resolved_specials:
        if special not in token_to_id:
            raise ValueError(f"Missing special token {special!r} in {path}")
        tid = token_to_id[special]
        ttype = token_types[tid]
        if ttype not in allowed_special_types:
            expected_desc = (
                "CONTROL(3) strictly (USER_DEFINED causes parse_special=false prompt injection)"
                if is_v3
                else "USER_DEFINED(4) or CONTROL(3)"
            )
            raise ValueError(
                f"Special token {special!r} (id={tid}) has token_type={ttype}, "
                f"expected {expected_desc}."
            )
        special_ids[special] = tid
        special_types[special] = ttype

    if is_v3:
        modes_field = reader.fields.get(NAZUNA_V3_MODES_KEY)
        modes_val = str(modes_field.contents()) if modes_field is not None else None
        if modes_val != NAZUNA_V3_MODES_VALUE:
            raise ValueError(
                f"Expected {NAZUNA_V3_MODES_KEY}={NAZUNA_V3_MODES_VALUE!r} in {path}, got {modes_val!r}."
            )

    add_space_prefix = (
        bool(reader.fields["tokenizer.ggml.add_space_prefix"].contents())
        if "tokenizer.ggml.add_space_prefix" in reader.fields
        else None
    )
    add_bos_token = (
        bool(reader.fields["tokenizer.ggml.add_bos_token"].contents())
        if "tokenizer.ggml.add_bos_token" in reader.fields
        else None
    )
    add_eos_token = (
        bool(reader.fields["tokenizer.ggml.add_eos_token"].contents())
        if "tokenizer.ggml.add_eos_token" in reader.fields
        else None
    )

    if add_space_prefix is not False:
        raise ValueError(
            f"Expected tokenizer.ggml.add_space_prefix=False in {path}, got {add_space_prefix!r}."
        )

    hf_parity_checked = False
    tokenize_parity_checked = False
    hf_tok = None

    if hf_tokenizer_dir is not None:
        hf_tok = load_tokenizer(hf_tokenizer_dir)
        if len(tokens) != len(hf_tok):
            raise ValueError(
                f"Vocab size mismatch: GGUF={len(tokens)} vs HF={len(hf_tok)} ({path})"
            )

        base_specials = [
            tok_str
            for tok_str in (
                hf_tok.unk_token or DEFAULT_UNK_TOKEN,
                hf_tok.bos_token or DEFAULT_BOS_TOKEN,
                hf_tok.eos_token or DEFAULT_EOS_TOKEN,
                hf_tok.pad_token or DEFAULT_PAD_TOKEN,
            )
            if tok_str is not None and tok_str in token_to_id
        ]
        check_tokens = (*base_specials, *resolved_specials)
        for tok_str in check_tokens:
            hf_id = hf_tok.convert_tokens_to_ids(tok_str)
            gguf_id = token_to_id.get(tok_str)
            if gguf_id != hf_id:
                raise ValueError(
                    f"Token ID mismatch for {tok_str!r}: GGUF={gguf_id} vs HF={hf_id} ({path})"
                )
            if tokens[hf_id] != tok_str:
                raise ValueError(
                    f"Token string mismatch at id={hf_id}: GGUF={tokens[hf_id]!r} vs expected={tok_str!r}"
                )
        hf_parity_checked = True

    if llama_tokenize_bin is not None:
        tok_bin = Path(llama_tokenize_bin)
        if not tok_bin.is_file():
            raise FileNotFoundError(f"llama-tokenize binary not found: {tok_bin}")
        if hf_tok is None:
            raise ValueError("hf_tokenizer_dir is required when llama_tokenize_bin is provided.")
        resolved_prompts = (
            smoke_prompts
            if smoke_prompts is not None
            else (
                (*DEFAULT_PROSE_SMOKE_PROMPTS, *DEFAULT_V3_INJECTION_PROMPTS)
                if is_v3
                else (DEFAULT_SMOKE_PROMPTS if is_fim else DEFAULT_PROSE_SMOKE_PROMPTS)
            )
        )
        v3_ctrl_id_set = set(special_ids.values()) if is_v3 else set()
        for prompt in resolved_prompts:
            if is_fim:
                cpp_ids = _run_llama_tokenize(tok_bin, path, prompt)
                hf_ids = hf_tok.encode(prompt, add_special_tokens=False)
                if cpp_ids != hf_ids:
                    raise ValueError(
                        f"llama-tokenize parity mismatch for {prompt!r}:\n"
                        f"  GGUF/llama.cpp: {cpp_ids}\n"
                        f"  HF tokenizer  : {hf_ids}"
                    )
            else:
                cpp_pref = _run_llama_tokenize(
                    tok_bin, path, " " + prompt, parse_special=not is_v3
                )
                hf_pref = encode_prose_segment(hf_tok, prompt, with_dummy_prefix=True)
                cpp_cont = _run_llama_tokenize(
                    tok_bin, path, prompt, parse_special=not is_v3
                )
                hf_cont = encode_prose_segment(hf_tok, prompt, with_dummy_prefix=False)
                if cpp_pref != hf_pref or cpp_cont != hf_cont:
                    raise ValueError(
                        f"llama-tokenize prose parity mismatch for {prompt!r}:\n"
                        f"  prefix GGUF={cpp_pref} vs HF={hf_pref}\n"
                        f"  cont   GGUF={cpp_cont} vs HF={hf_cont}"
                    )
                if is_v3 and (
                    any(i in v3_ctrl_id_set for i in cpp_pref)
                    or any(i in v3_ctrl_id_set for i in cpp_cont)
                ):
                    raise ValueError(
                        f"Prompt-injection leak: V3 CONTROL token emitted for literal {prompt!r}: "
                        f"pref={cpp_pref}, cont={cpp_cont}"
                    )
        tokenize_parity_checked = True

    return GgufVerificationReport(
        gguf_path=path,
        file_size_bytes=file_size,
        architecture=arch,
        vocab_size=len(tokens),
        tensor_count=len(reader.tensors),
        special_token_ids=special_ids,
        special_token_types=special_types,
        add_space_prefix=add_space_prefix,
        add_bos_token=add_bos_token,
        add_eos_token=add_eos_token,
        hf_parity_checked=hf_parity_checked,
        tokenize_parity_checked=tokenize_parity_checked,
    )


@dataclass(frozen=True)
class GgufExportResult:
    """Outputs produced by HF -> FP16/F32 GGUF -> Q8_0 / Q4_K_M export."""

    base_gguf: Path
    quantized_ggufs: dict[str, Path]
    reports: dict[str, GgufVerificationReport]


def export_hf_to_gguf(
    hf_model_dir: str | Path,
    output_dir: str | Path,
    *,
    model_name: str | None = None,
    outtype: str = "f16",
    quant_types: Sequence[str] = ("Q8_0", "Q4_K_M"),
    llama_cpp_dir: str | Path | None = None,
    verify: bool = True,
) -> GgufExportResult:
    """Convert an HF checkpoint to FP16/F32 GGUF, patch FIM metadata, quantize, and verify."""
    hf_dir = Path(hf_model_dir)
    if not hf_dir.is_dir():
        raise FileNotFoundError(f"HF model directory not found: {hf_dir}")

    paths = find_llama_cpp_paths(llama_cpp_dir)
    if not paths.can_convert:
        raise FileNotFoundError(
            f"convert_hf_to_gguf.py not found at {paths.convert_script}. "
            "Run ./python/export/setup_llama_cpp.sh or set LLAMA_CPP_DIR."
        )
    if quant_types and not paths.can_quantize:
        raise FileNotFoundError(
            f"llama-quantize not found at {paths.quantize_bin}. "
            "Run ./python/export/setup_llama_cpp.sh or set LLAMA_CPP_DIR."
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = model_name or hf_dir.name
    base_gguf = out_dir / f"{stem}-{outtype.lower()}.gguf"

    conv = subprocess.run(
        [
            sys.executable,
            str(paths.convert_script),
            str(hf_dir),
            "--outfile",
            str(base_gguf),
            "--outtype",
            outtype,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if conv.returncode != 0:
        raise RuntimeError(
            f"convert_hf_to_gguf.py failed (rc={conv.returncode}):\n"
            f"{conv.stderr.strip() or conv.stdout.strip()}"
        )

    patch_gguf_tokenizer_metadata(base_gguf, special_tokens=None)

    quantized: dict[str, Path] = {}
    for qtype in quant_types:
        q_path = out_dir / f"{stem}-{qtype.lower()}.gguf"
        q_res = subprocess.run(
            [str(paths.quantize_bin), str(base_gguf), str(q_path), qtype],
            check=False,
            capture_output=True,
            text=True,
        )
        if q_res.returncode != 0:
            raise RuntimeError(
                f"llama-quantize ({qtype}) failed (rc={q_res.returncode}):\n"
                f"{q_res.stderr.strip() or q_res.stdout.strip()}"
            )
        quantized[qtype] = q_path

    reports: dict[str, GgufVerificationReport] = {}
    if verify:
        tok_bin = paths.tokenize_bin if paths.can_tokenize else None
        reports[outtype.upper()] = verify_gguf_file(
            base_gguf,
            hf_tokenizer_dir=hf_dir,
            expected_special_tokens=None,
            llama_tokenize_bin=tok_bin,
        )
        for qtype, q_path in quantized.items():
            reports[qtype] = verify_gguf_file(
                q_path,
                hf_tokenizer_dir=hf_dir,
                expected_special_tokens=None,
                llama_tokenize_bin=tok_bin,
            )

    return GgufExportResult(
        base_gguf=base_gguf,
        quantized_ggufs=quantized,
        reports=reports,
    )


def compare_gguf_scores(base_gguf: Path, quant_gguf: Path, eval_jsonl: Path) -> dict:
    """Compare unnormalized candidate log probabilities on identical contexts."""
    from python.eval.validation import gguf_scorer, load_rows, score_row, top1

    max_error = total_error = 0.0
    count = agreements = examples = 0
    rows = load_rows(eval_jsonl)
    with gguf_scorer(base_gguf) as base, gguf_scorer(quant_gguf) as quant:
        for row in rows:
            if not row.candidates:
                continue
            ref = score_row(base, row)
            scores = score_row(quant, row)
            for x, y in zip(ref, scores, strict=True):
                error = abs(x - y)
                max_error = max(error, max_error)
                total_error += error
                count += 1
            agreements += top1(ref) == top1(scores)
            examples += 1
    if not count:
        raise ValueError("No candidates to compare")
    return {
        "base_gguf": str(base_gguf),
        "quant_gguf": str(quant_gguf),
        "rows": examples,
        "candidates": count,
        "max_abs_error": max_error,
        "mean_abs_error": total_error / count,
        "top1_agreement": agreements / examples,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Patch or verify GGUF tokenizer metadata and FIM special tokens."
    )
    parser.add_argument(
        "--patch",
        default=None,
        help="Patch tokenizer metadata on this GGUF file in-place (or to --output).",
    )
    parser.add_argument(
        "--output",
        "-o",
        default=None,
        help="Optional output path when using --patch.",
    )
    parser.add_argument(
        "--gguf",
        nargs="+",
        default=None,
        help="One or more GGUF files to verify.",
    )
    parser.add_argument(
        "--hf-dir",
        default=None,
        help="HuggingFace model/tokenizer directory to verify token ID parity against.",
    )
    parser.add_argument(
        "--check-tokenize",
        action="store_true",
        help="Also verify exact token ID parity via llama-tokenize binary.",
    )
    parser.add_argument(
        "--llama-cpp-dir",
        default=None,
        help="Optional path to llama.cpp directory.",
    )
    parser.add_argument("--eval-jsonl", type=Path, help="Compare --gguf BASE QUANT [QUANT ...].")
    parser.add_argument("--base-gguf", type=Path)
    parser.add_argument("--q4-gguf", type=Path)
    parser.add_argument("--report-json", type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)

    if args.base_gguf or args.q4_gguf:
        if args.gguf or not (args.base_gguf and args.q4_gguf):
            raise ValueError("Use --base-gguf and --q4-gguf together, or --gguf")
        args.gguf = [args.base_gguf, args.q4_gguf]
    if args.eval_jsonl and len(args.gguf or []) < 2:
        raise ValueError("--eval-jsonl requires a base GGUF and a quantized GGUF")

    if args.patch:
        out_path = patch_gguf_tokenizer_metadata(args.patch, dst_gguf=args.output, special_tokens=None)
        print(f"Patched GGUF tokenizer metadata: {out_path}")
        if not args.gguf:
            return

    if not args.gguf:
        raise ValueError("Specify --gguf <path...> to verify or --patch <path> to patch.")

    tok_bin: Path | None = None
    if args.check_tokenize:
        paths = find_llama_cpp_paths(args.llama_cpp_dir)
        if not paths.can_tokenize:
            raise FileNotFoundError(
                f"llama-tokenize not found at {paths.tokenize_bin}. "
                "Run ./python/export/setup_llama_cpp.sh or set LLAMA_CPP_DIR."
            )
        tok_bin = paths.tokenize_bin

    for gpath in args.gguf:
        report = verify_gguf_file(
            gpath,
            hf_tokenizer_dir=args.hf_dir,
            expected_special_tokens=None,
            llama_tokenize_bin=tok_bin,
        )
        print(
            f"[OK] {report.gguf_path.name} | arch={report.architecture} | "
            f"size={report.file_size_mib:.2f} MiB ({report.file_size_bytes:,} B) | "
            f"vocab={report.vocab_size} | tensors={report.tensor_count} | "
            f"special_ids={report.special_token_ids} | "
            f"hf_parity={report.hf_parity_checked} | tokenize_parity={report.tokenize_parity_checked}"
        )

    if args.eval_jsonl:
        results = [
            compare_gguf_scores(Path(args.gguf[0]), Path(q), args.eval_jsonl) for q in args.gguf[1:]
        ]
        report_json = json.dumps(results, indent=2)
        print(report_json)
        if args.report_json:
            args.report_json.parent.mkdir(parents=True, exist_ok=True)
            args.report_json.write_text(report_json + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
