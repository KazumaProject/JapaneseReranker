"""Train a SentencePiece Unigram tokenizer with FIM special tokens and export to HF format."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, replace
from pathlib import Path

import sentencepiece as spm
import yaml
from tokenizers import AddedToken, Tokenizer, decoders, normalizers
from tokenizers.models import Unigram
from transformers import PreTrainedTokenizerFast

DEFAULT_UNK_TOKEN = "<unk>"
DEFAULT_BOS_TOKEN = "<s>"
DEFAULT_EOS_TOKEN = "</s>"
DEFAULT_PAD_TOKEN = "<pad>"

FIM_SPECIAL_TOKENS: tuple[str, ...] = (
    "<PRE>",
    "<SUF>",
    "<READ>",
    "<MID>",
    "<END>",
)

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "tokenizer.yaml"


@dataclass(frozen=True)
class TokenizerConfig:
    """Configuration for SentencePiece Unigram + HF PreTrainedTokenizerFast."""

    vocab_size: int = 12000
    model_type: str = "unigram"
    character_coverage: float = 0.9995
    byte_fallback: bool = True
    split_by_unicode_script: bool = True
    split_by_number: bool = True
    split_by_whitespace: bool = True
    add_dummy_prefix: bool = False
    remove_extra_whitespaces: bool = False
    normalization_rule_name: str = "identity"
    hard_vocab_limit: bool = True
    max_sentence_length: int = 4192
    input_sentence_size: int = 2_000_000
    shuffle_input_sentence: bool = True
    unk_token: str = DEFAULT_UNK_TOKEN
    bos_token: str = DEFAULT_BOS_TOKEN
    eos_token: str = DEFAULT_EOS_TOKEN
    pad_token: str = DEFAULT_PAD_TOKEN
    fim_special_tokens: tuple[str, ...] = FIM_SPECIAL_TOKENS

    @classmethod
    def from_yaml(cls, path: str | Path) -> TokenizerConfig:
        """Load tokenizer configuration from a YAML file."""
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

        base_special = raw.get("base_special_tokens", {})
        fim_tokens = tuple(raw.get("fim_special_tokens", FIM_SPECIAL_TOKENS))

        return cls(
            vocab_size=int(raw.get("vocab_size", cls.vocab_size)),
            model_type=str(raw.get("model_type", cls.model_type)),
            character_coverage=float(raw.get("character_coverage", cls.character_coverage)),
            byte_fallback=bool(raw.get("byte_fallback", cls.byte_fallback)),
            split_by_unicode_script=bool(
                raw.get("split_by_unicode_script", cls.split_by_unicode_script)
            ),
            split_by_number=bool(raw.get("split_by_number", cls.split_by_number)),
            split_by_whitespace=bool(raw.get("split_by_whitespace", cls.split_by_whitespace)),
            add_dummy_prefix=bool(raw.get("add_dummy_prefix", cls.add_dummy_prefix)),
            remove_extra_whitespaces=bool(
                raw.get("remove_extra_whitespaces", cls.remove_extra_whitespaces)
            ),
            normalization_rule_name=str(
                raw.get("normalization_rule_name", cls.normalization_rule_name)
            ),
            hard_vocab_limit=bool(raw.get("hard_vocab_limit", cls.hard_vocab_limit)),
            max_sentence_length=int(raw.get("max_sentence_length", cls.max_sentence_length)),
            input_sentence_size=int(raw.get("input_sentence_size", cls.input_sentence_size)),
            shuffle_input_sentence=bool(
                raw.get("shuffle_input_sentence", cls.shuffle_input_sentence)
            ),
            unk_token=str(base_special.get("unk_token", DEFAULT_UNK_TOKEN)),
            bos_token=str(base_special.get("bos_token", DEFAULT_BOS_TOKEN)),
            eos_token=str(base_special.get("eos_token", DEFAULT_EOS_TOKEN)),
            pad_token=str(base_special.get("pad_token", DEFAULT_PAD_TOKEN)),
            fim_special_tokens=fim_tokens,
        )


def _normalize_input_paths(input_paths: str | Path | Sequence[str | Path]) -> list[Path]:
    if isinstance(input_paths, (str, Path)):
        paths = [Path(input_paths)]
    else:
        paths = [Path(p) for p in input_paths]

    if not paths:
        raise ValueError("At least one input corpus path is required.")

    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(f"Corpus file not found: {path}")
        if path.stat().st_size == 0:
            raise ValueError(f"Corpus file is empty: {path}")

    return paths


def train_sentencepiece(
    input_paths: str | Path | Sequence[str | Path],
    model_prefix: str | Path,
    config: TokenizerConfig | None = None,
    *,
    minloglevel: int = 2,
) -> Path:
    """Train a SentencePiece Unigram model and return the ``.model`` path."""
    cfg = config or TokenizerConfig()
    resolved_inputs = _normalize_input_paths(input_paths)
    prefix_path = Path(model_prefix)
    prefix_path.parent.mkdir(parents=True, exist_ok=True)

    # FIM tokens are registered as user_defined_symbols so that both raw SentencePiece
    # and llama.cpp parse them as atomic single tokens in plain text.
    spm.SentencePieceTrainer.train(
        input=",".join(str(p) for p in resolved_inputs),
        model_prefix=str(prefix_path),
        model_type=cfg.model_type,
        vocab_size=cfg.vocab_size,
        character_coverage=cfg.character_coverage,
        byte_fallback=cfg.byte_fallback,
        split_by_unicode_script=cfg.split_by_unicode_script,
        split_by_number=cfg.split_by_number,
        split_by_whitespace=cfg.split_by_whitespace,
        add_dummy_prefix=cfg.add_dummy_prefix,
        remove_extra_whitespaces=cfg.remove_extra_whitespaces,
        normalization_rule_name=cfg.normalization_rule_name,
        hard_vocab_limit=cfg.hard_vocab_limit,
        max_sentence_length=cfg.max_sentence_length,
        input_sentence_size=cfg.input_sentence_size,
        shuffle_input_sentence=cfg.shuffle_input_sentence,
        unk_id=0,
        bos_id=1,
        eos_id=2,
        pad_id=3,
        unk_piece=cfg.unk_token,
        bos_piece=cfg.bos_token,
        eos_piece=cfg.eos_token,
        pad_piece=cfg.pad_token,
        user_defined_symbols=list(cfg.fim_special_tokens),
        minloglevel=minloglevel,
    )

    model_path = Path(f"{prefix_path}.model")
    if not model_path.is_file():
        raise RuntimeError(f"SentencePiece failed to produce model file: {model_path}")
    return model_path


def build_hf_tokenizer(
    spm_model_path: str | Path,
    config: TokenizerConfig | None = None,
) -> PreTrainedTokenizerFast:
    """Wrap a trained SentencePiece Unigram model into a HuggingFace ``PreTrainedTokenizerFast``.

    Preserves exact token IDs, Unigram scores, byte fallback decoding, and atomic
    FIM special token handling so that HF tokenization matches SentencePiece C++
    and downstream ``llama.cpp`` GGUF inference.
    """
    cfg = config or TokenizerConfig()
    if cfg.model_type != "unigram":
        raise ValueError(f"Only 'unigram' model_type is supported, got {cfg.model_type!r}.")
    if cfg.normalization_rule_name != "identity":
        raise ValueError(
            "Exact SentencePiece/HF parity requires normalization_rule_name='identity', "
            f"got {cfg.normalization_rule_name!r}."
        )
    if cfg.add_dummy_prefix or cfg.remove_extra_whitespaces:
        raise ValueError(
            "FIM tokenizer requires add_dummy_prefix=False and remove_extra_whitespaces=False "
            "to guarantee exact round-trip and prefix/candidate split consistency."
        )

    model_path = Path(spm_model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f"SentencePiece model not found: {model_path}")

    sp = spm.SentencePieceProcessor(model_file=str(model_path))
    piece_size = sp.get_piece_size()
    vocab = [(sp.id_to_piece(i), float(sp.get_score(i))) for i in range(piece_size)]

    backend = Tokenizer(
        Unigram(
            vocab,
            unk_id=sp.unk_id(),
            byte_fallback=cfg.byte_fallback,
        )
    )
    backend.normalizer = normalizers.Replace(" ", "▁")
    backend.pre_tokenizer = None

    decoder_steps: list[decoders.Decoder] = [decoders.Replace("▁", " ")]
    if cfg.byte_fallback:
        decoder_steps.append(decoders.ByteFallback())
    decoder_steps.append(decoders.Fuse())
    backend.decoder = decoders.Sequence(decoder_steps)

    base_special_tokens = [
        sp.id_to_piece(token_id)
        for token_id in (sp.unk_id(), sp.bos_id(), sp.eos_id(), sp.pad_id())
        if token_id >= 0
    ]
    fim_tokens = list(cfg.fim_special_tokens)

    for tok in fim_tokens:
        if sp.piece_to_id(tok) == sp.unk_id():
            raise ValueError(f"FIM special token {tok!r} is missing from {model_path}.")

    backend.add_special_tokens(
        [
            AddedToken(token, normalized=False, special=True)
            for token in (*base_special_tokens, *fim_tokens)
        ]
    )

    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        unk_token=cfg.unk_token,
        bos_token=cfg.bos_token,
        eos_token=cfg.eos_token,
        pad_token=cfg.pad_token,
        additional_special_tokens=fim_tokens,
        clean_up_tokenization_spaces=False,
    )

    if len(hf_tokenizer) != piece_size:
        raise RuntimeError(
            f"Vocab size mismatch between SentencePiece ({piece_size}) "
            f"and HF tokenizer ({len(hf_tokenizer)})."
        )
    for token in (*base_special_tokens, *fim_tokens):
        sp_id = sp.piece_to_id(token)
        hf_id = hf_tokenizer.convert_tokens_to_ids(token)
        if sp_id != hf_id:
            raise RuntimeError(
                f"Token ID mismatch for {token!r}: SentencePiece={sp_id}, HF={hf_id}."
            )

    return hf_tokenizer


def train_and_save_tokenizer(
    input_paths: str | Path | Sequence[str | Path],
    output_dir: str | Path,
    config: TokenizerConfig | None = None,
    *,
    minloglevel: int = 2,
) -> PreTrainedTokenizerFast:
    """Train SentencePiece, convert to HF ``PreTrainedTokenizerFast``, and save both.

    Saves HuggingFace tokenizer files (``tokenizer.json``, ``tokenizer_config.json``)
    alongside ``tokenizer.model`` and ``tokenizer.vocab`` in ``output_dir`` for
    seamless downstream GGUF conversion with ``llama.cpp``.
    """
    cfg = config or TokenizerConfig()
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    spm_prefix = out_path / "tokenizer"
    spm_model_path = train_sentencepiece(
        input_paths=input_paths,
        model_prefix=spm_prefix,
        config=cfg,
        minloglevel=minloglevel,
    )
    hf_tokenizer = build_hf_tokenizer(spm_model_path=spm_model_path, config=cfg)
    hf_tokenizer.save_pretrained(str(out_path))
    return hf_tokenizer


def load_tokenizer(tokenizer_dir: str | Path) -> PreTrainedTokenizerFast:
    """Load a saved HuggingFace ``PreTrainedTokenizerFast`` from disk."""
    return PreTrainedTokenizerFast.from_pretrained(str(tokenizer_dir))


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train SentencePiece Unigram tokenizer with FIM special tokens and save in HF format."
    )
    parser.add_argument(
        "--input",
        "-i",
        nargs="+",
        required=True,
        help="One or more UTF-8 text corpus files.",
    )
    parser.add_argument(
        "--output",
        "-o",
        required=True,
        help="Output directory for HF tokenizer and tokenizer.model.",
    )
    parser.add_argument(
        "--config",
        "-c",
        default=str(DEFAULT_CONFIG_PATH),
        help="Path to tokenizer YAML config (default: configs/tokenizer.yaml).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Optional override for vocab_size.",
    )
    parser.add_argument(
        "--no-hard-vocab-limit",
        action="store_true",
        help="Allow SentencePiece to produce fewer tokens than vocab_size on small corpora.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show SentencePiece training INFO logs.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    config = TokenizerConfig.from_yaml(args.config)
    if args.vocab_size is not None:
        config = replace(config, vocab_size=args.vocab_size)
    if args.no_hard_vocab_limit:
        config = replace(config, hard_vocab_limit=False)

    tokenizer = train_and_save_tokenizer(
        input_paths=args.input,
        output_dir=args.output,
        config=config,
        minloglevel=0 if args.verbose else 2,
    )
    print(
        f"Saved tokenizer to {args.output} "
        f"(vocab_size={len(tokenizer)}, special_tokens={tokenizer.all_special_tokens})"
    )


if __name__ == "__main__":
    main()
