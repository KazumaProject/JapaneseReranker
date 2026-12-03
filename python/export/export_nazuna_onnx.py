"""Export Nazuna (v6_xsmall / v6_small) to compact self-contained INT8 ONNX for browser inference.

Graph inputs:
  - input_ids:      int64  [B, T]
  - attention_mask: int64  [B, T]
  - cand_mask:      float32 [B, T - 1]  (1.0 on target candidate+right positions, 0.0 elsewhere)

Graph output:
  - scores:         float32 [B]  (exact conditional log-likelihood sum in nats)

Embedding compression:
  Per-row symmetric INT8 (`int8 [V, H]` + `float32 [V, 1]` scale) cuts embedding storage 4x
  (e.g. 32 MB -> 8.2 MB for XSmall) while using only universally supported Gather/Cast/Mul ops.
  All linear MatMul projections (including lm_head) are quantized to QUInt8 via
  `onnxruntime.quantization.quantize_dynamic`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from python.train.prose import build_prose_candidate_ids, build_prose_prefix_ids  # noqa: E402


class NazunaOnnxScorer(nn.Module):
    """Stateless causal LM scorer returning per-candidate log-likelihood directly."""

    def __init__(self, lm: AutoModelForCausalLM) -> None:
        super().__init__()
        # Untie lm_head from embed_tokens so lm_head stays a standard Linear (quantized by ORT)
        # while embed_tokens is replaced with compact per-row INT8 Gather + dequantization.
        emb_weight = lm.get_input_embeddings().weight.detach().to(torch.float32)
        lm_head_weight = lm.lm_head.weight.detach().to(torch.float32).clone()

        # Per-row symmetric INT8 quantization for embedding table
        max_abs = emb_weight.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
        scale = max_abs / 127.0
        q_emb = torch.round(emb_weight / scale).clamp(-127, 127).to(torch.int8)

        self.register_buffer("q_emb", q_emb)
        self.register_buffer("emb_scale", scale)

        self.model = lm.model
        # Replace embed_tokens with dummy tiny parameter so the FP32 table is NOT serialized in ONNX
        self.model.embed_tokens = nn.Identity()

        self.lm_head = nn.Linear(lm_head_weight.shape[1], lm_head_weight.shape[0], bias=False)
        with torch.no_grad():
            self.lm_head.weight.copy_(lm_head_weight)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        cand_mask: torch.Tensor,
    ) -> torch.Tensor:
        # Compact INT8 embedding lookup + dequantization
        inputs_embeds = F.embedding(input_ids, self.q_emb).to(torch.float32) * F.embedding(
            input_ids, self.emb_scale
        )
        # Run transformer decoder without KV cache (clean static ops for WASM)
        hidden = self.model(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            use_cache=False,
        ).last_hidden_state
        # Compute logits only on positions [0 .. T-2] that predict targets [1 .. T-1]
        logits = self.lm_head(hidden[:, :-1, :])
        log_probs = F.log_softmax(logits, dim=-1)
        targets = input_ids[:, 1:].unsqueeze(-1)
        tok_lp = torch.gather(log_probs, dim=-1, index=targets).squeeze(-1)
        return (tok_lp * cand_mask).sum(dim=-1)


def export_tokenizer_json(hf_dir: Path, out_path: Path) -> None:
    tok_json_path = hf_dir / "tokenizer.json"
    with open(tok_json_path, encoding="utf-8") as f:
        tok = json.load(f)
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True)
    payload = {
        "bos_id": int(tokenizer.bos_token_id if tokenizer.bos_token_id is not None else 1),
        "eos_id": int(tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 2),
        "pad_id": int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 4),
        "unk_id": int(tok["model"].get("unk_id", 0)),
        "byte_fallback": bool(tok["model"].get("byte_fallback", True)),
        "vocab": [[piece, round(float(score), 6)] for piece, score in tok["model"]["vocab"]],
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))
    print(f"Exported tokenizer: {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def build_test_batch(tokenizer, left: str, right: str, candidates: list[str], style: str = "[表記:標準]"):
    prefix_ids, has_left = build_prose_prefix_ids(tokenizer, left, style=style)
    pad_id = int(tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 4)
    seqs = []
    starts = []
    lens = []
    for c in candidates:
        cids = build_prose_candidate_ids(tokenizer, c, right, has_left=has_left)
        seqs.append([*prefix_ids, *cids])
        starts.append(len(prefix_ids))
        lens.append(len(cids))
    max_t = max(len(s) for s in seqs)
    b = len(seqs)
    input_ids = np.full((b, max_t), pad_id, dtype=np.int64)
    attn = np.zeros((b, max_t), dtype=np.int64)
    cmask = np.zeros((b, max_t - 1), dtype=np.float32)
    for i, s in enumerate(seqs):
        input_ids[i, : len(s)] = s
        attn[i, : len(s)] = 1
        cmask[i, starts[i] - 1 : starts[i] - 1 + lens[i]] = 1.0
    return input_ids, attn, cmask


def export_one(hf_dir: Path, out_onnx: Path) -> None:
    print(f"\n=== Exporting {hf_dir.name} -> {out_onnx} ===")
    tokenizer = AutoTokenizer.from_pretrained(str(hf_dir), use_fast=True)
    lm = AutoModelForCausalLM.from_pretrained(str(hf_dir), dtype=torch.float32)
    lm.eval()

    # Reference PyTorch scores BEFORE modifying lm
    test_cases = [
        ("服を", "", ["切る", "着る", "きる", "斬る"], "[表記:標準]"),
        ("紙を", "", ["切る", "着る", "きる", "斬る"], "[表記:標準]"),
        ("", "金額", ["光景", "後継", "口径", "合計"], "[表記:標準]"),
        ("本日は", "お願いします", ["よろしく", "宜しく"], "[表記:標準]"),
        ("本日は", "お願いします", ["よろしく", "宜しく"], "[表記:硬め]"),
    ]
    ref_scores = []
    with torch.inference_mode():
        for left, right, cands, style in test_cases:
            ids, attn, cmask = build_test_batch(tokenizer, left, right, cands, style)
            logits = lm(
                input_ids=torch.from_numpy(ids),
                attention_mask=torch.from_numpy(attn),
                use_cache=False,
            ).logits
            lp = F.log_softmax(logits[:, :-1, :], dim=-1)
            tok_lp = lp.gather(-1, torch.from_numpy(ids[:, 1:]).unsqueeze(-1)).squeeze(-1)
            sc = (tok_lp * torch.from_numpy(cmask)).sum(dim=-1).numpy()
            ref_scores.append(sc)

    wrapper = NazunaOnnxScorer(lm)
    wrapper.eval()

    dummy_ids = torch.tensor([[1, 10, 20, 30, 40], [1, 10, 25, 35, 4]], dtype=torch.long)
    dummy_attn = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 1, 0]], dtype=torch.long)
    dummy_cmask = torch.tensor([[0.0, 1.0, 1.0, 1.0], [0.0, 1.0, 1.0, 0.0]], dtype=torch.float32)

    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmpdir:
        fp32_path = Path(tmpdir) / "model_fp32.onnx"
        torch.onnx.export(
            wrapper,
            (dummy_ids, dummy_attn, dummy_cmask),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "cand_mask"],
            output_names=["scores"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq"},
                "attention_mask": {0: "batch", 1: "seq"},
                "cand_mask": {0: "batch", 1: "seq_minus_1"},
                "scores": {0: "batch"},
            },
            opset_version=17,
            dynamo=False,
        )
        # Ensure single-file graph before quantizing
        model_proto = onnx.load(str(fp32_path), load_external_data=True)
        fp32_single = Path(tmpdir) / "model_fp32_single.onnx"
        onnx.save_model(model_proto, str(fp32_single), save_as_external_data=False)
        print(f"FP32 ONNX (w/ INT8 emb): {fp32_single.stat().st_size / (1024 * 1024):.1f} MiB")

        quantize_dynamic(
            model_input=str(fp32_single),
            model_output=str(out_onnx),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            weight_type=QuantType.QUInt8,
        )

    size_mb = out_onnx.stat().st_size / (1024 * 1024)
    print(f"Quantized INT8 ONNX: {out_onnx} ({size_mb:.2f} MiB)")

    # Verify ONNX Runtime parity + speed
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    max_diff = 0.0
    for (left, right, cands, style), ref in zip(test_cases, ref_scores):
        ids, attn, cmask = build_test_batch(tokenizer, left, right, cands, style)
        t0 = time.perf_counter()
        out = sess.run(
            ["scores"],
            {"input_ids": ids, "attention_mask": attn, "cand_mask": cmask},
        )[0]
        ms = (time.perf_counter() - t0) * 1000.0
        diff = float(np.max(np.abs(out - ref)))
        max_diff = max(max_diff, diff)
        ref_top = cands[int(np.argmax(ref))]
        ort_top = cands[int(np.argmax(out))]
        print(
            f"  [{left}|{cands[0]}..|{right}] ({style}) ref_top={ref_top} ort_top={ort_top} "
            f"max_diff={diff:.3f} nats ({ms:.1f} ms)"
        )
        assert ref_top == ort_top, f"Top-1 mismatch: {ref_top} vs {ort_top}"
    print(f"PASS {hf_dir.name}: all Top-1 match! max_abs_diff={max_diff:.3f} nats")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--models-root",
        type=Path,
        default=REPO_ROOT / "artifacts" / "hf_models",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=REPO_ROOT / "spaces" / "nazuna-demo" / "models",
    )
    args = parser.parse_args()

    export_tokenizer_json(args.models_root / "v6_xsmall", args.out_dir / "tokenizer_unigram_xsmall.json")
    export_tokenizer_json(args.models_root / "v6_small", args.out_dir / "tokenizer_unigram_small.json")
    export_one(args.models_root / "v6_xsmall", args.out_dir / "nazuna-xsmall-q8.onnx")
    export_one(args.models_root / "v6_small", args.out_dir / "nazuna-small-q8.onnx")


if __name__ == "__main__":
    main()
