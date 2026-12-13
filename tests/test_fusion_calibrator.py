import json
from contextlib import nullcontext
from unittest.mock import Mock

import pytest
import torch

from python.eval.validation import Row
from python.rerank import fusion_calibrator as cal
from python.rerank.fusion import FusionConfig, fuse_scores
from python.train.train_stage2 import compute_stage2_loss


def test_formula_context_mask_and_gradients():
    cfg = FusionConfig(
        T=2,
        gamma=0.5,
        w_ctx_empty=0.4,
        w_ctx_present=1,
        theta_H=1,
        k=4,
        scale=100,
        w_viterbi_noisy=2,
    )
    scores = torch.tensor([[1.0, 1.0, 100.0], [1.0, 1.0, 1.0]], requires_grad=True)
    fused = fuse_scores(
        scores,
        [[1, 3, 100], [1, 3, 1]],
        [[300, 400, 0], [300, 400, 5000]],
        cfg,
        has_context=[False, True],
        is_noisy=[False, True],
        valid_mask=torch.tensor([[True, True, False], [True, True, True]]),
    )
    assert fused[0, :2].tolist() == pytest.approx([0.2, -0.5])
    assert fused[0, :2].tolist() == pytest.approx(
        fuse_scores([1, 1], [1, 3], [300, 400], cfg, has_context=False)
    )
    assert fused[1, 2].item() == pytest.approx(0.5 * (0.5 + 1 / 3) - 40)
    assert fused[0, 2].isneginf()
    fused[:, 0].sum().backward()
    assert scores.grad.isfinite().all() and scores.grad[0, 2] == 0
    assert fuse_scores([1], [3], [10], cfg, has_context=True)[0] > 0
    with pytest.raises(ValueError):
        FusionConfig(T=0)


def test_loss_and_inference_share_fusion():
    cfg = FusionConfig(gamma=0.4)
    logits = torch.zeros(2, 3, 3)
    _, ce, _, raw = compute_stage2_loss(
        logits,
        torch.tensor([[0, 1, 2], [0, 2, 1]]),
        torch.tensor([[1.0, 1.0], [1.0, 0.0]]),
        torch.tensor([0, 0]),
        torch.tensor([0, 1]),
        torch.tensor([1]),
        alpha=0,
        has_context=torch.tensor([True]),
        fusion_config=cfg,
        viterbi_scores=torch.tensor([[-100.0, -400.0]]),
    )
    scores = fuse_scores(raw[0].tolist(), [2, 1], [100, 400], cfg, has_context=True)
    assert ce.item() == pytest.approx(-torch.tensor(scores).log_softmax(-1)[1].item())


def test_cache_and_cli(tmp_path, monkeypatch):
    val, base, model, cache, out = [
        tmp_path / name
        for name in ("val.jsonl", "base.jsonl", "q4.gguf", "cache.jsonl", "fusion.yaml")
    ]
    val.write_text(
        json.dumps({"label": 1, "candidates": ["x", "y"], "viterbi_scores": [0, -100]}) + "\n"
    )
    base.write_text('{"top1":0}\n')
    model.write_bytes(b"q4")
    scorer = Mock()
    scorer.score_candidates_with_lengths.return_value = ([-8.0, -1.0], [1, 1])
    monkeypatch.setattr(cal, "gguf_scorer", lambda path: nullcontext(scorer))
    argv = [
        "--val-jsonl",
        str(val),
        "--gguf-model",
        str(model),
        "--baseline-preds",
        str(base),
        "--cache-scores",
        str(cache),
        "--output-yaml",
        str(out),
        "--starts",
        "2",
    ]
    cal.main(argv)
    cfg = FusionConfig.from_yaml(out)
    cal.main(argv)
    assert cfg == FusionConfig.from_yaml(out)
    assert scorer.score_candidates_with_lengths.call_count == 1
    model.write_bytes(b"q8")
    with pytest.raises(ValueError, match="Stale"):
        cal.main(argv)


def test_infeasible_and_empty_pool():
    rows = [
        Row.parse({"label": 1, "candidates": ["a", "b"]}, 0),
        Row.parse({"label": -1, "candidates": []}, 1),
    ]
    data = cal.Calibration(rows, [([0.0, 0.0], [1, 1]), ([], [])], [True, False])
    with pytest.raises(ValueError, match="No feasible"):
        data.optimize(max_harm=0, starts=1)
    _, metrics = data.optimize(max_harm=1, min_empty_delta=-100, starts=1)
    assert metrics["strict"] == 0 and metrics["harm"] == 1
    assert metrics["empty_delta_pt"] == -50
