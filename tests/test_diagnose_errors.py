import json

import pytest

from python.eval.diagnose_errors import CATEGORIES, diagnose
from python.eval.scorer import BaseRerankScorer
from python.eval.validation import Row, baseline_hits, load_rows
from python.rerank.fusion import FusionConfig

V6 = FusionConfig.from_yaml("configs/train_v6_xsmall.yaml")


class Scores(BaseRerankScorer):
    def __init__(self, *scores):
        self.scores = iter(scores)

    def score_candidates(self, **kwargs):
        return next(self.scores)

    def score_candidates_with_lengths(self, **inputs):
        scores = self.score_candidates(**inputs)
        return scores, [1] * len(scores)


def test_exclusive_errors_and_paired_metrics(tmp_path):
    rows = [
        Row.parse(
            {
                "candidates": ["カナ", "仮名"],
                "label": label,
                "right": "です" if i == 1 else "",
                "reading": "かな",
                "viterbi_scores": [-1000, -2000],
            },
            i,
        )
        for i, label in enumerate([-1, 1, 1, 1, 1])
    ]
    fp = Scores([1, 0], [0, 1], [0, 0.1], [1, 0], [1, 0])
    gg = Scores([1, 0], [1, 0], [0, 0.1], [1, 0], [0, 1])
    report = diagnose(rows, fp, gg, V6, tmp_path, [False, True, False, False, False])
    errors = [json.loads(line) for line in (tmp_path / "errors.jsonl").read_text().splitlines()]
    assert [e["category"] for e in errors] == list(CATEGORIES)
    assert report["total_errors"] == sum(report["counts"].values()) == 4
    assert report["slices"]["ctx_empty"]["top1"]["gguf_fused_top1"] == 0.25
    assert report["slices"]["has_right_context=true"]["counts"]["quant_flip"] == 1
    assert report["wins"] == report["losses"] == report["harm"] == 1
    assert report["net"] == 0 and report["empty_delta_pt"] == 25
    assert baseline_hits(rows, tmp_path / "predictions.jsonl") == [False] * 4 + [True]
    with pytest.raises(ValueError):
        baseline_hits(rows[::-1], tmp_path / "predictions.jsonl")


def test_empty_pool_and_locked_split(tmp_path):
    row = Row.parse({"candidates": [], "gold": "あ"}, 0)
    assert diagnose([row], Scores([]), Scores([]), V6, tmp_path)["counts"]["pool_miss"] == 1
    for path, split in (
        ("anthy.jsonl", "val"),
        ("ajimee_v2.jsonl", "val"),
        ("val.jsonl", "test"),
        ("train.jsonl", "val"),
        ("val.jsonl", "train"),
    ):
        file = tmp_path / path
        file.write_text(json.dumps({"split": split}))
        with pytest.raises(ValueError):
            load_rows(file)
