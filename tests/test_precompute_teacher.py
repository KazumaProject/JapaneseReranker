import json
import math
import weakref
from types import SimpleNamespace

import pytest
import torch

from python.train import precompute_teacher as teacher


class BoundaryTokenizer:
    is_fast = True
    bos_token_id = 0
    pad_token_id = 0
    eos_token_id = 0

    def __init__(self):
        self.calls = []

    def __call__(self, text, *, return_offsets_mapping, add_special_tokens):
        self.calls.append(text)
        assert return_offsets_mapping and not add_special_tokens
        offsets = []
        i = 0
        while i < len(text):
            end = i + (2 if text.startswith("東京", i) else 1)
            offsets.append((i, end))
            i = end
        return {"input_ids": [1] * len(offsets), "offset_mapping": offsets}


class Uniform:
    def get_output_embeddings(self):
        return None

    def __call__(self, input_ids, **kw):
        return SimpleNamespace(logits=torch.zeros(*input_ids.shape, 4))


def test_boundary_crossing_and_shifted_targets():
    tok = BoundaryTokenizer()
    ids, mask = teacher.encode_teacher_sequence(tok, "あ東", "京", "駅", 8)
    assert ids == [0, 1, 1, 1] and mask == [False, True, True]
    assert tok.calls == ["あ東京駅"]
    scores = teacher.score_candidates_with_teacher_model(
        Uniform(),
        tok,
        [
            {"left": "あ東", "candidates": ["京", "町"], "right": "駅"},
            {"left": "東", "candidates": ["京駅"], "right": ""},
        ],
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    # Pool-level boundary-merge-invariant scoring: "あ東京駅" merges "東"+"京" so both candidates
    # condition on shared pre-merge prefix "あ": "東京"+"駅" (2 toks) vs "東"+"町"+"駅" (3 toks).
    assert scores[0] == pytest.approx([-2 * math.log(4), -3 * math.log(4)])
    assert scores[1] == pytest.approx([-2 * math.log(4)])


def test_trim_by_character_and_slow_fallback():
    tok = BoundaryTokenizer()
    ids, mask = teacher.encode_teacher_sequence(tok, "あい東", "京", "駅", 3)
    assert tok.calls == ["あい東京駅", "い東京駅", "東京駅"]
    assert ids == [0, 1, 1] and mask == [True, True]
    tok.is_fast = False
    tok.encode = lambda text, add_special_tokens: [1] * len(text)
    ids, mask = teacher.encode_teacher_sequence(tok, "東", "京", "駅", 5)
    assert ids == [0, 1, 1, 1] and mask == [False, True, True]


def test_ensemble_sequential_and_resume(tmp_path, monkeypatch):
    loaded = []
    refs = []

    def load(name, **kw):
        assert all(ref() is None for ref in refs)
        model = Uniform()
        model.name = name
        loaded.append(name)
        refs.append(weakref.ref(model))
        return model, torch.device("cpu")

    def score(model, tok, rows, **kwargs):
        return [[r["i"], 0] if model.name == "a" else [0, r["i"]] for r in rows]

    monkeypatch.setattr(teacher, "_load_teacher_model", load)
    monkeypatch.setattr(teacher.AutoTokenizer, "from_pretrained", lambda name: BoundaryTokenizer())
    monkeypatch.setattr(teacher, "score_candidates_with_teacher_model", score)
    source = tmp_path / "train.jsonl"
    dest = tmp_path / "scores.jsonl"
    source.write_text(
        "".join(
            json.dumps({"i": i, "left": "長" * i, "candidates": ["a", "b"]}) + "\n"
            for i in [3, 1, 2]
        )
    )
    args = [
        "--input",
        str(source),
        "--output",
        str(dest),
        "--teacher-models",
        "a",
        "b",
        "--teacher-weights",
        "0.25",
        "0.75",
        "--teacher-temps",
        "1",
        "2",
        "--device",
        "cpu",
        "--batch-size",
        "1",
    ]
    teacher.main(args + ["--max-records", "2"])
    teacher.main(args)
    assert loaded == ["a", "b", "a", "b"]
    rows = [json.loads(line) for line in dest.read_text().splitlines()]
    assert [r["i"] for r in rows] == [3, 1, 2]
    for row in rows:
        i = row["i"]
        assert row["teacher_scores_per_model"] == [[i, 0], [0, i]]
        expected = 0.25 * torch.tensor([float(i), 0]).log_softmax(0) + 0.75 * torch.tensor(
            [0, i / 2]
        ).log_softmax(0)
        assert row["teacher_scores"] == pytest.approx(expected.tolist())
    with pytest.raises(ValueError):
        teacher.precompute_teacher_jsonl(
            source, dest, teacher_models=["a", "b"], teacher_temps=[0, 2]
        )
    teacher.precompute_teacher_jsonl(
        source, dest, teacher_model_name="a", resume=False, device_spec="cpu"
    )
    assert json.loads(dest.read_text().splitlines()[0])["teacher_scores"] == [3, 0]
