import copy
import json

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM

from python.export import merge_wise_ft as wise


def tiny(fill=0, tied=True):
    config = LlamaConfig(
        vocab_size=16,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        tie_word_embeddings=tied,
    )
    model = LlamaForCausalLM(config).half()
    with torch.no_grad():
        for p in model.parameters():
            p.fill_(fill)
    return model


@pytest.mark.parametrize("tied", [True, False])
def test_interpolation_preserves_tying_and_precision(tied):
    base = tiny(0, tied)
    merged = wise.interpolate(base, tiny(2, tied), 0.75, 0.25)
    assert merged.lm_head.weight.dtype == torch.float16
    assert (merged.lm_head.weight is merged.model.embed_tokens.weight) == tied
    assert (merged.model.embed_tokens.weight == 0.5).all()
    assert (merged.lm_head.weight == 0.5).all()
    assert (merged.model.norm.weight == 1.5).all()
    assert not base.model.norm.weight.any()


def test_reject_mismatch():
    base = tiny()
    ft = copy.deepcopy(base)
    ft.model.norm.weight = torch.nn.Parameter(torch.ones(3))
    with pytest.raises(ValueError, match="Shape"):
        wise.interpolate(base, ft, 0.2, 0.5)
    del ft.model.norm
    with pytest.raises(ValueError, match="keys"):
        wise.interpolate(base, ft, 0.2, 0.5)


def test_sweep_constraints_and_tokenizer(tmp_path, monkeypatch):
    for i in (0, 1):
        model = tmp_path / str(i)
        tiny(i).save_pretrained(model)
        (model / "tokenizer.json").write_text(str(i))
    val = tmp_path / "val.jsonl"
    val.write_text('{"label":0,"candidates":["a","b"]}\n' * 3)
    out = tmp_path / "out"
    fusion = tmp_path / "fusion.yaml"
    fusion.write_text("{}")
    argv = [
        "--base-model",
        str(tmp_path / "0"),
        "--ft-model",
        str(tmp_path / "1"),
        "--output-dir",
        str(out),
        "--sweep-alphas",
        "0,0.5,1",
        "--eval-jsonl",
        str(val),
        "--fusion-config",
        str(fusion),
        "--export-gguf",
        "--max-harm",
        "0",
    ]
    with pytest.raises(ValueError, match="Tokenizer"):
        wise.main(argv)
    (tmp_path / "1/tokenizer.json").write_text("0")
    results = iter(
        [[True, False, False], [False, True, True], [True, False, True], [True, False, False]]
    )
    monkeypatch.setattr(wise, "export_and_score", lambda *args: next(results))
    wise.main(argv)
    report = json.loads((out / "sweep_results.json").read_text())
    assert report["best"]["alpha"] == 0.5
    assert (wise.load_checkpoint(out / "best").model.norm.weight == 0.5).all()
    assert wise.select_best([{"strict": 1, "harm": 0, "empty_delta_pt": -1}], 2, 0) is None
