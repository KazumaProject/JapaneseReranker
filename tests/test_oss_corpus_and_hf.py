"""Offline tests for OSS corpus streaming/mixing/filtering and Hugging Face Hub sync utilities."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pytest

from python.data.fetch_oss_corpus import (
    DEFAULT_CORPUS_SOURCES,
    CorpusFetchConfig,
    CorpusSourceConfig,
    clean_and_split_sentences,
    extract_texts_from_record,
    fetch_oss_corpus,
    is_clean_japanese_sentence,
    is_modern_kana_record,
    is_modern_kana_sentence,
    normalize_text,
)
from python.data.generate_fim import LeakFilter
from python.utils.hf_sync import (
    DEFAULT_MODEL_IGNORE_PATTERNS,
    download_data,
    download_model,
    upload_data,
    upload_model,
)
from python.utils.hf_sync import (
    main as hf_sync_main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
COLAB_NOTEBOOK = REPO_ROOT / "notebooks" / "run_colab_train.ipynb"


def test_default_corpus_sources_match_plan_ratios() -> None:
    by_key = {s.key: s for s in DEFAULT_CORPUS_SOURCES}
    assert set(by_key.keys()) == {"fineweb2", "wikipedia", "aozora", "chat"}
    assert by_key["fineweb2"].dataset_id == "HuggingFaceFW/fineweb-2"
    assert by_key["fineweb2"].dataset_name == "jpn_Jpan"
    assert by_key["fineweb2"].weight == pytest.approx(0.55)
    assert by_key["wikipedia"].dataset_id == "wikimedia/wikipedia"
    assert by_key["wikipedia"].dataset_name == "20231101.ja"
    assert by_key["wikipedia"].weight == pytest.approx(0.25)
    assert by_key["aozora"].weight == pytest.approx(0.10)
    assert by_key["aozora"].modern_kana_only is True
    assert by_key["chat"].weight == pytest.approx(0.10)
    assert sum(s.weight for s in DEFAULT_CORPUS_SOURCES) == pytest.approx(1.0)


def test_text_cleaning_noise_and_modern_kana_filters() -> None:
    # NFKC normalization + sentence splitting
    raw = "全角１２３と　スペースを正規化する。二番目の日本語の文です！"
    sents = clean_and_split_sentences(raw)
    assert sents == ["全角123と スペースを正規化する。", "二番目の日本語の文です!"]

    assert normalize_text("ＡＢＣ\u3000テスト\x07") == "ABC テスト"

    # Noise filters: too short, too long, URL, low Japanese ratio, no hiragana
    assert is_clean_japanese_sentence("短い文。") is False
    assert is_clean_japanese_sentence("あ" * 300) is False
    assert is_clean_japanese_sentence("詳細は https://example.com をご覧ください。") is False
    assert is_clean_japanese_sentence("This is mostly English text with 日本語.") is False
    assert is_clean_japanese_sentence("漢字熟語連続見出記号一覧表") is False
    assert is_clean_japanese_sentence("昨日は橋を渡って学校へ行きました。") is True

    # Modern kana filters for Aozora
    assert is_modern_kana_record({"meta": {"文字遣い種別": "新字新仮名"}}) is True
    assert is_modern_kana_record({"meta": {"文字遣い種別": "旧字旧仮名"}}) is False
    assert is_modern_kana_sentence("吾輩は猫である。名前はまだ無い。") is True
    assert is_modern_kana_sentence("それは実に不思議なことだと思ふのである。") is False
    assert is_modern_kana_sentence("庭の隅に美しい花が咲いてゐた。") is False

    # Chat utterances extraction
    chat_rec = {"utterances": [{"text": "今日はいい天気ですね。"}, {"text": "本当ですね。"}]}
    assert extract_texts_from_record(chat_rec, preferred_field="utterances") == [
        "今日はいい天気ですね。",
        "本当ですね。",
    ]


def test_fetch_oss_corpus_mixing_ratios_filtering_and_leak_exclusion(tmp_path: Path) -> None:
    leaked_sentence = "昨日は橋を渡って学校へ行った。"  # 15 chars
    leak_filter = LeakFilter.from_texts([leaked_sentence], min_match_chars=15)

    def mock_loader(src: CorpusSourceConfig) -> Iterable[Mapping[str, Any]]:
        if src.key == "fineweb2":
            yield {"text": "This is pure English noise that must be dropped."}
            yield {"text": f"前置きです。{leaked_sentence}後置きです。"}
            for i in range(200):
                yield {"text": f"ウェブ記事の自然な日本語の文章番号{i:03d}を出力します。"}
        elif src.key == "wikipedia":
            for i in range(100):
                yield {"text": f"百科事典の日本語の解説文章番号{i:03d}を記録します。"}
        elif src.key == "aozora":
            # Archaic metadata record -> rejected
            yield {
                "meta": {"文字遣い種別": "旧字旧仮名"},
                "text": "昔あるところに不思議な物語が伝はつてゐたのである。",
            }
            # Archaic text in modern record -> rejected
            yield {
                "meta": {"文字遣い種別": "新字新仮名"},
                "text": "静かな夜に遠い故郷のことを思ふのである。",
            }
            for i in range(60):
                yield {
                    "meta": {"文字遣い種別": "新字新仮名"},
                    "text": f"現代仮名遣いの小説の文章番号{i:03d}を静かに読みます。",
                }
        elif src.key == "chat":
            for i in range(60):
                yield {
                    "utterances": [
                        {"text": f"友達と雑談している自然な会話文番号{i:03d}ですよ。"},
                        {"text": "短い"},  # filtered out
                    ]
                }

    config = CorpusFetchConfig(
        output_dir=tmp_path,
        max_chars=None,
        max_docs=100,
        val_ratio=0.10,
        seed=42,
    )
    stats = fetch_oss_corpus(config, leak_filter=leak_filter, dataset_loader=mock_loader)

    assert stats.train_path.is_file()
    assert stats.val_path.is_file()
    assert stats.train_sentences + stats.val_sentences == 100
    assert stats.val_sentences > 0
    assert stats.train_sentences > stats.val_sentences

    # Exact 55 / 25 / 10 / 10 mixing ratio across the 100 accepted sentences!
    assert stats.per_source["fineweb2"].sentences_accepted == 55
    assert stats.per_source["wikipedia"].sentences_accepted == 25
    assert stats.per_source["aozora"].sentences_accepted == 10
    assert stats.per_source["chat"].sentences_accepted == 10

    # Verify noise, archaic, and benchmark-leak exclusions worked
    assert stats.per_source["fineweb2"].filtered_noise >= 1
    assert stats.per_source["fineweb2"].filtered_leaked >= 1
    assert stats.per_source["aozora"].filtered_archaic >= 2
    assert stats.per_source["chat"].filtered_noise >= 1

    all_written = (
        stats.train_path.read_text(encoding="utf-8") + stats.val_path.read_text(encoding="utf-8")
    )
    assert leaked_sentence not in all_written
    assert "思ふ" not in all_written
    assert "English noise" not in all_written


def test_fetch_oss_corpus_skips_failed_source_gracefully(tmp_path: Path) -> None:
    def flaky_loader(src: CorpusSourceConfig) -> Iterable[Mapping[str, Any]]:
        if src.key == "aozora":
            raise ConnectionError("Simulated HF Hub outage")
        for i in range(30):
            yield {"text": f"ソース{src.key}の正常な日本語テスト文番号{i:03d}です。"}

    config = CorpusFetchConfig(
        output_dir=tmp_path,
        max_chars=None,
        max_docs=40,
        val_ratio=0.0,
        skip_on_error=True,
        seed=7,
    )
    stats = fetch_oss_corpus(config, dataset_loader=flaky_loader)
    assert stats.per_source["aozora"].failed is True
    assert "Simulated HF Hub outage" in stats.per_source["aozora"].error_message
    assert stats.per_source["fineweb2"].sentences_accepted > 0
    assert stats.per_source["wikipedia"].sentences_accepted > 0
    assert stats.per_source["chat"].sentences_accepted > 0


class _MockHfApi:
    """In-memory mock of huggingface_hub.HfApi for offline unit tests."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def create_repo(self, **kwargs: Any) -> str:
        self.calls.append(("create_repo", kwargs))
        return f"https://huggingface.co/{kwargs['repo_id']}"

    def upload_folder(self, **kwargs: Any) -> None:
        self.calls.append(("upload_folder", kwargs))

    def upload_file(self, **kwargs: Any) -> None:
        self.calls.append(("upload_file", kwargs))

    def snapshot_download(self, **kwargs: Any) -> str:
        self.calls.append(("snapshot_download", kwargs))
        local_dir = Path(kwargs["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        return str(local_dir)


def test_hf_sync_upload_and_download_data_and_models(tmp_path: Path) -> None:
    mock_api = _MockHfApi()

    # 1. upload-data (folder) -> private=True Dataset repo
    data_dir = tmp_path / "data_bundle"
    data_dir.mkdir()
    (data_dir / "stage1_fim.jsonl").write_text("{}\n", encoding="utf-8")

    url = upload_data(data_dir, "user/ime-data", api=mock_api)  # type: ignore[arg-type]
    assert url == "https://huggingface.co/datasets/user/ime-data"
    assert mock_api.calls[0] == (
        "create_repo",
        {"repo_id": "user/ime-data", "repo_type": "dataset", "private": True, "exist_ok": True},
    )
    assert mock_api.calls[1][0] == "upload_folder"
    assert mock_api.calls[1][1]["repo_type"] == "dataset"

    # 2. upload-data (single file)
    single_file = data_dir / "stage1_fim.jsonl"
    upload_data(
        single_file,
        "user/ime-data",
        path_in_repo="v1/stage1_fim.jsonl",
        api=mock_api,  # type: ignore[arg-type]
    )
    assert mock_api.calls[-1][0] == "upload_file"
    assert mock_api.calls[-1][1]["path_in_repo"] == "v1/stage1_fim.jsonl"

    # 3. download-data via snapshot_download
    dl_dir = tmp_path / "downloaded_data"
    out_dir = download_data("user/ime-data", dl_dir, api=mock_api)  # type: ignore[arg-type]
    assert out_dir == dl_dir
    assert mock_api.calls[-1] == (
        "snapshot_download",
        {"repo_id": "user/ime-data", "repo_type": "dataset", "local_dir": str(dl_dir)},
    )

    # 4. upload-model -> private=True Model repo ignoring checkpoint-* by default
    model_dir = tmp_path / "model_stage2"
    model_dir.mkdir()
    (model_dir / "config.json").write_text("{}", encoding="utf-8")
    upload_model(model_dir, "user/ime-model", api=mock_api)  # type: ignore[arg-type]
    assert mock_api.calls[-2][1]["repo_type"] == "model"
    assert mock_api.calls[-2][1]["private"] is True
    assert mock_api.calls[-1][0] == "upload_folder"
    for pat in DEFAULT_MODEL_IGNORE_PATTERNS:
        assert pat in mock_api.calls[-1][1]["ignore_patterns"]

    # 5. download-model
    dl_model = tmp_path / "downloaded_model"
    out_model = download_model("user/ime-model", dl_model, api=mock_api)  # type: ignore[arg-type]
    assert out_model == dl_model
    assert mock_api.calls[-1][1]["repo_type"] == "model"


def test_hf_sync_cli_subcommands(tmp_path: Path) -> None:
    mock_api = _MockHfApi()
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "stage1_lm_corpus.txt").write_text("テスト\n", encoding="utf-8")
    model_dir = tmp_path / "model"
    model_dir.mkdir()

    hf_sync_main(
        ["upload-data", "--local-path", str(data_dir), "--repo-id", "org/ds"],
        api=mock_api,  # type: ignore[arg-type]
    )
    hf_sync_main(
        ["download-data", "--repo-id", "org/ds", "--local-dir", str(tmp_path / "dl_ds")],
        api=mock_api,  # type: ignore[arg-type]
    )
    hf_sync_main(
        ["upload-model", "--local-dir", str(model_dir), "--repo-id", "org/mod"],
        api=mock_api,  # type: ignore[arg-type]
    )
    hf_sync_main(
        ["download-model", "--repo-id", "org/mod", "--local-dir", str(tmp_path / "dl_mod")],
        api=mock_api,  # type: ignore[arg-type]
    )

    methods = [name for name, _ in mock_api.calls]
    assert methods == [
        "create_repo",
        "upload_folder",
        "snapshot_download",
        "create_repo",
        "upload_folder",
        "snapshot_download",
    ]


def test_colab_notebook_hybrid_hf_and_drive_workflow() -> None:
    nb = json.loads(COLAB_NOTEBOOK.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "download-data" in source
    assert "upload-model" in source
    assert "/content/data" in source
    assert "/content/drive/MyDrive/ime-reranker/checkpoints" in source
    assert "python.utils.hf_sync" in source
