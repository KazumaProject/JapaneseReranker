"""Hugging Face Hub sync utilities for Private Dataset and Model repositories."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi

DEFAULT_MODEL_IGNORE_PATTERNS: tuple[str, ...] = (
    "checkpoint-*",
    "checkpoint-*/**",
    "training_state.pt",
)


def _get_api(api: HfApi | None = None, token: str | None = None) -> HfApi:
    if api is not None:
        return api
    resolved_token = token or os.environ.get("HF_TOKEN")
    return HfApi(token=resolved_token)


def upload_data(
    local_path: str | Path,
    repo_id: str,
    *,
    path_in_repo: str | None = None,
    private: bool = True,
    token: str | None = None,
    commit_message: str | None = None,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    api: HfApi | None = None,
) -> str:
    """Upload a local dataset file or folder to a Hugging Face Dataset repository."""
    src = Path(local_path)
    if not src.exists():
        raise FileNotFoundError(f"Local data path does not exist: {src}")

    hf_api = _get_api(api=api, token=token)
    hf_api.create_repo(
        repo_id=repo_id,
        repo_type="dataset",
        private=private,
        exist_ok=True,
    )

    if src.is_dir():
        kwargs: dict[str, Any] = {
            "folder_path": str(src),
            "repo_id": repo_id,
            "repo_type": "dataset",
            "commit_message": commit_message or f"Upload dataset folder {src.name}",
        }
        if path_in_repo:
            kwargs["path_in_repo"] = path_in_repo
        if allow_patterns:
            kwargs["allow_patterns"] = list(allow_patterns)
        if ignore_patterns:
            kwargs["ignore_patterns"] = list(ignore_patterns)
        hf_api.upload_folder(**kwargs)
        return f"https://huggingface.co/datasets/{repo_id}"

    remote_path = path_in_repo or src.name
    hf_api.upload_file(
        path_or_fileobj=str(src),
        path_in_repo=remote_path,
        repo_id=repo_id,
        repo_type="dataset",
        commit_message=commit_message or f"Upload dataset file {remote_path}",
    )
    return f"https://huggingface.co/datasets/{repo_id}"


def download_data(
    repo_id: str,
    local_dir: str | Path,
    *,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    revision: str | None = None,
    token: str | None = None,
    api: HfApi | None = None,
) -> Path:
    """Download a Hugging Face Dataset repository into ``local_dir`` via ``snapshot_download``."""
    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    hf_api = _get_api(api=api, token=token)

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "dataset",
        "local_dir": str(dst),
    }
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    if ignore_patterns:
        kwargs["ignore_patterns"] = list(ignore_patterns)
    if revision:
        kwargs["revision"] = revision

    downloaded = hf_api.snapshot_download(**kwargs)
    return Path(downloaded) if isinstance(downloaded, (str, Path)) else dst


def upload_model(
    local_dir: str | Path,
    repo_id: str,
    *,
    path_in_repo: str | None = None,
    private: bool = True,
    token: str | None = None,
    commit_message: str | None = None,
    include_checkpoints: bool = False,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    api: HfApi | None = None,
) -> str:
    """Upload a trained HF model directory to a Hugging Face Model repository."""
    src = Path(local_dir)
    if not src.is_dir():
        raise FileNotFoundError(f"Local model directory not found: {src}")

    hf_api = _get_api(api=api, token=token)
    hf_api.create_repo(
        repo_id=repo_id,
        repo_type="model",
        private=private,
        exist_ok=True,
    )

    merged_ignore: list[str] = list(ignore_patterns) if ignore_patterns else []
    if not include_checkpoints:
        for pat in DEFAULT_MODEL_IGNORE_PATTERNS:
            if pat not in merged_ignore:
                merged_ignore.append(pat)

    kwargs: dict[str, Any] = {
        "folder_path": str(src),
        "repo_id": repo_id,
        "repo_type": "model",
        "commit_message": commit_message or f"Upload model checkpoint {src.name}",
    }
    if path_in_repo:
        kwargs["path_in_repo"] = path_in_repo
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    if merged_ignore:
        kwargs["ignore_patterns"] = merged_ignore

    hf_api.upload_folder(**kwargs)
    return f"https://huggingface.co/{repo_id}"


def download_model(
    repo_id: str,
    local_dir: str | Path,
    *,
    allow_patterns: Sequence[str] | None = None,
    ignore_patterns: Sequence[str] | None = None,
    revision: str | None = None,
    token: str | None = None,
    api: HfApi | None = None,
) -> Path:
    """Download a Hugging Face Model repository into ``local_dir`` via ``snapshot_download``."""
    dst = Path(local_dir)
    dst.mkdir(parents=True, exist_ok=True)
    hf_api = _get_api(api=api, token=token)

    kwargs: dict[str, Any] = {
        "repo_id": repo_id,
        "repo_type": "model",
        "local_dir": str(dst),
    }
    if allow_patterns:
        kwargs["allow_patterns"] = list(allow_patterns)
    if ignore_patterns:
        kwargs["ignore_patterns"] = list(ignore_patterns)
    if revision:
        kwargs["revision"] = revision

    downloaded = hf_api.snapshot_download(**kwargs)
    return Path(downloaded) if isinstance(downloaded, (str, Path)) else dst


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sync IME FIM Reranker datasets and models with Hugging Face Hub."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # upload-data
    p_up_data = sub.add_parser("upload-data", help="Upload local data file/dir to HF Dataset Repo.")
    p_up_data.add_argument("--local-path", required=True, help="Local file or folder to upload.")
    p_up_data.add_argument("--repo-id", required=True, help="Target HF Dataset repo (user/repo).")
    p_up_data.add_argument("--path-in-repo", default=None, help="Optional subdir/path inside repo.")
    p_up_data.add_argument("--public", action="store_true", help="Create public repo (default: private).")
    p_up_data.add_argument("--allow-patterns", nargs="*", default=None)
    p_up_data.add_argument("--ignore-patterns", nargs="*", default=None)
    p_up_data.add_argument("--commit-message", default=None)
    p_up_data.add_argument("--token", default=None)

    # download-data
    p_dn_data = sub.add_parser("download-data", help="Download HF Dataset Repo to local directory.")
    p_dn_data.add_argument("--repo-id", required=True, help="Source HF Dataset repo (user/repo).")
    p_dn_data.add_argument("--local-dir", required=True, help="Destination local directory.")
    p_dn_data.add_argument("--allow-patterns", nargs="*", default=None)
    p_dn_data.add_argument("--ignore-patterns", nargs="*", default=None)
    p_dn_data.add_argument("--revision", default=None)
    p_dn_data.add_argument("--token", default=None)

    # upload-model
    p_up_mod = sub.add_parser("upload-model", help="Upload trained model folder to HF Model Repo.")
    p_up_mod.add_argument("--local-dir", required=True, help="Local model directory to upload.")
    p_up_mod.add_argument("--repo-id", required=True, help="Target HF Model repo (user/repo).")
    p_up_mod.add_argument("--path-in-repo", default=None, help="Optional subdir inside repo.")
    p_up_mod.add_argument("--public", action="store_true", help="Create public repo (default: private).")
    p_up_mod.add_argument("--include-checkpoints", action="store_true")
    p_up_mod.add_argument("--allow-patterns", nargs="*", default=None)
    p_up_mod.add_argument("--ignore-patterns", nargs="*", default=None)
    p_up_mod.add_argument("--commit-message", default=None)
    p_up_mod.add_argument("--token", default=None)

    # download-model
    p_dn_mod = sub.add_parser("download-model", help="Download HF Model Repo to local directory.")
    p_dn_mod.add_argument("--repo-id", required=True, help="Source HF Model repo (user/repo).")
    p_dn_mod.add_argument("--local-dir", required=True, help="Destination local directory.")
    p_dn_mod.add_argument("--allow-patterns", nargs="*", default=None)
    p_dn_mod.add_argument("--ignore-patterns", nargs="*", default=None)
    p_dn_mod.add_argument("--revision", default=None)
    p_dn_mod.add_argument("--token", default=None)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None, *, api: HfApi | None = None) -> None:
    args = parse_args(argv)

    if args.command == "upload-data":
        url = upload_data(
            local_path=args.local_path,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
            private=not args.public,
            token=args.token,
            commit_message=args.commit_message,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
            api=api,
        )
        print(f"Uploaded data {args.local_path} -> {url}")
    elif args.command == "download-data":
        out = download_data(
            repo_id=args.repo_id,
            local_dir=args.local_dir,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
            revision=args.revision,
            token=args.token,
            api=api,
        )
        print(f"Downloaded dataset {args.repo_id} -> {out}")
    elif args.command == "upload-model":
        url = upload_model(
            local_dir=args.local_dir,
            repo_id=args.repo_id,
            path_in_repo=args.path_in_repo,
            private=not args.public,
            token=args.token,
            commit_message=args.commit_message,
            include_checkpoints=args.include_checkpoints,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
            api=api,
        )
        print(f"Uploaded model {args.local_dir} -> {url}")
    elif args.command == "download-model":
        out = download_model(
            repo_id=args.repo_id,
            local_dir=args.local_dir,
            allow_patterns=args.allow_patterns,
            ignore_patterns=args.ignore_patterns,
            revision=args.revision,
            token=args.token,
            api=api,
        )
        print(f"Downloaded model {args.repo_id} -> {out}")


if __name__ == "__main__":
    main()
