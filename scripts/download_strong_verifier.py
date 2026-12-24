"""Download a strong 7B/8B ungated open verifier into cleanroom models/ via hf-mirror.com."""

from __future__ import annotations

import argparse
import os
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--dest-dir", type=Path, required=True)
    args = parser.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    from huggingface_hub import snapshot_download

    args.dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"[DL] Downloading {args.repo_id} -> {args.dest_dir} via {os.environ['HF_ENDPOINT']}", flush=True)
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(args.dest_dir),
        ignore_patterns=["*.msgpack", "*.h5", "*.ot", "original/*"],
    )
    print(f"[OK] Downloaded {args.repo_id} -> {args.dest_dir}", flush=True)


if __name__ == "__main__":
    main()
