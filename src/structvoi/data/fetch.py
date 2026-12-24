"""Official raw benchmark downloader with SHA-256 verification (Zero prior cache reuse)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import requests


BENCHMARK_SOURCES: dict[str, dict[str, str]] = {
    "cmb_train": {
        "url": "https://huggingface.co/datasets/FreedomIntelligence/CMB/resolve/main/CMB-Exam/CMB-train/CMB-train-merge.json",
        "relpath": "cmb/CMB-train-merge.json",
        "description": "Official FreedomIntelligence/CMB training split (TCM multi-select extracted freshly)",
    },
    "ptm_prescriptions": {
        "url": "https://raw.githubusercontent.com/yao8839836/PTM/master/data/prescriptions.txt",
        "relpath": "ptm/prescriptions.txt",
        "description": "Official yao8839836/PTM prescriptions raw text",
    },
    "multirc_parquet_meta": {
        "url": "https://huggingface.co/api/datasets/aps/super_glue/parquet/multirc",
        "relpath": "multirc/parquet_index.json",
        "description": "Official SuperGLUE MultiRC parquet manifest from HuggingFace Hub",
    },
    "qampari_dev": {
        "url": "https://huggingface.co/datasets/momo4382/QAMPARI/resolve/main/dev_data.jsonl",
        "relpath": "qampari/dev_data.jsonl",
        "description": "Official QAMPARI dev jsonl (alias-cluster open-set QA)",
    },
    "qampari_test": {
        "url": "https://huggingface.co/datasets/momo4382/QAMPARI/resolve/main/test_data.jsonl",
        "relpath": "qampari/test_data.jsonl",
        "description": "Official QAMPARI test jsonl (alias-cluster open-set QA)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dest: Path, timeout: int = 60, max_retries: int = 3) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with requests.get(url, stream=True, timeout=timeout) as resp:
                resp.raise_for_status()
                with dest.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=1 << 16):
                        if chunk:
                            f.write(chunk)
            return {
                "url": url,
                "path": str(dest),
                "bytes": dest.stat().st_size,
                "sha256": sha256_file(dest),
            }
        except requests.RequestException as exc:
            last_err = exc
            if attempt == max_retries:
                raise
    assert last_err is not None
    raise last_err


def fetch_all_benchmarks(
    raw_dir: Path,
    manifest_path: Path,
    only: list[str] | None = None,
    timeout: int = 60,
) -> dict[str, Any]:
    """Download selected official benchmark files and write manifests/raw_sha256.json."""
    keys = list(BENCHMARK_SOURCES.keys()) if only is None else list(only)
    records: dict[str, Any] = {}
    for k in keys:
        spec = BENCHMARK_SOURCES[k]
        dest = raw_dir / spec["relpath"]
        info = download_file(spec["url"], dest, timeout=timeout)
        info["description"] = spec["description"]
        records[k] = info

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(records, indent=2, ensure_ascii=False), encoding="utf-8")
    return records
