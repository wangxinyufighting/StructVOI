"""Ingest and seal ONLY the new MMLU-Pro & TruthfulQA-MC2 benchmarks (leaves existing splits untouched)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from server_fetch_and_split import ingest_mmlu_pro, ingest_truthfulqa_mc2
from structvoi.data.parsers import parse_mmlu_pro_parquets, parse_truthfulqa_mc2_parquet
from structvoi.data.splits import build_clean_room_splits


def main() -> None:
    os.environ.setdefault("USE_HF_MIRROR", "1")
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    vault_dir = ROOT / "sealed_vault"
    manifest_dir = ROOT / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    summary = {}

    # 1. MMLU-Pro (10-option mutually exclusive, 14 academic categories)
    mp_info = ingest_mmlu_pro(raw_dir)
    mp_recs = parse_mmlu_pro_parquets(raw_dir / "mmlu_pro", max_records=2400, seed=20261224)
    print(f"[PARSE] MMLU-Pro stratified total={len(mp_recs)}", flush=True)
    mp_bundle = build_clean_room_splits(
        "mmlu_pro", mp_recs, ratios=(0.25, 0.25, 0.50),
        jaccard_threshold=0.70, seed=20261224,
        processed_dir=proc_dir, sealed_vault_dir=vault_dir,
    )
    summary["mmlu_pro"] = {"raw": mp_info, "manifest": mp_bundle.manifest}
    print("[OK] MMLU-Pro counts:", mp_bundle.manifest["counts"], flush=True)

    # 2. TruthfulQA-MC2 (multi-true factuality, 3..7 shuffled options)
    tqa_info = ingest_truthfulqa_mc2(raw_dir)
    tqa_recs = parse_truthfulqa_mc2_parquet(
        raw_dir / "truthfulqa" / "mc_validation.parquet", min_options=3, max_options=7, seed=20261224
    )
    print(f"[PARSE] TruthfulQA-MC2 total={len(tqa_recs)}", flush=True)
    tqa_bundle = build_clean_room_splits(
        "truthfulqa_mc2", tqa_recs, ratios=(0.25, 0.20, 0.55),
        jaccard_threshold=0.70, seed=20261224,
        processed_dir=proc_dir, sealed_vault_dir=vault_dir,
    )
    summary["truthfulqa_mc2"] = {"raw": tqa_info, "manifest": tqa_bundle.manifest}
    print("[OK] TruthfulQA-MC2 counts:", tqa_bundle.manifest["counts"], flush=True)

    (manifest_dir / "new_benchmarks_manifest.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[DONE] Sealed MMLU-Pro and TruthfulQA-MC2 cleanly.", flush=True)


if __name__ == "__main__":
    main()
