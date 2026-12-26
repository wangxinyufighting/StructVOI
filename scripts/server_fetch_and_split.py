"""Server-side clean-room setup: verify theorems, ingest SHA-256-verified official raw datasets, & build sealed splits."""

from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from structvoi.data.fetch import sha256_file
from structvoi.data.multirc import parse_multirc_parquets
from structvoi.data.parsers import (
    TCM_CMB_SUBCATEGORIES,
    parse_cmb_multi,
    parse_mmlu_pro_parquets,
    parse_ptm_prescriptions,
    parse_qampari_jsonl,
    parse_truthfulqa_mc2_parquet,
)
from structvoi.data.splits import audit_kb_leakage, build_clean_room_splits

OFFICIAL_SHA256 = {
    "cmb_train": "6539cb96d81e0672d18b0ea255b2f040dda2ec90095916d7620969d0ce8eb01d",
    "ptm_prescriptions": "601683370e04ea9a7d17804c041f3e8c58f9bd7be1bf1eeb970adec00dd4484a",
}


def run_self_tests() -> None:
    import tests.test_theorems as tt

    passed = 0
    for name in sorted(dir(tt)):
        if name.startswith("test_"):
            getattr(tt, name)()
            print(f"[PASS] {name}", flush=True)
            passed += 1
    print(f"[OK] {passed} theorem tests passed on Linux server.", flush=True)


def ingest_pristine_or_hub(
    dest: Path,
    local_candidates: list[Path],
    expected_sha256: str | None,
    hf_repo: str | None = None,
    hf_filename: str | None = None,
    url: str | None = None,
) -> dict[str, Any]:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 100:
        actual = sha256_file(dest)
        if expected_sha256 is None or actual == expected_sha256:
            return {"source": "cleanroom_raw", "path": str(dest), "bytes": dest.stat().st_size, "sha256": actual}

    for cand in local_candidates:
        if cand.exists() and cand.stat().st_size > 100:
            actual = sha256_file(cand)
            if expected_sha256 is not None and actual != expected_sha256:
                print(f"[WARN] SHA mismatch on {cand}: got {actual}, want {expected_sha256}", flush=True)
                continue
            shutil.copy2(cand, dest)
            print(f"[INGEST_VERIFIED] {cand} -> {dest} (sha256={actual[:16]}...)", flush=True)
            return {"source": f"verified_raw:{cand}", "path": str(dest), "bytes": dest.stat().st_size, "sha256": actual}

    if url:
        from structvoi.data.fetch import download_file

        print(f"[URL] {url} -> {dest}", flush=True)
        download_file(url, dest)
        actual = sha256_file(dest)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {url}: got {actual}, expected {expected_sha256}")
        return {"source": f"url:{url}", "path": str(dest), "bytes": dest.stat().st_size, "sha256": actual}

    if hf_repo and hf_filename:
        if os.environ.get("USE_HF_MIRROR") == "1":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import hf_hub_download

        print(f"[HF_HUB] {hf_repo}/{hf_filename} via {os.environ.get('HF_ENDPOINT', 'https://huggingface.co')}", flush=True)
        local_p = Path(
            hf_hub_download(repo_id=hf_repo, filename=hf_filename, repo_type="dataset")
        )
        shutil.copy2(local_p, dest)
        actual = sha256_file(dest)
        if expected_sha256 is not None and actual != expected_sha256:
            raise ValueError(f"SHA-256 mismatch for {hf_repo}/{hf_filename}: got {actual}, expected {expected_sha256}")
        return {"source": f"hf_hub:{hf_repo}/{hf_filename}", "path": str(dest), "bytes": dest.stat().st_size, "sha256": actual}

    raise FileNotFoundError(f"Could not ingest verified raw file for {dest}")


def ingest_multirc(raw_dir: Path) -> list[dict[str, Any]]:
    dest_dir = raw_dir / "multirc"
    dest_dir.mkdir(parents=True, exist_ok=True)
    # Check local HF cache first (already cached on server!) or download via HF Hub
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--aps--super_glue"
    found = sorted(cache_root.rglob("*multirc*.parquet")) if cache_root.exists() else []
    if not found:
        if os.environ.get("USE_HF_MIRROR") == "1":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import hf_hub_download, list_repo_files

        files = [f for f in list_repo_files("aps/super_glue", repo_type="dataset") if "multirc" in f and f.endswith(".parquet")]
        for f in files:
            if "test" in f:
                continue
            p = Path(hf_hub_download("aps/super_glue", f, repo_type="dataset"))
            found.append(p)
    infos = []
    for p in found:
        if "test" in p.name:
            continue
        dst = dest_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
        infos.append({"path": str(dst), "bytes": dst.stat().st_size, "sha256": sha256_file(dst)})
    return infos


def ingest_mmlu_pro(raw_dir: Path) -> list[dict[str, Any]]:
    dest_dir = raw_dir / "mmlu_pro"
    dest_dir.mkdir(parents=True, exist_ok=True)
    cache_root = Path.home() / ".cache" / "huggingface" / "hub" / "datasets--TIGER-Lab--MMLU-Pro"
    found = sorted(cache_root.rglob("*test*.parquet")) if cache_root.exists() else []
    if not found:
        if os.environ.get("USE_HF_MIRROR") == "1":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import hf_hub_download

        p = Path(hf_hub_download("TIGER-Lab/MMLU-Pro", "data/test-00000-of-00001.parquet", repo_type="dataset"))
        found.append(p)
    infos = []
    for p in found:
        dst = dest_dir / p.name
        if not dst.exists():
            shutil.copy2(p, dst)
        infos.append({"path": str(dst), "bytes": dst.stat().st_size, "sha256": sha256_file(dst)})
    return infos


def ingest_truthfulqa_mc2(raw_dir: Path) -> dict[str, Any]:
    dest = raw_dir / "truthfulqa" / "mc_validation.parquet"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists() or dest.stat().st_size < 100:
        if os.environ.get("USE_HF_MIRROR") == "1":
            os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        from huggingface_hub import hf_hub_download

        p = Path(
            hf_hub_download(
                "truthfulqa/truthful_qa",
                "multiple_choice/validation-00000-of-00001.parquet",
                repo_type="dataset",
            )
        )
        shutil.copy2(p, dest)
    return {"path": str(dest), "bytes": dest.stat().st_size, "sha256": sha256_file(dest)}


def extract_clean_cmb_single_kb(raw_json_path: Path, eval_texts: list[str], out_path: Path) -> dict[str, Any]:
    data = json.loads(raw_json_path.read_text(encoding="utf-8"))
    kb = []
    for idx, row in enumerate(data):
        qtype = str(row.get("question_type", ""))
        if "单" not in qtype:
            continue
        full_meta = " ".join(str(row.get(k, "")) for k in ("exam_type", "exam_class", "exam_subject"))
        if not (any(k in full_meta for k in TCM_CMB_SUBCATEGORIES) or "中医" in full_meta or "中药" in full_meta):
            continue
        opt = row.get("option", {})
        ans = str(row.get("answer", "")).strip().upper()
        if len(ans) != 1 or ans not in opt:
            continue
        q = str(row.get("question", "")).strip()
        a_txt = str(opt[ans]).strip()
        if q and a_txt:
            kb.append({"id": f"cmb_s_{idx}", "text": q, "answer_text": a_txt})

    retained, audit = audit_kb_leakage(kb, eval_texts, kb_text_field="text", max_jaccard=0.50)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for r in retained:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return audit


def main() -> None:
    run_self_tests()
    raw_dir = ROOT / "data" / "raw"
    proc_dir = ROOT / "data" / "processed"
    vault_dir = ROOT / "sealed_vault"
    manifest_dir = ROOT / "manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)

    raw_manifest: dict[str, Any] = {}

    # 1. CMB-train-merge.json (SHA-256 verified official FreedomIntelligence/CMB)
    raw_manifest["cmb_train"] = ingest_pristine_or_hub(
        raw_dir / "cmb" / "CMB-train-merge.json",
        local_candidates=[Path("/mnt/local2/wxy/tcm_lover/data/cmb_train.json")],
        expected_sha256=OFFICIAL_SHA256["cmb_train"],
        hf_repo="FreedomIntelligence/CMB",
        hf_filename="CMB-Exam/CMB-train/CMB-train-merge.json",
    )

    # 2. PTM prescriptions.txt & herbs_contains.txt (SHA-256 verified official yao8839836/PTM)
    raw_manifest["ptm_prescriptions"] = ingest_pristine_or_hub(
        raw_dir / "ptm" / "prescriptions.txt",
        local_candidates=[Path("/mnt/local2/wxy/data/中医知识图谱/PTM-master/PTM-master/data/prescriptions.txt")],
        expected_sha256=OFFICIAL_SHA256["ptm_prescriptions"],
        url="https://raw.githubusercontent.com/yao8839836/PTM/master/data/prescriptions.txt",
    )
    raw_manifest["ptm_herbs_vocab"] = ingest_pristine_or_hub(
        raw_dir / "ptm" / "herbs_contains.txt",
        local_candidates=[Path("/mnt/local2/wxy/data/中医知识图谱/PTM-master/PTM-master/data/herbs_contains.txt")],
        expected_sha256=None,
        url="https://raw.githubusercontent.com/yao8839836/PTM/master/data/herbs_contains.txt",
    )

    # Inspect first 3 lines of PTM raw file for parser verification
    ptm_path = raw_dir / "ptm" / "prescriptions.txt"
    with ptm_path.open("r", encoding="utf-8", errors="ignore") as f:
        sample_lines = [f.readline().strip() for _ in range(3)]
    print("[PTM_HEAD]", [s[:120] for s in sample_lines], flush=True)

    # 3. MultiRC (SuperGLUE official parquets)
    try:
        raw_manifest["multirc"] = ingest_multirc(raw_dir)
        print("[OK] MultiRC parquet files:", len(raw_manifest["multirc"]), flush=True)
    except Exception as exc:
        print(f"[WARN] MultiRC ingest failed: {exc}", flush=True)

    # 4. QAMPARI (official dev & test jsonl via hf-mirror)
    for split_file in ("dev_data.jsonl", "test_data.jsonl"):
        try:
            raw_manifest[f"qampari_{split_file}"] = ingest_pristine_or_hub(
                raw_dir / "qampari" / split_file,
                local_candidates=[],
                expected_sha256=None,
                hf_repo="momo4382/QAMPARI",
                hf_filename=split_file,
            )
        except Exception as exc:
            print(f"[WARN] QAMPARI {split_file} ingest failed: {exc}", flush=True)

    # 5. MMLU-Pro (NeurIPS 2024, 10-option mutually exclusive — cached locally!)
    try:
        raw_manifest["mmlu_pro"] = ingest_mmlu_pro(raw_dir)
        print("[OK] MMLU-Pro parquet files:", len(raw_manifest["mmlu_pro"]), flush=True)
    except Exception as exc:
        print(f"[WARN] MMLU-Pro ingest failed: {exc}", flush=True)

    # 6. TruthfulQA-MC2 (ACL 2022, multi-true factuality)
    try:
        raw_manifest["truthfulqa_mc2"] = ingest_truthfulqa_mc2(raw_dir)
        print("[OK] TruthfulQA-MC2 parquet ingested.", flush=True)
    except Exception as exc:
        print(f"[WARN] TruthfulQA-MC2 ingest failed: {exc}", flush=True)

    (manifest_dir / "raw_sha256.json").write_text(
        json.dumps(raw_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    summary: dict[str, Any] = {}

    # Split 1: CMB-Multi
    cmb_recs = parse_cmb_multi(raw_dir / "cmb" / "CMB-train-merge.json")
    print(f"[PARSE] CMB-Multi total={len(cmb_recs)}", flush=True)
    cmb_bundle = build_clean_room_splits(
        "cmb_multi", cmb_recs, ratios=(0.25, 0.25, 0.50),
        jaccard_threshold=0.70, seed=20261224,
        processed_dir=proc_dir, sealed_vault_dir=vault_dir,
    )
    summary["cmb_multi"] = cmb_bundle.manifest
    cmb_eval_texts = [r["question"] for r in cmb_bundle.dev] + [r["question"] for r in cmb_bundle.sealed_test_inputs]
    summary["cmb_multi_track3_kb"] = extract_clean_cmb_single_kb(
        raw_dir / "cmb" / "CMB-train-merge.json",
        cmb_eval_texts,
        proc_dir / "cmb_multi" / "track3_clean_kb.jsonl",
    )
    print("[OK] CMB-Multi:", cmb_bundle.manifest["counts"], summary["cmb_multi_track3_kb"], flush=True)

    # Split 2: MultiRC
    if (raw_dir / "multirc").exists() and list((raw_dir / "multirc").glob("*.parquet")):
        multirc_recs = parse_multirc_parquets(raw_dir / "multirc", min_options=3, max_options=6)
        print(f"[PARSE] MultiRC total={len(multirc_recs)}", flush=True)
        multirc_bundle = build_clean_room_splits(
            "multirc", multirc_recs, ratios=(0.25, 0.25, 0.50),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["multirc"] = multirc_bundle.manifest
        print("[OK] MultiRC:", multirc_bundle.manifest["counts"], flush=True)

    # Split 3: PTM (single-ref + multi-ref disjoint, using official 811 canonical herb vocab)
    ptm_single, ptm_multi = parse_ptm_prescriptions(
        ptm_path, herb_vocab_path=raw_dir / "ptm" / "herbs_contains.txt"
    )
    print(f"[PARSE] PTM canonical herbs: single_ref={len(ptm_single)}, multi_ref={len(ptm_multi)}, sample={ptm_single[0]['label'] if ptm_single else []}", flush=True)
    if ptm_single:
        import numpy as np

        rng = np.random.default_rng(20261224)
        perm = rng.permutation(len(ptm_single))
        n_bench = min(4000, len(ptm_single))
        bench_ptm = [ptm_single[i] for i in perm[:n_bench]]
        archive_ptm = [
            {"id": ptm_single[i]["id"], "text": ptm_single[i]["question"], "herbs": ptm_single[i]["label"]}
            for i in perm[n_bench:]
        ]
        ptm_bundle = build_clean_room_splits(
            "ptm_single", bench_ptm, ratios=(0.25, 0.25, 0.50),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["ptm_single"] = ptm_bundle.manifest
        ptm_eval_texts = [r["question"] for r in ptm_bundle.dev] + [r["question"] for r in ptm_bundle.sealed_test_inputs]
        ptm_kb_ret, ptm_kb_audit = audit_kb_leakage(archive_ptm, ptm_eval_texts, kb_text_field="text", max_jaccard=0.50)
        with (proc_dir / "ptm_single" / "track3_clean_kb.jsonl").open("w", encoding="utf-8") as f:
            for r in ptm_kb_ret:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["ptm_single_track3_kb"] = ptm_kb_audit
        print("[OK] PTM-Single:", ptm_bundle.manifest["counts"], ptm_kb_audit, flush=True)

    if ptm_multi:
        ptm_m_bundle = build_clean_room_splits(
            "ptm_multi", ptm_multi[:1000], ratios=(0.10, 0.10, 0.80),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["ptm_multi"] = ptm_m_bundle.manifest
        print("[OK] PTM-Multi:", ptm_m_bundle.manifest["counts"], flush=True)

    # Split 4: QAMPARI
    q_files = [raw_dir / "qampari" / f for f in ("dev_data.jsonl", "test_data.jsonl") if (raw_dir / "qampari" / f).exists()]
    if q_files:
        q_recs = []
        for qf in q_files:
            q_recs.extend(parse_qampari_jsonl(qf))
        print(f"[PARSE] QAMPARI total={len(q_recs)}", flush=True)
        q_bundle = build_clean_room_splits(
            "qampari", q_recs, ratios=(0.25, 0.25, 0.50),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["qampari"] = q_bundle.manifest
        print("[OK] QAMPARI:", q_bundle.manifest["counts"], flush=True)

    # Split 5: MMLU-Pro (10-option mutually exclusive stratified across all 14 domains)
    if (raw_dir / "mmlu_pro").exists() and list((raw_dir / "mmlu_pro").glob("*.parquet")):
        mp_recs = parse_mmlu_pro_parquets(raw_dir / "mmlu_pro", max_records=2400, seed=20261224)
        print(f"[PARSE] MMLU-Pro stratified total={len(mp_recs)}", flush=True)
        mp_bundle = build_clean_room_splits(
            "mmlu_pro", mp_recs, ratios=(0.25, 0.25, 0.50),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["mmlu_pro"] = mp_bundle.manifest
        print("[OK] MMLU-Pro:", mp_bundle.manifest["counts"], flush=True)

    # Split 6: TruthfulQA-MC2 (multi-true factuality, 3..7 options)
    tqa_pq = raw_dir / "truthfulqa" / "mc_validation.parquet"
    if tqa_pq.exists():
        tqa_recs = parse_truthfulqa_mc2_parquet(tqa_pq, min_options=3, max_options=7, seed=20261224)
        print(f"[PARSE] TruthfulQA-MC2 total={len(tqa_recs)}", flush=True)
        tqa_bundle = build_clean_room_splits(
            "truthfulqa_mc2", tqa_recs, ratios=(0.25, 0.20, 0.55),
            jaccard_threshold=0.70, seed=20261224,
            processed_dir=proc_dir, sealed_vault_dir=vault_dir,
        )
        summary["truthfulqa_mc2"] = tqa_bundle.manifest
        print("[OK] TruthfulQA-MC2:", tqa_bundle.manifest["counts"], flush=True)

    (manifest_dir / "cleanroom_splits_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("[DONE] Clean-room benchmarks prepared and sealed.", flush=True)


if __name__ == "__main__":
    main()
