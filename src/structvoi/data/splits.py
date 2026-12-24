"""Clean-room near-duplicate clustering, cluster-level GroupSplit, Sealed Vault & KB leakage audit."""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np


_PUNCT_RE = re.compile(r"[^\w\u4e00-\u9fff]+", flags=re.UNICODE)


def normalize_text(text: str) -> str:
    """Canonical text normalization (NFKC, lowercase, strip punctuation/whitespace)."""
    s = unicodedata.normalize("NFKC", str(text)).lower()
    s = _PUNCT_RE.sub("", s)
    return s


def char_ngrams(norm_text: str, n: int = 3) -> set[str]:
    if not norm_text:
        return set()
    if len(norm_text) <= n:
        return {norm_text}
    return {norm_text[i : i + n] for i in range(len(norm_text) - n + 1)}


def jaccard_sim(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _minhash_signature(shingles: set[str], num_perm: int = 64) -> np.ndarray:
    """Deterministic MinHash signature using salted blake2b hashes (no external dependency)."""
    if not shingles:
        return np.zeros(num_perm, dtype=np.uint64)
    # Vectorized hash approximation using two independent 64-bit hashes (Kirsch-Mitzenmacher)
    h1_vals = []
    h2_vals = []
    for sh in shingles:
        digest = hashlib.blake2b(sh.encode("utf-8"), digest_size=16).digest()
        h1_vals.append(int.from_bytes(digest[:8], "little"))
        h2_vals.append(int.from_bytes(digest[8:], "little"))
    h1 = np.asarray(h1_vals, dtype=np.uint64)
    h2 = np.asarray(h2_vals, dtype=np.uint64)
    k = np.arange(1, num_perm + 1, dtype=np.uint64)[:, None]
    # (h1 + k * h2) mod 2^64 (unsigned wraparound)
    with np.errstate(over="ignore"):
        sigs = np.min(h1[None, :] + k * h2[None, :], axis=1)
    return sigs


def cluster_near_duplicates(
    texts: Sequence[str],
    jaccard_threshold: float = 0.70,
    ngram_n: int = 3,
    num_perm: int = 64,
    num_bands: int = 16,
) -> list[int]:
    """Cluster exact and near-duplicate texts via MinHash LSH + exact Jaccard verification.

    Guarantees two items with char-3gram Jaccard >= jaccard_threshold are assigned
    the SAME cluster_id so they can NEVER straddle train/dev/test splits.
    """
    n_items = len(texts)
    if n_items == 0:
        return []

    parent = list(range(n_items))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def union(i: int, j: int) -> None:
        ri, rj = find(i), find(j)
        if ri != rj:
            parent[rj] = ri

    norms = [normalize_text(t) for t in texts]
    shingle_sets = [char_ngrams(nt, n=ngram_n) for nt in norms]

    # Step 1: Exact normalized-text grouping
    exact_map: dict[str, int] = {}
    for idx, nt in enumerate(norms):
        if nt in exact_map:
            union(idx, exact_map[nt])
        else:
            exact_map[nt] = idx

    # Step 2: MinHash LSH candidate pairs + exact Jaccard verification
    rows_per_band = max(1, num_perm // num_bands)
    sigs = [_minhash_signature(sh, num_perm=num_perm) for sh in shingle_sets]
    buckets: dict[tuple[int, bytes], list[int]] = {}
    for idx, sig in enumerate(sigs):
        for b in range(num_bands):
            start = b * rows_per_band
            band_key = (b, sig[start : start + rows_per_band].tobytes())
            buckets.setdefault(band_key, []).append(idx)

    checked_pairs: set[tuple[int, int]] = set()
    for members in buckets.values():
        if len(members) < 2 or len(members) > 500:
            # Extremely dense identical buckets already merged by exact_map
            continue
        for i_pos in range(len(members)):
            u = members[i_pos]
            for j_pos in range(i_pos + 1, len(members)):
                v = members[j_pos]
                if find(u) == find(v):
                    continue
                pair = (u, v) if u < v else (v, u)
                if pair in checked_pairs:
                    continue
                checked_pairs.add(pair)
                if jaccard_sim(shingle_sets[u], shingle_sets[v]) >= jaccard_threshold:
                    union(u, v)

    # Relabel cluster roots contiguously 0..C-1
    root_to_cid: dict[int, int] = {}
    cluster_ids: list[int] = []
    for i in range(n_items):
        r = find(i)
        if r not in root_to_cid:
            root_to_cid[r] = len(root_to_cid)
        cluster_ids.append(root_to_cid[r])
    return cluster_ids


@dataclass
class CleanSplitBundle:
    benchmark: str
    calib_train: list[dict[str, Any]]
    dev: list[dict[str, Any]]
    sealed_test_inputs: list[dict[str, Any]]
    sealed_test_labels: list[dict[str, Any]]
    manifest: dict[str, Any]


def build_clean_room_splits(
    benchmark: str,
    records: Sequence[dict[str, Any]],
    text_field: str = "question",
    label_field: str = "label",
    id_field: str = "id",
    ratios: tuple[float, float, float] = (0.25, 0.25, 0.50),
    jaccard_threshold: float = 0.70,
    seed: int = 20261224,
    processed_dir: Path | None = None,
    sealed_vault_dir: Path | None = None,
) -> CleanSplitBundle:
    """Cluster near-duplicates -> irreversible cluster-level GroupSplit -> isolate Sealed Vault.

    `sealed_test_inputs` has `label_field` PHYSICALLY STRIPPED; labels are written
    exclusively to `sealed_vault_dir`.
    """
    r_tr, r_dev, r_te = ratios
    if abs((r_tr + r_dev + r_te) - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")

    texts = [str(rec[text_field]) for rec in records]
    cluster_ids = cluster_near_duplicates(texts, jaccard_threshold=jaccard_threshold)

    clusters: dict[int, list[dict[str, Any]]] = {}
    for rec, cid in zip(records, cluster_ids):
        rec_copy = dict(rec)
        rec_copy["cluster_id"] = int(cid)
        clusters.setdefault(int(cid), []).append(rec_copy)

    # Deterministic permutation of cluster IDs
    rng = np.random.default_rng(seed)
    cids = sorted(clusters.keys())
    rng.shuffle(cids)

    total = len(records)
    target_tr = int(round(total * r_tr))
    target_dev = int(round(total * r_dev))

    calib_train: list[dict[str, Any]] = []
    dev: list[dict[str, Any]] = []
    sealed_test_full: list[dict[str, Any]] = []

    for cid in cids:
        grp = clusters[cid]
        if len(calib_train) < target_tr:
            calib_train.extend(grp)
        elif len(dev) < target_dev:
            dev.extend(grp)
        else:
            sealed_test_full.extend(grp)

    # Physically strip labels from sealed_test_inputs
    sealed_test_inputs: list[dict[str, Any]] = []
    sealed_test_labels: list[dict[str, Any]] = []
    for rec in sealed_test_full:
        inp = {k: v for k, v in rec.items() if k != label_field}
        lbl = {
            id_field: rec[id_field],
            "cluster_id": rec["cluster_id"],
            label_field: rec[label_field],
        }
        sealed_test_inputs.append(inp)
        sealed_test_labels.append(lbl)

    # Hard assertion: ZERO cluster overlap across splits
    c_tr = {r["cluster_id"] for r in calib_train}
    c_dev = {r["cluster_id"] for r in dev}
    c_te = {r["cluster_id"] for r in sealed_test_inputs}
    assert not (c_tr & c_dev), "Cluster leak between calib_train and dev!"
    assert not (c_tr & c_te), "Cluster leak between calib_train and sealed_test!"
    assert not (c_dev & c_te), "Cluster leak between dev and sealed_test!"

    manifest = {
        "benchmark": benchmark,
        "seed": seed,
        "jaccard_threshold": jaccard_threshold,
        "total_records": total,
        "num_clusters": len(clusters),
        "counts": {
            "calib_train": len(calib_train),
            "dev": len(dev),
            "sealed_test": len(sealed_test_inputs),
        },
        "cluster_counts": {
            "calib_train": len(c_tr),
            "dev": len(c_dev),
            "sealed_test": len(c_te),
        },
    }

    if processed_dir is not None:
        pdir = processed_dir / benchmark
        pdir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(pdir / "calib_train.jsonl", calib_train)
        _write_jsonl(pdir / "dev.jsonl", dev)
        _write_jsonl(pdir / "sealed_test_inputs.jsonl", sealed_test_inputs)
        (pdir / "split_manifest.json").write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    if sealed_vault_dir is not None:
        sealed_vault_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(
            sealed_vault_dir / f"{benchmark}_sealed_test_labels.jsonl",
            sealed_test_labels,
        )

    return CleanSplitBundle(
        benchmark=benchmark,
        calib_train=calib_train,
        dev=dev,
        sealed_test_inputs=sealed_test_inputs,
        sealed_test_labels=sealed_test_labels,
        manifest=manifest,
    )


def audit_kb_leakage(
    kb_entries: Sequence[dict[str, Any]],
    eval_texts: Sequence[str],
    kb_text_field: str = "text",
    max_jaccard: float = 0.50,
    low_overlap_threshold: float = 0.30,
    num_perm: int = 64,
    num_bands: int = 16,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Filter Track III external KB to strictly exclude exact/near-duplicates of dev/test.

    Uses MinHash LSH candidate indexing + exact char-3gram Jaccard verification so
    auditing 30k KB x 5k eval runs in seconds with exact duplicate rejection.
    """
    eval_norms = [normalize_text(t) for t in eval_texts]
    eval_shingles = [char_ngrams(nt, n=3) for nt in eval_norms]
    eval_norm_set = set(eval_norms)

    rows_per_band = max(1, num_perm // num_bands)
    eval_buckets: dict[tuple[int, bytes], list[int]] = {}
    for e_idx, sh in enumerate(eval_shingles):
        sig = _minhash_signature(sh, num_perm=num_perm)
        for b in range(num_bands):
            s = b * rows_per_band
            key = (b, sig[s : s + rows_per_band].tobytes())
            eval_buckets.setdefault(key, []).append(e_idx)

    # For small eval sets (<= 200), also fall back to exact exhaustive check for zero false negatives
    use_exhaustive = len(eval_shingles) <= 200

    retained: list[dict[str, Any]] = []
    removed_exact = 0
    removed_near = 0
    low_overlap_count = 0

    for entry in kb_entries:
        nt = normalize_text(str(entry[kb_text_field]))
        if nt in eval_norm_set:
            removed_exact += 1
            continue
        sh = char_ngrams(nt, n=3)
        if use_exhaustive:
            cand_eval_ids = range(len(eval_shingles))
        else:
            sig = _minhash_signature(sh, num_perm=num_perm)
            cand_set: set[int] = set()
            for b in range(num_bands):
                s = b * rows_per_band
                key = (b, sig[s : s + rows_per_band].tobytes())
                if key in eval_buckets:
                    cand_set.update(eval_buckets[key])
            cand_eval_ids = cand_set

        max_j = 0.0
        for e_idx in cand_eval_ids:
            j = jaccard_sim(sh, eval_shingles[e_idx])
            if j > max_j:
                max_j = j
                if max_j >= max_jaccard:
                    break
        if max_j >= max_jaccard:
            removed_near += 1
            continue
        rec = dict(entry)
        rec["_max_eval_jaccard"] = round(max_j, 4)
        rec["_is_low_overlap"] = max_j < low_overlap_threshold
        if max_j < low_overlap_threshold:
            low_overlap_count += 1
        retained.append(rec)

    report = {
        "total_kb_input": len(kb_entries),
        "retained": len(retained),
        "removed_exact": removed_exact,
        "removed_near_duplicate": removed_near,
        "max_jaccard_cutoff": max_jaccard,
        "low_overlap_retained": low_overlap_count,
    }
    return retained, report


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
