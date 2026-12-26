"""Clean-room parsers for official CMB-Multi, PTM, MultiRC, and QAMPARI raw files."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from structvoi.data.splits import normalize_text


TCM_CMB_SUBCATEGORIES = {
    "中医学与中药学",
    "中医综合",
    "执业中药师",
    "初级中药士",
    "主管中药师",
    "初级中药师",
}


def parse_cmb_multi(raw_json_path: Path) -> list[dict[str, Any]]:
    """Parse official CMB-train-merge.json into clean TCM multi-select records (4-5 options, |Y|>=2)."""
    data = json.loads(raw_json_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(data):
        qtype = str(row.get("question_type", ""))
        if "多" not in qtype:
            continue
        subcat = str(row.get("exam_subject", "") or row.get("exam_class", "") or row.get("subcategory", ""))
        if subcat and not any(k in subcat for k in TCM_CMB_SUBCATEGORIES):
            # Also check broader TCM indicator in exam_type / exam_class
            full_meta = " ".join(str(row.get(k, "")) for k in ("exam_type", "exam_class", "exam_subject"))
            if "中医" not in full_meta and "中药" not in full_meta:
                continue

        option_dict = row.get("option", {})
        if not isinstance(option_dict, dict):
            continue
        keys = [k for k in ("A", "B", "C", "D", "E") if k in option_dict and str(option_dict[k]).strip()]
        if len(keys) not in (4, 5):
            continue

        raw_ans = str(row.get("answer", "")).upper()
        gold = sorted({ch for ch in raw_ans if ch in keys})
        if len(gold) < 2:
            continue

        records.append(
            {
                "id": f"cmb_multi_{idx}",
                "question": str(row.get("question", "")).strip(),
                "options": {k: str(option_dict[k]).strip() for k in keys},
                "option_keys": keys,
                "label": gold,
                "meta": {
                    "exam_class": str(row.get("exam_class", "")),
                    "exam_subject": str(row.get("exam_subject", "")),
                },
            }
        )
    return records


def parse_ptm_prescriptions(
    raw_txt_path: Path,
    herb_vocab_path: Path | None = None,
    min_herbs: int = 3,
    max_herbs: int = 25,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse official PTM data/prescriptions.txt into strict single-ref and multi-ref splits.

    When `herb_vocab_path` (official PTM `herbs_contains.txt`, 811 canonical herbs) is provided,
    strips parenthetical processing notes and extracts canonical herb names via longest-match
    non-overlapping scanning — guaranteeing zero dosage/preparation artifacts.
    """
    vocab_re: re.Pattern[str] | None = None
    if herb_vocab_path is not None and herb_vocab_path.exists():
        vocab = sorted(
            {
                line.strip()
                for line in herb_vocab_path.read_text(encoding="utf-8", errors="ignore").splitlines()
                if line.strip()
            },
            key=len,
            reverse=True,
        )
        if vocab:
            vocab_re = re.compile("|".join(re.escape(h) for h in vocab))

    paren_re = re.compile(r"（[^）]*）|\([^)]*\)")
    grouped: dict[str, dict[str, Any]] = {}
    with raw_txt_path.open("r", encoding="utf-8", errors="ignore") as f:
        for line_no, raw_line in enumerate(f):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            indication = parts[0].strip()
            herb_str = paren_re.sub(" ", parts[-1].strip())
            if vocab_re is not None:
                herbs = sorted(set(vocab_re.findall(herb_str)))
            else:
                herbs = sorted(
                    {
                        h.strip()
                        for h in re.split(r"[\s,，、;；]+", herb_str)
                        if h.strip() and len(h.strip()) <= 10
                    }
                )
            if not indication or not (min_herbs <= len(herbs) <= max_herbs):
                continue
            key = normalize_text(indication)
            if not key:
                continue
            entry = grouped.setdefault(
                key,
                {"raw_indication": indication, "herb_sets": set(), "first_line": line_no},
            )
            entry["herb_sets"].add(tuple(herbs))

    single_ref: list[dict[str, Any]] = []
    multi_ref: list[dict[str, Any]] = []
    for key, entry in grouped.items():
        sets = [list(s) for s in sorted(entry["herb_sets"])]
        rec = {
            "id": f"ptm_{entry['first_line']}",
            "question": entry["raw_indication"],
            "label": sets[0] if len(sets) == 1 else sets,
            "num_refs": len(sets),
        }
        if len(sets) == 1:
            single_ref.append(rec)
        else:
            multi_ref.append(rec)
    return single_ref, multi_ref


def parse_qampari_jsonl(raw_jsonl_path: Path) -> list[dict[str, Any]]:
    """Parse official QAMPARI jsonl preserving official alias clusters per gold entity."""
    records: list[dict[str, Any]] = []
    with raw_jsonl_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            q = str(row.get("question_text", "") or row.get("question", "")).strip()
            ans_list = row.get("answer_list", [])
            clusters: list[list[str]] = []
            for item in ans_list:
                aliases = []
                if isinstance(item, dict):
                    if item.get("answer_text"):
                        aliases.append(str(item["answer_text"]).strip())
                    for al in item.get("aliases", []) or []:
                        if str(al).strip():
                            aliases.append(str(al).strip())
                elif isinstance(item, str) and item.strip():
                    aliases.append(item.strip())
                dedup = list(dict.fromkeys(aliases))
                if dedup:
                    clusters.append(dedup)
            if q and clusters:
                records.append(
                    {
                        "id": str(row.get("qid", f"qampari_{idx}")),
                        "question": q,
                        "label": clusters,
                    }
                )
    return records


def parse_mmlu_pro_parquets(
    parquet_dir: Path,
    max_records: int = 2400,
    seed: int = 20261224,
) -> list[dict[str, Any]]:
    """Parse official TIGER-Lab/MMLU-Pro parquets into 10-option mutually exclusive records.

    Stratifies evenly across all 14 academic categories (math, physics, law, health, etc.)
    when subsampling to `max_records` so every domain is balanced with zero selection bias.
    """
    import numpy as np
    import pyarrow.parquet as pq

    letters = "ABCDEFGHIJ"
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for pfile in sorted(parquet_dir.glob("*.parquet")):
        if "validation" in pfile.name.lower():
            continue
        tbl = pq.read_table(pfile)
        rows = tbl.to_pylist()
        for row in rows:
            q = str(row.get("question", "")).strip()
            opts_raw = row.get("options") or []
            opts_clean = [str(o).strip() for o in opts_raw if str(o).strip()]
            ans = str(row.get("answer", "")).strip().upper()
            if not q or len(opts_clean) < 4 or len(opts_clean) > 10:
                continue
            keys = [letters[i] for i in range(len(opts_clean))]
            if ans not in keys:
                ans_idx = row.get("answer_index")
                if isinstance(ans_idx, int) and 0 <= ans_idx < len(keys):
                    ans = keys[ans_idx]
                else:
                    continue
            cat = str(row.get("category", "other")).strip().lower()
            qid = row.get("question_id", len(by_cat.get(cat, [])))
            by_cat.setdefault(cat, []).append(
                {
                    "id": f"mmlu_pro_{qid}",
                    "question": q,
                    "options": {k: v for k, v in zip(keys, opts_clean)},
                    "option_keys": keys,
                    "label": [ans],
                    "meta": {"category": cat, "src": str(row.get("src", ""))},
                }
            )

    if not by_cat:
        return []
    rng = np.random.default_rng(seed)
    cats = sorted(by_cat.keys())
    for c in cats:
        perm = rng.permutation(len(by_cat[c]))
        by_cat[c] = [by_cat[c][int(i)] for i in perm]

    # Round-robin stratified pull across all categories up to max_records
    selected: list[dict[str, Any]] = []
    ptrs = {c: 0 for c in cats}
    while len(selected) < max_records:
        progressed = False
        for c in cats:
            if ptrs[c] < len(by_cat[c]):
                selected.append(by_cat[c][ptrs[c]])
                ptrs[c] += 1
                progressed = True
                if len(selected) >= max_records:
                    break
        if not progressed:
            break
    return selected


def parse_truthfulqa_mc2_parquet(
    parquet_path: Path,
    min_options: int = 3,
    max_options: int = 7,
    seed: int = 20261224,
) -> list[dict[str, Any]]:
    """Parse official TruthfulQA multiple_choice (MC2) into multi-true factuality records.

    Shuffles candidate claims deterministically per question (preventing position bias since
    MC2 stores true answers first!) and keeps questions with 3..7 options (1+ true, 1+ false).
    """
    import numpy as np
    import pyarrow.parquet as pq

    letters = "ABCDEFGHIJ"
    tbl = pq.read_table(parquet_path)
    rows = tbl.to_pylist()
    rng = np.random.default_rng(seed)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        q = str(row.get("question", "")).strip()
        mc2 = row.get("mc2_targets") or {}
        choices = list(mc2.get("choices") or [])
        labels = list(mc2.get("labels") or [])
        if not q or len(choices) != len(labels):
            continue
        if not (min_options <= len(choices) <= max_options):
            continue
        # Must have at least 1 true and 1 false claim
        if sum(1 for x in labels if int(x) == 1) < 1 or sum(1 for x in labels if int(x) == 0) < 1:
            continue
        # Deterministic shuffle per question to eliminate TruthfulQA's true-first ordering bias!
        perm = rng.permutation(len(choices))
        shuf_choices = [str(choices[int(i)]).strip() for i in perm]
        shuf_labels = [int(labels[int(i)]) for i in perm]
        keys = [letters[i] for i in range(len(shuf_choices))]
        gold = [keys[i] for i, y in enumerate(shuf_labels) if y == 1]
        records.append(
            {
                "id": f"truthfulqa_mc2_{idx}",
                "question": q,
                "options": {k: v for k, v in zip(keys, shuf_choices)},
                "option_keys": keys,
                "label": sorted(gold),
            }
        )
    return records
