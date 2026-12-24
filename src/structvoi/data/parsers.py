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
