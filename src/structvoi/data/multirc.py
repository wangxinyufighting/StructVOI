"""Clean-room parser for official SuperGLUE MultiRC parquet files."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def parse_multirc_parquets(multirc_dir: Path, min_options: int = 3, max_options: int = 8) -> list[dict[str, Any]]:
    """Group SuperGLUE MultiRC (paragraph, question, answer, label) rows into structured multi-select questions."""
    import pyarrow.parquet as pq

    grouped: dict[tuple[str, str], dict[str, Any]] = {}
    parquet_files = sorted(multirc_dir.glob("*.parquet"))
    for pf in parquet_files:
        table = pq.read_table(pf)
        cols = table.to_pydict()
        n_rows = len(cols["paragraph"])
        for i in range(n_rows):
            para = str(cols["paragraph"][i]).strip()
            q = str(cols["question"][i]).strip()
            ans = str(cols["answer"][i]).strip()
            lbl = int(cols["label"][i])
            if lbl not in (0, 1):
                # Skip unlabeled test rows if any
                continue
            key = (para, q)
            entry = grouped.setdefault(
                key,
                {
                    "paragraph": para,
                    "question_only": q,
                    "answers": [],
                    "seen_ans": set(),
                },
            )
            if ans not in entry["seen_ans"]:
                entry["seen_ans"].add(ans)
                entry["answers"].append((ans, lbl))

    records: list[dict[str, Any]] = []
    for idx, (_, entry) in enumerate(grouped.items()):
        ans_pairs = entry["answers"]
        if not (min_options <= len(ans_pairs) <= max_options):
            continue
        gold_indices = [i for i, (_, y) in enumerate(ans_pairs) if y == 1]
        # MultiRC structured multi-select: require at least 1 true and 1 false option
        if len(gold_indices) == 0 or len(gold_indices) == len(ans_pairs):
            continue
        option_keys = [chr(ord("A") + i) for i in range(len(ans_pairs))]
        options = {k: ans_pairs[i][0] for i, k in enumerate(option_keys)}
        gold = [option_keys[i] for i in gold_indices]
        records.append(
            {
                "id": f"multirc_{idx}",
                "question": f"Passage: {entry['paragraph']}\nQuestion: {entry['question_only']}",
                "options": options,
                "option_keys": option_keys,
                "label": gold,
            }
        )
    return records
