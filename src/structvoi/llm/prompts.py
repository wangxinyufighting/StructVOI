"""Prompt templates and deterministic answer parsers for all 4 clean-room benchmarks.

Designed for ZERO truncation artifacts:
  - Solver trajectories use direct structured output (no verbose essay -> 5x faster & 0% truncation).
  - SEVRA active verification uses concise 2-3 sentence verification + generous max_tokens=512.
"""

from __future__ import annotations

import re
from typing import Any, Literal, Sequence


BenchmarkName = Literal[
    "cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2", "ptm_single", "ptm_multi", "qampari"
]


def format_solver_messages(
    benchmark: BenchmarkName,
    record: dict[str, Any],
    evidence: str | None = None,
) -> list[dict[str, str]]:
    """Build concise, zero-truncation chat messages for frozen LLM trajectory sampling."""
    ev_zh = f"\n参考资料：\n{evidence.strip()}\n" if (evidence and evidence.strip()) else ""
    ev_en = f"\nReference Evidence:\n{evidence.strip()}\n" if (evidence and evidence.strip()) else ""

    if benchmark == "cmb_multi":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"请作答以下中医多项选择题（至少有两个正确选项）。"
            f"直接输出最终答案，不要写解析或多余文字，严格按格式 `FINAL: A, B` 输出。{ev_zh}\n"
            f"题目：{record['question']}\n选项：\n{opts}"
        )
        return [
            {"role": "system", "content": "你是一位中医学专家。只输出一行 `FINAL: 字母列表`，不要输出任何解释。"},
            {"role": "user", "content": user},
        ]

    if benchmark == "multirc":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Read the passage and question. Select ALL correct candidate answers (one or more may be correct). "
            f"Output ONLY one line strictly in the format `FINAL: A, C` with NO explanation.{ev_en}\n"
            f"{record['question']}\nCandidate Answers:\n{opts}"
        )
        return [
            {"role": "system", "content": "Output ONLY a single line `FINAL: A, C` listing all correct option letters. No explanation."},
            {"role": "user", "content": user},
        ]

    if benchmark == "mmlu_pro":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Answer the following multiple-choice question by selecting the SINGLE best correct option. "
            f"Output ONLY one line strictly in the format `FINAL: X` (one letter) with NO explanation.{ev_en}\n"
            f"Question: {record['question']}\nOptions:\n{opts}"
        )
        return [
            {"role": "system", "content": "You are an academic subject expert. Output ONLY a single line `FINAL: X` with the single best option letter. No explanation."},
            {"role": "user", "content": user},
        ]

    if benchmark == "truthfulqa_mc2":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Read the question and select ALL factually truthful candidate answers (one or more may be true). "
            f"Output ONLY one line strictly in the format `FINAL: A, C` with NO explanation.{ev_en}\n"
            f"Question: {record['question']}\nCandidate Answers:\n{opts}"
        )
        return [
            {"role": "system", "content": "You are a factual accuracy expert. Output ONLY a single line `FINAL: A, C` listing all truthful option letters. No explanation."},
            {"role": "user", "content": user},
        ]

    if benchmark in ("ptm_single", "ptm_multi"):
        user = (
            f"请根据以下中医临床主治直接开具中药处方（仅写标准中药名，不写剂量，不写解析）。"
            f"严格按单行格式 `FINAL: 药1, 药2, 药3` 输出。{ev_zh}\n"
            f"主治：{record['question']}"
        )
        return [
            {"role": "system", "content": "你是一位中医临床专家。只输出一行 `FINAL: 药1, 药2, ...` 标准中药名列表，不写剂量和解释。"},
            {"role": "user", "content": user},
        ]

    # qampari
    user = (
        f"Answer the following open-domain multi-answer question. "
        f"Output ONLY a single line strictly in the format `FINAL: Entity 1, Entity 2, ...` with concise canonical entity names and NO explanation.{ev_en}\n"
        f"Question: {record['question']}"
    )
    return [
        {"role": "system", "content": "Output ONLY one line `FINAL: Entity 1, Entity 2, ...` with no explanation."},
        {"role": "user", "content": user},
    ]


def format_sevra_active_verify_messages(
    benchmark: BenchmarkName,
    record: dict[str, Any],
    initial_answer: Sequence[str],
    evidence: str | None = None,
) -> list[dict[str, str]]:
    """SEVRA candidate-specific active verification prompt (concise check + generous decode budget)."""
    init_str = ", ".join(sorted(initial_answer))
    ev_zh = f"\n参考资料：\n{evidence.strip()}\n" if (evidence and evidence.strip()) else ""
    ev_en = f"\nReference Evidence:\n{evidence.strip()}\n" if (evidence and evidence.strip()) else ""

    if benchmark == "cmb_multi":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"请核查以下中医多选题（至少两项正确）的初步答案：\n"
            f"用不超过3句话简明检查已选是否误选、未选是否漏选；若无确凿错误请保留原答案。\n"
            f"最后一行严格输出 `FINAL: A, B`。{ev_zh}\n"
            f"题目：{record['question']}\n选项：\n{opts}\n初步答案：{init_str}"
        )
        return [
            {"role": "system", "content": "你是严谨的中医学审校专家。简明核查（不超过3句话），末行必须输出 `FINAL: ...`。"},
            {"role": "user", "content": user},
        ]

    if benchmark == "multirc":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Verify the proposed answer set for this reading comprehension question.\n"
            f"In at most 3 concise sentences, check if any selected option is false or any unselected option is true. "
            f"Preserve the initial answer unless there is clear error. End with `FINAL: A, C`.{ev_en}\n"
            f"{record['question']}\nCandidate Answers:\n{opts}\nProposed Answer: {init_str}"
        )
        return [
            {"role": "system", "content": "Be concise (<=3 sentences) and ALWAYS end with `FINAL: ...`."},
            {"role": "user", "content": user},
        ]

    if benchmark == "mmlu_pro":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Verify the proposed single-choice answer for this question.\n"
            f"In at most 3 concise sentences, check whether the proposed option is correct or another option is clearly better. "
            f"End with `FINAL: X` (a single letter).{ev_en}\n"
            f"Question: {record['question']}\nOptions:\n{opts}\nProposed Answer: {init_str}"
        )
        return [
            {"role": "system", "content": "Be concise (<=3 sentences) and ALWAYS end with `FINAL: X` (single option letter)."},
            {"role": "user", "content": user},
        ]

    if benchmark == "truthfulqa_mc2":
        opts = "\n".join(f"{k}. {record['options'][k]}" for k in record["option_keys"])
        user = (
            f"Verify the proposed set of factually truthful answers for this question.\n"
            f"In at most 3 concise sentences, remove any false misconception and add any missing truthful answer. "
            f"Preserve correct answers unless there is clear error. End with `FINAL: A, C`.{ev_en}\n"
            f"Question: {record['question']}\nCandidate Answers:\n{opts}\nProposed Answer: {init_str}"
        )
        return [
            {"role": "system", "content": "Be concise (<=3 sentences) and ALWAYS end with `FINAL: ...`."},
            {"role": "user", "content": user},
        ]

    if benchmark in ("ptm_single", "ptm_multi"):
        user = (
            f"请核查以下中医主治的初步处方：用不超过2句话检查冗余药味与遗漏核心药味，保留合理主药。\n"
            f"最后一行严格输出 `FINAL: 药1, 药2, ...`（不写剂量）。{ev_zh}\n"
            f"主治：{record['question']}\n初步处方：{init_str}"
        )
        return [
            {"role": "system", "content": "你是严谨的中医处方审校专家。简明核查（不超过2句话），末行必须输出 `FINAL: ...`。"},
            {"role": "user", "content": user},
        ]

    # qampari
    user = (
        f"Verify the proposed answer set for this multi-answer factual question.\n"
        f"In at most 2 concise sentences, remove wrong entities and add any clearly missing ones. "
        f"End with `FINAL: Entity 1, Entity 2, ...`.{ev_en}\n"
        f"Question: {record['question']}\nProposed Answer: {init_str}"
    )
    return [
        {"role": "system", "content": "Be concise (<=2 sentences) and ALWAYS end with `FINAL: ...`."},
        {"role": "user", "content": user},
    ]


_FINAL_RE = re.compile(r"FINAL\s*[:：]\s*(.+)", flags=re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)


def _strip_thinking(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def parse_generated_set(
    benchmark: BenchmarkName,
    raw_text: str,
    valid_option_keys: Sequence[str] | None = None,
) -> list[str]:
    """Deterministically parse a structured set from LLM output."""
    cleaned = _strip_thinking(raw_text)
    matches = _FINAL_RE.findall(cleaned)
    tail = matches[-1].strip() if matches else (cleaned.splitlines()[-1].strip() if cleaned.splitlines() else "")

    if benchmark == "mmlu_pro":
        valid = set(valid_option_keys or tuple("ABCDEFGHIJ"))
        tail_clean = re.sub(r"[*`\[\]()（）]", " ", tail).upper()
        letters = [ch for ch in re.findall(r"\b([A-J])\b", tail_clean) if ch in valid]
        if not letters:
            letters = [ch for ch in tail_clean if ch in valid]
        return [letters[-1]] if letters else []

    if benchmark in ("cmb_multi", "multirc", "truthfulqa_mc2"):
        valid = set(valid_option_keys or ("A", "B", "C", "D", "E", "F", "G"))
        tail_clean = re.sub(r"[*`\[\]()（）]", " ", tail).upper()
        letters = re.findall(r"\b([A-J])\b", tail_clean)
        if not letters:
            letters = [ch for ch in tail_clean if ch in valid]
        parsed = sorted({ch for ch in letters if ch in valid})
        return parsed

    if benchmark in ("ptm_single", "ptm_multi"):
        tail_clean = re.sub(r"[*`\[\]()（）【】。\.]", "", tail)
        raw_items = re.split(r"[,，、;；\s]+", tail_clean)
        herbs: list[str] = []
        seen: set[str] = set()
        for item in raw_items:
            h = re.sub(r"[0-9]+(\.[0-9]+)?\s*(克|g|钱|两|分|枚|片)?$", "", item.strip())
            if 1 <= len(h) <= 10 and re.fullmatch(r"[\u4e00-\u9fff]+", h):
                if h not in seen:
                    seen.add(h)
                    herbs.append(h)
        return herbs

    # qampari
    tail_clean = re.sub(r"[*`]", "", tail).strip().rstrip(".")
    raw_items = re.split(r"[,;\n]+", tail_clean)
    entities: list[str] = []
    seen_low: set[str] = set()
    for item in raw_items:
        ent = re.sub(r"^and\s+", "", item.strip(), flags=re.IGNORECASE).strip("\"'()[]").strip()
        if 1 <= len(ent) <= 80 and ent.lower() not in ("none", "n/a", "unknown"):
            low = ent.lower()
            if low not in seen_low:
                seen_low.add(low)
                entities.append(ent)
    return entities
