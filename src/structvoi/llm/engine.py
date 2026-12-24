"""Frozen LLM multi-trajectory sampler & true KV-Cache prefix-sharing atomic verifier.

Explicitly measures and separates:
  - Prefill tokens & CUDA prefill wall-clock latency (paid ONCE per question x)
  - Suffix tokens & CUDA suffix wall-clock latency (tiny amortized cost per atom v)
  - Decode tokens (exactly 2 single-token log-prob reads per bidirectional polarity probe)
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass
from typing import Any, Literal, Sequence

from structvoi.core.calibration import bidirectional_polarity_score


@dataclass
class TrajectorySample:
    raw_text: str
    parsed_set: frozenset[str]
    mean_logprob: float
    prompt_tokens: int
    decode_tokens: int
    latency_ms: float


@dataclass
class AtomicProbeOutput:
    atom: str
    z_score: float
    log_p_inc_yes: float
    log_p_inc_no: float
    log_p_exc_yes: float
    log_p_exc_no: float
    prefill_tokens: int
    suffix_tokens: int
    decode_tokens: int
    prefill_ms: float
    suffix_ms: float


def build_atomic_polarity_prompts(
    task_type: Literal["closed_zh", "closed_en", "open_zh", "open_en"],
    question: str,
    atom: str,
    evidence: str | None = None,
) -> tuple[str, str, str]:
    """Return (shared_prefix, inc_suffix, exc_suffix) for KV-Cache prefix sharing.

    The shared prefix contains the full question (and optional matched evidence E(x)),
    prefilled EXACTLY ONCE per question. Only the short ~15-token suffix varies per atom.
    """
    ev_block = ""
    if evidence and evidence.strip():
        if task_type.endswith("_zh"):
            ev_block = f"\n参考资料：\n{evidence.strip()}\n"
        else:
            ev_block = f"\nReference Evidence:\n{evidence.strip()}\n"

    if task_type == "closed_zh":
        prefix = f"请根据以下中医多选题题干，逐项严谨判断候选选项是否正确。{ev_block}\n题干：{question.strip()}\n"
        inc_suffix = f"\n候选选项：「{atom}」\n判断：该选项是否应当选入正确答案？只回答“是”或“否”：\n答案："
        exc_suffix = f"\n候选选项：「{atom}」\n判断：该选项是否应当从正确答案中排除？只回答“是”或“否”：\n答案："
    elif task_type == "open_zh":
        prefix = f"请根据以下中医临床主治，判断候选药味是否适合纳入处方。{ev_block}\n临床主治：{question.strip()}\n"
        inc_suffix = f"\n候选药味：「{atom}」\n判断：该药味是否应当纳入本方？只回答“是”或“否”：\n答案："
        exc_suffix = f"\n候选药味：「{atom}」\n判断：该药味是否应当从本方中排除？只回答“是”或“否”：\n答案："
    elif task_type == "closed_en":
        prefix = (
            f"Determine whether each candidate answer is correct for the question below."
            f"{ev_block}\nQuestion: {question.strip()}\n"
        )
        inc_suffix = (
            f"\nCandidate Answer: {atom}\n"
            f"Question: Should this candidate be INCLUDED in the correct answer set? Reply Yes or No.\nAnswer:"
        )
        exc_suffix = (
            f"\nCandidate Answer: {atom}\n"
            f"Question: Should this candidate be EXCLUDED from the correct answer set? Reply Yes or No.\nAnswer:"
        )
    else:  # open_en (QAMPARI)
        prefix = (
            f"Determine whether each candidate entity belongs to the answer set for the question below."
            f"{ev_block}\nQuestion: {question.strip()}\n"
        )
        inc_suffix = (
            f"\nCandidate Entity: {atom}\n"
            f"Question: Should this entity be INCLUDED in the answer set? Reply Yes or No.\nAnswer:"
        )
        exc_suffix = (
            f"\nCandidate Entity: {atom}\n"
            f"Question: Should this entity be EXCLUDED from the answer set? Reply Yes or No.\nAnswer:"
        )
    return prefix, inc_suffix, exc_suffix


def _clone_past_key_values(past_kv: Any) -> Any:
    """Safely clone HuggingFace DynamicCache / tuple KV-Cache before appending suffix tokens."""
    # DynamicCache in transformers >= 4.45 supports deepcopy cleanly
    return copy.deepcopy(past_kv)


class PrefixCachedAtomicVerifier:
    """Frozen HuggingFace causal LM verifier with true KV-Cache prefix sharing.

    Designed for Colab A100 (BF16) across Qwen3-4B/8B/14B and Llama-3.1-8B.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        device: str = "cuda",
        yes_tokens_zh: Sequence[str] = ("是",),
        no_tokens_zh: Sequence[str] = ("否",),
        yes_tokens_en: Sequence[str] = (" Yes", "Yes"),
        no_tokens_en: Sequence[str] = (" No", "No"),
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = device
        self.yes_ids_zh = self._resolve_single_token_ids(yes_tokens_zh)
        self.no_ids_zh = self._resolve_single_token_ids(no_tokens_zh)
        self.yes_ids_en = self._resolve_single_token_ids(yes_tokens_en)
        self.no_ids_en = self._resolve_single_token_ids(no_tokens_en)

    def _resolve_single_token_ids(self, texts: Sequence[str]) -> list[int]:
        ids: list[int] = []
        for t in texts:
            toks = self.tokenizer.encode(t, add_special_tokens=False)
            if len(toks) == 1 and toks[0] not in ids:
                ids.append(int(toks[0]))
        if not ids:
            # Fallback to first subtoken if multi-token
            toks = self.tokenizer.encode(texts[0], add_special_tokens=False)
            ids.append(int(toks[0]))
        return ids

    def _sync(self) -> None:
        import torch

        if self.device.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()

    def _log_prob_yes_no(self, logits_1d: Any, is_zh: bool) -> tuple[float, float]:
        import torch
        import torch.nn.functional as F

        log_probs = F.log_softmax(logits_1d.float(), dim=-1)
        yes_ids = self.yes_ids_zh if is_zh else self.yes_ids_en
        no_ids = self.no_ids_zh if is_zh else self.no_ids_en
        lp_yes = float(torch.logsumexp(log_probs[yes_ids], dim=0).item())
        lp_no = float(torch.logsumexp(log_probs[no_ids], dim=0).item())
        return lp_yes, lp_no

    def probe_atoms_with_shared_prefix(
        self,
        task_type: Literal["closed_zh", "closed_en", "open_zh", "open_en"],
        question: str,
        atoms: Sequence[str],
        evidence: str | None = None,
    ) -> list[AtomicProbeOutput]:
        """Prefill (question + evidence) ONCE, then score all requested atoms via cached KV."""
        import torch

        if not atoms:
            return []

        is_zh = task_type.endswith("_zh")
        prefix, _, _ = build_atomic_polarity_prompts(task_type, question, atoms[0], evidence)

        # 1. One-time Prefill of shared prefix
        prefix_ids = self.tokenizer(prefix, return_tensors="pt", add_special_tokens=True).input_ids.to(self.device)
        prefill_tok_count = int(prefix_ids.shape[1])

        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            prefill_out = self.model(input_ids=prefix_ids, use_cache=True)
        self._sync()
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        base_kv = prefill_out.past_key_values

        results: list[AtomicProbeOutput] = []
        for idx, atom in enumerate(atoms):
            _, inc_suffix, exc_suffix = build_atomic_polarity_prompts(task_type, question, atom, evidence)
            inc_ids = self.tokenizer(inc_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)
            exc_ids = self.tokenizer(exc_suffix, return_tensors="pt", add_special_tokens=False).input_ids.to(self.device)

            self._sync()
            ts = time.perf_counter()
            with torch.inference_mode():
                kv_inc = _clone_past_key_values(base_kv)
                out_inc = self.model(input_ids=inc_ids, past_key_values=kv_inc, use_cache=True)
                lp_inc_yes, lp_inc_no = self._log_prob_yes_no(out_inc.logits[0, -1, :], is_zh=is_zh)

                kv_exc = _clone_past_key_values(base_kv)
                out_exc = self.model(input_ids=exc_ids, past_key_values=kv_exc, use_cache=True)
                lp_exc_yes, lp_exc_no = self._log_prob_yes_no(out_exc.logits[0, -1, :], is_zh=is_zh)
            self._sync()
            suffix_ms = (time.perf_counter() - ts) * 1000.0

            z = bidirectional_polarity_score(lp_inc_yes, lp_inc_no, lp_exc_yes, lp_exc_no)
            results.append(
                AtomicProbeOutput(
                    atom=atom,
                    z_score=z,
                    log_p_inc_yes=lp_inc_yes,
                    log_p_inc_no=lp_inc_no,
                    log_p_exc_yes=lp_exc_yes,
                    log_p_exc_no=lp_exc_no,
                    prefill_tokens=prefill_tok_count if idx == 0 else 0,
                    suffix_tokens=int(inc_ids.shape[1] + exc_ids.shape[1]),
                    decode_tokens=2,
                    prefill_ms=prefill_ms if idx == 0 else 0.0,
                    suffix_ms=suffix_ms,
                )
            )
        return results
