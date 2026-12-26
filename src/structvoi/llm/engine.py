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
    tokenization_ms: float = 0.0
    uncached_ms: float = 0.0


SPLIT_SENTINEL = "<<<STRUCTVOI_ATOM_SPLIT>>>"


def build_atomic_polarity_prompts(
    task_type: Literal["closed_zh", "closed_en", "single_en", "open_zh", "open_en"],
    question: str,
    atom: str,
    evidence: str | None = None,
    all_options_text: str | None = None,
    atom_label: str | None = None,
) -> tuple[str, str, str]:
    """Return (shared_prefix, inc_suffix, exc_suffix) for plain-completion KV-Cache fallback."""
    ev_block = ""
    if evidence and evidence.strip():
        if task_type.endswith("_zh"):
            ev_block = f"\n参考资料：\n{evidence.strip()}\n"
        else:
            ev_block = f"\nReference Evidence:\n{evidence.strip()}\n"

    opts_block = ""
    if all_options_text and all_options_text.strip():
        if task_type.endswith("_zh"):
            opts_block = f"\n全部候选选项：\n{all_options_text.strip()}\n"
        else:
            opts_block = f"\nAll Candidate Answers:\n{all_options_text.strip()}\n"

    atom_disp = f"{atom_label}. {atom}" if atom_label else atom

    if task_type == "closed_zh":
        prefix = f"请根据以下中医多选题题干与全部选项，逐项严谨判断候选选项是否正确。{ev_block}\n题干：{question.strip()}{opts_block}\n"
        inc_suffix = f"\n待判断选项：「{atom_disp}」\n判断：该选项是否应当选入正确答案？只回答“是”或“否”：\n答案："
        exc_suffix = f"\n待判断选项：「{atom_disp}」\n判断：该选项是否应当从正确答案中排除？只回答“是”或“否”：\n答案："
    elif task_type == "open_zh":
        prefix = f"请根据以下中医临床主治，判断候选药味是否适合纳入处方。{ev_block}\n临床主治：{question.strip()}\n"
        inc_suffix = f"\n候选药味：「{atom_disp}」\n判断：该药味是否应当纳入本方？只回答“是”或“否”：\n答案："
        exc_suffix = f"\n候选药味：「{atom_disp}」\n判断：该药味是否应当从本方中排除？只回答“是”或“否”：\n答案："
    elif task_type == "closed_en":
        prefix = (
            f"Determine whether each candidate answer is correct for the question below."
            f"{ev_block}\n{question.strip()}{opts_block}\n"
        )
        inc_suffix = (
            f"\nTarget Candidate: {atom_disp}\n"
            f"Question: Should this candidate be INCLUDED in the correct answer set? Reply Yes or No.\nAnswer:"
        )
        exc_suffix = (
            f"\nTarget Candidate: {atom_disp}\n"
            f"Question: Should this candidate be EXCLUDED from the correct answer set? Reply Yes or No.\nAnswer:"
        )
    elif task_type == "single_en":
        prefix = (
            f"Determine whether the target option is the SINGLE best correct answer among all options below."
            f"{ev_block}\nQuestion: {question.strip()}{opts_block}\n"
        )
        inc_suffix = (
            f"\nTarget Option: {atom_disp}\n"
            f"Question: Is this option the SINGLE correct answer? Reply Yes or No.\nAnswer:"
        )
        exc_suffix = (
            f"\nTarget Option: {atom_disp}\n"
            f"Question: Should this option be EXCLUDED as incorrect? Reply Yes or No.\nAnswer:"
        )
    else:  # open_en (QAMPARI)
        prefix = (
            f"Determine whether each candidate entity belongs to the answer set for the question below."
            f"{ev_block}\nQuestion: {question.strip()}\n"
        )
        inc_suffix = (
            f"\nCandidate Entity: {atom_disp}\n"
            f"Question: Should this entity be INCLUDED in the answer set? Reply Yes or No.\nAnswer:"
        )
        exc_suffix = (
            f"\nCandidate Entity: {atom_disp}\n"
            f"Question: Should this entity be EXCLUDED from the answer set? Reply Yes or No.\nAnswer:"
        )
    return prefix, inc_suffix, exc_suffix


def build_chat_atomic_polarity_prompts(
    tokenizer: Any,
    task_type: Literal["closed_zh", "closed_en", "single_en", "open_zh", "open_en"],
    question: str,
    atoms: Sequence[str],
    evidence: str | None = None,
    all_options_text: str | None = None,
    atom_labels: Sequence[str] | None = None,
) -> tuple[str, list[tuple[str, str]], bool]:
    """Build ChatML Instruct-aligned (shared_prefix, [(inc_suffix, exc_suffix), ...], is_chat).

    Places full comparative context (question + ALL candidate options A..E + optional evidence)
    inside the shared ChatML system+user prefix (prefilled ONCE in KV-Cache) without revealing
    the weak solver's draft (zero anchoring / sycophancy bias!).
    Uses a unique sentinel split so it works identically across Qwen2.5, Qwen3, GLM-4, Phi-4, and Llama.
    """
    has_chat = hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None) is not None
    if not has_chat:
        p0, _, _ = build_atomic_polarity_prompts(
            task_type, question, atoms[0], evidence=evidence,
            all_options_text=all_options_text,
            atom_label=(atom_labels[0] if atom_labels else None),
        )
        pairs = []
        for i, a in enumerate(atoms):
            _, inc_s, exc_s = build_atomic_polarity_prompts(
                task_type, question, a, evidence=evidence,
                all_options_text=all_options_text,
                atom_label=(atom_labels[i] if atom_labels else None),
            )
            pairs.append((inc_s, exc_s))
        return p0, pairs, False

    ev_block = ""
    if evidence and evidence.strip():
        if task_type.endswith("_zh"):
            ev_block = f"参考资料：\n{evidence.strip()}\n\n"
        else:
            ev_block = f"Reference Evidence:\n{evidence.strip()}\n\n"

    opts_block = ""
    if all_options_text and all_options_text.strip():
        if task_type.endswith("_zh"):
            opts_block = f"\n全部候选选项：\n{all_options_text.strip()}"
        else:
            opts_block = f"\nAll Candidate Answers:\n{all_options_text.strip()}"

    if task_type == "closed_zh":
        sys_msg = "你是严谨的中医学专家。请结合题干与全部选项的对比关系，判断指定选项是否属于多项选择题的正确答案（至少两项正确）。只输出一个字：“是”或“否”。"
        shared_user = f"{ev_block}题干：{question.strip()}{opts_block}"
    elif task_type == "open_zh":
        sys_msg = "你是严谨的中医临床处方专家。请根据临床主治（及参考医案）判断指定中药是否适合纳入核心处方。只输出一个字：“是”或“否”。"
        shared_user = f"{ev_block}临床主治：{question.strip()}"
    elif task_type == "closed_en":
        sys_msg = "You are a rigorous expert evaluator. Consider the question and all candidate answers together to judge whether a target candidate is correct (one or more may be correct). Reply with a single word: Yes or No."
        shared_user = f"{ev_block}{question.strip()}{opts_block}"
    elif task_type == "single_en":
        sys_msg = "You are a rigorous academic expert. Consider the question and ALL candidate options A-J together to judge whether the specified option is the SINGLE best correct answer. Reply with a single word: Yes or No."
        shared_user = f"{ev_block}Question: {question.strip()}{opts_block}"
    else:
        sys_msg = "You are a rigorous factual knowledge expert. Judge whether the candidate entity belongs to the true answer set for the question. Reply with a single word: Yes or No."
        shared_user = f"{ev_block}Question: {question.strip()}"

    def _render_pair(atom_text: str, lbl: str | None) -> tuple[str, str, str]:
        disp = f"{lbl}. {atom_text}" if lbl else atom_text
        if task_type == "closed_zh":
            inc_q = f"请判断选项「{disp}」是否应当【选入】正确答案？只回答“是”或“否”："
            exc_q = f"请判断选项「{disp}」是否应当从正确答案中【排除】？只回答“是”或“否”："
        elif task_type == "open_zh":
            inc_q = f"请判断候选药味「{disp}」是否应当【纳入】本方？只回答“是”或“否”："
            exc_q = f"请判断候选药味「{disp}」是否应当从本方中【排除】？只回答“是”或“否”："
        elif task_type == "closed_en":
            inc_q = f"Should candidate \"{disp}\" be INCLUDED in the correct answer set? Reply ONLY Yes or No:"
            exc_q = f"Should candidate \"{disp}\" be EXCLUDED from the correct answer set? Reply ONLY Yes or No:"
        elif task_type == "single_en":
            inc_q = f"Is option \"{disp}\" the SINGLE best correct answer among all options? Reply ONLY Yes or No:"
            exc_q = f"Should option \"{disp}\" be EXCLUDED as incorrect among all options? Reply ONLY Yes or No:"
        else:
            inc_q = f"Should entity \"{disp}\" be INCLUDED in the answer set? Reply ONLY Yes or No:"
            exc_q = f"Should entity \"{disp}\" be EXCLUDED from the answer set? Reply ONLY Yes or No:"

        def _split_one(q_part: str) -> tuple[str, str]:
            msgs = [
                {"role": "system", "content": sys_msg},
                {"role": "user", "content": f"{shared_user}\n{SPLIT_SENTINEL}{q_part}"},
            ]
            try:
                full = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
            except TypeError:
                full = tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=True
                )
            except Exception:
                # Fallback for templates that disallow a separate system role
                msgs_u = [{"role": "user", "content": f"{sys_msg}\n\n{shared_user}\n{SPLIT_SENTINEL}{q_part}"}]
                full = tokenizer.apply_chat_template(
                    msgs_u, tokenize=False, add_generation_prompt=True
                )
            pref, suff = full.split(SPLIT_SENTINEL, 1)
            return pref, suff

        p_inc, s_inc = _split_one(inc_q)
        _, s_exc = _split_one(exc_q)
        return p_inc, s_inc, s_exc

    shared_prefix = ""
    suffix_pairs: list[tuple[str, str]] = []
    for i, atom_text in enumerate(atoms):
        lbl = atom_labels[i] if atom_labels else None
        pref, s_inc, s_exc = _render_pair(atom_text, lbl)
        if i == 0:
            shared_prefix = pref
        suffix_pairs.append((s_inc, s_exc))
    return shared_prefix, suffix_pairs, True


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
        # Warm up CUDA kernels once so measured prefill_ms / suffix_ms exclude JIT compilation
        self._warmup()

    def _warmup(self) -> None:
        import torch

        ids = torch.tensor([[1, 2, 3, 4]], device=self.device)
        with torch.inference_mode():
            out = self.model(input_ids=ids, use_cache=True)
            kv = out.past_key_values
            self.model(input_ids=ids[:, :2], past_key_values=kv, use_cache=True)
        self._sync()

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

    def _expand_dynamic_cache(self, base_kv: Any, batch_size: int) -> Any:
        """Expand a batch=1 DynamicCache to `batch_size` along dim=0 (supports transformers 4.x & 5.x)."""
        from transformers.cache_utils import DynamicCache

        new_cache = DynamicCache()
        if hasattr(base_kv, "layers") and len(base_kv.layers) > 0 and hasattr(base_kv.layers[0], "keys"):
            for layer_idx, layer in enumerate(base_kv.layers):
                k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
                v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
                new_cache.update(k, v, layer_idx)
        else:
            for layer_idx in range(len(base_kv.key_cache)):
                k = base_kv.key_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
                v = base_kv.value_cache[layer_idx].expand(batch_size, -1, -1, -1).contiguous()
                new_cache.update(k, v, layer_idx)
        return new_cache

    def probe_atoms_with_shared_prefix(
        self,
        task_type: Literal["closed_zh", "closed_en", "single_en", "open_zh", "open_en"],
        question: str,
        atoms: Sequence[str],
        evidence: str | None = None,
        suffix_batch_size: int = 16,
        all_options_text: str | None = None,
        atom_labels: Sequence[str] | None = None,
        use_chat_template: bool = True,
    ) -> list[AtomicProbeOutput]:
        """Prefill (question + full comparative options + evidence) ONCE, then score all atom suffixes in batched KV-Cache passes.

        Supports native ChatML Instruct templates across Qwen2.5/Qwen3/GLM-4/Phi-4/Llama!
        """
        import torch

        if not atoms:
            return []

        is_zh = task_type.endswith("_zh")
        if use_chat_template:
            prefix, suffix_pairs, is_chat = build_chat_atomic_polarity_prompts(
                self.tokenizer,
                task_type=task_type,
                question=question,
                atoms=atoms,
                evidence=evidence,
                all_options_text=all_options_text,
                atom_labels=atom_labels,
            )
        else:
            is_chat = False
            prefix, _, _ = build_atomic_polarity_prompts(
                task_type, question, atoms[0], evidence=evidence,
                all_options_text=all_options_text,
                atom_label=(atom_labels[0] if atom_labels else None),
            )
            suffix_pairs = []
            for i, a in enumerate(atoms):
                _, inc_s, exc_s = build_atomic_polarity_prompts(
                    task_type, question, a, evidence=evidence,
                    all_options_text=all_options_text,
                    atom_label=(atom_labels[i] if atom_labels else None),
                )
                suffix_pairs.append((inc_s, exc_s))

        # 1. Bit-exact token-level Longest Common Prefix across all 2*M full ChatML prompts.
        # Guarantees prefix_ids + suffix_ids == tokenizer.encode(prefix + suffix) identically
        # across Qwen2.5, Qwen3, GLM-4, Phi-4, and Llama with zero BPE boundary mismatch!
        t_tok_start = time.perf_counter()
        full_token_lists: list[list[int]] = []
        for inc_suffix, exc_suffix in suffix_pairs:
            full_token_lists.append(
                self.tokenizer.encode(prefix + inc_suffix, add_special_tokens=(not is_chat))
            )
            full_token_lists.append(
                self.tokenizer.encode(prefix + exc_suffix, add_special_tokens=(not is_chat))
            )

        min_full_len = min(len(t) for t in full_token_lists)
        lcp_len = 0
        ref_seq = full_token_lists[0]
        while lcp_len < min_full_len - 1:
            tok_i = ref_seq[lcp_len]
            if all(seq[lcp_len] == tok_i for seq in full_token_lists[1:]):
                lcp_len += 1
            else:
                break
        if lcp_len == 0:
            # Fallback if prefix was empty
            prefix_ids = self.tokenizer(
                prefix, return_tensors="pt", add_special_tokens=(not is_chat)
            ).input_ids.to(self.device)
            prefill_tok_count = int(prefix_ids.shape[1])
            suffix_token_lists = [
                self.tokenizer.encode(s, add_special_tokens=False)
                for pair in suffix_pairs
                for s in pair
            ]
        else:
            prefix_ids = torch.tensor([ref_seq[:lcp_len]], dtype=torch.long, device=self.device)
            prefill_tok_count = lcp_len
            suffix_token_lists = [seq[lcp_len:] for seq in full_token_lists]
        tokenization_ms = (time.perf_counter() - t_tok_start) * 1000.0

        self._sync()
        t0 = time.perf_counter()
        with torch.inference_mode():
            prefill_out = self.model(input_ids=prefix_ids, use_cache=True)
        self._sync()
        prefill_ms = (time.perf_counter() - t0) * 1000.0
        base_kv = prefill_out.past_key_values

        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.tokenizer.eos_token_id if self.tokenizer.eos_token_id is not None else 0

        can_batch_kv = (
            (hasattr(base_kv, "key_cache") and hasattr(base_kv, "value_cache"))
            or (hasattr(base_kv, "layers") and len(base_kv.layers) > 0 and hasattr(base_kv.layers[0], "keys"))
        )
        all_lp_yes: list[float] = []
        all_lp_no: list[float] = []
        all_lens: list[int] = [len(t) for t in suffix_token_lists]
        batch_ms_per_seq: list[float] = []

        if can_batch_kv:
            # Score all suffixes in mini-batches of `suffix_batch_size` sharing the prefilled KV prefix
            total_s = len(suffix_token_lists)
            for start in range(0, total_s, suffix_batch_size):
                chunk = suffix_token_lists[start : start + suffix_batch_size]
                bs = len(chunk)
                max_len = max(len(t) for t in chunk)
                input_ids = torch.full((bs, max_len), pad_id, dtype=torch.long, device=self.device)
                attn_mask = torch.zeros((bs, prefill_tok_count + max_len), dtype=torch.long, device=self.device)
                attn_mask[:, :prefill_tok_count] = 1
                last_pos = []
                for bi, toks in enumerate(chunk):
                    L = len(toks)
                    input_ids[bi, :L] = torch.tensor(toks, dtype=torch.long, device=self.device)
                    attn_mask[bi, prefill_tok_count : prefill_tok_count + L] = 1
                    last_pos.append(L - 1)

                pos_ids = (
                    torch.arange(prefill_tok_count, prefill_tok_count + max_len, dtype=torch.long, device=self.device)
                    .unsqueeze(0)
                    .expand(bs, -1)
                )
                cache_pos = torch.arange(prefill_tok_count, prefill_tok_count + max_len, dtype=torch.long, device=self.device)

                self._sync()
                ts = time.perf_counter()
                with torch.inference_mode():
                    exp_kv = self._expand_dynamic_cache(base_kv, bs)
                    out = self.model(
                        input_ids=input_ids,
                        attention_mask=attn_mask,
                        position_ids=pos_ids,
                        cache_position=cache_pos,
                        past_key_values=exp_kv,
                        use_cache=False,
                    )
                self._sync()
                chunk_ms = (time.perf_counter() - ts) * 1000.0

                for bi, pos in enumerate(last_pos):
                    lpy, lpn = self._log_prob_yes_no(out.logits[bi, pos, :], is_zh=is_zh)
                    all_lp_yes.append(lpy)
                    all_lp_no.append(lpn)
                    batch_ms_per_seq.append(chunk_ms / bs)
        else:
            has_crop = hasattr(base_kv, "crop")
            for toks in suffix_token_lists:
                ids = torch.tensor([toks], dtype=torch.long, device=self.device)
                self._sync()
                ts = time.perf_counter()
                with torch.inference_mode():
                    kv = base_kv if has_crop else _clone_past_key_values(base_kv)
                    out = self.model(input_ids=ids, past_key_values=kv, use_cache=True)
                    lpy, lpn = self._log_prob_yes_no(out.logits[0, -1, :], is_zh=is_zh)
                    if has_crop:
                        base_kv.crop(prefill_tok_count)
                self._sync()
                all_lp_yes.append(lpy)
                all_lp_no.append(lpn)
                batch_ms_per_seq.append((time.perf_counter() - ts) * 1000.0)

        results: list[AtomicProbeOutput] = []
        for idx, atom in enumerate(atoms):
            i_inc = 2 * idx
            i_exc = 2 * idx + 1
            z = bidirectional_polarity_score(
                all_lp_yes[i_inc], all_lp_no[i_inc], all_lp_yes[i_exc], all_lp_no[i_exc]
            )
            results.append(
                AtomicProbeOutput(
                    atom=atom,
                    z_score=z,
                    log_p_inc_yes=all_lp_yes[i_inc],
                    log_p_inc_no=all_lp_no[i_inc],
                    log_p_exc_yes=all_lp_yes[i_exc],
                    log_p_exc_no=all_lp_no[i_exc],
                    prefill_tokens=prefill_tok_count if idx == 0 else 0,
                    suffix_tokens=all_lens[i_inc] + all_lens[i_exc],
                    decode_tokens=2,
                    prefill_ms=prefill_ms if idx == 0 else 0.0,
                    suffix_ms=batch_ms_per_seq[i_inc] + batch_ms_per_seq[i_exc],
                    tokenization_ms=tokenization_ms if idx == 0 else 0.0,
                )
            )
        return results

    def probe_atoms_uncached_same_sequence(
        self,
        task_type: Literal["closed_zh", "closed_en", "single_en", "open_zh", "open_en"],
        question: str,
        atoms: Sequence[str],
        probe_indices: Sequence[int],
        evidence: str | None = None,
        all_options_text: str | None = None,
        atom_labels: Sequence[str] | None = None,
        use_chat_template: bool = True,
    ) -> dict[str, Any]:
        """Measure true uncached wall-clock latency on the EXACT SAME probe sequence (no KV reuse).

        Directly isolates the pure KV-Cache prefix sharing speedup without changing which atoms
        or how many atoms are probed.
        """
        import torch

        if not atoms or not probe_indices:
            return {"probe_indices": [], "per_atom_uncached_ms": [], "total_uncached_ms": 0.0}

        is_zh = task_type.endswith("_zh")
        if use_chat_template:
            prefix, suffix_pairs, is_chat = build_chat_atomic_polarity_prompts(
                self.tokenizer,
                task_type=task_type,
                question=question,
                atoms=atoms,
                evidence=evidence,
                all_options_text=all_options_text,
                atom_labels=atom_labels,
            )
        else:
            is_chat = False
            prefix, _, _ = build_atomic_polarity_prompts(
                task_type, question, atoms[0], evidence=evidence,
                all_options_text=all_options_text,
                atom_label=(atom_labels[0] if atom_labels else None),
            )
            suffix_pairs = [
                build_atomic_polarity_prompts(
                    task_type, question, a, evidence=evidence,
                    all_options_text=all_options_text,
                    atom_label=(atom_labels[i] if atom_labels else None),
                )[1:]
                for i, a in enumerate(atoms)
            ]

        per_atom_ms: list[float] = []
        z_scores: list[float] = []
        for idx in probe_indices:
            inc_s, exc_s = suffix_pairs[int(idx)]
            inc_ids = torch.tensor(
                [self.tokenizer.encode(prefix + inc_s, add_special_tokens=(not is_chat))],
                dtype=torch.long,
                device=self.device,
            )
            exc_ids = torch.tensor(
                [self.tokenizer.encode(prefix + exc_s, add_special_tokens=(not is_chat))],
                dtype=torch.long,
                device=self.device,
            )
            self._sync()
            t0 = time.perf_counter()
            with torch.inference_mode():
                out_inc = self.model(input_ids=inc_ids, use_cache=False)
                lpy_i, lpn_i = self._log_prob_yes_no(out_inc.logits[0, -1, :], is_zh=is_zh)
                out_exc = self.model(input_ids=exc_ids, use_cache=False)
                lpy_e, lpn_e = self._log_prob_yes_no(out_exc.logits[0, -1, :], is_zh=is_zh)
            self._sync()
            per_atom_ms.append((time.perf_counter() - t0) * 1000.0)
            z_scores.append(bidirectional_polarity_score(lpy_i, lpn_i, lpy_e, lpn_e))

        return {
            "probe_indices": [int(i) for i in probe_indices],
            "per_atom_uncached_ms": per_atom_ms,
            "total_uncached_ms": float(sum(per_atom_ms)),
            "z_scores": z_scores,
        }
