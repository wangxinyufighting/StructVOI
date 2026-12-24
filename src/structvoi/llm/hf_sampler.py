"""Fast HuggingFace Transformers BF16 + FlashAttention-2 (SDPA) batched sampler & SEVRA runner.

Designed for Colab A100-SXM4-40GB (and any environment without vLLM, e.g., Python 3.13 + torch 2.14).
Produces the EXACT same JSONL schema, exact token/latency ledgers, and fail-fast sanity checks as `vllm_sampler.py`.
"""

from __future__ import annotations

import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

from structvoi.llm.prompts import (
    BenchmarkName,
    format_sevra_active_verify_messages,
    format_solver_messages,
    parse_generated_set,
)


def _render_chat_prompts(tokenizer: Any, msg_list: Sequence[list[dict[str, str]]]) -> list[str]:
    rendered = []
    for msgs in msg_list:
        try:
            s = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
        except TypeError:
            s = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True
            )
        rendered.append(s)
    return rendered


def _load_hf_model_and_tokenizer(model_path: str, trust_remote_code: bool = False) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=trust_remote_code,
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            trust_remote_code=trust_remote_code,
        )
    model = model.cuda().eval()
    return model, tok


def _extract_texts_lens_and_logprobs(
    tokenizer: Any,
    gen_ids: Any,
    scores: Sequence[Any],
    eos_token_ids: set[int],
    pad_token_id: int,
) -> tuple[list[str], list[int], list[float]]:
    """Compute decoded texts, exact decode token counts (stopping at EOS), and exact mean token logprobs."""
    import torch
    import torch.nn.functional as F

    bsz, seq_len = gen_ids.shape
    n_steps = min(seq_len, len(scores))

    # Compute per-step log-prob of each generated token on GPU cleanly
    step_lps = torch.zeros((bsz, n_steps), dtype=torch.float32, device=gen_ids.device)
    for t in range(n_steps):
        lp = F.log_softmax(scores[t].float(), dim=-1)
        tok = gen_ids[:, t].unsqueeze(-1)
        vals = lp.gather(-1, tok).squeeze(-1)
        vals = torch.where(torch.isfinite(vals), vals, torch.full_like(vals, -50.0))
        step_lps[:, t] = vals

    gen_cpu = gen_ids.detach().cpu().tolist()
    lp_cpu = step_lps.detach().cpu().tolist()

    texts: list[str] = []
    lens: list[int] = []
    mean_lps: list[float] = []

    for i in range(bsz):
        row_ids = gen_cpu[i]
        row_lps = lp_cpu[i]
        # Find exact termination (first EOS or pad)
        valid_len = len(row_ids)
        for pos, tid in enumerate(row_ids):
            if tid in eos_token_ids:
                valid_len = pos + 1
                break
            if tid == pad_token_id and pos > 0:
                valid_len = pos
                break
        trimmed = row_ids[:valid_len]
        txt = tokenizer.decode(trimmed, skip_special_tokens=True)
        texts.append(txt)
        lens.append(valid_len)
        lp_slice = row_lps[: min(valid_len, len(row_lps))]
        mean_lps.append(float(sum(lp_slice) / len(lp_slice)) if lp_slice else 0.0)

    return texts, lens, mean_lps


def _get_eos_set(tokenizer: Any, model: Any) -> set[int]:
    eos_set: set[int] = set()
    for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int):
            eos_set.add(src)
        elif isinstance(src, (list, tuple)):
            eos_set.update(int(x) for x in src if x is not None)
    return eos_set


def run_hf_sampling(
    model_path: str,
    benchmark: BenchmarkName,
    records: Sequence[dict[str, Any]],
    out_jsonl: Path,
    n_samples: int = 10,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 128,
    seed: int = 20261224,
    greedy_batch_size: int = 32,
    sample_prompt_batch: int = 4,
    sample_k_chunk: int = 10,
    evidence_map: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Generate 1 greedy + `n_samples` stochastic trajectories per record via batched HF BF16 + SDPA."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_hf_model_and_tokenizer(model_path, trust_remote_code=trust_remote_code)
    eos_set = _get_eos_set(tokenizer, model)
    pad_id = int(tokenizer.pad_token_id)

    msg_list = [
        format_solver_messages(
            benchmark, r, evidence=(evidence_map.get(r["id"]) if evidence_map else None)
        )
        for r in records
    ]
    prompts = _render_chat_prompts(tokenizer, msg_list)
    n_rec = len(records)

    # Sort indices by prompt length to minimize padding waste (huge 2x speedup on variable-length passages!)
    prompt_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(n_rec), key=lambda i: prompt_lens[i])

    # 1. Batched Greedy Pass
    greedy_texts = [""] * n_rec
    greedy_toks = [0] * n_rec
    greedy_lps = [0.0] * n_rec

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n_rec, greedy_batch_size):
            idxs = order[start : start + greedy_batch_size]
            batch_prompts = [prompts[i] for i in idxs]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            out = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            gen_ids = out.sequences[:, in_len:]
            txts, lens, lps = _extract_texts_lens_and_logprobs(tokenizer, gen_ids, out.scores, eos_set, pad_id)
            for orig_i, t, ln, lp in zip(idxs, txts, lens, lps):
                greedy_texts[orig_i] = t
                greedy_toks[orig_i] = ln
                greedy_lps[orig_i] = lp
            del out, enc
    torch.cuda.synchronize()
    t_greedy_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  [HF GREEDY] {benchmark} N={n_rec} done in {t_greedy_ms/1000:.1f}s ({t_greedy_ms/max(1,n_rec):.1f}ms/q)", flush=True)

    # Immediate fail-fast check BEFORE spending time on K=20 stochastic sampling!
    n_valid_g = sum(1 for r, t in zip(records, greedy_texts) if parse_generated_set(benchmark, t, r.get("option_keys")))
    n_trunc_g = sum(1 for ln in greedy_toks if ln >= max_tokens)
    valid_rate = n_valid_g / max(1, n_rec)
    trunc_rate = n_trunc_g / max(1, n_rec)
    mean_toks = sum(greedy_toks) / max(1, n_rec)
    print(
        f"[SANITY SAMPLE] {benchmark}: valid_parse={valid_rate:.1%}, trunc={trunc_rate:.1%}, "
        f"mean_greedy_tok={mean_toks:.1f} (max={max_tokens}) | ex0={repr(greedy_texts[0][:100])}",
        flush=True,
    )
    if trunc_rate > 0.20 or valid_rate < 0.70:
        del model
        gc.collect()
        torch.cuda.empty_cache()
        raise RuntimeError(
            f"FAIL-FAST SANITY ABORT on {benchmark}: trunc_rate={trunc_rate:.1%}, valid_rate={valid_rate:.1%}"
        )

    # 2. Batched Stochastic Sampling Pass (K trajectories per prompt)
    all_trajs: list[list[dict[str, Any]]] = [[] for _ in range(n_rec)]
    t_sample_ms = 0.0
    if n_samples > 0 and temperature > 0.0:
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        k_done_total = 0
        chunk_round = 0
        with torch.inference_mode():
            while k_done_total < n_samples:
                cur_k = min(sample_k_chunk, n_samples - k_done_total)
                torch.manual_seed(seed + 100 + chunk_round)
                torch.cuda.manual_seed_all(seed + 100 + chunk_round)
                for start in range(0, n_rec, sample_prompt_batch):
                    idxs = order[start : start + sample_prompt_batch]
                    batch_prompts = [prompts[i] for i in idxs]
                    enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                    in_len = int(enc["input_ids"].shape[1])
                    out = model.generate(
                        **enc,
                        max_new_tokens=max_tokens,
                        do_sample=True,
                        temperature=temperature,
                        top_p=top_p,
                        num_return_sequences=cur_k,
                        pad_token_id=pad_id,
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                    gen_ids = out.sequences[:, in_len:]
                    txts, lens, lps = _extract_texts_lens_and_logprobs(tokenizer, gen_ids, out.scores, eos_set, pad_id)
                    for b_i, orig_i in enumerate(idxs):
                        opt_keys = records[orig_i].get("option_keys")
                        for r_i in range(cur_k):
                            flat = b_i * cur_k + r_i
                            all_trajs[orig_i].append(
                                {
                                    "text": txts[flat],
                                    "parsed": parse_generated_set(benchmark, txts[flat], opt_keys),
                                    "mean_logprob": lps[flat],
                                    "decode_tokens": lens[flat],
                                }
                            )
                    del out, enc
                    if ((start // sample_prompt_batch) + 1) % 50 == 0:
                        el = time.perf_counter() - t1
                        print(
                            f"    [HF SAMPLE] round {chunk_round+1} (k={k_done_total+cur_k}/{n_samples}): "
                            f"{min(start + sample_prompt_batch, n_rec)}/{n_rec} ({el:.1f}s)",
                            flush=True,
                        )
                k_done_total += cur_k
                chunk_round += 1
        torch.cuda.synchronize()
        t_sample_ms = (time.perf_counter() - t1) * 1000.0
        print(
            f"  [HF SAMPLE DONE] {benchmark} N={n_rec} K={n_samples} in {t_sample_ms/1000:.1f}s "
            f"({t_sample_ms/max(1,n_rec):.1f}ms/q)",
            flush=True,
        )
    else:
        # strong_full mode (n_samples=1, temperature=0.0): reuse greedy cleanly
        for i, r in enumerate(records):
            all_trajs[i] = [
                {
                    "text": greedy_texts[i],
                    "parsed": parse_generated_set(benchmark, greedy_texts[i], r.get("option_keys")),
                    "mean_logprob": greedy_lps[i],
                    "decode_tokens": greedy_toks[i],
                }
            ]
        t_sample_ms = t_greedy_ms

    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            opt_keys = rec.get("option_keys")
            row = {
                "id": rec["id"],
                "cluster_id": rec.get("cluster_id"),
                "prompt_tokens": prompt_lens[i],
                "greedy": {
                    "text": greedy_texts[i],
                    "parsed": parse_generated_set(benchmark, greedy_texts[i], opt_keys),
                    "mean_logprob": greedy_lps[i],
                    "decode_tokens": greedy_toks[i],
                    "avg_latency_ms": t_greedy_ms / max(1, n_rec),
                },
                "trajectories": all_trajs[i],
                "avg_sample_batch_latency_ms": t_sample_ms / max(1, n_rec),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_jsonl


def run_hf_active_verify(
    model_path: str,
    benchmark: BenchmarkName,
    records: Sequence[dict[str, Any]],
    initial_answers: dict[str, list[str]],
    out_jsonl: Path,
    max_tokens: int = 384,
    seed: int = 20261224,
    batch_size: int = 24,
    evidence_map: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Run SEVRA whole-answer active verification rewrite via batched HF BF16 + SDPA."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer = _load_hf_model_and_tokenizer(model_path, trust_remote_code=trust_remote_code)
    eos_set = _get_eos_set(tokenizer, model)
    pad_id = int(tokenizer.pad_token_id)

    msg_list = [
        format_sevra_active_verify_messages(
            benchmark,
            r,
            initial_answers.get(r["id"], []),
            evidence=(evidence_map.get(r["id"]) if evidence_map else None),
        )
        for r in records
    ]
    prompts = _render_chat_prompts(tokenizer, msg_list)
    n_rec = len(records)
    prompt_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(n_rec), key=lambda i: prompt_lens[i])

    out_texts = [""] * n_rec
    out_toks = [0] * n_rec
    out_lps = [0.0] * n_rec

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        for start in range(0, n_rec, batch_size):
            idxs = order[start : start + batch_size]
            batch_prompts = [prompts[i] for i in idxs]
            enc = tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
            in_len = int(enc["input_ids"].shape[1])
            out = model.generate(
                **enc,
                max_new_tokens=max_tokens,
                do_sample=False,
                temperature=None,
                top_p=None,
                top_k=None,
                pad_token_id=pad_id,
                return_dict_in_generate=True,
                output_scores=True,
            )
            gen_ids = out.sequences[:, in_len:]
            txts, lens, lps = _extract_texts_lens_and_logprobs(tokenizer, gen_ids, out.scores, eos_set, pad_id)
            for orig_i, t, ln, lp in zip(idxs, txts, lens, lps):
                out_texts[orig_i] = t
                out_toks[orig_i] = ln
                out_lps[orig_i] = lp
            del out, enc
            if ((start // batch_size) + 1) % 20 == 0:
                print(f"    [HF SEVRA] {min(start + batch_size, n_rec)}/{n_rec} ({time.perf_counter()-t0:.1f}s)", flush=True)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = total_ms / max(1, n_rec)

    n_valid_a = 0
    n_trunc_a = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for i, rec in enumerate(records):
            parsed = parse_generated_set(benchmark, out_texts[i], rec.get("option_keys"))
            if parsed:
                n_valid_a += 1
            if out_toks[i] >= max_tokens:
                n_trunc_a += 1
            row = {
                "id": rec["id"],
                "prompt_tokens": prompt_lens[i],
                "decode_tokens": out_toks[i],
                "avg_latency_ms": avg_ms,
                "text": out_texts[i],
                "parsed": parsed,
                "mean_logprob": out_lps[i],
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[SANITY SEVRA] {benchmark}: valid_parse={n_valid_a/max(1,n_rec):.1%}, trunc={n_trunc_a/max(1,n_rec):.1%}, "
        f"mean_tok={sum(out_toks)/max(1,n_rec):.1f} (max={max_tokens}) in {total_ms/1000:.1f}s",
        flush=True,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return out_jsonl
