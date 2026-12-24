"""Fast vLLM 0.24 multi-trajectory sampler & active-verification runner pinned strictly to GPU UUID."""

from __future__ import annotations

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


def _mean_seq_logprob(completion_output: Any) -> float:
    lps = getattr(completion_output, "logprobs", None)
    if not lps:
        return 0.0
    vals = []
    for tok_dict in lps:
        if not tok_dict:
            continue
        # First entry is the sampled token's logprob
        first = next(iter(tok_dict.values()))
        lp = getattr(first, "logprob", None)
        if lp is not None:
            vals.append(float(lp))
    return float(sum(vals) / len(vals)) if vals else 0.0


def run_vllm_sampling(
    model_path: str,
    benchmark: BenchmarkName,
    records: Sequence[dict[str, Any]],
    out_jsonl: Path,
    n_samples: int = 10,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 256,
    seed: int = 20261224,
    gpu_memory_utilization: float = 0.72,
    max_model_len: int = 4096,
    evidence_map: dict[str, str] | None = None,
) -> Path:
    """Generate 1 greedy + `n_samples` stochastic trajectories per record using vLLM, recording full cost."""
    from vllm import LLM, SamplingParams

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        enforce_eager=False,
        seed=seed,
    )
    tokenizer = llm.get_tokenizer()

    msg_list = [
        format_solver_messages(
            benchmark, r, evidence=(evidence_map.get(r["id"]) if evidence_map else None)
        )
        for r in records
    ]
    prompts = _render_chat_prompts(tokenizer, msg_list)

    greedy_params = SamplingParams(
        n=1, temperature=0.0, max_tokens=max_tokens, logprobs=1, seed=seed
    )
    sample_params = SamplingParams(
        n=n_samples,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        logprobs=1,
        seed=seed + 100,
    )

    t0 = time.perf_counter()
    greedy_outs = llm.generate(prompts, greedy_params, use_tqdm=True)
    t_greedy_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    sample_outs = llm.generate(prompts, sample_params, use_tqdm=True)
    t_sample_ms = (time.perf_counter() - t1) * 1000.0

    n_rec = max(1, len(records))
    n_valid_g = 0
    n_trunc_g = 0
    g_tok_sum = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec, g_out, s_out in zip(records, greedy_outs, sample_outs):
            opt_keys = rec.get("option_keys")
            p_toks = len(g_out.prompt_token_ids)
            g_comp = g_out.outputs[0]
            greedy_parsed = parse_generated_set(benchmark, g_comp.text, opt_keys)
            g_toks = len(g_comp.token_ids)
            g_tok_sum += g_toks
            if greedy_parsed:
                n_valid_g += 1
            if g_toks >= max_tokens:
                n_trunc_g += 1

            trajs = []
            for comp in s_out.outputs:
                trajs.append(
                    {
                        "text": comp.text,
                        "parsed": parse_generated_set(benchmark, comp.text, opt_keys),
                        "mean_logprob": _mean_seq_logprob(comp),
                        "decode_tokens": len(comp.token_ids),
                    }
                )

            row = {
                "id": rec["id"],
                "cluster_id": rec.get("cluster_id"),
                "prompt_tokens": p_toks,
                "greedy": {
                    "text": g_comp.text,
                    "parsed": greedy_parsed,
                    "mean_logprob": _mean_seq_logprob(g_comp),
                    "decode_tokens": g_toks,
                    "avg_latency_ms": t_greedy_ms / n_rec,
                },
                "trajectories": trajs,
                "avg_sample_batch_latency_ms": t_sample_ms / n_rec,
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    valid_rate = n_valid_g / n_rec
    trunc_rate = n_trunc_g / n_rec
    mean_toks = g_tok_sum / n_rec
    print(
        f"[SANITY SAMPLE] {benchmark}: valid_parse={valid_rate:.1%}, trunc={trunc_rate:.1%}, "
        f"mean_greedy_tok={mean_toks:.1f} (max={max_tokens}) | ex0={repr(greedy_outs[0].outputs[0].text[:80])}",
        flush=True,
    )
    if trunc_rate > 0.20 or valid_rate < 0.70:
        raise RuntimeError(
            f"FAIL-FAST SANITY ABORT on {benchmark}: trunc_rate={trunc_rate:.1%}, valid_rate={valid_rate:.1%}"
        )

    del llm
    return out_jsonl


def run_vllm_active_verify(
    model_path: str,
    benchmark: BenchmarkName,
    records: Sequence[dict[str, Any]],
    initial_answers: dict[str, list[str]],
    out_jsonl: Path,
    max_tokens: int = 384,
    seed: int = 20261224,
    gpu_memory_utilization: float = 0.72,
    max_model_len: int = 4096,
    evidence_map: dict[str, str] | None = None,
) -> Path:
    """Run SEVRA whole-answer active verification rewrite via vLLM, recording full token & latency ledger."""
    from vllm import LLM, SamplingParams

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    llm = LLM(
        model=model_path,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        seed=seed,
    )
    tokenizer = llm.get_tokenizer()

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
    params = SamplingParams(n=1, temperature=0.0, max_tokens=max_tokens, logprobs=1, seed=seed)

    t0 = time.perf_counter()
    outs = llm.generate(prompts, params, use_tqdm=True)
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = total_ms / max(1, len(records))

    n_valid_a = 0
    n_trunc_a = 0
    a_tok_sum = 0
    with out_jsonl.open("w", encoding="utf-8") as f:
        for rec, out in zip(records, outs):
            comp = out.outputs[0]
            parsed = parse_generated_set(benchmark, comp.text, rec.get("option_keys"))
            toks = len(comp.token_ids)
            a_tok_sum += toks
            if parsed:
                n_valid_a += 1
            if toks >= max_tokens:
                n_trunc_a += 1
            row = {
                "id": rec["id"],
                "prompt_tokens": len(out.prompt_token_ids),
                "decode_tokens": toks,
                "avg_latency_ms": avg_ms,
                "text": comp.text,
                "parsed": parsed,
                "mean_logprob": _mean_seq_logprob(comp),
            }
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    n_rec = max(1, len(records))
    print(
        f"[SANITY SEVRA] {benchmark}: valid_parse={n_valid_a/n_rec:.1%}, trunc={n_trunc_a/n_rec:.1%}, "
        f"mean_tok={a_tok_sum/n_rec:.1f} (max={max_tokens})",
        flush=True,
    )
    del llm
    return out_jsonl
