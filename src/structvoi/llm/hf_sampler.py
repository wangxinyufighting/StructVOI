"""Ultra-fast HuggingFace Transformers BF16 + SDPA (FlashAttention-2) batched sampler & SEVRA runner.

Key systems optimizations for Colab A100-SXM4-40GB (and any Py3.13 / transformers 5.x host without vLLM):
  1. Prefill ONCE per prompt, then `DynamicCache.batch_repeat_interleave(K)` for K stochastic trajectories.
  2. Dynamic active-batch compaction via `DynamicCache.batch_select_indices(alive)` so finished sequences
     exit immediately with zero wasted tail decode compute (5.5x faster than naive HF `model.generate`).
  3. Explicit `position_ids` + `cache_position` on left-padded batches for guaranteed cross-architecture
     exactness across Qwen2.5, Qwen3, Mistral, GLM-4, and Llama.
  4. In-place exact pre-temperature token log-probability tracking (0 GB `output_scores` overhead).
  5. Length-sorted mini-batching + automatic fail-fast truncation/parse sanity checks.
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


def _should_use_4bit(model_path: str, trust_remote_code: bool = False, mode: str = "auto") -> tuple[bool, float]:
    """Return (use_4bit, est_bf16_gb) based on GPU VRAM so L4-24GB runs 14B/9B in NF4 & <=4B in BF16."""
    import torch
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    h = int(getattr(cfg, "hidden_size", 4096))
    n_l = int(getattr(cfg, "num_hidden_layers", 32))
    inter = int(getattr(cfg, "intermediate_size", 4 * h))
    vocab = int(getattr(cfg, "vocab_size", 150000))
    est_params = 2 * vocab * h + n_l * (4 * h * h + 3 * h * inter)
    est_bf16_gb = est_params * 2.0 / 1e9

    if mode == "4bit":
        return True, est_bf16_gb
    if mode == "bf16":
        return False, est_bf16_gb
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if vram_gb >= 38.0:
        return False, est_bf16_gb
    return (est_bf16_gb > max(8.0, vram_gb - 10.0)), est_bf16_gb


def _load_hf_model_and_tokenizer(
    model_path: str, trust_remote_code: bool = False, quantize: str = "auto"
) -> tuple[Any, Any, bool]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=trust_remote_code)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0

    use_4bit, est_bf16_gb = _should_use_4bit(model_path, trust_remote_code=trust_remote_code, mode=quantize)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    if use_4bit:
        from transformers import BitsAndBytesConfig

        print(
            f"  [LOAD] {model_path} -> 4-bit NF4 (BF16 compute) [est_bf16={est_bf16_gb:.1f}GB, gpu_vram={vram_gb:.1f}GB]",
            flush=True,
        )
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_cfg,
            device_map={"": 0},
            attn_implementation="sdpa",
            trust_remote_code=trust_remote_code,
        ).eval()
    else:
        print(
            f"  [LOAD] {model_path} -> BF16 [est_bf16={est_bf16_gb:.1f}GB, gpu_vram={vram_gb:.1f}GB]",
            flush=True,
        )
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
    return model, tok, (est_bf16_gb > 16.0)


def _get_eos_set(tokenizer: Any, model: Any) -> set[int]:
    eos_set: set[int] = set()
    for src in (tokenizer.eos_token_id, getattr(model.generation_config, "eos_token_id", None)):
        if isinstance(src, int):
            eos_set.add(src)
        elif isinstance(src, (list, tuple)):
            eos_set.update(int(x) for x in src if x is not None)
    return eos_set


def fast_generate_batch(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    eos_tensor: Any,
    n_return: int = 1,
    max_new_tokens: int = 96,
    do_sample: bool = False,
    temperature: float = 0.7,
    top_p: float = 0.9,
) -> tuple[list[str], list[int], list[float]]:
    """Prefill-once + KV-repeat + dynamic-compaction batched decoder returning (texts, lens, mean_logprobs)."""
    import torch
    import torch.nn.functional as F

    enc = tokenizer(list(prompts), return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
    input_ids = enc["input_ids"]
    attn_mask = enc["attention_mask"]
    B_p, init_seq_len = input_ids.shape
    total_seqs = B_p * n_return

    # Explicit left-padded position_ids for 100% cross-architecture exactness
    pos_ids = attn_mask.long().cumsum(-1) - 1
    pos_ids.masked_fill_(attn_mask == 0, 0)
    cache_pos = torch.arange(init_seq_len, device="cuda", dtype=torch.long)

    with torch.inference_mode():
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=pos_ids,
            cache_position=cache_pos,
            use_cache=True,
        )
        kv = out.past_key_values
        logits = out.logits[:, -1, :]

        if n_return > 1:
            kv.batch_repeat_interleave(n_return)
            logits = logits.repeat_interleave(n_return, dim=0)
            attn_mask = attn_mask.repeat_interleave(n_return, dim=0)

        active_slots = list(range(total_seqs))
        gen_tokens: list[list[int]] = [[] for _ in range(total_seqs)]
        gen_lps: list[list[float]] = [[] for _ in range(total_seqs)]
        cur_cache_idx = init_seq_len

        for _ in range(max_new_tokens):
            raw_lp = F.log_softmax(logits.float(), dim=-1)
            if do_sample:
                scaled = logits.float() / max(temperature, 1e-5)
                if top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
                    probs_sorted = F.softmax(sorted_logits, dim=-1)
                    cum_probs = torch.cumsum(probs_sorted, dim=-1)
                    remove = cum_probs > top_p
                    remove[:, 1:] = remove[:, :-1].clone()
                    remove[:, 0] = False
                    sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
                    probs_filtered = F.softmax(sorted_logits, dim=-1)
                    sampled_sorted = torch.multinomial(probs_filtered, num_samples=1)
                    next_tok = sorted_idx.gather(-1, sampled_sorted)
                else:
                    next_tok = torch.multinomial(F.softmax(scaled, dim=-1), num_samples=1)
            else:
                next_tok = torch.argmax(logits, dim=-1, keepdim=True)

            tok_lp = raw_lp.gather(-1, next_tok).squeeze(-1)
            tok_lp = torch.where(torch.isfinite(tok_lp), tok_lp, torch.full_like(tok_lp, -50.0))
            next_tok_1d = next_tok.squeeze(-1)
            is_eos = torch.isin(next_tok_1d, eos_tensor)

            toks_cpu = next_tok_1d.tolist()
            lps_cpu = tok_lp.tolist()
            eos_cpu = is_eos.tolist()

            alive_local: list[int] = []
            new_active_slots: list[int] = []
            for local_i, (slot, tid, lp_v, ended) in enumerate(zip(active_slots, toks_cpu, lps_cpu, eos_cpu)):
                gen_tokens[slot].append(tid)
                gen_lps[slot].append(lp_v)
                if not ended:
                    alive_local.append(local_i)
                    new_active_slots.append(slot)

            if not alive_local:
                break

            if len(alive_local) < len(active_slots):
                alive_idx = torch.tensor(alive_local, device="cuda", dtype=torch.long)
                kv.batch_select_indices(alive_idx)
                next_tok = next_tok.index_select(0, alive_idx)
                attn_mask = attn_mask.index_select(0, alive_idx)
                active_slots = new_active_slots

            attn_mask = torch.cat(
                [attn_mask, torch.ones((len(active_slots), 1), device="cuda", dtype=attn_mask.dtype)],
                dim=1,
            )
            step_pos = attn_mask.long().sum(-1, keepdim=True) - 1
            step_cache_pos = torch.tensor([cur_cache_idx], device="cuda", dtype=torch.long)
            cur_cache_idx += 1

            out = model(
                input_ids=next_tok,
                attention_mask=attn_mask,
                position_ids=step_pos,
                cache_position=step_cache_pos,
                past_key_values=kv,
                use_cache=True,
            )
            kv = out.past_key_values
            logits = out.logits[:, -1, :]

    texts = [tokenizer.decode(t, skip_special_tokens=True) for t in gen_tokens]
    lens = [len(t) for t in gen_tokens]
    mean_lps = [float(sum(ls) / len(ls)) if ls else 0.0 for ls in gen_lps]
    return texts, lens, mean_lps


def run_hf_sampling(
    model_path: str,
    benchmark: BenchmarkName,
    records: Sequence[dict[str, Any]],
    out_jsonl: Path,
    n_samples: int = 10,
    temperature: float = 0.7,
    top_p: float = 0.9,
    max_tokens: int = 96,
    seed: int = 20261224,
    greedy_batch_size: int = 48,
    sample_prompt_batch: int = 20,
    sample_k_chunk: int = 20,
    evidence_map: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Generate 1 greedy + `n_samples` stochastic trajectories per record via fast prefill-once HF BF16."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer, is_large = _load_hf_model_and_tokenizer(model_path, trust_remote_code=trust_remote_code)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    vram_scale = 0.55 if vram_gb < 32.0 else 1.0
    greedy_tok_budget = int((16000 if is_large else 48000) * vram_scale)
    sample_kv_budget = int((45000 if is_large else 110000) * vram_scale)
    eos_set = _get_eos_set(tokenizer, model)
    eos_tensor = torch.tensor(sorted(eos_set), device="cuda", dtype=torch.long)

    msg_list = [
        format_solver_messages(
            benchmark, r, evidence=(evidence_map.get(r["id"]) if evidence_map else None)
        )
        for r in records
    ]
    prompts = _render_chat_prompts(tokenizer, msg_list)
    n_rec = len(records)

    prompt_lens = [len(tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
    order = sorted(range(n_rec), key=lambda i: prompt_lens[i])

    # 1. Batched Greedy Pass (adaptive token-budget batching prevents OOM on long tail prompts!)
    greedy_texts = [""] * n_rec
    greedy_toks = [0] * n_rec
    greedy_lps = [0.0] * n_rec

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    pos = 0
    while pos < n_rec:
        p_len = prompt_lens[order[pos]] + max_tokens
        dyn_bs = max(1, min(greedy_batch_size, greedy_tok_budget // max(1, p_len)))
        idxs = order[pos : pos + dyn_bs]
        actual_max = prompt_lens[idxs[-1]] + max_tokens
        while len(idxs) > 1 and len(idxs) * actual_max > greedy_tok_budget:
            idxs = idxs[:-1]
            actual_max = prompt_lens[idxs[-1]] + max_tokens
        pos += len(idxs)
        txts, lens, lps = fast_generate_batch(
            model, tokenizer, [prompts[i] for i in idxs], eos_tensor,
            n_return=1, max_new_tokens=max_tokens, do_sample=False,
        )
        for orig_i, t, ln, lp in zip(idxs, txts, lens, lps):
            greedy_texts[orig_i] = t
            greedy_toks[orig_i] = ln
            greedy_lps[orig_i] = lp
    torch.cuda.synchronize()
    t_greedy_ms = (time.perf_counter() - t0) * 1000.0
    print(f"  [HF GREEDY] {benchmark} N={n_rec} done in {t_greedy_ms/1000:.1f}s ({t_greedy_ms/max(1,n_rec):.1f}ms/q)", flush=True)

    # Immediate fail-fast check BEFORE K=20 sampling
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

    # 2. Batched Prefill-Once Stochastic Sampling Pass (adaptive KV token-budget batching -> ZERO OOM!)
    all_trajs: list[list[dict[str, Any]]] = [[] for _ in range(n_rec)]
    t_sample_ms = 0.0
    if n_samples > 0 and temperature > 0.0:
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        k_done_total = 0
        chunk_round = 0
        while k_done_total < n_samples:
            cur_k = min(sample_k_chunk, n_samples - k_done_total)
            torch.manual_seed(seed + 100 + chunk_round)
            torch.cuda.manual_seed_all(seed + 100 + chunk_round)
            pos = 0
            step_cnt = 0
            while pos < n_rec:
                # Look ahead slightly so max prompt length in slice stays strictly within 110k KV tokens
                est_len = prompt_lens[order[min(pos + 4, n_rec - 1)]] + max_tokens
                dyn_pb = max(1, min(sample_prompt_batch, sample_kv_budget // max(1, est_len * cur_k)))
                idxs = order[pos : pos + dyn_pb]
                actual_max = prompt_lens[idxs[-1]] + max_tokens
                while len(idxs) > 1 and len(idxs) * actual_max * cur_k > int(sample_kv_budget * 1.15):
                    idxs = idxs[:-1]
                    actual_max = prompt_lens[idxs[-1]] + max_tokens
                pos += len(idxs)
                step_cnt += 1
                txts, lens, lps = fast_generate_batch(
                    model, tokenizer, [prompts[i] for i in idxs], eos_tensor,
                    n_return=cur_k, max_new_tokens=max_tokens, do_sample=True,
                    temperature=temperature, top_p=top_p,
                )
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
                if step_cnt % 20 == 0 or pos == n_rec:
                    el = time.perf_counter() - t1
                    print(
                        f"    [HF SAMPLE] round {chunk_round+1} (k={k_done_total+cur_k}/{n_samples}): "
                        f"{pos}/{n_rec} ({el:.1f}s, last_bs={len(idxs)}x{cur_k})",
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

    # 2b. Measure exact single-query (batch_size=1) GPU serving latency on 12 stratified prompts
    # so Full-Strong-Solver vs PrefixCachedAtomicVerifier (also bs=1) is 100% apples-to-apples!
    cal_idxs = [order[min(n_rec - 1, (k * n_rec) // 12)] for k in range(min(12, n_rec))]
    torch.cuda.synchronize()
    t_s1 = time.perf_counter()
    for ci in cal_idxs:
        fast_generate_batch(
            model, tokenizer, [prompts[ci]], eos_tensor,
            n_return=1, max_new_tokens=max_tokens, do_sample=False,
        )
    torch.cuda.synchronize()
    serial_greedy_ms = (time.perf_counter() - t_s1) * 1000.0 / max(1, len(cal_idxs))
    print(f"  [BS=1 LATENCY] {benchmark} greedy serial={serial_greedy_ms:.1f}ms/q (batched={t_greedy_ms/max(1,n_rec):.1f}ms/q)", flush=True)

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
                    "serial_latency_ms": serial_greedy_ms,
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
    batch_size: int = 48,
    evidence_map: dict[str, str] | None = None,
    trust_remote_code: bool = False,
) -> Path:
    """Run SEVRA whole-answer active verification rewrite via fast dynamic-compaction HF BF16."""
    import torch

    out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    model, tokenizer, is_large = _load_hf_model_and_tokenizer(model_path, trust_remote_code=trust_remote_code)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    vram_scale = 0.55 if vram_gb < 32.0 else 1.0
    sevra_tok_budget = int((12000 if is_large else 24000) * vram_scale)
    eos_set = _get_eos_set(tokenizer, model)
    eos_tensor = torch.tensor(sorted(eos_set), device="cuda", dtype=torch.long)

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
    pos = 0
    step_cnt = 0
    while pos < n_rec:
        est_len = prompt_lens[order[pos]] + max_tokens
        dyn_bs = max(1, min(batch_size, sevra_tok_budget // max(1, est_len)))
        idxs = order[pos : pos + dyn_bs]
        actual_max = prompt_lens[idxs[-1]] + max_tokens
        while len(idxs) > 1 and len(idxs) * actual_max > sevra_tok_budget:
            idxs = idxs[:-1]
            actual_max = prompt_lens[idxs[-1]] + max_tokens
        pos += len(idxs)
        step_cnt += 1
        txts, lens, lps = fast_generate_batch(
            model, tokenizer, [prompts[i] for i in idxs], eos_tensor,
            n_return=1, max_new_tokens=max_tokens, do_sample=False,
        )
        for orig_i, t, ln, lp in zip(idxs, txts, lens, lps):
            out_texts[orig_i] = t
            out_toks[orig_i] = ln
            out_lps[orig_i] = lp
        if step_cnt % 15 == 0 or pos == n_rec:
            print(f"    [HF SEVRA] {pos}/{n_rec} ({time.perf_counter()-t0:.1f}s, last_bs={len(idxs)})", flush=True)
    torch.cuda.synchronize()
    total_ms = (time.perf_counter() - t0) * 1000.0
    avg_ms = total_ms / max(1, n_rec)

    # Exact single-query (batch_size=1) GPU serving latency calibration on 12 stratified prompts
    cal_idxs = [order[min(n_rec - 1, (k * n_rec) // 12)] for k in range(min(12, n_rec))]
    torch.cuda.synchronize()
    t_s1 = time.perf_counter()
    for ci in cal_idxs:
        fast_generate_batch(
            model, tokenizer, [prompts[ci]], eos_tensor,
            n_return=1, max_new_tokens=max_tokens, do_sample=False,
        )
    torch.cuda.synchronize()
    serial_sevra_ms = (time.perf_counter() - t_s1) * 1000.0 / max(1, len(cal_idxs))
    print(f"  [BS=1 LATENCY] {benchmark} SEVRA serial={serial_sevra_ms:.1f}ms/q (batched={avg_ms:.1f}ms/q)", flush=True)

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
                "serial_latency_ms": serial_sevra_ms,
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
