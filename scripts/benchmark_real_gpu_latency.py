"""Measure TRUE single-query GPU wall-clock latency (ZERO analytical approximations, ZERO batch mixing).

Directly resolves the two remaining hardware-latency experimental debts:
  1. Calls `PrefixCachedAtomicVerifier.probe_atoms_with_shared_prefix` AND
     `PrefixCachedAtomicVerifier.probe_atoms_uncached_same_sequence` (`engine.py`) on the
     EXACT queried atom sequences exported in `v5_cases/{tag}_cases.jsonl` (real GPU speedup!).
  2. Measures TRUE single-query (`batch_size=1`) serial latency for:
       - Base K=10 multi-trajectory drafting (`Qwen3-4B`, `Qwen2.5-3B`, `Qwen3-1.7B`)
       - Full-Strong greedy solving (`Qwen3-4B`)
     across all 5 benchmarks (`truthfulqa_mc2`, `cmb_multi`, `multirc`, `mmlu_pro`, `ptm_single`),
     eliminating any batch-amortized vs. serial latency mixing!

Built-in GPU Safety Guard:
  Before loading any model, inspects `nvidia-smi` for the target GPU and aborts cleanly unless
  free VRAM >= `--min-free-gb` (default 18 GB) and GPU utilization <= `--max-gpu-util` (default 10%),
  preventing both OOM collisions with shared jobs and contaminated timing measurements.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structvoi.llm.engine import PrefixCachedAtomicVerifier
from structvoi.llm.hf_sampler import _get_eos_set, _load_hf_model_and_tokenizer, _render_chat_prompts
from structvoi.llm.prompts import format_solver_messages

TASK_TYPE_MAP = {
    "cmb_multi": "closed_zh",
    "multirc": "closed_en",
    "mmlu_pro": "single_en",
    "truthfulqa_mc2": "closed_en",
    "ptm_single": "open_zh",
}

DEFAULT_BENCHMARKS = [
    ("truthfulqa_mc2", "tqa_t2_3b_4b"),
    ("cmb_multi", "cmb_t2_3b_4b_chatml"),
    ("multirc", "mrc_t2_3b_4b_chatml"),
    ("mmlu_pro", "mmlu_pro_t2_3b_4b"),
    ("ptm_single", "ptm_t2_3b_4b_v5"),
]


def check_gpu_idle_guard(gpu_idx: int, min_free_gb: float, max_util_pct: int, force: bool) -> dict[str, Any]:
    cmd = [
        "nvidia-smi",
        f"--id={gpu_idx}",
        "--query-gpu=index,name,memory.used,memory.free,memory.total,utilization.gpu",
        "--format=csv,noheader,nounits",
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    parts = [p.strip() for p in out.split(",")]
    info = {
        "gpu_index": int(parts[0]),
        "gpu_name": parts[1],
        "mem_used_mib": float(parts[2]),
        "mem_free_mib": float(parts[3]),
        "mem_total_mib": float(parts[4]),
        "util_pct": float(parts[5]),
    }
    free_gb = info["mem_free_mib"] / 1024.0
    if not force and (free_gb < min_free_gb or info["util_pct"] > max_util_pct):
        raise SystemExit(
            f"[SAFE ABORT] GPU {gpu_idx} ({info['gpu_name']}) is NOT safely idle for clean latency timing: "
            f"free={free_gb:.1f} GB (<{min_free_gb:.1f} GB required), util={info['util_pct']:.0f}% (>{max_util_pct}% max). "
            f"Wait for an idle GPU or pass --force explicitly."
        )
    return info


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def _serial_generate_single_query(
    model: Any,
    tokenizer: Any,
    prompt_text: str,
    n_samples: int,
    temperature: float,
    max_new_tokens: int,
) -> tuple[float, int]:
    """True batch_size=1 single-query generation (prefill once, then K=n_samples parallel decode or greedy)."""
    import torch

    enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False).to("cuda")
    in_len = int(enc["input_ids"].shape[1])
    eos_ids = list(_get_eos_set(tokenizer, model))
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        if n_samples == 1 and temperature <= 1e-6:
            out = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            gen_toks = int(out.shape[1] - in_len)
        else:
            out = model.generate(
                **enc,
                do_sample=True,
                temperature=temperature,
                top_p=0.95,
                num_return_sequences=n_samples,
                max_new_tokens=max_new_tokens,
                eos_token_id=eos_ids,
                pad_token_id=pad_id,
                use_cache=True,
            )
            gen_toks = int((out[:, in_len:] != pad_id).sum().item())
    torch.cuda.synchronize()
    ms = (time.perf_counter() - t0) * 1000.0
    return ms, gen_toks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--min-free-gb", type=float, default=18.0)
    parser.add_argument("--max-gpu-util", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--n-queries", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--k-base", type=int, default=10)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--verifier-model", default="/mnt/local2/wxy/models/Qwen3-4B-Instruct-2507")
    parser.add_argument("--base-3b-model", default="/mnt/local2/wxy/models/Qwen2.5-3B-Instruct")
    parser.add_argument("--base-17b-model", default="/mnt/local2/wxy/models/Qwen3-1.7B")
    parser.add_argument("--cases-dir", type=Path, default=ROOT / "runs_v5" / "v5_cases")
    parser.add_argument("--out-json", type=Path, default=ROOT / "runs_v5" / "real_gpu_latency_audit.json")
    args = parser.parse_args()

    gpu_info = check_gpu_idle_guard(args.gpu, args.min_free_gb, args.max_gpu_util, args.force)
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)

    import torch

    report: dict[str, Any] = {
        "gpu_info": gpu_info,
        "n_queries_per_benchmark": args.n_queries,
        "warmup_queries": args.warmup,
        "k_base": args.k_base,
        "benchmarks": {},
    }

    # Preload benchmark sealed-test records + real v5 queried atom sequences
    bench_payloads: dict[str, list[dict[str, Any]]] = {}
    for bench, case_tag in DEFAULT_BENCHMARKS:
        recs = _load_jsonl(ROOT / "data" / "processed" / bench / "sealed_test_inputs.jsonl")
        rec_map = {r["id"]: r for r in recs}
        case_file = args.cases_dir / f"{case_tag}_cases.jsonl"
        cases = _load_jsonl(case_file)
        # Prioritize queries where StructVOI actually triggered (>=1 atom queried) for exact same-sequence cache timing,
        # while also keeping representative unselected queries for overall serial generation latency!
        samp_path = ROOT / "runs" / bench / "qwen25_3b_base" / "samples.jsonl"
        samp_map = {r["id"]: r for r in _load_jsonl(samp_path)} if samp_path.exists() else {}
        picked = []
        for c in cases:
            if c["id"] not in rec_map:
                continue
            r = rec_map[c["id"]]
            is_closed = bench != "ptm_single"
            if is_closed:
                akeys = list(r["option_keys"])
                atexts = [r["options"][k] for k in akeys]
                all_opts = "\n".join(f"{k}. {r['options'][k]}" for k in akeys)
                alabels = list(akeys)
            else:
                srow = samp_map.get(c["id"], {})
                cnt: Counter[str] = Counter()
                for tr in srow.get("trajectories", []):
                    for item in tr.get("parsed", []):
                        cnt[item] += 1
                akeys = [a for a, _ in cnt.most_common(25)]
                atexts = list(akeys)
                all_opts = None
                alabels = None
            q_idx = [int(i) for i in c.get("structvoi_hi_atoms_queried", []) if int(i) < len(atexts)]
            picked.append({
                "id": c["id"],
                "record": r,
                "atom_texts": atexts,
                "all_options_text": all_opts,
                "atom_labels": alabels,
                "queried_indices": q_idx,
            })
            if len(picked) >= args.n_queries + args.warmup:
                break
        bench_payloads[bench] = picked

    # Stage 1: Qwen3-4B (Cached vs Uncached Same-Sequence Probing + Serial Full-Strong + Serial 4B Base-10)
    print(f"[STAGE 1] Loading Verifier/Strong model: {args.verifier_model}", flush=True)
    m4, t4, _ = _load_hf_model_and_tokenizer(args.verifier_model, quantize="bf16")
    verifier = PrefixCachedAtomicVerifier(m4, t4, device="cuda")

    for bench, _ in DEFAULT_BENCHMARKS:
        items = bench_payloads[bench]
        task_type = TASK_TYPE_MAP[bench]
        cached_ms_l, uncached_ms_l, anal_unc_ms_l, k_l = [], [], [], []
        strong_serial_ms_l, base4b_serial_ms_l = [], []

        for idx, it in enumerate(items):
            q_idx = it["queried_indices"]
            # Real GPU cached vs real GPU uncached on the EXACT same queried atom subset!
            if q_idx:
                sub_atoms = [it["atom_texts"][i] for i in q_idx]
                sub_labels = [it["atom_labels"][i] for i in q_idx] if it["atom_labels"] else None
                t_c0 = time.perf_counter()
                torch.cuda.synchronize()
                pouts = verifier.probe_atoms_with_shared_prefix(
                    task_type=task_type,
                    question=it["record"]["question"],
                    atoms=sub_atoms,
                    all_options_text=it["all_options_text"],
                    atom_labels=sub_labels,
                    use_chat_template=True,
                )
                torch.cuda.synchronize()
                c_ms = (time.perf_counter() - t_c0) * 1000.0
                pf_ms = float(pouts[0].prefill_ms)
                sf_ms = float(sum(p.suffix_ms for p in pouts))
                anal_ms = 2.0 * len(q_idx) * pf_ms + sf_ms

                unc = verifier.probe_atoms_uncached_same_sequence(
                    task_type=task_type,
                    question=it["record"]["question"],
                    atoms=it["atom_texts"],
                    probe_indices=q_idx,
                    all_options_text=it["all_options_text"],
                    atom_labels=it["atom_labels"],
                    use_chat_template=True,
                )
                u_ms = float(unc["total_uncached_ms"])
            else:
                c_ms, u_ms, anal_ms = 0.0, 0.0, 0.0

            # True serial single-query Full-Strong (greedy) & Base-4B (K=10)
            prompt = _render_chat_prompts(t4, [format_solver_messages(bench, it["record"])])[0]
            st_ms, _ = _serial_generate_single_query(m4, t4, prompt, 1, 0.0, args.max_new_tokens)
            b4_ms, _ = _serial_generate_single_query(m4, t4, prompt, args.k_base, 0.7, args.max_new_tokens)

            if idx >= args.warmup:
                cached_ms_l.append(c_ms)
                uncached_ms_l.append(u_ms)
                anal_unc_ms_l.append(anal_ms)
                k_l.append(len(q_idx))
                strong_serial_ms_l.append(st_ms)
                base4b_serial_ms_l.append(b4_ms)

        trig_c = [c for c, k in zip(cached_ms_l, k_l) if k > 0]
        trig_u = [u for u, k in zip(uncached_ms_l, k_l) if k > 0]
        trig_a = [a for a, k in zip(anal_unc_ms_l, k_l) if k > 0]
        real_spd = (sum(trig_u) / sum(trig_c)) if sum(trig_c) > 0 else 1.0
        anal_spd = (sum(trig_a) / sum(trig_c)) if sum(trig_c) > 0 else 1.0
        report["benchmarks"][bench] = {
            "n_measured": len(k_l),
            "n_triggered": len(trig_c),
            "mean_atoms_all": round(float(np.mean(k_l)), 3),
            "mean_atoms_triggered": round(float(np.mean([k for k in k_l if k > 0])), 3) if trig_c else 0.0,
            "measured_cached_ms_all": round(float(np.mean(cached_ms_l)), 2),
            "measured_uncached_ms_all": round(float(np.mean(uncached_ms_l)), 2),
            "measured_cached_ms_triggered": round(float(np.mean(trig_c)), 2) if trig_c else 0.0,
            "measured_uncached_ms_triggered": round(float(np.mean(trig_u)), 2) if trig_u else 0.0,
            "measured_kv_cache_speedup": round(real_spd, 3),
            "analytical_bound_speedup_same_run": round(anal_spd, 3),
            "serial_full_strong_4b_ms": round(float(np.mean(strong_serial_ms_l)), 2),
            "serial_base_10draft_4b_ms": round(float(np.mean(base4b_serial_ms_l)), 2),
        }
        print(f"  [{bench:15s}] cached={report['benchmarks'][bench]['measured_cached_ms_triggered']:.1f}ms "
              f"uncached={report['benchmarks'][bench]['measured_uncached_ms_triggered']:.1f}ms "
              f"real_speedup={real_spd:.2f}x (anal={anal_spd:.2f}x) "
              f"Strong4B={report['benchmarks'][bench]['serial_full_strong_4b_ms']:.1f}ms", flush=True)

    del verifier, m4, t4
    gc.collect()
    torch.cuda.empty_cache()

    # Stage 2 & 3: Serial single-query Base 10-Draft for Qwen2.5-3B and Qwen3-1.7B
    for tag_key, m_path in [("serial_base_10draft_3b_ms", args.base_3b_model), ("serial_base_10draft_17b_ms", args.base_17b_model)]:
        if not Path(m_path).exists():
            continue
        print(f"[STAGE] Loading Base model for serial K={args.k_base}: {m_path}", flush=True)
        mb, tb, _ = _load_hf_model_and_tokenizer(m_path, quantize="bf16")
        for bench, _ in DEFAULT_BENCHMARKS:
            ms_l = []
            for idx, it in enumerate(bench_payloads[bench]):
                prompt = _render_chat_prompts(tb, [format_solver_messages(bench, it["record"])])[0]
                ms, _ = _serial_generate_single_query(mb, tb, prompt, args.k_base, 0.7, args.max_new_tokens)
                if idx >= args.warmup:
                    ms_l.append(ms)
            report["benchmarks"][bench][tag_key] = round(float(np.mean(ms_l)), 2)
            print(f"  [{bench:15s}] {tag_key}={report['benchmarks'][bench][tag_key]:.1f}ms", flush=True)
        del mb, tb
        gc.collect()
        torch.cuda.empty_cache()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Wrote real GPU single-query latency audit -> {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
