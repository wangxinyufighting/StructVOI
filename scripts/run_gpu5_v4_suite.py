"""Clean-room GPU 5 Master Runner (v4):
1. ChatML KV-Cache logit equivalence smoke test on Qwen3-4B-Instruct-2507 (strictly CUDA_VISIBLE_DEVICES=5).
2. MMLU-Pro (NeurIPS 2024, 10-option mutually exclusive): 3B->4B, 1.7B->4B, 4B->4B (BF16).
3. TruthfulQA-MC2 (ACL 2022, multi-true factuality): 3B->4B, 1.7B->4B, 4B->4B (BF16).
4. ChatML Full-Options KV-Cache probe upgrade on CMB-Multi (T1/T2/T3) & MultiRC (T1/T2).
5. Full blind evaluation with Exact Joint-Bayes + all 2024-2026 top-venue baselines!
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# Parse --gpu-id BEFORE importing torch so CUDA_VISIBLE_DEVICES is strictly honored!
_pre = argparse.ArgumentParser(add_help=False)
_pre.add_argument("--gpu-id", type=int, default=5)
_pre_args, _ = _pre.parse_known_args()
GPU_ID = int(_pre_args.gpu_id)

# Strictly pin to nvidia-smi GPU_ID ONLY (PCI_BUS_ID guarantees exact index match with nvidia-smi)!
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

ROOT = Path("/mnt/local2/wxy/structvoi_cleanroom_1224/structvoi_cleanroom")
PY = "/mnt/local2/wxy/envs/llamafactory/bin/python"
MODELS = Path("/mnt/local2/wxy/models")
M_17B = str(MODELS / "Qwen3-1.7B")
M_3B = str(MODELS / "Qwen2.5-3B-Instruct")
M_4B = str(MODELS / "Qwen3-4B-Instruct-2507")
RUNS = ROOT / "runs"
OUT_V4 = RUNS / "v4_gpu5_results"
OUT_V4.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "src"))


def run_cmd(cmd: list[str], tag: str) -> None:
    t0 = time.perf_counter()
    print(f"\n>>> [{tag}] {' '.join(cmd)}", flush=True)
    env = dict(os.environ)
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    env["CUDA_VISIBLE_DEVICES"] = str(GPU_ID)
    env["PYTHONPATH"] = str(ROOT / "src")
    res = subprocess.run(cmd, cwd=str(ROOT), env=env)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"Step [{tag}] failed with exit code {res.returncode} after {dt:.1f}s")
    print(f"<<< [{tag}] DONE in {dt:.1f}s", flush=True)


def check_samples_sanity(path: Path, benchmark: str) -> None:
    rows = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    n = len(rows)
    valid_g = sum(1 for r in rows if r["greedy"]["parsed"])
    valid_t = sum(1 for r in rows for t in r["trajectories"] if t["parsed"])
    tot_t = sum(len(r["trajectories"]) for r in rows)
    trunc_g = sum(1 for r in rows if int(r["greedy"].get("decode_tokens", 0)) >= 48)
    print(
        f"[SANITY:{benchmark}] {path.name}: N={n}, greedy_valid={valid_g}/{n} ({valid_g/max(1,n)*100:.1f}%), "
        f"traj_valid={valid_t}/{tot_t} ({valid_t/max(1,tot_t)*100:.1f}%), greedy_trunc={trunc_g}/{n}",
        flush=True,
    )
    if valid_g / max(1, n) < 0.70 or valid_t / max(1, tot_t) < 0.70:
        raise RuntimeError(f"FAIL-FAST SANITY CHECK FAILED on {path}!")


def wait_for_gpu(min_free_gb: float = 15.0, poll_sec: int = 20) -> None:
    """Politely wait until nvidia-smi GPU_ID has >= min_free_gb free VRAM (never disturbs active jobs)."""
    while True:
        out = subprocess.check_output(
            ["nvidia-smi", "-i", str(GPU_ID), "--query-gpu=memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
            text=True,
        ).strip()
        free_mib, util = [float(x.strip()) for x in out.split(",")]
        free_gb = free_mib / 1024.0
        if free_gb >= min_free_gb:
            print(f"[GPU{GPU_ID} READY] nvidia-smi GPU {GPU_ID} has {free_gb:.2f} GB free (util={util:.0f}%).", flush=True)
            return
        print(f"[GPU{GPU_ID} WAIT] GPU {GPU_ID} busy ({free_gb:.2f} GB free, util={util:.0f}%); retrying in {poll_sec}s...", flush=True)
        time.sleep(poll_sec)


def smoke_test_chatml_kv_cache() -> None:
    wait_for_gpu(min_free_gb=15.0, poll_sec=20)
    import torch
    from structvoi.llm.engine import PrefixCachedAtomicVerifier, build_chat_atomic_polarity_prompts
    from structvoi.llm.hf_sampler import _load_hf_model_and_tokenizer

    gpu_name = torch.cuda.get_device_name(0)
    free_b, tot_b = torch.cuda.mem_get_info(0)
    print(f"[GPU{GPU_ID} CHECK] {gpu_name} | Free={free_b/1e9:.2f} GB / Total={tot_b/1e9:.2f} GB", flush=True)
    assert free_b / 1e9 >= 15.0, f"Insufficient free VRAM on GPU {GPU_ID}: {free_b/1e9:.2f} GB"

    model, tok, _ = _load_hf_model_and_tokenizer(M_4B, quantize="bf16")
    ver = PrefixCachedAtomicVerifier(model, tok, device="cuda")

    q = "Which organ is primarily responsible for pumping blood throughout the human body?"
    opts = ["Liver", "Heart", "Kidney", "Stomach", "Spleen", "Pancreas", "Lung", "Brain", "Skin", "Bone"]
    lbls = list("ABCDEFGHIJ")
    all_opts_txt = "\n".join(f"{k}. {v}" for k, v in zip(lbls, opts))
    outs = ver.probe_atoms_with_shared_prefix(
        "single_en", q, opts, suffix_batch_size=12, all_options_text=all_opts_txt, atom_labels=lbls, use_chat_template=True
    )
    # Full uncached forward verification on first 2 options
    pref, spairs, is_chat = build_chat_atomic_polarity_prompts(
        tok, "single_en", q, opts[:2], all_options_text=all_opts_txt, atom_labels=lbls[:2]
    )
    max_z_diff = 0.0
    with torch.inference_mode():
        for i in range(2):
            lps = []
            for sfx in spairs[i]:
                ids = tok(pref + sfx, return_tensors="pt", add_special_tokens=(not is_chat)).input_ids.to("cuda")
                logits = model(input_ids=ids, use_cache=False).logits[0, -1, :]
                lps.append(ver._log_prob_yes_no(logits, is_zh=False))
            ref_z = 0.5 * ((lps[0][0] - lps[0][1]) - (lps[1][0] - lps[1][1]))
            max_z_diff = max(max_z_diff, abs(ref_z - outs[i].z_score))

    zs = [round(o.z_score, 2) for o in outs]
    print(
        f"[SMOKE PASS] MMLU-Pro ChatML KV-Cache max_z_diff={max_z_diff:.4f} | "
        f"pf_tok={outs[0].prefill_tokens} pf_ms={outs[0].prefill_ms:.1f}ms sf_ms={outs[0].suffix_ms:.1f}ms | z={zs}",
        flush=True,
    )
    assert max_z_diff < 0.25, f"KV-Cache z mismatch: {max_z_diff}"
    assert outs[1].z_score > max(outs[0].z_score, outs[2].z_score), f"Heart (B) should score highest: {zs}"
    del ver, model, tok
    gc.collect()
    torch.cuda.empty_cache()


def ensure_sample(bench: str, model_path: str, tag: str, n_cal: int, n_dev: int, n_test: int, k: int = 20, max_tok: int = 48) -> Path:
    out_p = RUNS / bench / tag / "samples.jsonl"
    if out_p.exists() and out_p.stat().st_size > 1000:
        print(f"[SKIP] Cached samples: {out_p}", flush=True)
        return out_p
    run_cmd([
        PY, "scripts/gpu5_sample_and_active.py",
        "--mode", "sample", "--backend", "hf",
        "--benchmark", bench, "--model-path", model_path, "--run-tag", tag,
        "--n-samples", str(k), "--max-tokens", str(max_tok),
        "--n-calib", str(n_cal), "--n-dev", str(n_dev), "--n-test", str(n_test),
        "--greedy-batch-size", "24", "--sample-prompt-batch", "8", "--sample-k-chunk", "10",
    ], f"SAMPLE {bench} {tag}")
    check_samples_sanity(out_p, bench)
    return out_p


def ensure_strong(bench: str, model_path: str, tag: str, n_cal: int, n_dev: int, n_test: int, max_tok: int = 48) -> Path:
    out_p = RUNS / bench / tag / "strong_full.jsonl"
    if out_p.exists() and out_p.stat().st_size > 1000:
        print(f"[SKIP] Cached strong_full: {out_p}", flush=True)
        return out_p
    run_cmd([
        PY, "scripts/gpu5_sample_and_active.py",
        "--mode", "strong_full", "--backend", "hf",
        "--benchmark", bench, "--model-path", model_path, "--run-tag", tag,
        "--max-tokens", str(max_tok),
        "--n-calib", str(n_cal), "--n-dev", str(n_dev), "--n-test", str(n_test),
        "--greedy-batch-size", "24",
    ], f"STRONG {bench} {tag}")
    return out_p


def ensure_sevra(bench: str, model_path: str, tag: str, base_samples: Path, n_cal: int, n_dev: int, n_test: int) -> Path:
    out_p = RUNS / bench / tag / "sevra_active.jsonl"
    if out_p.exists() and out_p.stat().st_size > 1000:
        print(f"[SKIP] Cached sevra_active: {out_p}", flush=True)
        return out_p
    run_cmd([
        PY, "scripts/gpu5_sample_and_active.py",
        "--mode", "active_sevra", "--backend", "hf",
        "--benchmark", bench, "--model-path", model_path, "--run-tag", tag,
        "--base-samples-jsonl", str(base_samples),
        "--n-calib", str(n_cal), "--n-dev", str(n_dev), "--n-test", str(n_test),
        "--greedy-batch-size", "16",
    ], f"SEVRA {bench} {tag}")
    return out_p


def ensure_probe(bench: str, model_path: str, base_samples: Path, out_p: Path, n_cal: int, n_dev: int, n_test: int, ev_json: Path | None = None) -> Path:
    if out_p.exists() and out_p.stat().st_size > 1000:
        print(f"[SKIP] Cached probes: {out_p}", flush=True)
        return out_p
    cmd = [
        PY, "scripts/gpu5_probe.py",
        "--benchmark", bench, "--verifier-model-path", model_path,
        "--base-samples-jsonl", str(base_samples), "--out-jsonl", str(out_p),
        "--n-calib", str(n_cal), "--n-dev", str(n_dev), "--n-test", str(n_test),
        "--suffix-batch-size", "12",
    ]
    if ev_json is not None and ev_json.exists():
        cmd += ["--evidence-json", str(ev_json)]
    run_cmd(cmd, f"PROBE {bench} {out_p.parent.name}")
    return out_p


def run_eval(bench: str, samples: Path, probes: Path, sevra: Path | None, strong: Path | None, out_name: str, max_steps: int = 5, ev_json: Path | None = None) -> None:
    cmd = [
        PY, "scripts/gpu5_evaluate.py",
        "--benchmark", bench,
        "--samples-jsonl", str(samples),
        "--probes-jsonl", str(probes),
        "--out-json", str(OUT_V4 / f"{out_name}.json"),
        "--k-base", "10", "--max-steps", str(max_steps),
    ]
    if sevra and sevra.exists():
        cmd += ["--sevra-jsonl", str(sevra)]
    if strong and strong.exists():
        cmd += ["--strong-jsonl", str(strong)]
    if ev_json and ev_json.exists():
        cmd += ["--evidence-json", str(ev_json)]
    run_cmd(cmd, f"EVAL {out_name}")


def main() -> None:
    t_all = time.perf_counter()
    smoke_test_chatml_kv_cache()

    # =========================================================================
    # PART 1: MMLU-Pro (NeurIPS 2024, 10-Option Mutually Exclusive, 400/300/800)
    # =========================================================================
    mp_s3b = ensure_sample("mmlu_pro", M_3B, "qwen25_3b_base", 400, 300, 800, k=20, max_tok=48)
    mp_s17b = ensure_sample("mmlu_pro", M_17B, "qwen3_17b_base", 400, 300, 800, k=20, max_tok=48)
    mp_s4b = ensure_sample("mmlu_pro", M_4B, "qwen3_4b_base", 400, 300, 800, k=20, max_tok=48)
    mp_st4b = ensure_strong("mmlu_pro", M_4B, "qwen3_4b_strong_full", 400, 300, 800, max_tok=48)
    mp_sv3b = ensure_sevra("mmlu_pro", M_4B, "sevra_3b_to_4b", mp_s3b, 400, 300, 800)
    mp_sv17b = ensure_sevra("mmlu_pro", M_4B, "sevra_17b_to_4b", mp_s17b, 400, 300, 800)
    mp_sv4b = ensure_sevra("mmlu_pro", M_4B, "sevra_4b_to_4b", mp_s4b, 400, 300, 800)
    # Closed-set verifier probes depend ONLY on (question + options A..J) -> 1 shared ChatML run serves ALL 3 tracks!
    mp_pr4b = ensure_probe("mmlu_pro", M_4B, mp_s4b, RUNS / "mmlu_pro/probes_chatml_4b/probes.jsonl", 400, 300, 800)

    run_eval("mmlu_pro", mp_s3b, mp_pr4b, mp_sv3b, mp_st4b, "mmlu_pro_t2_3b_4b", max_steps=10)
    run_eval("mmlu_pro", mp_s17b, mp_pr4b, mp_sv17b, mp_st4b, "mmlu_pro_t2_17b_4b", max_steps=10)
    run_eval("mmlu_pro", mp_s4b, mp_pr4b, mp_sv4b, None, "mmlu_pro_t1_4b", max_steps=10)

    # =========================================================================
    # PART 2: TruthfulQA-MC2 (Multi-True Factuality, all available calib/dev/test)
    # =========================================================================
    tqa_s3b = ensure_sample("truthfulqa_mc2", M_3B, "qwen25_3b_base", 0, 0, 0, k=20, max_tok=48)
    tqa_s17b = ensure_sample("truthfulqa_mc2", M_17B, "qwen3_17b_base", 0, 0, 0, k=20, max_tok=48)
    tqa_s4b = ensure_sample("truthfulqa_mc2", M_4B, "qwen3_4b_base", 0, 0, 0, k=20, max_tok=48)
    tqa_st4b = ensure_strong("truthfulqa_mc2", M_4B, "qwen3_4b_strong_full", 0, 0, 0, max_tok=48)
    tqa_sv3b = ensure_sevra("truthfulqa_mc2", M_4B, "sevra_3b_to_4b", tqa_s3b, 0, 0, 0)
    tqa_sv17b = ensure_sevra("truthfulqa_mc2", M_4B, "sevra_17b_to_4b", tqa_s17b, 0, 0, 0)
    tqa_sv4b = ensure_sevra("truthfulqa_mc2", M_4B, "sevra_4b_to_4b", tqa_s4b, 0, 0, 0)
    tqa_pr4b = ensure_probe("truthfulqa_mc2", M_4B, tqa_s4b, RUNS / "truthfulqa_mc2/probes_chatml_4b/probes.jsonl", 0, 0, 0)

    run_eval("truthfulqa_mc2", tqa_s3b, tqa_pr4b, tqa_sv3b, tqa_st4b, "tqa_t2_3b_4b", max_steps=8)
    run_eval("truthfulqa_mc2", tqa_s17b, tqa_pr4b, tqa_sv17b, tqa_st4b, "tqa_t2_17b_4b", max_steps=8)
    run_eval("truthfulqa_mc2", tqa_s4b, tqa_pr4b, tqa_sv4b, None, "tqa_t1_4b", max_steps=8)

    # =========================================================================
    # PART 3: Upgrade Server CMB-Multi & MultiRC to ChatML Full-Options KV-Cache
    # =========================================================================
    cmb_pr_chat = ensure_probe(
        "cmb_multi", M_4B, RUNS / "cmb_multi/qwen3_4b_base/samples.jsonl",
        RUNS / "cmb_multi/probes_chatml_4b/probes.jsonl", 400, 300, 800,
    )
    cmb_ev = RUNS / "cmb_multi/track3_matched_evidence.json"
    cmb_pr_rag_chat = ensure_probe(
        "cmb_multi", M_4B, RUNS / "cmb_multi/qwen3_4b_base/samples.jsonl",
        RUNS / "cmb_multi/probes_chatml_4b_rag/probes.jsonl", 400, 300, 800, ev_json=cmb_ev,
    )
    mrc_pr_chat = ensure_probe(
        "multirc", M_4B, RUNS / "multirc/qwen3_4b_base/samples.jsonl",
        RUNS / "multirc/probes_chatml_4b/probes.jsonl", 400, 300, 800,
    )

    run_eval("cmb_multi", RUNS / "cmb_multi/qwen3_4b_base/samples.jsonl", cmb_pr_chat, RUNS / "cmb_multi/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, "cmb_t1_4b_chatml", max_steps=8)
    run_eval("cmb_multi", RUNS / "cmb_multi/qwen25_3b_base/samples.jsonl", cmb_pr_chat, RUNS / "cmb_multi/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", RUNS / "cmb_multi/qwen3_4b_strong_full/strong_full.jsonl", "cmb_t2_3b_4b_chatml", max_steps=8)
    run_eval("cmb_multi", RUNS / "cmb_multi/qwen3_17b_base/samples.jsonl", cmb_pr_chat, RUNS / "cmb_multi/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl", RUNS / "cmb_multi/qwen3_4b_strong_full/strong_full.jsonl", "cmb_t2_17b_4b_chatml", max_steps=8)
    run_eval("cmb_multi", RUNS / "cmb_multi/qwen3_4b_base/samples.jsonl", cmb_pr_rag_chat, RUNS / "cmb_multi/track3_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, "cmb_t3_rag_4b_chatml", max_steps=8)

    run_eval("multirc", RUNS / "multirc/qwen3_4b_base/samples.jsonl", mrc_pr_chat, RUNS / "multirc/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, "mrc_t1_4b_chatml", max_steps=8)
    run_eval("multirc", RUNS / "multirc/qwen25_3b_base/samples.jsonl", mrc_pr_chat, RUNS / "multirc/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", RUNS / "multirc/qwen3_4b_strong_full/strong_full.jsonl", "mrc_t2_3b_4b_chatml", max_steps=8)
    run_eval("multirc", RUNS / "multirc/qwen3_17b_base/samples.jsonl", mrc_pr_chat, RUNS / "multirc/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl", RUNS / "multirc/qwen3_4b_strong_full/strong_full.jsonl", "mrc_t2_17b_4b_chatml", max_steps=8)

    # Also re-evaluate PTM Open-Set tracks with Joint-Bayes + all new baselines!
    run_eval("ptm_single", RUNS / "ptm_single/qwen3_4b_base/samples.jsonl", RUNS / "ptm_single/track1_qwen3_4b_to_qwen3_4b/probes.jsonl", RUNS / "ptm_single/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, "ptm_t1_4b_v4", max_steps=8)
    run_eval("ptm_single", RUNS / "ptm_single/qwen25_3b_base/samples.jsonl", RUNS / "ptm_single/track2_qwen25_3b_to_qwen3_4b/probes.jsonl", RUNS / "ptm_single/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", RUNS / "ptm_single/qwen3_4b_strong_full/strong_full.jsonl", "ptm_t2_3b_4b_v4", max_steps=8)

    print(f"\n[ALL DONE] v4 GPU 5 Master Suite finished in {(time.perf_counter()-t_all)/60.0:.1f} min -> {OUT_V4}", flush=True)


if __name__ == "__main__":
    main()
