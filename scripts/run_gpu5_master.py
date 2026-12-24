"""Master clean-room GPU 5 experiment runner & consolidated paper-table reporter."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
HF_PY = "/mnt/local2/wxy/envs/llamafactory/bin/python"
VLLM_PY = "/mnt/local2/wxy/envs/vllm024/bin/python"

GPU5_UUID = "GPU-4875de95-9eaf-8f9f-75cc-20dbd3ad7714"

MODELS = {
    "qwen3_4b": "/mnt/local2/wxy/models/Qwen3-4B-Instruct-2507",
    "qwen25_3b": "/mnt/local2/wxy/models/Qwen2.5-3B-Instruct",
    "qwen3_17b": "/mnt/local2/wxy/models/Qwen3-1.7B",
}


def make_gpu5_env() -> dict[str, str]:
    env = os.environ.copy()
    env.update(
        {
            "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
            "CUDA_VISIBLE_DEVICES": GPU5_UUID,
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "VLLM_USE_FLASHINFER_SAMPLER": "0",
            "VLLM_NO_USAGE_STATS": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "PYTHONPATH": str(ROOT / "src"),
        }
    )
    return env


def run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    print(f"\n$ {' '.join(cmd)}", flush=True)
    t0 = time.perf_counter()
    subprocess.run(cmd, env=env, cwd=str(ROOT), check=True)
    print(f"  [OK in {time.perf_counter() - t0:.1f}s]", flush=True)


def run_one_experiment(
    benchmark: str,
    solver_tag: str,
    verifier_tag: str,
    track: str,
    n_calib: int,
    n_dev: int,
    n_test: int,
    k_samples: int = 20,
    max_tokens: int = 96,
    gpu_mem_util: float = 0.65,
    extra_verifier_path: str | None = None,
) -> Path:
    env = make_gpu5_env()
    solver_path = MODELS.get(solver_tag, solver_tag)
    verifier_path = extra_verifier_path or MODELS.get(verifier_tag, verifier_tag)

    run_dir = ROOT / "runs" / benchmark / f"{solver_tag}_base"
    track_dir = ROOT / "runs" / benchmark / f"{track}_{solver_tag}_to_{verifier_tag}"
    run_dir.mkdir(parents=True, exist_ok=True)
    track_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"\n================ [{benchmark} | {track} | {solver_tag} -> {verifier_tag}] ================",
        flush=True,
    )

    ev_json = ROOT / "runs" / benchmark / "track3_matched_evidence.json"
    ev_args: list[str] = []
    if track == "track3":
        if not ev_json.exists():
            run_cmd(
                [HF_PY, "scripts/gpu5_retrieve.py", "--benchmark", benchmark, "--top-k", "3"],
                env,
            )
        ev_args = ["--evidence-json", str(ev_json)]

    # Step 1: Base sampling (K=20 + Greedy)
    samples_jsonl = run_dir / "samples.jsonl"
    if not samples_jsonl.exists():
        run_cmd(
            [
                VLLM_PY, "scripts/gpu5_sample_and_active.py",
                "--mode", "sample",
                "--benchmark", benchmark,
                "--model-path", solver_path,
                "--run-tag", f"{solver_tag}_base",
                "--n-samples", str(k_samples),
                "--max-tokens", str(max_tokens),
                "--n-calib", str(n_calib),
                "--n-dev", str(n_dev),
                "--n-test", str(n_test),
                "--gpu-mem-util", str(gpu_mem_util),
            ],
            env,
        )

    # Step 2: SEVRA whole-answer active verification (with matched evidence in Track 3!)
    sevra_jsonl = track_dir / "sevra_active.jsonl"
    if not sevra_jsonl.exists():
        run_cmd(
            [
                VLLM_PY, "scripts/gpu5_sample_and_active.py",
                "--mode", "active_sevra",
                "--benchmark", benchmark,
                "--model-path", solver_path,
                "--run-tag", f"{track}_{solver_tag}_to_{verifier_tag}",
                "--base-samples-jsonl", str(samples_jsonl),
                "--n-calib", str(n_calib),
                "--n-dev", str(n_dev),
                "--n-test", str(n_test),
                "--gpu-mem-util", str(gpu_mem_util),
                *ev_args,
            ],
            env,
        )

    # Step 3: Full-Strong-Solver baseline (for Track 2)
    strong_jsonl: Path | None = None
    if track == "track2":
        strong_dir = ROOT / "runs" / benchmark / f"{verifier_tag}_strong_full"
        strong_jsonl = strong_dir / "strong_full.jsonl"
        if not strong_jsonl.exists():
            run_cmd(
                [
                    VLLM_PY, "scripts/gpu5_sample_and_active.py",
                    "--mode", "strong_full",
                    "--benchmark", benchmark,
                    "--model-path", verifier_path,
                    "--run-tag", f"{verifier_tag}_strong_full",
                    "--max-tokens", str(max_tokens),
                    "--n-calib", str(n_calib),
                    "--n-dev", str(n_dev),
                    "--n-test", str(n_test),
                    "--gpu-mem-util", str(gpu_mem_util),
                ],
                env,
            )

    # Step 4: True KV-Cache Prefix-Sharing Bidirectional Polarity Atomic Probing
    probes_jsonl = track_dir / "probes.jsonl"
    if not probes_jsonl.exists():
        extra_flags = ["--include-retrieved-atoms"] if (track == "track3" and benchmark == "ptm_single") else []
        run_cmd(
            [
                HF_PY, "scripts/gpu5_probe.py",
                "--benchmark", benchmark,
                "--verifier-model-path", verifier_path,
                "--base-samples-jsonl", str(samples_jsonl),
                "--out-jsonl", str(probes_jsonl),
                "--n-calib", str(n_calib),
                "--n-dev", str(n_dev),
                "--n-test", str(n_test),
                *ev_args,
                *extra_flags,
            ],
            env,
        )

    # Step 5: Clean-Room Calibration + Sealed Blind Evaluation
    out_json = track_dir / "sealed_eval_report.json"
    eval_cmd = [
        HF_PY, "scripts/gpu5_evaluate.py",
        "--benchmark", benchmark,
        "--samples-jsonl", str(samples_jsonl),
        "--probes-jsonl", str(probes_jsonl),
        "--sevra-jsonl", str(sevra_jsonl),
        "--out-json", str(out_json),
        "--k-base", "10",
        "--max-steps", "3",
    ]
    if strong_jsonl is not None and strong_jsonl.exists():
        eval_cmd.extend(["--strong-jsonl", str(strong_jsonl)])
    run_cmd(eval_cmd, env)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=["cmb_all", "multirc_all", "ptm_all", "qampari_all", "full_matrix"], required=True)
    parser.add_argument("--k-samples", type=int, default=20)
    args = parser.parse_args()

    jobs: list[tuple[str, str, str, str, int, int, int]] = []
    if args.suite in ("cmb_all", "full_matrix"):
        jobs += [
            ("cmb_multi", "qwen3_4b", "qwen3_4b", "track1", 400, 300, 800),
            ("cmb_multi", "qwen25_3b", "qwen3_4b", "track2", 400, 300, 800),
            ("cmb_multi", "qwen3_17b", "qwen3_4b", "track2", 400, 300, 800),
            ("cmb_multi", "qwen3_4b", "qwen3_4b", "track3", 400, 300, 800),
        ]
    if args.suite in ("multirc_all", "full_matrix"):
        jobs += [
            ("multirc", "qwen3_4b", "qwen3_4b", "track1", 400, 300, 800),
            ("multirc", "qwen25_3b", "qwen3_4b", "track2", 400, 300, 800),
            ("multirc", "qwen3_17b", "qwen3_4b", "track2", 400, 300, 800),
        ]
    if args.suite in ("ptm_all", "full_matrix"):
        jobs += [
            ("ptm_single", "qwen3_4b", "qwen3_4b", "track1", 400, 300, 800),
            ("ptm_single", "qwen25_3b", "qwen3_4b", "track2", 400, 300, 800),
            ("ptm_single", "qwen3_4b", "qwen3_4b", "track3", 400, 300, 800),
        ]
    if args.suite in ("qampari_all", "full_matrix"):
        jobs += [
            ("qampari", "qwen3_4b", "qwen3_4b", "track1", 350, 250, 600),
            ("qampari", "qwen25_3b", "qwen3_4b", "track2", 350, 250, 600),
        ]

    reports: list[dict[str, Any]] = []
    for bench, s_tag, v_tag, track, n_c, n_d, n_t in jobs:
        out_p = run_one_experiment(bench, s_tag, v_tag, track, n_c, n_d, n_t, k_samples=args.k_samples)
        rep = json.loads(out_p.read_text(encoding="utf-8"))
        reports.append({"job": f"{bench}/{track}/{s_tag}->{v_tag}", "report_path": str(out_p), "summary": rep})

    agg_path = ROOT / "runs" / f"consolidated_{args.suite}.json"
    agg_path.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[ALL DONE] Saved consolidated report -> {agg_path}", flush=True)


if __name__ == "__main__":
    main()
