"""Run vLLM 0.24 multi-trajectory sampling (K=20 + greedy) & SEVRA/Strong whole-answer baselines on GPU 5."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structvoi.baselines.methods import cw_set_mbr, sc_majority_vote
from structvoi.llm.hf_sampler import run_hf_active_verify, run_hf_sampling
from structvoi.llm.vllm_sampler import run_vllm_active_verify, run_vllm_sampling


def _resolve_backend(req: str) -> str:
    if req != "auto":
        return req
    try:
        import vllm  # noqa: F401
        return "vllm"
    except Exception:
        return "hf"


def load_split_records(
    benchmark: str, n_calib: int, n_dev: int, n_test: int, test_offset: int = 0
) -> list[dict[str, Any]]:
    pdir = ROOT / "data" / "processed" / benchmark
    limits = [
        ("calib_train", pdir / "calib_train.jsonl", 0, n_calib),
        ("dev", pdir / "dev.jsonl", 0, n_dev),
        ("sealed_test", pdir / "sealed_test_inputs.jsonl", test_offset, n_test),
    ]
    all_recs: list[dict[str, Any]] = []
    for sp, path, off, lim in limits:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if off > 0:
            rows = rows[off:]
        if lim > 0:
            rows = rows[:lim]
        for r in rows:
            r = dict(r)
            r["_split"] = sp
            all_recs.append(r)
    return all_recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["sample", "active_sevra", "strong_full"], required=True)
    parser.add_argument(
        "--benchmark",
        choices=["cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2", "ptm_single", "ptm_multi", "qampari"],
        required=True,
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--run-tag", required=True)
    parser.add_argument("--n-samples", type=int, default=10)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--n-calib", type=int, default=400)
    parser.add_argument("--n-dev", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=800)
    parser.add_argument("--test-offset", type=int, default=0)
    parser.add_argument("--gpu-mem-util", type=float, default=0.72)
    parser.add_argument("--backend", choices=["auto", "vllm", "hf"], default="auto")
    parser.add_argument("--greedy-batch-size", type=int, default=48)
    parser.add_argument("--sample-prompt-batch", type=int, default=20)
    parser.add_argument("--sample-k-chunk", type=int, default=20)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--base-samples-jsonl", type=Path, default=None)
    parser.add_argument("--evidence-json", type=Path, default=None)
    args = parser.parse_args()
    backend = _resolve_backend(args.backend)

    recs = load_split_records(args.benchmark, args.n_calib, args.n_dev, args.n_test, test_offset=args.test_offset)
    ev_map: dict[str, str] | None = None
    if args.evidence_json and args.evidence_json.exists():
        raw_ev = json.loads(args.evidence_json.read_text(encoding="utf-8"))
        ev_map = {qid: v["evidence_text"] for qid, v in raw_ev.items()}

    out_dir = ROOT / "runs" / args.benchmark / args.run_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.mode == "sample":
        out_path = out_dir / "samples.jsonl"
        print(f"[SAMPLE:{backend}] bench={args.benchmark} model={args.model_path} N={len(recs)} K={args.n_samples}", flush=True)
        if backend == "vllm":
            run_vllm_sampling(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                out_jsonl=out_path,
                n_samples=args.n_samples,
                max_tokens=args.max_tokens,
                gpu_memory_utilization=args.gpu_mem_util,
                evidence_map=ev_map,
            )
        else:
            run_hf_sampling(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                out_jsonl=out_path,
                n_samples=args.n_samples,
                max_tokens=args.max_tokens,
                greedy_batch_size=args.greedy_batch_size,
                sample_prompt_batch=args.sample_prompt_batch,
                sample_k_chunk=args.sample_k_chunk,
                evidence_map=ev_map,
                trust_remote_code=args.trust_remote_code,
            )
        print(f"[OK] Wrote {out_path}", flush=True)

    elif args.mode == "strong_full":
        out_path = out_dir / "strong_full.jsonl"
        print(f"[STRONG_FULL:{backend}] bench={args.benchmark} model={args.model_path} N={len(recs)}", flush=True)
        if backend == "vllm":
            run_vllm_sampling(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                out_jsonl=out_path,
                n_samples=1,
                temperature=0.0,
                max_tokens=args.max_tokens,
                gpu_memory_utilization=args.gpu_mem_util,
                evidence_map=ev_map,
            )
        else:
            run_hf_sampling(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                out_jsonl=out_path,
                n_samples=1,
                temperature=0.0,
                max_tokens=args.max_tokens,
                greedy_batch_size=args.greedy_batch_size,
                evidence_map=ev_map,
                trust_remote_code=args.trust_remote_code,
            )
        print(f"[OK] Wrote {out_path}", flush=True)

    elif args.mode == "active_sevra":
        assert args.base_samples_jsonl and args.base_samples_jsonl.exists(), "Need --base-samples-jsonl"
        base_rows = [json.loads(line) for line in args.base_samples_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
        init_ans: dict[str, list[str]] = {}
        is_closed = args.benchmark in ("cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2")
        for row in base_rows:
            trajs = [frozenset(t["parsed"]) for t in row["trajectories"] if t["parsed"]]
            if not trajs:
                init_ans[row["id"]] = row["greedy"]["parsed"]
            elif is_closed:
                init_ans[row["id"]] = sorted(sc_majority_vote(trajs))
            else:
                init_ans[row["id"]] = sorted(cw_set_mbr(trajs))

        out_path = out_dir / "sevra_active.jsonl"
        print(f"[SEVRA_ACTIVE:{backend}] bench={args.benchmark} model={args.model_path} N={len(recs)}", flush=True)
        if backend == "vllm":
            run_vllm_active_verify(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                initial_answers=init_ans,
                out_jsonl=out_path,
                max_tokens=512,
                gpu_memory_utilization=args.gpu_mem_util,
                evidence_map=ev_map,
            )
        else:
            run_hf_active_verify(
                model_path=args.model_path,
                benchmark=args.benchmark,
                records=recs,
                initial_answers=init_ans,
                out_jsonl=out_path,
                max_tokens=384,
                batch_size=args.greedy_batch_size,
                evidence_map=ev_map,
                trust_remote_code=args.trust_remote_code,
            )
        print(f"[OK] Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
