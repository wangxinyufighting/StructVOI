"""Parallel CPU re-evaluation of all 15 cached GPU-server tracks under StructVOI v5.

Runs:
  1. Primary StructVOI v5 (exact prior offset, martingale LR alignment, OOF sequential
     cross-probe debiasing, exact 2-step closed-set lookahead, risk-aware decoder,
     Strong-SC@K / Strong-CISC@K baselines, true 2-draft oracle & Full-Strong paired CIs,
     full E2E latency + same-sequence uncached ablation, per-example cases export).
  2. Controlled v5 Component Ablation Suite across all 15 tracks:
     - v5_noseq:  exact_2step + risk-aware decoder WITHOUT sequential tempering/debiasing
     - v5_1step:  discounted_1step + sequential tempering + risk-aware decoder
  3. Real-Data Controlled Within-Task Support-Coverage Sweep on REAL PTM-Single sealed-test
     probes (fixing task, solver, verifier, Set-F1, and budget T=8 while varying available
     gold herb coverage in {25%, 50%, 75%, 100%} of candidate support!).
"""

from __future__ import annotations

import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

# (tag, benchmark, samples, probes, sevra, strong, strong_samples, max_steps, evidence)
TRACKS: list[tuple[str, str, str, str, str | None, str | None, str | None, int, str | None]] = [
    # TruthfulQA-MC2 (3 tracks)
    (
        "tqa_t2_3b_4b", "truthfulqa_mc2",
        "runs/truthfulqa_mc2/qwen25_3b_base/samples.jsonl",
        "runs/truthfulqa_mc2/probes_chatml_4b/probes.jsonl",
        "runs/truthfulqa_mc2/sevra_3b_to_4b/sevra_active.jsonl",
        "runs/truthfulqa_mc2/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/truthfulqa_mc2/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    (
        "tqa_t2_17b_4b", "truthfulqa_mc2",
        "runs/truthfulqa_mc2/qwen3_17b_base/samples.jsonl",
        "runs/truthfulqa_mc2/probes_chatml_4b/probes.jsonl",
        "runs/truthfulqa_mc2/sevra_17b_to_4b/sevra_active.jsonl",
        "runs/truthfulqa_mc2/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/truthfulqa_mc2/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    (
        "tqa_t1_4b", "truthfulqa_mc2",
        "runs/truthfulqa_mc2/qwen3_4b_base/samples.jsonl",
        "runs/truthfulqa_mc2/probes_chatml_4b/probes.jsonl",
        "runs/truthfulqa_mc2/sevra_4b_to_4b/sevra_active.jsonl",
        None, None, 8, None,
    ),
    # MMLU-Pro (3 tracks)
    (
        "mmlu_pro_t2_3b_4b", "mmlu_pro",
        "runs/mmlu_pro/qwen25_3b_base/samples.jsonl",
        "runs/mmlu_pro/probes_chatml_4b/probes.jsonl",
        "runs/mmlu_pro/sevra_3b_to_4b/sevra_active.jsonl",
        "runs/mmlu_pro/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/mmlu_pro/qwen3_4b_base/samples.jsonl",
        10, None,
    ),
    (
        "mmlu_pro_t2_17b_4b", "mmlu_pro",
        "runs/mmlu_pro/qwen3_17b_base/samples.jsonl",
        "runs/mmlu_pro/probes_chatml_4b/probes.jsonl",
        "runs/mmlu_pro/sevra_17b_to_4b/sevra_active.jsonl",
        "runs/mmlu_pro/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/mmlu_pro/qwen3_4b_base/samples.jsonl",
        10, None,
    ),
    (
        "mmlu_pro_t1_4b", "mmlu_pro",
        "runs/mmlu_pro/qwen3_4b_base/samples.jsonl",
        "runs/mmlu_pro/probes_chatml_4b/probes.jsonl",
        "runs/mmlu_pro/sevra_4b_to_4b/sevra_active.jsonl",
        None, None, 10, None,
    ),
    # CMB-Multi ChatML (4 tracks: T1, T2 3B->4B, T2 1.7B->4B, T3 RAG)
    (
        "cmb_t1_4b_chatml", "cmb_multi",
        "runs/cmb_multi/qwen3_4b_base/samples.jsonl",
        "runs/cmb_multi/probes_chatml_4b/probes.jsonl",
        "runs/cmb_multi/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl",
        None, None, 8, None,
    ),
    (
        "cmb_t2_3b_4b_chatml", "cmb_multi",
        "runs/cmb_multi/qwen25_3b_base/samples.jsonl",
        "runs/cmb_multi/probes_chatml_4b/probes.jsonl",
        "runs/cmb_multi/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl",
        "runs/cmb_multi/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/cmb_multi/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    (
        "cmb_t2_17b_4b_chatml", "cmb_multi",
        "runs/cmb_multi/qwen3_17b_base/samples.jsonl",
        "runs/cmb_multi/probes_chatml_4b/probes.jsonl",
        "runs/cmb_multi/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl",
        "runs/cmb_multi/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/cmb_multi/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    (
        "cmb_t3_rag_4b_chatml", "cmb_multi",
        "runs/cmb_multi/qwen3_4b_base/samples.jsonl",
        "runs/cmb_multi/probes_chatml_4b_rag/probes.jsonl",
        "runs/cmb_multi/track3_qwen3_4b_to_qwen3_4b/sevra_active.jsonl",
        None, None, 8, "runs/cmb_multi/track3_matched_evidence.json",
    ),
    # MultiRC ChatML (3 tracks: T1, T2 3B->4B, T2 1.7B->4B)
    (
        "mrc_t1_4b_chatml", "multirc",
        "runs/multirc/qwen3_4b_base/samples.jsonl",
        "runs/multirc/probes_chatml_4b/probes.jsonl",
        "runs/multirc/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl",
        None, None, 8, None,
    ),
    (
        "mrc_t2_3b_4b_chatml", "multirc",
        "runs/multirc/qwen25_3b_base/samples.jsonl",
        "runs/multirc/probes_chatml_4b/probes.jsonl",
        "runs/multirc/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl",
        "runs/multirc/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/multirc/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    (
        "mrc_t2_17b_4b_chatml", "multirc",
        "runs/multirc/qwen3_17b_base/samples.jsonl",
        "runs/multirc/probes_chatml_4b/probes.jsonl",
        "runs/multirc/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl",
        "runs/multirc/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/multirc/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
    # PTM-Single Open-Set (2 tracks: T1 4B->4B, T2 3B->4B)
    (
        "ptm_t1_4b_v5", "ptm_single",
        "runs/ptm_single/qwen3_4b_base/samples.jsonl",
        "runs/ptm_single/track1_qwen3_4b_to_qwen3_4b/probes.jsonl",
        "runs/ptm_single/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl",
        None, None, 8, None,
    ),
    (
        "ptm_t2_3b_4b_v5", "ptm_single",
        "runs/ptm_single/qwen25_3b_base/samples.jsonl",
        "runs/ptm_single/track2_qwen25_3b_to_qwen3_4b/probes.jsonl",
        "runs/ptm_single/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl",
        "runs/ptm_single/qwen3_4b_strong_full/strong_full.jsonl",
        "runs/ptm_single/qwen3_4b_base/samples.jsonl",
        8, None,
    ),
]


def _run_one_job(job: tuple[str, list[str], Path]) -> tuple[str, int, float, str]:
    label, cmd, out_json = job
    t0 = time.perf_counter()
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src")
    env["OMP_NUM_THREADS"] = "2"
    env["OPENBLAS_NUM_THREADS"] = "2"
    env["MKL_NUM_THREADS"] = "2"
    res = subprocess.run(cmd, cwd=str(ROOT), env=env, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    if res.returncode != 0:
        return label, res.returncode, dt, res.stderr[-1500:]
    d = json.loads(out_json.read_text(encoding="utf-8"))
    r = d["sealed_test_results"]
    base = r["Calibrated-Base"]["score"] * 100
    bal = r["StructVOI-Balanced"]["score"] * 100
    hi = r["StructVOI-HighAcc"]["score"] * 100
    st = r["Full-Strong-Solver"]["score"] * 100 if "Full-Strong-Solver" in r else float("nan")
    td = d.get("two_draft_oracle_and_strong_paired")
    td_str = ""
    if td:
        hi_td = td["StructVOI-HighAcc"]
        td_str = (
            f" | 2DraftOra={hi_td['two_draft_oracle_mean']*100:.2f}% "
            f"BothWrongFix={hi_td['both_drafts_wrong_fixed_count']}/{hi_td['both_drafts_wrong_count']} "
            f"dStrong={hi_td['delta_vs_strong']*100:+.2f}(p={hi_td['p_vs_strong']:.4f})"
        )
    seq_flag = "SEQ=ON" if d.get("v5_config", {}).get("use_sequential_tempering") else "SEQ=OFF"
    msg = (
        f"[{label:30s}] ({dt:5.1f}s) {seq_flag:7s} Base={base:5.2f}% Bal={bal:5.2f}% Hi={hi:5.2f}% "
        f"Strong={st:5.2f}% W/R={r['StructVOI-HighAcc']['w_to_r']}/{r['StructVOI-HighAcc']['r_to_w']} "
        f"ver={r['StructVOI-HighAcc']['mean_latency_ms']:5.1f}ms e2e={r['StructVOI-HighAcc']['mean_e2e_latency_ms']:5.1f}ms"
        f"{td_str}"
    )
    return label, 0, dt, msg


def run_real_ptm_within_task_support_sweep(out_file: Path) -> dict[str, Any]:
    """Controlled within-task support-coverage sweep on REAL PTM-Single sealed-test probes!

    Holds task (PTM-Single), solver (Qwen2.5-3B), verifier (Qwen3-4B), Set-F1, and budget (T=8)
    strictly fixed while varying candidate support coverage across {25%, 50%, 75%, 100%} of
    the gold herbs present in each query's real candidate universe V(x).
    """
    sys.path.insert(0, str(ROOT / "src"))
    from structvoi.core.belief import OpenSetBelief
    from structvoi.core.calibration import ConditionalResidualCalibrator
    from structvoi.core.decoder import decode_open_set_gfm
    from structvoi.core.evoi import StructVOIController
    from structvoi.eval.blind_eval import (
        compute_budget_limited_oracle_open,
        compute_three_way_decomposition,
        set_f1,
    )

    pdir = ROOT / "data" / "processed" / "ptm_single"
    vault = {
        r["id"]: r["label"]
        for r in [json.loads(l) for l in (ROOT / "sealed_vault/ptm_single_sealed_test_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    }
    calib_recs = [json.loads(l) for l in (pdir / "calib_train.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    test_recs = [json.loads(l) for l in (pdir / "sealed_test_inputs.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    samp_map = {r["id"]: r for r in [json.loads(l) for l in (ROOT / "runs/ptm_single/qwen25_3b_base/samples.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}
    probe_map = {r["id"]: r for r in [json.loads(l) for l in (ROOT / "runs/ptm_single/track2_qwen25_3b_to_qwen3_4b/probes.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]}

    k_base = 10
    # Fit calibrator strictly on calib_train (100% clean-room!)
    p_cal, zu_cal, ze_cal, y_cal = [], [], [], []
    for rec in calib_recs:
        qid = rec["id"]
        if qid not in samp_map or qid not in probe_map:
            continue
        srow, prow = samp_map[qid], probe_map[qid]
        arows = prow["atoms"]
        akeys = [a["atom_key"] for a in arows]
        k2i = {k: i for i, k in enumerate(akeys)}
        trajs = [frozenset(k2i[x] for x in tr["parsed"] if x in k2i) for tr in srow["trajectories"][:k_base]]
        raw_p = np.zeros(len(akeys), dtype=np.float64)
        for ts in trajs:
            for v in ts:
                raw_p[v] += 1.0 / max(1, len(trajs))
        raw_p_s = np.clip((raw_p * k_base + 0.25) / (k_base + 1.0), 1e-4, 1.0 - 1e-4)
        gset = set(rec["label"])
        for v, ar in enumerate(arows):
            si = float(ar["z_unidir"])
            se = float(ar["lp_exc_no"]) - float(ar["lp_exc_yes"])
            p_cal.append(float(raw_p_s[v]))
            zu_cal.append(si)
            ze_cal.append(se)
            y_cal.append(1 if ar["atom_key"] in gset else 0)

    cal = ConditionalResidualCalibrator(l2_reg=0.01, n_bins=20, enforce_martingale_lr=True).fit(
        p_cal, zu_cal, y_cal, z_exc_neg=ze_cal
    )
    v_dist = cal.get_verifier_distribution()
    ctrl = StructVOIController(risk_lambda=0.05, cost_eta=0.002, max_steps=8, k_min=1, risk_aware_decode=True)

    rng = np.random.default_rng(20261226)
    # Assemble real sealed-test items
    real_test = []
    for rec in test_recs:
        qid = rec["id"]
        if qid not in samp_map or qid not in probe_map:
            continue
        srow, prow = samp_map[qid], probe_map[qid]
        arows = prow["atoms"]
        akeys = [a["atom_key"] for a in arows]
        k2i = {k: i for i, k in enumerate(akeys)}
        trajs = [frozenset(k2i[x] for x in tr["parsed"] if x in k2i) for tr in srow["trajectories"][:k_base]]
        raw_p = np.zeros(len(akeys), dtype=np.float64)
        for ts in trajs:
            for v in ts:
                raw_p[v] += 1.0 / max(1, len(trajs))
        raw_p_s = np.clip((raw_p * k_base + 0.25) / (k_base + 1.0), 1e-4, 1.0 - 1e-4)
        gset = set(vault[qid])
        # Deterministic permutation of gold atoms present in V(x) for nested coverage thinning
        pos_idx = [i for i, k in enumerate(akeys) if k in gset]
        neg_idx = [i for i, k in enumerate(akeys) if k not in gset]
        rng.shuffle(pos_idx)
        real_test.append((akeys, arows, raw_p_s, gset, pos_idx, neg_idx))

    sweep = []
    for retain_frac in (0.25, 0.50, 0.75, 1.00):
        u_base_l, u_sup_l, u_bud_l, u_voi_l = [], [], [], []
        for akeys, arows, raw_p_s, gset, pos_idx, neg_idx in real_test:
            n_keep_pos = int(round(retain_frac * len(pos_idx)))
            kept_orig = sorted(pos_idx[:n_keep_pos] + neg_idx)
            if not kept_orig:
                continue
            sub_keys = [akeys[i] for i in kept_orig]
            sub_rows = [arows[i] for i in kept_orig]
            sub_raw_p = raw_p_s[kept_orig]
            sub_cal_p = cal.predict_prior_prob(sub_raw_p)
            b0 = OpenSetBelief(sub_keys, sub_cal_p)
            a0, _ = decode_open_set_gfm(b0, k_min=1)

            def _lr_fn(v: int, _b: Any, _sr=sub_rows, _sp=sub_raw_p) -> float:
                si = float(_sr[v]["z_unidir"])
                se = float(_sr[v]["lp_exc_no"]) - float(_sr[v]["lp_exc_yes"])
                return cal.predict_lr(float(_sp[v]), si, z_exc_neg=se)

            res = ctrl.run(b0, _lr_fn, lambda v, b: v_dist, cost_prefill=1.0, cost_suffix=0.35)
            pred_base = {sub_keys[i] for i in a0}
            pred_voi = {sub_keys[i] for i in res.final_action}
            gold_in_sub = {k for k in sub_keys if k in gset}
            gold_in_sub_idx = frozenset(i for i, k in enumerate(sub_keys) if k in gset)
            n_missed = len(gset) - len(gold_in_sub)

            u_base_l.append(set_f1(pred_base, gset))
            u_sup_l.append(set_f1(gold_in_sub, gset))
            u_bud_l.append(
                compute_budget_limited_oracle_open(b0, gold_in_sub_idx, budget=8, k_min=1, gold_extra_missed=n_missed)
            )
            u_voi_l.append(set_f1(pred_voi, gset))

        dec = compute_three_way_decomposition(u_base_l, u_sup_l, u_bud_l, u_voi_l)
        sweep.append(
            {
                "retained_gold_support_frac": retain_frac,
                "n": len(u_base_l),
                "u_base": round(dec.u_base, 5),
                "u_support_oracle": round(dec.u_support_oracle, 5),
                "u_budget_oracle_T8": round(dec.u_budget_oracle, 5),
                "u_structvoi": round(dec.u_final, 5),
                "support_deficit": round(dec.support_deficit, 5),
                "budget_deficit": round(dec.budget_deficit, 5),
                "verifier_gap": round(dec.verifier_calibration_noise_gap, 5),
                "achieved_gain": round(dec.achieved_gain, 5),
            }
        )

    report = {
        "benchmark": "ptm_single_real_t2_3b_to_4b",
        "solver": "Qwen2.5-3B-Instruct",
        "verifier": "Qwen3-4B-Instruct-2507",
        "budget_T": 8,
        "cal_asym_weights": [round(x, 5) for x in (cal.bilateral_weights_ or (0.0, 0.0))],
        "sweep": sweep,
    }
    out_file.parent.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    t0 = time.perf_counter()
    out_root = ROOT / "runs_v5"
    primary_dir = out_root / "v5_primary"
    cases_dir = out_root / "v5_cases"
    nonc_dir = out_root / "v5_abl_no_nc"
    step1_dir = out_root / "v5_abl_1step"
    for d in (primary_dir, cases_dir, nonc_dir, step1_dir):
        d.mkdir(parents=True, exist_ok=True)

    jobs: list[tuple[str, list[str], Path]] = []

    def build_cmd(
        tag: str,
        bench: str,
        samp: str,
        prob: str,
        sev: str | None,
        strg: str | None,
        strg_samp: str | None,
        msteps: int,
        ev: str | None,
        out_json: Path,
        extra_flags: list[str],
    ) -> list[str]:
        cmd = [
            PY, "scripts/gpu5_evaluate.py",
            "--benchmark", bench,
            "--samples-jsonl", samp,
            "--probes-jsonl", prob,
            "--out-json", str(out_json),
            "--k-base", "10",
            "--max-steps", str(msteps),
        ] + extra_flags
        if sev:
            cmd += ["--sevra-jsonl", sev]
        if strg:
            cmd += ["--strong-jsonl", strg]
        if strg_samp:
            cmd += ["--strong-samples-jsonl", strg_samp]
        if ev:
            cmd += ["--evidence-json", ev]
        return cmd

    for tr in TRACKS:
        tag, bench, samp, prob, sev, strg, strg_samp, msteps, ev = tr
        # 1. Primary v5.1 (non-collapsibility beta_p>=1 + 3-strata EVOI + exact prior offset + DEV-gated seq + exact 2-step + risk-aware decode + heterogeneous atom costs + full cases export)
        out_p = primary_dir / f"{tag}.json"
        cases_p = cases_dir / f"{tag}_cases.jsonl"
        jobs.append((
            f"v51:{tag}",
            build_cmd(tag, bench, samp, prob, sev, strg, strg_samp, msteps, ev, out_p, [
                "--lookahead-mode", "exact_2step",
                "--seq-calibration-mode", "dev_gated",
                "--n-prior-strata", "3",
                "--export-cases-jsonl", str(cases_p),
            ]),
            out_p,
        ))
        # 2. Ablation A: v5.0 baseline without Upgrade A (beta_p=1, strata=1, no seq) — isolates non-collapsibility + 3-strata EVOI
        out_nc = nonc_dir / f"{tag}.json"
        jobs.append((
            f"no_nc:{tag}",
            build_cmd(tag, bench, samp, prob, sev, strg, strg_samp, msteps, ev, out_nc, [
                "--lookahead-mode", "exact_2step",
                "--seq-calibration-mode", "off",
                "--no-noncollapsible-slope",
                "--n-prior-strata", "1",
            ]),
            out_nc,
        ))
        # 3. Ablation B: v5.1 with Eq. (9) discounted_1step (isolates exact 2-step lookahead on closed-set)
        if bench in ("truthfulqa_mc2", "mmlu_pro", "cmb_multi", "multirc"):
            out_s1 = step1_dir / f"{tag}.json"
            jobs.append((
                f"1step:{tag}",
                build_cmd(tag, bench, samp, prob, sev, strg, strg_samp, msteps, ev, out_s1, [
                    "--lookahead-mode", "discounted_1step",
                    "--seq-calibration-mode", "dev_gated",
                    "--n-prior-strata", "3",
                ]),
                out_s1,
            ))

    # Longest-job-first scheduling: start slow PTM & MMLU-Pro jobs immediately so total wall time drops ~2.5x!
    def _prio(j: tuple[str, list[str], Path]) -> int:
        lbl = j[0]
        if "ptm_" in lbl:
            return 0
        if "mmlu_pro_" in lbl:
            return 1
        return 2

    jobs.sort(key=_prio)

    print(f"[LAUNCH] Running {len(jobs)} CPU evaluation jobs across 15 server tracks (max_workers=15, LJF order)...", flush=True)
    failures = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=15) as ex:
        for label, rc, dt, msg in ex.map(_run_one_job, jobs):
            if rc != 0:
                print(f"[FAIL] {label} (rc={rc}, {dt:.1f}s):\n{msg}", flush=True)
                failures.append(label)
            else:
                print(msg, flush=True)

    print("\n[SWEEP] Running Real-Data Within-Task Support-Coverage Sweep on PTM-Single T2 (3B->4B)...", flush=True)
    sweep_rep = run_real_ptm_within_task_support_sweep(out_root / "ptm_real_support_sweep.json")
    print(json.dumps(sweep_rep, indent=2, ensure_ascii=False), flush=True)

    print(f"\n[ALL DONE] Total wall time: {time.perf_counter() - t0:.1f}s | failures={failures}", flush=True)
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
