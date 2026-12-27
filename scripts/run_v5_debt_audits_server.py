"""Pay off v5.1 CPU experimental debts (ZERO algorithm changes, ZERO edits to src/ or gpu5_evaluate.py).

Runs on the GPU server's CPU cores:
  1. 2x2 Decoupled Upgrade-A Ablation across all 15 tracks:
       - v5_abl_beta_only   : beta_p >= 1 ONLY (--n-prior-strata 1 --seq-calibration-mode off)
       - v5_abl_strata_only : 3-strata ONLY    (--no-noncollapsible-slope --n-prior-strata 3 --seq-calibration-mode off)
     Combined with existing `v5_abl_no_nc` (0,0) and `v5_primary` (1,1), completes the 2x2 table.
  2. Standalone Read-Only Paired Statistical Audit & Missing Per-Query HighAcc Controls across all 15 tracks:
       - Adds missing `Diag-MaxEnt-w-VOIGate-HighAcc` (ordinary MAP & exact risk-matched lambda)
         and `Diag-MaxEnt-w-VOIGate-Bal-RiskMatched` + 5-seed `Diag-Random-w-VOIGate` controls.
       - Computes cluster-bootstrap 95% paired CIs & permutation p-values (5,000 resamples) for:
           * Balanced vs Diag-ME (MAP & risk-matched), Diag-Random, MaxEnt-Atom, MaxEnt-LatMatched
           * HighAcc  vs Diag-ME-HighAcc (MAP & risk-matched), Diag-Random-HighAcc, MaxEnt-Atom-HighB, MaxEnt-LatMatched-HighB
           * HighAcc  vs 2-Draft Oracle & Strong-CISC@10 across all 9 cross-scale tracks
           * 1step -> 2step Difference-in-Differences [(VOI_2s - VOI_1s) - (DiagME_2s - DiagME_1s)] across 13 closed tracks
       - Computes DEV-ONLY diagnostics (never reading sealed_vault/):
           * Full 3-candidate DEV selection grid (explaining MMLU-Pro T1 eta_high degeneracy)
           * Budget saturation (k=0, 0<k<m, k=m) and exact atom-set overlap between EVOI & Max-Entropy
           * On 0<k<m partial-verification DEV queries, evaluates Base / EVOI / Diag-ME / Diag-Random
             and exact Same-k_i Atom-Subset Oracle (for m <= 10 closed-set queries).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import itertools
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np
from scipy.special import expit as sigmoid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from gpu5_evaluate import (
    _atom_is_positive,
    _extract_herb_retr_scores,
    _extract_polarities,
    _extract_query_features,
    _fit_closed_joint_prior,
    _legal_sets,
    _logit,
    _score_prediction,
    load_jsonl,
)
from run_server_v5_cpu_reeval import TRACKS
from structvoi.baselines.methods import (
    max_entropy_atom_verifier,
    strong_model_sampling_baseline,
)
from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import ConditionalResidualCalibrator
from structvoi.core.decoder import (
    decode_closed_set_map,
    decode_closed_set_risk_adjusted,
    decode_open_set_gfm,
    decode_open_set_gfm_risk_adjusted,
)
from structvoi.core.evoi import StructVOIController
from structvoi.eval.blind_eval import (
    cluster_paired_bootstrap_ci,
    paired_sign_flip_pvalue,
)

PY = sys.executable


def _run_ablation_job(job: tuple[str, list[str], Path]) -> tuple[str, int, float, str]:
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
    ca = d["channel_calibration_audit"]
    bp = d["calibration_diagnostics"].get("cal_prior_slope_beta", 1.0)
    msg = (
        f"[{label:38s}] ({dt:5.1f}s) beta={bp:.2f} "
        f"Bal={r['StructVOI-Balanced']['score']*100:5.2f}% "
        f"Hi={r['StructVOI-HighAcc']['score']*100:5.2f}% "
        f"ECE={ca['post_ece']:.3f} R->W={r['StructVOI-HighAcc']['r_to_w']}"
    )
    return label, 0, dt, msg


def _paired_stat(
    ref_scores: list[float],
    new_scores: list[float],
    cluster_ids: list[int],
    n_resamples: int = 5000,
    seed: int = 20261224,
) -> dict[str, Any]:
    ref_a = np.asarray(ref_scores, dtype=np.float64)
    new_a = np.asarray(new_scores, dtype=np.float64)
    delta, lo, hi = cluster_paired_bootstrap_ci(
        ref_a, new_a, cluster_ids, n_resamples=n_resamples, seed=seed
    )
    pval = paired_sign_flip_pvalue(
        ref_a, new_a, cluster_ids, n_resamples=n_resamples, seed=seed
    )
    return {
        "ref_mean": round(float(np.mean(ref_a)), 5),
        "new_mean": round(float(np.mean(new_a)), 5),
        "delta": round(float(delta), 5),
        "ci_95": [round(float(lo), 5), round(float(hi), 5)],
        "p_value": round(float(pval), 6),
        "w_to_r": int(np.sum(new_a > ref_a + 1e-12)),
        "r_to_w": int(np.sum(new_a < ref_a - 1e-12)),
    }


def _decode_with_risk(
    belief: ClosedSetBelief | OpenSetBelief,
    a0: frozenset[int],
    risk_lambda: float,
    is_closed: bool,
    min_size: int,
) -> frozenset[int]:
    if is_closed:
        if risk_lambda > 0.0:
            return decode_closed_set_risk_adjusted(belief, anchor_action=a0, risk_lambda=risk_lambda)[0]
        return decode_closed_set_map(belief)[0]
    if risk_lambda > 0.0:
        return decode_open_set_gfm_risk_adjusted(belief, anchor_action=a0, risk_lambda=risk_lambda, k_min=min_size)[0]
    return decode_open_set_gfm(belief, k_min=min_size)[0]


def _run_maxent_exact(
    b0: ClosedSetBelief | OpenSetBelief,
    lr_fn: Any,
    budget: int,
    a0: frozenset[int],
    risk_lambda: float,
    is_closed: bool,
    min_size: int,
) -> tuple[frozenset[int], list[int]]:
    belief = b0.copy()
    queried: list[int] = []
    used: set[int] = set()
    for _ in range(min(max(0, int(budget)), belief.num_atoms)):
        scores = {}
        for v in range(belief.num_atoms):
            if v in used:
                continue
            p = float(np.clip(belief.marginal(v), 1e-9, 1.0 - 1e-9))
            scores[v] = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))
        if not scores:
            break
        best_v = max(scores, key=lambda v: scores[v])
        belief = belief.update(best_v, float(lr_fn(best_v, belief)))
        used.add(best_v)
        queried.append(best_v)
    af = _decode_with_risk(belief, a0, risk_lambda, is_closed, min_size)
    return af, queried


def _run_random_exact(
    b0: ClosedSetBelief | OpenSetBelief,
    lr_fn: Any,
    budget: int,
    a0: frozenset[int],
    risk_lambda: float,
    is_closed: bool,
    min_size: int,
    rng: np.random.Generator,
) -> frozenset[int]:
    belief = b0.copy()
    m = belief.num_atoms
    n_q = min(max(0, int(budget)), m)
    chosen = [int(i) for i in rng.choice(m, size=n_q, replace=False)] if n_q > 0 else []
    for v in chosen:
        belief = belief.update(v, float(lr_fn(v, belief)))
    return _decode_with_risk(belief, a0, risk_lambda, is_closed, min_size)


def audit_one_track(
    track: tuple[str, str, str, str, str | None, str | None, str | None, int, str | None],
    runs_v5_dir: Path,
    seed: int = 20261224,
) -> tuple[str, dict[str, Any]]:
    tag, benchmark, samples_rel, probes_rel, sevra_rel, strong_rel, strong_samp_rel, max_steps, ev_rel = track
    t0 = time.perf_counter()

    is_closed = benchmark in ("cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2")
    min_size = 2 if benchmark == "cmb_multi" else 1
    max_size = 1 if benchmark == "mmlu_pro" else None
    k_base = 10

    pdir = ROOT / "data" / "processed" / benchmark
    vault_file = ROOT / "sealed_vault" / f"{benchmark}_sealed_test_labels.jsonl"

    calib_recs = load_jsonl(pdir / "calib_train.jsonl")
    dev_recs = load_jsonl(pdir / "dev.jsonl")
    test_inp_recs = load_jsonl(pdir / "sealed_test_inputs.jsonl")

    sample_map = {r["id"]: r for r in load_jsonl(ROOT / samples_rel)}
    probe_map = {r["id"]: r for r in load_jsonl(ROOT / probes_rel)}
    strong_map = {r["id"]: r for r in load_jsonl(ROOT / strong_rel)} if (strong_rel and (ROOT / strong_rel).exists()) else {}
    strong_samples_map = (
        {r["id"]: r for r in load_jsonl(ROOT / strong_samp_rel)}
        if (strong_samp_rel and (ROOT / strong_samp_rel).exists())
        else {}
    )
    ev_map = json.loads((ROOT / ev_rel).read_text(encoding="utf-8")) if (ev_rel and (ROOT / ev_rel).exists()) else {}

    def assemble(rec: dict[str, Any], include_gold: bool) -> dict[str, Any] | None:
        qid = rec["id"]
        if qid not in sample_map or qid not in probe_map:
            return None
        srow = sample_map[qid]
        prow = probe_map[qid]
        atom_rows = prow["atoms"]
        atom_keys = [a["atom_key"] for a in atom_rows]
        key_to_idx = {k: i for i, k in enumerate(atom_keys)}
        all_trajs = srow["trajectories"]
        base_trajs = all_trajs[:k_base]
        traj_sets = [frozenset(key_to_idx[x] for x in tr["parsed"] if x in key_to_idx) for tr in base_trajs]
        traj_lps = [float(tr.get("mean_logprob", 0.0)) for tr in base_trajs]
        mean_lp_q = float(np.mean(traj_lps)) if traj_lps else -0.5
        raw_conf = float(-np.log(max(-mean_lp_q, 1e-4)))
        lp_arr = np.asarray(traj_lps, dtype=np.float64)
        lp_arr -= np.max(lp_arr) if len(lp_arr) else 0.0
        traj_w = np.exp(lp_arr)
        traj_w = traj_w / traj_w.sum() if traj_w.sum() > 0 else np.ones(len(traj_sets)) / max(1, len(traj_sets))
        m = len(atom_keys)
        raw_p = np.zeros(m, dtype=np.float64)
        for ts in traj_sets:
            for v in ts:
                raw_p[v] += 1.0 / max(1, len(traj_sets))
        retr_map = _extract_herb_retr_scores(ev_map.get(qid)) if (not is_closed and ev_map) else {}
        retr_scores = np.array([retr_map.get(k, 0.0) for k in atom_keys], dtype=np.float64)
        item = {
            "id": qid,
            "cluster_id": int(rec.get("cluster_id", 0)),
            "atom_keys": atom_keys,
            "atom_rows": atom_rows,
            "traj_sets": traj_sets,
            "traj_weights": traj_w.tolist(),
            "raw_conf": raw_conf,
            "raw_p": raw_p,
            "retr_scores": retr_scores,
            "strong": strong_map.get(qid),
            "strong_samples": strong_samples_map.get(qid),
        }
        if include_gold:
            item["gold"] = rec["label"]
        return item

    calib_items = [x for r in calib_recs if (x := assemble(r, True)) is not None]
    dev_items = [x for r in dev_recs if (x := assemble(r, True)) is not None]
    test_items = [x for r in test_inp_recs if (x := assemble(r, False)) is not None]

    # Exact Phase 1 calibration matching gpu5_evaluate.py
    if is_closed:
        g_set, g_marg, g_size, g_bias, g_conf, conf_mu, conf_sd = _fit_closed_joint_prior(
            calib_items, min_size=min_size, max_size=max_size
        )
    else:
        g_set, g_marg, g_size, g_bias, g_conf, conf_mu, conf_sd = 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0

    use_open_retr_prior = (not is_closed) and bool(ev_map) and any(
        float(np.max(it["retr_scores"])) > 0.0 for it in calib_items if len(it["retr_scores"]) > 0
    )
    open_retr_prior_w = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if use_open_retr_prior:
        X_rp, y_rp = [], []
        for it in calib_items:
            raw_p_s = np.clip((it["raw_p"] * k_base + 0.25) / (k_base + 1.0), 1e-4, 1.0 - 1e-4)
            for v, arow in enumerate(it["atom_rows"]):
                X_rp.append([1.0, float(_logit(raw_p_s[v])), float(it["retr_scores"][v])])
                y_rp.append(_atom_is_positive(benchmark, arow["atom_key"], it["gold"]))
        open_retr_prior_w = ConditionalResidualCalibrator._fit_logistic(
            np.asarray(X_rp, dtype=np.float64), np.asarray(y_rp, dtype=np.float64), l2_reg=0.01, nonneg_cols=(1, 2)
        )

    def open_base_p_vec(it: dict[str, Any]) -> np.ndarray:
        raw_p_s = np.clip((it["raw_p"] * k_base + 0.25) / (k_base + 1.0), 1e-4, 1.0 - 1e-4)
        if use_open_retr_prior:
            logits = open_retr_prior_w[0] + open_retr_prior_w[1] * _logit(raw_p_s) + open_retr_prior_w[2] * it["retr_scores"]
            return np.clip(sigmoid(logits), 1e-4, 1.0 - 1e-4)
        return raw_p_s

    p_cal, zu_cal, ze_cal, y_cal = [], [], [], []
    for it in calib_items:
        m = len(it["atom_keys"])
        if is_closed:
            lsets = _legal_sets(m, min_size, max_size=max_size)
            cz = float(sigmoid(np.clip((it["raw_conf"] - conf_mu) / conf_sd, -2.5, 2.5)))
            b0 = ClosedSetBelief.from_trajectories(
                it["atom_keys"], it["traj_sets"], lsets,
                weights=it["traj_weights"],
                gamma_set=g_set, gamma_marg=g_marg, gamma_size=g_size, gamma_bias=g_bias,
                gamma_conf=g_conf, conf_score=cz, use_log_set=True,
            )
            p_vec = b0.all_marginals()
        else:
            p_vec = open_base_p_vec(it)
        for v, arow in enumerate(it["atom_rows"]):
            si, se = _extract_polarities(arow)
            p_cal.append(float(p_vec[v]))
            zu_cal.append(si)
            ze_cal.append(se)
            y_cal.append(_atom_is_positive(benchmark, arow["atom_key"], it["gold"]))

    exact_off = bool(is_closed)
    cal_asym = ConditionalResidualCalibrator(
        l2_reg=0.01, n_bins=20, use_exact_prior_offset=exact_off,
        enforce_martingale_lr=True, fit_noncollapsible_prior_slope=True, n_prior_strata=3,
    ).fit(p_cal, zu_cal, y_cal, z_exc_neg=ze_cal)

    def build_b0(it: dict[str, Any]) -> ClosedSetBelief | OpenSetBelief:
        m = len(it["atom_keys"])
        if is_closed:
            lsets = _legal_sets(m, min_size, max_size=max_size)
            cz = float(sigmoid(np.clip((it["raw_conf"] - conf_mu) / conf_sd, -2.5, 2.5)))
            return ClosedSetBelief.from_trajectories(
                it["atom_keys"], it["traj_sets"], lsets,
                weights=it["traj_weights"],
                gamma_set=g_set, gamma_marg=g_marg, gamma_size=g_size, gamma_bias=g_bias,
                gamma_conf=g_conf, conf_score=cz, use_log_set=True,
            )
        return OpenSetBelief(it["atom_keys"], cal_asym.predict_prior_prob(open_base_p_vec(it)))

    def _c_sf(arows: list[dict[str, Any]]) -> float:
        if not arows:
            return 0.25
        pf_ms = float(arows[0].get("prefill_ms", 0.0))
        mean_sf_ms = float(np.mean([float(a.get("suffix_ms", 0.0)) for a in arows]))
        if pf_ms > 1e-3 and mean_sf_ms > 0.0:
            return float(np.clip(mean_sf_ms / pf_ms, 0.02, 2.0))
        pf_tok = float(arows[0].get("prefill_tokens", 1.0))
        mean_sf_tok = float(np.mean([float(a.get("suffix_tokens", 30.0)) for a in arows]))
        return float(np.clip(mean_sf_tok / max(pf_tok, 1.0), 0.02, 2.0))

    def _c_atoms(arows: list[dict[str, Any]]) -> list[float]:
        if not arows:
            return []
        pf_ms = float(arows[0].get("prefill_ms", 0.0))
        if pf_ms > 1e-3 and all(float(a.get("suffix_ms", 0.0)) > 0.0 for a in arows):
            return [float(np.clip(float(a["suffix_ms"]) / pf_ms, 0.02, 2.0)) for a in arows]
        pf_tok = max(float(arows[0].get("prefill_tokens", 1.0)), 1.0)
        return [float(np.clip(float(a.get("suffix_tokens", 30.0)) / pf_tok, 0.02, 2.0)) for a in arows]

    def _lr_and_dist(arows_q: list[dict[str, Any]], ip_q: np.ndarray) -> tuple[Any, Any]:
        def _blr(v: int, _b: Any, _ar=arows_q, _ip=ip_q) -> float:
            si, se = _extract_polarities(_ar[v])
            return cal_asym.predict_lr(float(_ip[v]), si, z_exc_neg=se)

        def _bdt(v: int, _b: Any, _ip=ip_q) -> Any:
            return cal_asym.get_verifier_distribution(has_evidence=0, p_prior=float(_ip[v]))

        return _blr, _bdt

    eff_lookahead = "exact_2step" if is_closed else "discounted_1step"

    # =========================================================================
    # DEV-ONLY DIAGNOSTICS (zero access to sealed_vault!)
    # =========================================================================
    dev_stage1_vals = []
    probe_ctrl_tmp = StructVOIController(risk_lambda=0.15, cost_eta=0.0, max_steps=max_steps, k_min=min_size)
    rho = probe_ctrl_tmp.batch_discount_rho
    dev_b0s = [build_b0(it) for it in dev_items]
    dev_ips = [(b0.all_marginals() if is_closed else open_base_p_vec(it)) for it, b0 in zip(dev_items, dev_b0s)]

    for it, b0, ip in zip(dev_items, dev_b0s, dev_ips):
        arows = it["atom_rows"]
        if not arows:
            continue
        c_sf = _c_sf(arows)
        _, bdt = _lr_and_dist(arows, ip)
        evois = sorted(probe_ctrl_tmp._compute_pool_evois(b0, list(range(len(arows))), bdt), reverse=True)[:max_steps]
        cum_val, disc, best_eta = 0.0, 1.0, 0.0
        for k, ek in enumerate(evois, start=1):
            if ek <= 0.0:
                break
            cum_val += disc * ek
            disc *= rho
            best_eta = max(best_eta, cum_val / (1.0 + k * c_sf))
        dev_stage1_vals.append(best_eta)

    pos_etas = [x for x in dev_stage1_vals if x > 1e-9]
    dev_grid_rows: list[dict[str, Any]] = []
    if pos_etas:
        eta_bal = float(np.quantile(pos_etas, 0.45))
        best_hi_obj = -float("inf")
        eta_high, risk_high = float(np.quantile(pos_etas, 0.05)), 0.05
        for q_cand, rl_cand in [(0.05, 0.05), (0.15, 0.10), (0.25, 0.15)]:
            eh = float(np.quantile(pos_etas, q_cand))
            ctmp = StructVOIController(
                risk_lambda=rl_cand, cost_eta=eh, max_steps=max_steps, k_min=min_size,
                risk_aware_decode=True, lookahead_mode=eff_lookahead,
            )
            sc_l, tr_l, at_l = [], [], []
            for it, b0, ip in zip(dev_items, dev_b0s, dev_ips):
                ar = it["atom_rows"]
                blr, bdt = _lr_and_dist(ar, ip)
                rd = ctmp.run(b0, blr, bdt, cost_prefill=1.0, cost_suffix=_c_sf(ar), atom_suffix_costs=_c_atoms(ar))
                sc_l.append(_score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(rd.final_action)], it["gold"]))
                tr_l.append(1.0 if rd.opened_prefix_cache else 0.0)
                at_l.append(len(rd.queried_atoms))
            dev_obj = float(np.mean(sc_l)) - 0.008 * float(np.mean(tr_l))
            dev_grid_rows.append({
                "q_cand": q_cand,
                "risk_lambda": rl_cand,
                "eta": round(eh, 6),
                "dev_score": round(float(np.mean(sc_l)), 5),
                "dev_trig": round(float(np.mean(tr_l)), 4),
                "dev_mean_atoms": round(float(np.mean(at_l)), 3),
                "dev_obj": round(dev_obj, 5),
            })
            if dev_obj > best_hi_obj:
                best_hi_obj = dev_obj
                eta_high, risk_high = eh, rl_cand
    else:
        eta_high, risk_high, eta_bal = 1e-4, 0.05, 0.005

    # DEV partial-verification (0 < k_i < m) diagnostic: why does EVOI ~ MaxEnt?
    dev_diag: dict[str, Any] = {
        "n_dev": len(dev_items),
        "n_pos_etas": len(pos_etas),
        "pos_eta_quantiles": {
            "q05": round(float(np.quantile(pos_etas, 0.05)), 6) if pos_etas else 0.0,
            "q25": round(float(np.quantile(pos_etas, 0.25)), 6) if pos_etas else 0.0,
            "q45": round(float(np.quantile(pos_etas, 0.45)), 6) if pos_etas else 0.0,
            "q75": round(float(np.quantile(pos_etas, 0.75)), 6) if pos_etas else 0.0,
        },
        "highacc_dev_grid": dev_grid_rows,
        "selected_eta_high": round(eta_high, 6),
        "selected_risk_high": risk_high,
        "selected_eta_bal": round(eta_bal, 6),
    }

    for op_name, eta_op, rl_op in [("Balanced", eta_bal, 0.15), ("HighAcc", eta_high, risk_high)]:
        ctrl_op = StructVOIController(
            risk_lambda=rl_op, cost_eta=eta_op, max_steps=max_steps, k_min=min_size,
            risk_aware_decode=True, lookahead_mode=eff_lookahead,
        )
        n_k0, n_kfull, n_kpart = 0, 0, 0
        m_list, k_part_list = [], []
        jacc_list, exact_set_list = [], []
        part_base, part_voi, part_me_risk, part_me_map, part_rand, part_oracle = [], [], [], [], [], []
        rng_dev = np.random.default_rng(seed + 77)
        for it, b0, ip in zip(dev_items, dev_b0s, dev_ips):
            ar = it["atom_rows"]
            m = len(ar)
            m_list.append(m)
            blr, bdt = _lr_and_dist(ar, ip)
            a0 = decode_closed_set_map(b0)[0] if is_closed else decode_open_set_gfm(b0, k_min=min_size)[0]
            r_op = ctrl_op.run(b0, blr, bdt, cost_prefill=1.0, cost_suffix=_c_sf(ar), atom_suffix_costs=_c_atoms(ar))
            kq = len(r_op.queried_atoms)
            if kq == 0:
                n_k0 += 1
            elif kq >= m:
                n_kfull += 1
            else:
                n_kpart += 1
                k_part_list.append(kq)
                sc_b = _score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(a0)], it["gold"])
                sc_v = _score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(r_op.final_action)], it["gold"])
                af_me_r, q_me = _run_maxent_exact(b0, blr, kq, a0, rl_op, is_closed, min_size)
                af_me_m, _ = _run_maxent_exact(b0, blr, kq, a0, 0.0, is_closed, min_size)
                sc_me_r = _score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(af_me_r)], it["gold"])
                sc_me_m = _score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(af_me_m)], it["gold"])
                r_sc_avg = float(np.mean([
                    _score_prediction(
                        benchmark,
                        [it["atom_keys"][i] for i in sorted(_run_random_exact(b0, blr, kq, a0, rl_op, is_closed, min_size, rng_dev))],
                        it["gold"],
                    )
                    for _ in range(5)
                ]))
                sv_set, sm_set = set(r_op.queried_atoms), set(q_me)
                jacc_list.append(len(sv_set & sm_set) / max(1, len(sv_set | sm_set)))
                exact_set_list.append(1.0 if sv_set == sm_set else 0.0)
                part_base.append(sc_b)
                part_voi.append(sc_v)
                part_me_risk.append(sc_me_r)
                part_me_map.append(sc_me_m)
                part_rand.append(r_sc_avg)

                # Same-k_i Atom-Subset Oracle on DEV (exact over all C(m, kq) subsets when m <= 10!)
                if is_closed and m <= 10:
                    lrs_all = [float(blr(v, b0)) for v in range(m)]
                    best_ora = 0.0
                    for comb in itertools.combinations(range(m), kq):
                        bc = b0.copy()
                        for vc in comb:
                            bc = bc.update(vc, lrs_all[vc])
                        ac = _decode_with_risk(bc, a0, rl_op, True, min_size)
                        sc_c = _score_prediction(benchmark, [it["atom_keys"][i] for i in sorted(ac)], it["gold"])
                        if sc_c > best_ora:
                            best_ora = sc_c
                            if best_ora >= 1.0:
                                break
                    part_oracle.append(best_ora)

        n_d = max(1, len(dev_items))
        dev_diag[f"partial_diag_{op_name}"] = {
            "mean_m": round(float(np.mean(m_list)), 2) if m_list else 0.0,
            "n_k0": n_k0,
            "n_k_partial": n_kpart,
            "n_k_full": n_kfull,
            "frac_k0": round(n_k0 / n_d, 4),
            "frac_k_partial": round(n_kpart / n_d, 4),
            "frac_k_full": round(n_kfull / n_d, 4),
            "mean_k_given_partial": round(float(np.mean(k_part_list)), 2) if k_part_list else 0.0,
            "evoi_vs_maxent_jaccard_on_partial": round(float(np.mean(jacc_list)), 4) if jacc_list else None,
            "evoi_vs_maxent_exact_same_set_rate": round(float(np.mean(exact_set_list)), 4) if exact_set_list else None,
            "partial_base_score": round(float(np.mean(part_base)), 5) if part_base else None,
            "partial_voi_score": round(float(np.mean(part_voi)), 5) if part_voi else None,
            "partial_me_risk_score": round(float(np.mean(part_me_risk)), 5) if part_me_risk else None,
            "partial_me_map_score": round(float(np.mean(part_me_map)), 5) if part_me_map else None,
            "partial_rand_risk_score": round(float(np.mean(part_rand)), 5) if part_rand else None,
            "partial_same_k_subset_oracle": round(float(np.mean(part_oracle)), 5) if part_oracle else None,
        }

    # =========================================================================
    # READ-ONLY SEALED-TEST PAIRED AUDIT (exact match verification + CIs/p-values)
    # =========================================================================
    vault_map = {r["id"]: r["label"] for r in load_jsonl(vault_file)}
    test_golds = [vault_map[it["id"]] for it in test_items]
    test_clusters = [it["cluster_id"] for it in test_items]

    ctrl_hi = StructVOIController(
        risk_lambda=risk_high, cost_eta=eta_high, max_steps=max_steps, k_min=min_size,
        risk_aware_decode=True, lookahead_mode=eff_lookahead,
    )
    ctrl_bal = StructVOIController(
        risk_lambda=0.15, cost_eta=eta_bal, max_steps=max_steps, k_min=min_size,
        risk_aware_decode=True, lookahead_mode=eff_lookahead,
    )
    ctrl_bal_1s = StructVOIController(
        risk_lambda=0.15, cost_eta=eta_bal, max_steps=max_steps, k_min=min_size,
        risk_aware_decode=True, lookahead_mode="discounted_1step",
    )

    test_b0s = [build_b0(it) for it in test_items]
    test_ips = [(b0.all_marginals() if is_closed else open_base_p_vec(it)) for it, b0 in zip(test_items, test_b0s)]

    voi_hi_res, voi_bal_res, voi_bal_1s_res = [], [], []
    lat_total_bal, lat_total_hi = 0.0, 0.0
    for it, b0, ip in zip(test_items, test_b0s, test_ips):
        ar = it["atom_rows"]
        c_sf = _c_sf(ar)
        c_at = _c_atoms(ar)
        blr, bdt = _lr_and_dist(ar, ip)
        r_hi = ctrl_hi.run(b0, blr, bdt, cost_prefill=1.0, cost_suffix=c_sf, atom_suffix_costs=c_at)
        r_bal = ctrl_bal.run(b0, blr, bdt, cost_prefill=1.0, cost_suffix=c_sf, atom_suffix_costs=c_at)
        voi_hi_res.append(r_hi)
        voi_bal_res.append(r_bal)
        if is_closed:
            voi_bal_1s_res.append(ctrl_bal_1s.run(b0, blr, bdt, cost_prefill=1.0, cost_suffix=c_sf, atom_suffix_costs=c_at))
        if r_bal.queried_atoms and ar:
            lat_total_bal += float(ar[0]["prefill_ms"]) + sum(float(ar[v]["suffix_ms"]) for v in r_bal.queried_atoms)
        if r_hi.queried_atoms and ar:
            lat_total_hi += float(ar[0]["prefill_ms"]) + sum(float(ar[v]["suffix_ms"]) for v in r_hi.queried_atoms)

    # Exact dataset-level global budget plans (bit-for-bit identical RNG consumption as gpu5_evaluate.py!)
    rng = np.random.default_rng(seed + 1)
    b_total_bal = sum(len(r.queried_atoms) for r in voi_bal_res)
    b_total_hi = sum(len(r.queried_atoms) for r in voi_hi_res)
    all_pairs, ent_scores = [], []
    for idx, it in enumerate(test_items):
        b0 = test_b0s[idx]
        for v in range(len(it["atom_rows"])):
            all_pairs.append((idx, v))
            pv = float(np.clip(b0.marginal(v), 1e-9, 1.0 - 1e-9))
            ent_scores.append(-(pv * np.log(pv) + (1.0 - pv) * np.log(1.0 - pv)))

    n_pairs = len(all_pairs)
    _ = rng.permutation(n_pairs) if n_pairs > 0 else np.array([], dtype=int)
    tie_eps = rng.uniform(0.0, 1e-9, size=n_pairs) if n_pairs > 0 else np.array([])
    ent_order = np.argsort(-(np.asarray(ent_scores) + tie_eps)) if n_pairs > 0 else np.array([], dtype=int)

    def _alloc_atoms(order_idx: np.ndarray, total_b: int) -> list[list[int]]:
        per_q: list[list[int]] = [[] for _ in range(len(test_items))]
        for fi in order_idx[: min(total_b, len(all_pairs))]:
            qi, vi = all_pairs[int(fi)]
            per_q[qi].append(vi)
        return per_q

    def _alloc_lat(order_idx: np.ndarray, total_ms: float) -> list[list[int]]:
        per_q: list[list[int]] = [[] for _ in range(len(test_items))]
        spent = 0.0
        for fi in order_idx:
            qi, vi = all_pairs[int(fi)]
            ar = test_items[qi]["atom_rows"]
            inc = (float(ar[0]["prefill_ms"]) if not per_q[qi] else 0.0) + float(ar[vi]["suffix_ms"])
            if spent + inc > total_ms and spent > 0.0:
                continue
            per_q[qi].append(vi)
            spent += inc
            if spent >= total_ms:
                break
        return per_q

    plan_me_bal = _alloc_atoms(ent_order, b_total_bal)
    plan_me_hi = _alloc_atoms(ent_order, b_total_hi)
    plan_mel_bal = _alloc_lat(ent_order, lat_total_bal)
    plan_mel_hi = _alloc_lat(ent_order, lat_total_hi)

    sc: dict[str, list[float]] = {
        "base": [], "voi_bal": [], "voi_hi": [],
        "diag_me_bal_map": [], "diag_me_bal_risk": [], "diag_rand_bal_risk": [],
        "diag_me_hi_map": [], "diag_me_hi_risk": [], "diag_rand_hi_risk": [],
        "me_atom_bal": [], "me_lat_bal": [], "me_atom_hi": [], "me_lat_hi": [],
        "strong": [], "two_draft_oracle": [], "strong_cisc10": [],
        "voi_bal_1s": [], "diag_me_bal_1s_map": [],
    }
    rng_rand = np.random.default_rng(seed + 999)
    has_strong = bool(strong_map)
    has_strong_trajs = bool(strong_samples_map) or (
        has_strong and any(len((it["strong"] or {}).get("trajectories") or []) >= 3 for it in test_items)
    )

    for idx, (it, b0, ip, g) in enumerate(zip(test_items, test_b0s, test_ips, test_golds)):
        ak = it["atom_keys"]
        ar = it["atom_rows"]
        blr, _ = _lr_and_dist(ar, ip)
        a0 = decode_closed_set_map(b0)[0] if is_closed else decode_open_set_gfm(b0, k_min=min_size)[0]
        a0_items = [ak[i] for i in sorted(a0)]

        s_base = _score_prediction(benchmark, a0_items, g)
        sc["base"].append(s_base)
        sc["voi_bal"].append(_score_prediction(benchmark, [ak[i] for i in sorted(voi_bal_res[idx].final_action)], g))
        sc["voi_hi"].append(_score_prediction(benchmark, [ak[i] for i in sorted(voi_hi_res[idx].final_action)], g))

        k_bal = len(voi_bal_res[idx].queried_atoms)
        k_hi = len(voi_hi_res[idx].queried_atoms)

        r_dme_bm = max_entropy_atom_verifier(b0, blr, budget=k_bal, k_min=min_size)
        sc["diag_me_bal_map"].append(_score_prediction(benchmark, [ak[i] for i in sorted(r_dme_bm.final_action)], g))
        af_dme_br, _ = _run_maxent_exact(b0, blr, k_bal, a0, 0.15, is_closed, min_size)
        sc["diag_me_bal_risk"].append(_score_prediction(benchmark, [ak[i] for i in sorted(af_dme_br)], g))
        sc["diag_rand_bal_risk"].append(float(np.mean([
            _score_prediction(benchmark, [ak[i] for i in sorted(_run_random_exact(b0, blr, k_bal, a0, 0.15, is_closed, min_size, rng_rand))], g)
            for _ in range(5)
        ])))

        r_dme_hm = max_entropy_atom_verifier(b0, blr, budget=k_hi, k_min=min_size)
        sc["diag_me_hi_map"].append(_score_prediction(benchmark, [ak[i] for i in sorted(r_dme_hm.final_action)], g))
        af_dme_hr, _ = _run_maxent_exact(b0, blr, k_hi, a0, risk_high, is_closed, min_size)
        sc["diag_me_hi_risk"].append(_score_prediction(benchmark, [ak[i] for i in sorted(af_dme_hr)], g))
        sc["diag_rand_hi_risk"].append(float(np.mean([
            _score_prediction(benchmark, [ak[i] for i in sorted(_run_random_exact(b0, blr, k_hi, a0, risk_high, is_closed, min_size, rng_rand))], g)
            for _ in range(5)
        ])))

        for key_name, plan_q in [
            ("me_atom_bal", plan_me_bal[idx]),
            ("me_lat_bal", plan_mel_bal[idx]),
            ("me_atom_hi", plan_me_hi[idx]),
            ("me_lat_hi", plan_mel_hi[idx]),
        ]:
            bt = b0.copy()
            for v in plan_q:
                bt = bt.update(v, blr(v, bt))
            at = decode_closed_set_map(bt)[0] if is_closed else decode_open_set_gfm(bt, k_min=min_size)[0]
            sc[key_name].append(_score_prediction(benchmark, [ak[i] for i in sorted(at)], g))

        if is_closed:
            sc["voi_bal_1s"].append(_score_prediction(benchmark, [ak[i] for i in sorted(voi_bal_1s_res[idx].final_action)], g))
            k_1s = len(voi_bal_1s_res[idx].queried_atoms)
            r_1s_me = max_entropy_atom_verifier(b0, blr, budget=k_1s, k_min=min_size)
            sc["diag_me_bal_1s_map"].append(_score_prediction(benchmark, [ak[i] for i in sorted(r_1s_me.final_action)], g))

        if has_strong and it["strong"]:
            st_pred = it["strong"]["greedy"]["parsed"] if it["strong"]["greedy"]["parsed"] else a0_items
            s_st = _score_prediction(benchmark, st_pred, g)
            sc["strong"].append(s_st)
            sc["two_draft_oracle"].append(max(s_base, s_st))
            if has_strong_trajs:
                st_src = it.get("strong_samples") or it["strong"]
                st_tr = st_src.get("trajectories") or []
                st_sets = [frozenset(t["parsed"]) for t in st_tr if t.get("parsed")]
                st_lps = [float(t.get("mean_logprob", 0.0)) for t in st_tr if t.get("parsed")]
                cisc10_set, _ = strong_model_sampling_baseline(st_sets, st_lps, k_samples=10, is_closed=is_closed, use_cisc=True)
                sc["strong_cisc10"].append(_score_prediction(benchmark, sorted(cisc10_set) if cisc10_set else st_pred, g))

    # Strict bit-for-bit verification against existing v5_primary/{tag}.json!
    v5_json = json.loads((runs_v5_dir / "v5_primary" / f"{tag}.json").read_text(encoding="utf-8"))
    r5 = v5_json["sealed_test_results"]
    verify_checks = [
        ("Calibrated-Base", sc["base"]),
        ("StructVOI-Balanced", sc["voi_bal"]),
        ("StructVOI-HighAcc", sc["voi_hi"]),
        ("Diag-MaxEnt-w-VOIGate", sc["diag_me_bal_map"]),
        ("Max-Entropy-Atom", sc["me_atom_bal"]),
        ("Max-Entropy-LatMatched", sc["me_lat_bal"]),
        ("Max-Entropy-Atom-HighB", sc["me_atom_hi"]),
        ("Max-Entropy-LatMatched-HighB", sc["me_lat_hi"]),
    ]
    max_verify_err = 0.0
    tie_break_notes: list[str] = []
    for m_nm, arr in verify_checks:
        err = abs(float(np.mean(arr)) - float(r5[m_nm]["score"]))
        max_verify_err = max(max_verify_err, err)
        strict_tol = 2e-4 if m_nm in ("Calibrated-Base", "StructVOI-Balanced", "StructVOI-HighAcc") else 3e-3
        if err > strict_tol:
            raise RuntimeError(f"[{tag}] Reconstruction mismatch on {m_nm}: got {np.mean(arr):.5f} vs json {r5[m_nm]['score']:.5f}")
        if err > 2e-4:
            tie_break_notes.append(f"{m_nm}:{np.mean(arr):.5f}_vs_{r5[m_nm]['score']:.5f}")

    paired: dict[str, Any] = {
        "bal_vs_diag_me_map": _paired_stat(sc["diag_me_bal_map"], sc["voi_bal"], test_clusters, seed=seed),
        "bal_vs_diag_me_risk": _paired_stat(sc["diag_me_bal_risk"], sc["voi_bal"], test_clusters, seed=seed + 1),
        "bal_vs_diag_rand_risk": _paired_stat(sc["diag_rand_bal_risk"], sc["voi_bal"], test_clusters, seed=seed + 2),
        "bal_vs_me_atom": _paired_stat(sc["me_atom_bal"], sc["voi_bal"], test_clusters, seed=seed + 3),
        "bal_vs_me_lat": _paired_stat(sc["me_lat_bal"], sc["voi_bal"], test_clusters, seed=seed + 4),
        "hi_vs_diag_me_map": _paired_stat(sc["diag_me_hi_map"], sc["voi_hi"], test_clusters, seed=seed + 5),
        "hi_vs_diag_me_risk": _paired_stat(sc["diag_me_hi_risk"], sc["voi_hi"], test_clusters, seed=seed + 6),
        "hi_vs_diag_rand_risk": _paired_stat(sc["diag_rand_hi_risk"], sc["voi_hi"], test_clusters, seed=seed + 7),
        "hi_vs_me_atom_hib": _paired_stat(sc["me_atom_hi"], sc["voi_hi"], test_clusters, seed=seed + 8),
        "hi_vs_me_lat_hib": _paired_stat(sc["me_lat_hi"], sc["voi_hi"], test_clusters, seed=seed + 9),
    }
    if has_strong and len(sc["two_draft_oracle"]) == len(test_items):
        paired["hi_vs_two_draft_oracle"] = _paired_stat(sc["two_draft_oracle"], sc["voi_hi"], test_clusters, seed=seed + 10)
        if len(sc["strong_cisc10"]) == len(test_items):
            paired["hi_vs_strong_cisc10"] = _paired_stat(sc["strong_cisc10"], sc["voi_hi"], test_clusters, seed=seed + 11)
    if is_closed:
        paired["step2_vs_step1_voi_bal"] = _paired_stat(sc["voi_bal_1s"], sc["voi_bal"], test_clusters, seed=seed + 12)
        paired["step2_vs_step1_diag_me_map"] = _paired_stat(sc["diag_me_bal_1s_map"], sc["diag_me_bal_map"], test_clusters, seed=seed + 13)
        # Difference-in-differences: (VOI_2s - VOI_1s) - (DiagME_2s - DiagME_1s)
        d_voi = [a - b for a, b in zip(sc["voi_bal"], sc["voi_bal_1s"])]
        d_me = [a - b for a, b in zip(sc["diag_me_bal_map"], sc["diag_me_bal_1s_map"])]
        paired["step2_vs_step1_did"] = _paired_stat(d_me, d_voi, test_clusters, seed=seed + 14)

    out = {
        "track_tag": tag,
        "benchmark": benchmark,
        "n_sealed_test": len(test_items),
        "max_reconstruction_err": round(max_verify_err, 7),
        "tie_break_notes": tie_break_notes,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "paired_tests": paired,
        "dev_diagnostics": dev_diag,
    }
    print(
        f"[AUDIT {tag:22s}] ({out['elapsed_s']:4.1f}s) err={max_verify_err:.1e} "
        f"Bal-DME(map/risk)={paired['bal_vs_diag_me_map']['delta']*100:+.2f}/{paired['bal_vs_diag_me_risk']['delta']*100:+.2f} "
        f"Hi-DME(map/risk)={paired['hi_vs_diag_me_map']['delta']*100:+.2f}/{paired['hi_vs_diag_me_risk']['delta']*100:+.2f} "
        f"Hi-Rand={paired['hi_vs_diag_rand_risk']['delta']*100:+.2f}",
        flush=True,
    )
    return tag, out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=15)
    parser.add_argument("--out-root", type=Path, default=ROOT / "runs_v5")
    parser.add_argument("--skip-ablations", action="store_true")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    t_all = time.perf_counter()
    if not args.skip_ablations:
        jobs: list[tuple[str, list[str], Path]] = []
        for tag, bench, samp, prob, sev, st, st_s, ms, ev in TRACKS:
            for sub_name, extra in [
                ("v5_abl_beta_only", ["--lookahead-mode", "exact_2step", "--seq-calibration-mode", "off", "--n-prior-strata", "1"]),
                ("v5_abl_strata_only", ["--lookahead-mode", "exact_2step", "--seq-calibration-mode", "off", "--no-noncollapsible-slope", "--n-prior-strata", "3"]),
            ]:
                out_j = args.out_root / sub_name / f"{tag}.json"
                if out_j.exists() and not args.force:
                    continue
                cmd = [
                    PY, "scripts/gpu5_evaluate.py",
                    "--benchmark", bench,
                    "--samples-jsonl", samp,
                    "--probes-jsonl", prob,
                    "--max-steps", str(ms),
                    "--out-json", str(out_j),
                ] + extra
                if sev:
                    cmd += ["--sevra-jsonl", sev]
                if st:
                    cmd += ["--strong-jsonl", st]
                if st_s:
                    cmd += ["--strong-samples-jsonl", st_s]
                if ev:
                    cmd += ["--evidence-json", ev]
                jobs.append((f"{sub_name}/{tag}", cmd, out_j))

        # LJF scheduling: mmlu_pro and ptm first
        def _priority(j: tuple[str, list[str], Path]) -> int:
            lbl = j[0]
            if "mmlu_pro" in lbl:
                return 0
            if "ptm" in lbl:
                return 1
            if "mrc" in lbl:
                return 2
            return 3

        jobs.sort(key=_priority)
        print(f"=== PART A: Running {len(jobs)} decoupled 2x2 Upgrade-A ablation jobs ({args.workers} workers) ===", flush=True)
        if jobs:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
                futs = [ex.submit(_run_ablation_job, j) for j in jobs]
                for fut in concurrent.futures.as_completed(futs):
                    lbl, rc, dt, msg = fut.result()
                    if rc != 0:
                        print(f"[FAIL] {lbl} ({dt:.1f}s):\n{msg}", flush=True)
                        sys.exit(1)
                    print(msg, flush=True)

    print(f"\n=== PART B: Running Paired Statistical Audit + Per-Query HighAcc Controls + DEV Diagnostics ===", flush=True)
    results: dict[str, Any] = {}
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(args.workers, len(TRACKS))) as ex:
        futs = {ex.submit(audit_one_track, tr, args.out_root): tr[0] for tr in TRACKS}
        for fut in concurrent.futures.as_completed(futs):
            tag, res = fut.result()
            results[tag] = res

    ordered = {tr[0]: results[tr[0]] for tr in TRACKS if tr[0] in results}
    out_audit = args.out_root / "v5_debt_paired_audits.json"
    out_audit.write_text(json.dumps({"tracks": ordered}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[OK] Wrote {out_audit} in {time.perf_counter() - t_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
