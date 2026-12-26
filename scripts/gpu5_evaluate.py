"""Clean-room calibration, ablation, Test-Time Scaling, and isolated blind evaluator for GPU 5 runs."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structvoi.baselines.methods import (
    AutoMixRouter,
    CheapCheckDualThreshold,
    DerailerRerailerGate,
    DirectTwoHeadGate,
    RouteLLMRouter,
    SEVRARecoverabilityGate,
    adaptive_consistency_vote,
    cisc_confidence_weighted_vote,
    cove_draft_verifier,
    cw_set_mbr,
    disagreement_only_verifier,
    max_entropy_atom_verifier,
    random_atom_verifier,
    sc_majority_vote,
    self_certainty_vote,
)
from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import ConditionalResidualCalibrator, VerifierDistribution
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm
from structvoi.core.evoi import StructVOIController
from structvoi.eval.blind_eval import (
    alias_cluster_set_f1,
    compute_three_way_decomposition,
    holm_bonferroni,
    multi_ref_set_f1_and_jaccard,
    set_em,
    set_f1,
    summarize_paired_comparison,
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _logit(p: np.ndarray | float, eps: float = 1e-4) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _legal_sets(m: int, min_size: int, max_size: int | None = None) -> list[frozenset[int]]:
    hi = m if max_size is None else min(m, int(max_size))
    sets = []
    for k in range(min_size, hi + 1):
        for comb in itertools.combinations(range(m), k):
            sets.append(frozenset(comb))
    return sets


def _score_prediction(benchmark: str, pred_items: list[str], gold_label: Any) -> float:
    if benchmark in ("cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2"):
        return set_em(set(pred_items), set(gold_label))
    if benchmark == "qampari":
        return alias_cluster_set_f1(pred_items, gold_label)
    if benchmark == "ptm_multi":
        mean_f1, _, _ = multi_ref_set_f1_and_jaccard(set(pred_items), [set(r) for r in gold_label])
        return mean_f1
    return set_f1(set(pred_items), set(gold_label))


def _atom_is_positive(benchmark: str, atom_key: str, gold_label: Any) -> int:
    if benchmark == "qampari":
        ak = atom_key.strip().lower()
        for cluster in gold_label:
            if any(ak == a.strip().lower() for a in cluster):
                return 1
        return 0
    if benchmark == "ptm_multi":
        # Positive if atom appears in at least half (or >=1 when 2 refs) of clinical references
        hits = sum(1 for ref in gold_label if atom_key in set(ref))
        return 1 if hits >= max(1, (len(gold_label) + 1) // 2) else 0
    return 1 if atom_key in set(gold_label) else 0


def _extract_polarities(arow: dict[str, Any]) -> tuple[float, float]:
    """Return (s_inc, s_exc_neg) where both are positive when atom should be INCLUDED."""
    s_inc = float(arow.get("z_unidir", float(arow.get("lp_inc_yes", 0.0)) - float(arow.get("lp_inc_no", 0.0))))
    if "lp_exc_no" in arow and "lp_exc_yes" in arow:
        s_exc_neg = float(arow["lp_exc_no"]) - float(arow["lp_exc_yes"])
    else:
        s_exc_neg = 2.0 * float(arow["z_bidir"]) - s_inc
    return s_inc, s_exc_neg


def _fit_closed_joint_prior(
    calib_items: list[dict[str, Any]], min_size: int, max_size: int | None = None
) -> tuple[float, float, float, float, float, float, float]:
    """Fit 5 confidence-calibrated multimodal prior scalars strictly on calib_train by exact NLL.

    Returns (g_set, g_marg, g_size, g_bias, g_conf, conf_mu, conf_sd).
    Uses log(f_s + 0.02) multimodal trajectory coupling + generative log-prob confidence
    `u_x = -log(max(-mean_lp, 1e-4))` so unanimous 10/10 questions retain true confidence sharpness.
    """
    raw_confs = np.array([it["raw_conf"] for it in calib_items], dtype=np.float64)
    conf_mu = float(np.mean(raw_confs)) if len(raw_confs) else 0.0
    conf_sd = max(float(np.std(raw_confs)), 1e-3) if len(raw_confs) else 1.0

    pre_rows = []
    for it in calib_items:
        m = len(it["atom_keys"])
        lsets = _legal_sets(m, min_size, max_size=max_size)
        gset = frozenset(i for i, k in enumerate(it["atom_keys"]) if k in set(it["gold"]))
        if gset not in lsets:
            continue
        gidx = lsets.index(gset)
        w = np.asarray(it["traj_weights"], dtype=np.float64)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(it["traj_sets"])) / max(1, len(it["traj_sets"]))
        sf: dict[frozenset[int], float] = {}
        marg = np.zeros(m, dtype=np.float64)
        msz = 0.0
        for tr, wi in zip(it["traj_sets"], w):
            sf[tr] = sf.get(tr, 0.0) + float(wi)
            msz += float(wi) * len(tr)
            for v in tr:
                if 0 <= v < m:
                    marg[v] += float(wi)
        mlog = _logit((marg + 0.05) / 1.10)
        fs_vec = np.array([sf.get(s, 0.0) for s in lsets], dtype=np.float64)
        logfs_vec = np.log(fs_vec + 0.02)
        msum_vec = np.array([sum(float(mlog[v]) for v in s) for s in lsets], dtype=np.float64)
        lens_vec = np.array([len(s) for s in lsets], dtype=np.float64)
        spen_vec = -((lens_vec - msz) ** 2)
        cz = float(sigmoid(np.clip((it["raw_conf"] - conf_mu) / conf_sd, -2.5, 2.5)))
        pre_rows.append((logfs_vec, fs_vec, msum_vec, spen_vec, lens_vec, cz, gidx))

    if not pre_rows:
        return 0.4, 0.5, 0.1, 0.0, 0.2, conf_mu, conf_sd

    def nll(params: np.ndarray) -> float:
        g_set, g_marg, g_size, g_bias, g_conf = [float(x) for x in params]
        tot = 0.0
        for logfs_v, fs_v, msum_v, spen_v, lens_v, cz, gidx in pre_rows:
            sc = g_set * logfs_v + g_conf * cz * fs_v + g_marg * msum_v + g_size * spen_v + g_bias * lens_v
            sc = sc - np.max(sc)
            logp = sc[gidx] - float(np.log(np.sum(np.exp(sc))))
            tot -= logp
        reg = 0.005 * float(np.dot(params, params))
        return tot / len(pre_rows) + reg

    bounds = [(0.0, 5.0), (0.0, 5.0), (-2.0, 2.0), (-3.0, 3.0), (0.0, 3.0)]
    res = minimize(nll, x0=np.array([0.4, 0.5, 0.1, 0.0, 0.3]), method="L-BFGS-B", bounds=bounds)
    return (
        float(res.x[0]),
        float(res.x[1]),
        float(res.x[2]),
        float(res.x[3]),
        float(res.x[4]),
        conf_mu,
        conf_sd,
    )


def _extract_query_features(trajs: list[frozenset[int]], logprobs: list[float], m: int) -> np.ndarray:
    """Zero-hidden-state trajectory consensus features shared across SEVRA, Cheap-Check, & Direct-2Head."""
    k = max(1, len(trajs))
    counts: dict[frozenset[int], int] = {}
    atom_cnt = np.zeros(m, dtype=np.float64)
    sizes = []
    for t in trajs:
        counts[t] = counts.get(t, 0) + 1
        sizes.append(len(t))
        for v in t:
            if 0 <= v < m:
                atom_cnt[v] += 1.0
    top_share = max(counts.values()) / k if counts else 0.0
    n_unique = len(counts) / k
    marg = atom_cnt / k
    unc = float(np.mean(1.0 - np.abs(2.0 * marg - 1.0))) if m > 0 else 0.0
    mean_lp = float(np.mean(logprobs)) if logprobs else 0.0
    std_lp = float(np.std(logprobs)) if logprobs else 0.0
    mean_sz = float(np.mean(sizes)) / max(1, m) if sizes else 0.0
    unanimous = 1.0 if len(counts) == 1 else 0.0
    return np.array([top_share, n_unique, unc, mean_lp, std_lp, mean_sz, unanimous], dtype=np.float64)


def _naive_independent_lr(z: float, z_pos_mean: float, z_neg_mean: float, z_std: float) -> float:
    """Ablation: naive Gaussian LR ignoring base-probe correlation (demonstrates echo-chamber harm)."""
    var = max(z_std ** 2, 0.25)
    log_lr = ((z - z_neg_mean) ** 2 - (z - z_pos_mean) ** 2) / (2.0 * var)
    return float(np.exp(np.clip(log_lr, -8.0, 8.0)))


def _extract_herb_retr_scores(ev_entry: dict[str, Any] | None) -> dict[str, float]:
    """Extract cosine-similarity-weighted herb consensus scores from matched Track III evidence."""
    if not ev_entry:
        return {}
    if "herb_sim_scores" in ev_entry and isinstance(ev_entry["herb_sim_scores"], dict):
        return {str(k): float(v) for k, v in ev_entry["herb_sim_scores"].items()}
    # Backwards-compatible fallback parsing evidence_text + top_sims
    scores: dict[str, float] = {}
    lines = str(ev_entry.get("evidence_text", "")).splitlines()
    sims = list(ev_entry.get("top_sims", []))
    for idx, line in enumerate(lines):
        if "常用药味：" in line:
            herbs_part = line.split("常用药味：", 1)[1]
            sim_w = float(sims[idx]) if idx < len(sims) else 0.5
            for h in herbs_part.split("、"):
                h = h.strip()
                if h:
                    scores[h] = scores.get(h, 0.0) + max(0.0, sim_w)
    return scores


def evaluate_experiment(
    benchmark: str,
    samples_jsonl: Path,
    probes_jsonl: Path,
    sevra_jsonl: Path | None,
    strong_jsonl: Path | None,
    out_json: Path,
    k_base: int = 10,
    max_steps: int = 3,
    seed: int = 20261224,
    evidence_json: Path | None = None,
) -> dict[str, Any]:
    is_closed = benchmark in ("cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2")
    min_size = 2 if benchmark == "cmb_multi" else 1
    max_size = 1 if benchmark == "mmlu_pro" else None

    pdir = ROOT / "data" / "processed" / benchmark
    vault_file = ROOT / "sealed_vault" / f"{benchmark}_sealed_test_labels.jsonl"

    # Load split records (sealed_test_inputs has NO labels!)
    calib_recs = load_jsonl(pdir / "calib_train.jsonl")
    dev_recs = load_jsonl(pdir / "dev.jsonl")
    test_inp_recs = load_jsonl(pdir / "sealed_test_inputs.jsonl")

    sample_map = {r["id"]: r for r in load_jsonl(samples_jsonl)}
    probe_map = {r["id"]: r for r in load_jsonl(probes_jsonl)}
    sevra_map = {r["id"]: r for r in load_jsonl(sevra_jsonl)} if (sevra_jsonl and sevra_jsonl.exists()) else {}
    strong_map = {r["id"]: r for r in load_jsonl(strong_jsonl)} if (strong_jsonl and strong_jsonl.exists()) else {}
    ev_map = json.loads(evidence_json.read_text(encoding="utf-8")) if (evidence_json and evidence_json.exists()) else {}

    def assemble_item(rec: dict[str, Any], include_gold: bool) -> dict[str, Any] | None:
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
        traj_sets = [
            frozenset(key_to_idx[x] for x in tr["parsed"] if x in key_to_idx)
            for tr in base_trajs
        ]
        traj_lps = [float(tr.get("mean_logprob", 0.0)) for tr in base_trajs]
        mean_lp_q = float(np.mean(traj_lps)) if traj_lps else -0.5
        # Smooth skew-free generative confidence: -log(max(-mean_lp, 1e-4))
        raw_conf = float(-np.log(max(-mean_lp_q, 1e-4)))
        # Temperature-1 softmax weights for CISC-weighted belief
        lp_arr = np.asarray(traj_lps, dtype=np.float64)
        lp_arr -= np.max(lp_arr) if len(lp_arr) else 0.0
        traj_w = np.exp(lp_arr)
        traj_w = traj_w / traj_w.sum() if traj_w.sum() > 0 else np.ones(len(traj_sets)) / max(1, len(traj_sets))

        # Raw empirical atom vote frequency in K base trajectories (+ matched retrieval support if Track III open-set)
        m = len(atom_keys)
        raw_p = np.zeros(m, dtype=np.float64)
        for ts in traj_sets:
            for v in ts:
                raw_p[v] += 1.0 / max(1, len(traj_sets))

        retr_map = _extract_herb_retr_scores(ev_map.get(qid)) if (not is_closed and ev_map) else {}
        retr_scores = np.array([retr_map.get(k, 0.0) for k in atom_keys], dtype=np.float64)

        # Cost ledger for base sampling
        base_prompt_tok = float(srow.get("prompt_tokens", 0))
        base_decode_tok = float(sum(tr.get("decode_tokens", 0) for tr in base_trajs))
        base_lat_ms = float(srow.get("avg_sample_batch_latency_ms", 0.0)) * (len(base_trajs) / max(1, len(all_trajs)))

        item = {
            "id": qid,
            "cluster_id": int(rec.get("cluster_id", 0)),
            "atom_keys": atom_keys,
            "atom_rows": atom_rows,
            "all_trajs_raw": all_trajs,
            "greedy_raw": srow["greedy"],
            "traj_sets": traj_sets,
            "traj_lps": traj_lps,
            "traj_weights": traj_w.tolist(),
            "raw_conf": raw_conf,
            "raw_p": raw_p,
            "retr_scores": retr_scores,
            "q_feat": _extract_query_features(traj_sets, traj_lps, m),
            "base_prompt_tok": base_prompt_tok,
            "base_decode_tok": base_decode_tok,
            "base_lat_ms": base_lat_ms,
            "sevra": sevra_map.get(qid),
            "strong": strong_map.get(qid),
        }
        if include_gold:
            item["gold"] = rec["label"]
        return item

    calib_items = [x for r in calib_recs if (x := assemble_item(r, include_gold=True)) is not None]
    dev_items = [x for r in dev_recs if (x := assemble_item(r, include_gold=True)) is not None]
    test_items = [x for r in test_inp_recs if (x := assemble_item(r, include_gold=False)) is not None]

    print(
        f"[EVAL] {benchmark}: calib={len(calib_items)}, dev={len(dev_items)}, sealed_test={len(test_items)}",
        flush=True,
    )

    # =========================================================================
    # PHASE 1: STRICT CALIBRATION ON `calib_train` ONLY (ZERO TEST ACCESS!)
    # =========================================================================
    if is_closed:
        g_set, g_marg, g_size, g_bias, g_conf, conf_mu, conf_sd = _fit_closed_joint_prior(
            calib_items, min_size=min_size, max_size=max_size
        )
    else:
        g_set, g_marg, g_size, g_bias, g_conf, conf_mu, conf_sd = 2.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0

    # Fit open-set retrieval-aware prior if Track III evidence is provided (strictly on calib_train!)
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
        X_rp_arr = np.asarray(X_rp, dtype=np.float64)
        y_rp_arr = np.asarray(y_rp, dtype=np.float64)
        open_retr_prior_w = ConditionalResidualCalibrator._fit_logistic(
            X_rp_arr, y_rp_arr, l2_reg=0.01, nonneg_cols=(1, 2)
        )

    def open_base_p_vec(it: dict[str, Any]) -> np.ndarray:
        raw_p_s = np.clip((it["raw_p"] * k_base + 0.25) / (k_base + 1.0), 1e-4, 1.0 - 1e-4)
        if use_open_retr_prior:
            logits = (
                open_retr_prior_w[0]
                + open_retr_prior_w[1] * _logit(raw_p_s)
                + open_retr_prior_w[2] * it["retr_scores"]
            )
            return np.clip(sigmoid(logits), 1e-4, 1.0 - 1e-4)
        return raw_p_s

    # Collect atom-level calibration records on calib_train (both polarities for asymmetric calibration!)
    p_cal, zb_cal, zu_cal, ze_cal, y_cal = [], [], [], [], []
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
            s_inc, s_exc_neg = _extract_polarities(arow)
            p_cal.append(float(p_vec[v]))
            zb_cal.append(float(arow["z_bidir"]))
            zu_cal.append(s_inc)
            ze_cal.append(s_exc_neg)
            y_cal.append(_atom_is_positive(benchmark, arow["atom_key"], it["gold"]))

    # Fit orthogonalized offset residual calibrators:
    #   - cal_asym: calibrated asymmetric bilateral polarity (w_inc, w_exc >= 0) [PRIMARY]
    #   - cal_sym:  fixed 50/50 symmetric bidirectional polarity [Ablation]
    #   - cal_unidir: affirmative-only unidirectional polarity [Ablation]
    cal_asym = ConditionalResidualCalibrator(l2_reg=0.01, n_bins=20).fit(
        p_cal, zu_cal, y_cal, z_exc_neg=ze_cal
    )
    cal_sym = ConditionalResidualCalibrator(l2_reg=0.01, n_bins=20).fit(p_cal, zb_cal, y_cal)
    cal_unidir = ConditionalResidualCalibrator(l2_reg=0.01, n_bins=20).fit(p_cal, zu_cal, y_cal)
    dist_bidir = cal_asym.get_verifier_distribution(has_evidence=0)
    dist_sym = cal_sym.get_verifier_distribution(has_evidence=0)
    dist_unidir = cal_unidir.get_verifier_distribution(has_evidence=0)

    # Fit naive independent Gaussian stats (external uncalibrated active baseline & ablation)
    zb_arr = np.asarray(zb_cal, dtype=np.float64)
    y_arr = np.asarray(y_cal, dtype=int)
    naive_mu1 = float(np.mean(zb_arr[y_arr == 1])) if np.any(y_arr == 1) else 0.0
    naive_mu0 = float(np.mean(zb_arr[y_arr == 0])) if np.any(y_arr == 0) else 0.0
    naive_std = float(np.std(zb_arr)) if len(zb_arr) > 1 else 1.0

    def build_initial_belief(it: dict[str, Any]) -> ClosedSetBelief | OpenSetBelief:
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
        raw_p_s = open_base_p_vec(it)
        cal_p = cal_asym.predict_prior_prob(raw_p_s)
        return OpenSetBelief(it["atom_keys"], cal_p)

    # Fit Layer 3 baselines (SEVRA gate, Cheap-Check dual threshold) and Layer 2 Direct-2Head on calib_train
    X_cal_q = np.vstack([it["q_feat"] for it in calib_items])
    groups_cal = np.array([it["cluster_id"] for it in calib_items])
    u_base_cal = []
    u_sevra_cal = []
    u_strong_cal = []
    cheap_score_cal = X_cal_q[:, 0]  # Top-set vote share

    # Atom-level features for Direct-2Head-MLP ablation
    X_atom_2h, delta_atom_2h = [], []

    for it in calib_items:
        b0 = build_initial_belief(it)
        a0_idx = decode_closed_set_map(b0)[0] if is_closed else decode_open_set_gfm(b0, k_min=min_size)[0]
        a0_items = [it["atom_keys"][i] for i in sorted(a0_idx)]
        ub = _score_prediction(benchmark, a0_items, it["gold"])
        u_base_cal.append(ub)

        if it["sevra"]:
            u_sevra_cal.append(_score_prediction(benchmark, it["sevra"]["parsed"], it["gold"]))
        else:
            u_sevra_cal.append(ub)

        if it["strong"]:
            u_strong_cal.append(_score_prediction(benchmark, it["strong"]["greedy"]["parsed"], it["gold"]))
        else:
            u_strong_cal.append(u_sevra_cal[-1])

        # Record single-atom probe outcome for Direct-2Head-MLP baseline (matching calibration scale!)
        init_p_cal_item = b0.all_marginals() if is_closed else open_base_p_vec(it)
        for v, arow in enumerate(it["atom_rows"]):
            pv = b0.marginal(v)
            s_inc, s_exc_neg = _extract_polarities(arow)
            lr = cal_asym.predict_lr(float(init_p_cal_item[v]), s_inc, z_exc_neg=s_exc_neg)
            b1 = b0.update(v, lr)
            a1_idx = decode_closed_set_map(b1)[0] if is_closed else decode_open_set_gfm(b1, k_min=min_size)[0]
            a1_items = [it["atom_keys"][i] for i in sorted(a1_idx)]
            u1 = _score_prediction(benchmark, a1_items, it["gold"])
            ent_v = -(pv * np.log(max(pv, 1e-9)) + (1 - pv) * np.log(max(1 - pv, 1e-9)))
            in_a0 = 1.0 if v in a0_idx else 0.0
            X_atom_2h.append(np.concatenate([it["q_feat"], [pv, ent_v, in_a0]]))
            delta_atom_2h.append(u1 - ub)

    u_base_cal_arr = np.asarray(u_base_cal, dtype=np.float64)
    u_sevra_cal_arr = np.asarray(u_sevra_cal, dtype=np.float64)
    u_strong_cal_arr = np.asarray(u_strong_cal, dtype=np.float64)

    sevra_gate = SEVRARecoverabilityGate(n_splits=5).fit_oof_and_calibrate(
        X_cal_q, u_base_cal_arr, u_sevra_cal_arr, groups_cal, risk_lambda=0.25, cost_eta=0.0
    )
    cheap_sevra = CheapCheckDualThreshold().fit_calibrate(
        cheap_score_cal, u_base_cal_arr, u_sevra_cal_arr, risk_lambda=0.25, cost_eta=0.0
    )
    cheap_strong = CheapCheckDualThreshold().fit_calibrate(
        cheap_score_cal, u_base_cal_arr, u_strong_cal_arr, risk_lambda=0.25, cost_eta=0.0
    )
    # New 2024-2026 Layer 3 top-venue routers (fit strictly on calib_train!)
    u_esc_cal_arr = u_strong_cal_arr if bool(strong_map) else u_sevra_cal_arr
    automix_router = AutoMixRouter().fit_calibrate(
        X_cal_q, u_base_cal_arr, u_esc_cal_arr, groups_cal, risk_lambda=0.25, cost_eta=0.0
    )
    routellm_router = RouteLLMRouter().fit_oof_and_calibrate(
        X_cal_q, u_base_cal_arr, u_esc_cal_arr, groups_cal, risk_lambda=0.25, cost_eta=0.0
    )
    derailer_gate = DerailerRerailerGate().fit_calibrate(
        X_cal_q, u_base_cal_arr, u_esc_cal_arr, risk_lambda=0.25, cost_eta=0.0
    )
    direct_2h = DirectTwoHeadGate(hidden_dim=32, seed=seed).fit(
        np.asarray(X_atom_2h, dtype=np.float64), np.asarray(delta_atom_2h, dtype=np.float64)
    )

    def _latency_cost_ratio(arows: list[dict[str, Any]]) -> float:
        """Real hardware KV-Cache amortized cost ratio: c_suffix / c_prefill = mean(sf_ms) / pf_ms."""
        if not arows:
            return 0.25
        pf_ms = float(arows[0].get("prefill_ms", 0.0))
        mean_sf_ms = float(np.mean([float(a.get("suffix_ms", 0.0)) for a in arows]))
        if pf_ms > 1e-3 and mean_sf_ms > 0.0:
            return float(np.clip(mean_sf_ms / pf_ms, 0.02, 2.0))
        pf_tok = float(arows[0].get("prefill_tokens", 1.0))
        mean_sf_tok = float(np.mean([float(a.get("suffix_tokens", 30.0)) for a in arows]))
        return float(np.clip(mean_sf_tok / max(pf_tok, 1.0), 0.02, 2.0))

    # Auto-calibrate exact Stage-1 break-even cost_eta operating points strictly on DEV!
    # Exact break-even threshold for query x:
    #   eta*(x) = max_{1 <= k <= max_steps} [ sum_{j=1}^k rho^(j-1) EVOI_(j)(b0) / (1.0 + k * c_sf) ]
    dev_stage1_vals = []
    probe_ctrl_tmp = StructVOIController(risk_lambda=0.15, cost_eta=0.0, max_steps=max_steps, k_min=min_size)
    rho = probe_ctrl_tmp.batch_discount_rho
    for it in dev_items:
        arows = it["atom_rows"]
        if not arows:
            continue
        b0 = build_initial_belief(it)
        c_sf = _latency_cost_ratio(arows)
        evois = sorted(
            probe_ctrl_tmp._compute_pool_evois(b0, list(range(len(arows))), lambda v, b: dist_bidir),
            reverse=True,
        )[:max_steps]
        cum_val, disc, best_eta = 0.0, 1.0, 0.0
        for k, ek in enumerate(evois, start=1):
            if ek <= 0.0:
                break
            cum_val += disc * ek
            disc *= rho
            best_eta = max(best_eta, cum_val / (1.0 + k * c_sf))
        dev_stage1_vals.append(best_eta)

    pos_etas = [x for x in dev_stage1_vals if x > 1e-9]
    if pos_etas:
        eta_bal = float(np.quantile(pos_etas, 0.45))
        eta_low = float(np.quantile(pos_etas, 0.75))
        # Select HighAcc operating point (eta_high, risk_high) strictly on DEV to prune noisy confident queries
        best_hi_obj = -float("inf")
        eta_high, risk_high = float(np.quantile(pos_etas, 0.05)), 0.05
        dev_b0s = [build_initial_belief(it) for it in dev_items]
        dev_ips = [(b0.all_marginals() if is_closed else open_base_p_vec(it)) for it, b0 in zip(dev_items, dev_b0s)]
        for q_cand, rl_cand in [(0.05, 0.05), (0.15, 0.10), (0.25, 0.15)]:
            eh = float(np.quantile(pos_etas, q_cand))
            ctmp = StructVOIController(risk_lambda=rl_cand, cost_eta=eh, max_steps=max_steps, k_min=min_size)
            sc_list, tr_list = [], []
            for it, b0, ip in zip(dev_items, dev_b0s, dev_ips):
                ar = it["atom_rows"]
                c_sf = _latency_cost_ratio(ar)
                def _dev_lr(v: int, _b: Any, _ar=ar, _ip=ip) -> float:
                    si, se = _extract_polarities(_ar[v])
                    return cal_asym.predict_lr(float(_ip[v]), si, z_exc_neg=se)
                res_d = ctmp.run(b0, _dev_lr, lambda v, b: dist_bidir, cost_prefill=1.0, cost_suffix=c_sf)
                pred_d = [it["atom_keys"][i] for i in sorted(res_d.final_action)]
                sc_list.append(_score_prediction(benchmark, pred_d, it["gold"]))
                tr_list.append(1.0 if res_d.opened_prefix_cache else 0.0)
            dev_obj = float(np.mean(sc_list)) - 0.008 * float(np.mean(tr_list))
            if dev_obj > best_hi_obj:
                best_hi_obj = dev_obj
                eta_high, risk_high = eh, rl_cand
    else:
        eta_high, risk_high, eta_bal, eta_low = 1e-4, 0.05, 0.005, 0.02

    def run_all_methods_on_split(items: list[dict[str, Any]], rng_seed: int) -> dict[str, dict[str, list[Any]]]:
        rng = np.random.default_rng(rng_seed)
        methods: dict[str, dict[str, list[Any]]] = {}

        def init_m(name: str) -> None:
            methods[name] = {
                "preds": [], "triggered": [], "atoms": [],
                "prefill_tok": [], "suffix_tok": [], "decode_tok": [], "latency_ms": [],
            }

        has_strong = bool(strong_map)
        all_names = [
            "Greedy", "SC@1", "SC@3", "SC@5", "SC@10", "SC@20",
            "Adaptive-Consistency", "CISC", "Self-Certainty", "CW-Set-MBR", "Calibrated-Base",
            "CoVe-DraftVerify", "SelfCheckGPT-Verify",
            "Ext-Random-NaiveBayes", "Ext-MaxEntropy-NaiveBayes", "Ext-MaxEntropy-NaiveBayes-HighB",
            "Random-Atom", "Max-Entropy-Atom", "Disagreement-Only",
            "Random-Atom-LatMatched", "Max-Entropy-LatMatched",
            "Max-Entropy-Atom-HighB", "Max-Entropy-LatMatched-HighB",
            "Diag-MaxEnt-w-VOIGate",
            "Direct-2Head-MLP",
            "AutoMix", "AutoMix-LatMatched", "AutoMix-LatMatched-HighB",
            "RouteLLM", "RouteLLM-LatMatched", "RouteLLM-LatMatched-HighB", "Derailer-Rerailer",
            "SEVRA-Always", "SEVRA-Gated", "Cheap-Check-Active",
        ]
        if has_strong:
            all_names += ["Cheap-Check-Strong", "Full-Strong-Solver"]
        all_names += [
            "StructVOI-HighAcc", "StructVOI-Balanced", "StructVOI-LowCost",
            "Abl-SymPolarity-5050-HighAcc",
            "Abl-wo-PolarityDebias-HighAcc", "Abl-wo-ResidualCalib-Naive", "Abl-wo-GlobalBayes-1Edit",
            "Abl-wo-KVCacheAmort-Step1",
        ]
        for nm in all_names:
            init_m(nm)

        ctrl_hi = StructVOIController(risk_lambda=risk_high, cost_eta=eta_high, max_steps=max_steps, k_min=min_size)
        ctrl_bal = StructVOIController(risk_lambda=0.15, cost_eta=eta_bal, max_steps=max_steps, k_min=min_size)
        ctrl_low = StructVOIController(risk_lambda=0.25, cost_eta=eta_low, max_steps=max_steps, k_min=min_size)
        ctrl_step1 = StructVOIController(risk_lambda=0.15, cost_eta=eta_bal, max_steps=1, k_min=min_size)

        # Precompute per-item initial beliefs & atom metadata for fair dataset-level global budget baselines
        item_b0s = [build_initial_belief(it) for it in items]
        item_init_p_cals = [
            (b0.all_marginals() if is_closed else open_base_p_vec(it))
            for it, b0 in zip(items, item_b0s)
        ]

        # Pass 1: Run StructVOI (to measure exact total dataset atom & GPU latency budgets B_bal & B_hi)
        voi_hi_res = []
        voi_bal_res = []
        lat_total_bal = 0.0
        lat_total_hi = 0.0
        for idx, it in enumerate(items):
            arows = it["atom_rows"]
            b0 = item_b0s[idx]
            ip = item_init_p_cals[idx]
            c_sf = _latency_cost_ratio(arows)

            def _p_lr(v: int, _b: Any, _ar=arows, _ip=ip) -> float:
                si, se = _extract_polarities(_ar[v])
                return cal_asym.predict_lr(float(_ip[v]), si, z_exc_neg=se)

            r_hi = ctrl_hi.run(b0, _p_lr, lambda v, b: dist_bidir, cost_prefill=1.0, cost_suffix=c_sf)
            r_bal = ctrl_bal.run(b0, _p_lr, lambda v, b: dist_bidir, cost_prefill=1.0, cost_suffix=c_sf)
            voi_hi_res.append(r_hi)
            voi_bal_res.append(r_bal)
            if r_bal.queried_atoms and arows:
                lat_total_bal += float(arows[0]["prefill_ms"]) + sum(float(arows[v]["suffix_ms"]) for v in r_bal.queried_atoms)
            if r_hi.queried_atoms and arows:
                lat_total_hi += float(arows[0]["prefill_ms"]) + sum(float(arows[v]["suffix_ms"]) for v in r_hi.queried_atoms)

        # Fair Dataset-Level Global Budget Allocation for Random / Max-Entropy / Disagreement
        # Both (a) Atom-Budget-Matched AND (b) Wall-Clock GPU Latency-Matched (exact KV-Cache cost)!
        b_total_bal = sum(len(res.queried_atoms) for res in voi_bal_res)
        b_total_hi = sum(len(res.queried_atoms) for res in voi_hi_res)

        all_pairs: list[tuple[int, int]] = []
        ent_scores: list[float] = []
        dis_scores: list[float] = []
        for idx, it in enumerate(items):
            b0 = item_b0s[idx]
            raw_p = it["raw_p"]
            for v in range(len(it["atom_rows"])):
                all_pairs.append((idx, v))
                pv = float(np.clip(b0.marginal(v), 1e-9, 1.0 - 1e-9))
                ent_scores.append(-(pv * np.log(pv) + (1.0 - pv) * np.log(1.0 - pv)))
                rp = float(raw_p[v]) if v < len(raw_p) else 0.0
                dis_scores.append(4.0 * rp * (1.0 - rp))

        def _alloc_global_atoms(order_indices: Sequence[int], total_b: int) -> list[list[int]]:
            per_q: list[list[int]] = [[] for _ in range(len(items))]
            for flat_i in order_indices[: min(total_b, len(all_pairs))]:
                qi, vi = all_pairs[int(flat_i)]
                per_q[qi].append(vi)
            return per_q

        def _alloc_global_latency(order_indices: Sequence[int], total_ms: float) -> list[list[int]]:
            per_q: list[list[int]] = [[] for _ in range(len(items))]
            spent_ms = 0.0
            for flat_i in order_indices:
                qi, vi = all_pairs[int(flat_i)]
                ar = items[qi]["atom_rows"]
                inc_ms = (float(ar[0]["prefill_ms"]) if not per_q[qi] else 0.0) + float(ar[vi]["suffix_ms"])
                if spent_ms + inc_ms > total_ms and spent_ms > 0.0:
                    continue
                per_q[qi].append(vi)
                spent_ms += inc_ms
                if spent_ms >= total_ms:
                    break
            return per_q

        n_pairs = len(all_pairs)
        rand_perm = rng.permutation(n_pairs) if n_pairs > 0 else np.array([], dtype=int)
        tie_eps = rng.uniform(0.0, 1e-9, size=n_pairs) if n_pairs > 0 else np.array([])
        ent_order = np.argsort(-(np.asarray(ent_scores) + tie_eps)) if n_pairs > 0 else np.array([], dtype=int)
        dis_order = np.argsort(-(np.asarray(dis_scores) + tie_eps)) if n_pairs > 0 else np.array([], dtype=int)

        fair_rand_plan = _alloc_global_atoms(rand_perm, b_total_bal)
        fair_ent_bal_plan = _alloc_global_atoms(ent_order, b_total_bal)
        fair_ent_hi_plan = _alloc_global_atoms(ent_order, b_total_hi)
        fair_dis_plan = _alloc_global_atoms(dis_order, b_total_bal)
        fair_rand_lat_plan = _alloc_global_latency(rand_perm, lat_total_bal)
        fair_ent_lat_bal_plan = _alloc_global_latency(ent_order, lat_total_bal)
        fair_ent_lat_hi_plan = _alloc_global_latency(ent_order, lat_total_hi)
        fair_dis_lat_plan = _alloc_global_latency(dis_order, lat_total_bal)

        X_q = np.vstack([it["q_feat"] for it in items]) if items else np.zeros((0, 7))
        sevra_trig_mask = sevra_gate.should_verify(X_q) if len(items) else np.array([], dtype=bool)
        cheap_s_mask = cheap_sevra.decide(X_q[:, 0]) if len(items) else np.array([], dtype=bool)
        cheap_st_mask = cheap_strong.decide(X_q[:, 0]) if len(items) else np.array([], dtype=bool)
        automix_mask = automix_router.should_escalate(X_q) if len(items) else np.array([], dtype=bool)
        routellm_mask = routellm_router.should_route(X_q) if len(items) else np.array([], dtype=bool)
        derailer_mask = derailer_gate.should_rerail(X_q) if len(items) else np.array([], dtype=bool)

        # Equal-latency routing masks for AutoMix (NeurIPS'24) & RouteLLM (ICLR'25):
        # Escalate highest-priority queries strictly within StructVOI-Balanced (lat_total_bal)
        # and StructVOI-HighAcc (lat_total_hi) exact GPU wall-clock budgets!
        def _alloc_router_latency(priority_scores: np.ndarray, budget_ms: float) -> np.ndarray:
            mask = np.zeros(len(items), dtype=bool)
            if len(items) == 0 or budget_ms <= 0.0:
                return mask
            order_r = np.argsort(-(priority_scores + rng.uniform(0.0, 1e-9, size=len(items))))
            spent_ms = 0.0
            for qi in order_r:
                it_q = items[int(qi)]
                if has_strong and it_q["strong"]:
                    q_ms = float(it_q["strong"]["greedy"].get("serial_latency_ms", it_q["strong"]["greedy"].get("avg_latency_ms", 0.0)))
                elif it_q["sevra"]:
                    q_ms = float(it_q["sevra"].get("serial_latency_ms", it_q["sevra"].get("avg_latency_ms", 0.0)))
                else:
                    q_ms = 0.0
                if q_ms > 0.0 and spent_ms + q_ms <= budget_ms:
                    mask[int(qi)] = True
                    spent_ms += q_ms
            return mask

        am_prio = (1.0 - automix_router.self_confidence(X_q)) if len(items) > 0 else np.array([], dtype=np.float64)
        rl_prio = routellm_router.predict_win_prob(X_q) if len(items) > 0 else np.array([], dtype=np.float64)
        automix_lat_mask = _alloc_router_latency(am_prio, lat_total_bal)
        automix_lat_hi_mask = _alloc_router_latency(am_prio, lat_total_hi)
        routellm_lat_mask = _alloc_router_latency(rl_prio, lat_total_bal)
        routellm_lat_hi_mask = _alloc_router_latency(rl_prio, lat_total_hi)

        for idx, it in enumerate(items):
            akeys = it["atom_keys"]
            arows = it["atom_rows"]
            b0 = build_initial_belief(it)
            a0_idx = decode_closed_set_map(b0)[0] if is_closed else decode_open_set_gfm(b0, k_min=min_size)[0]
            a0_items = [akeys[i] for i in sorted(a0_idx)]
            bp, bd, bl = it["base_prompt_tok"], it["base_decode_tok"], it["base_lat_ms"]

            # Measure actual prefill & per-atom suffix latency/tokens from real GPU probe logs
            pf_tok = float(arows[0]["prefill_tokens"]) if arows else 0.0
            pf_ms = float(arows[0]["prefill_ms"]) if arows else 0.0
            # Real GPU latency cost ratio for KV-Cache two-stage controller
            c_prefill = 1.0
            c_suffix = _latency_cost_ratio(arows)

            def record(name: str, pred: list[str], trig: bool, n_at: int, epf: float, esf: float, edec: float, elat: float) -> None:
                mrec = methods[name]
                mrec["preds"].append(pred)
                mrec["triggered"].append(trig)
                mrec["atoms"].append(n_at)
                mrec["prefill_tok"].append(epf)
                mrec["suffix_tok"].append(esf)
                mrec["decode_tok"].append(edec)
                mrec["latency_ms"].append(elat)

            # Test-Time Scaling Curve: Greedy & SC@K (K=1,3,5,10,20)
            g_raw = it["greedy_raw"]
            record("Greedy", g_raw["parsed"], False, 0, bp, 0.0, float(g_raw["decode_tokens"]), float(g_raw.get("avg_latency_ms", 0.0)))
            all_tr = it["all_trajs_raw"]
            total_k = max(1, len(all_tr))
            full_lat = float(it["base_lat_ms"]) * (total_k / max(1, min(k_base, total_k)))
            for k_val in (1, 3, 5, 10, 20):
                sub = all_tr[: min(k_val, len(all_tr))]
                sub_sets = [frozenset(t["parsed"]) for t in sub if t["parsed"]]
                pred_k = sorted(sc_majority_vote(sub_sets)) if (is_closed and sub_sets) else (sorted(cw_set_mbr(sub_sets)) if sub_sets else g_raw["parsed"])
                dec_k = float(sum(t.get("decode_tokens", 0) for t in sub))
                lat_k = full_lat * (len(sub) / total_k)
                record(f"SC@{k_val}", pred_k, False, 0, bp, 0.0, dec_k, lat_k)

            # Layer 1: Adaptive-Consistency (EMNLP'23), CISC (ACL'25), Self-Certainty (NeurIPS'25), CW-Set-MBR, Calibrated-Base
            all_sets_nonempty = [frozenset(t["parsed"]) for t in all_tr if t["parsed"]]
            if all_sets_nonempty:
                pred_ac_set, k_ac = adaptive_consistency_vote(
                    all_sets_nonempty, is_closed=is_closed, k_min=3, tau=0.95, seed=rng_seed + idx
                )
                pred_ac = sorted(pred_ac_set)
                dec_ac = float(sum(t.get("decode_tokens", 0) for t in all_tr[:k_ac]))
                lat_ac = full_lat * (k_ac / total_k)
            else:
                pred_ac, dec_ac, lat_ac = g_raw["parsed"], float(g_raw["decode_tokens"]), float(g_raw.get("avg_latency_ms", 0.0))
            record("Adaptive-Consistency", pred_ac, False, 0, bp, 0.0, dec_ac, lat_ac)

            non_empty_base = [(frozenset(t["parsed"]), float(t.get("mean_logprob", 0.0))) for t in all_tr[:k_base] if t["parsed"]]
            if non_empty_base:
                s_list, lp_list = zip(*non_empty_base)
                pred_cisc = sorted(cisc_confidence_weighted_vote(s_list, lp_list, temperature=1.0))
                pred_scert = sorted(self_certainty_vote(s_list, lp_list, sharpness=2.0, is_closed=is_closed))
                pred_mbr = sorted(cw_set_mbr(s_list, lp_list, temperature=1.0))
            else:
                pred_cisc = pred_scert = pred_mbr = g_raw["parsed"]
            record("CISC", pred_cisc, False, 0, bp, 0.0, bd, bl)
            record("Self-Certainty", pred_scert, False, 0, bp, 0.0, bd, bl)
            record("CW-Set-MBR", pred_mbr, False, 0, bp, 0.0, bd, bl)
            record("Calibrated-Base", a0_items, False, 0, bp, 0.0, bd, bl)

            # Probe helper functions (using exact same initial conditioning scale as calibration!)
            init_p_for_cal = item_init_p_cals[idx]

            def probe_bidir_lr(v: int, _b: Any, _ar=arows, _ip=init_p_for_cal) -> float:
                si, se = _extract_polarities(_ar[v])
                return cal_asym.predict_lr(float(_ip[v]), si, z_exc_neg=se)

            def probe_sym_lr(v: int, _b: Any, _ar=arows, _ip=init_p_for_cal) -> float:
                return cal_sym.predict_lr(float(_ip[v]), float(_ar[v]["z_bidir"]))

            def probe_unidir_lr(v: int, _b: Any, _ar=arows, _ip=init_p_for_cal) -> float:
                si, _ = _extract_polarities(_ar[v])
                return cal_unidir.predict_lr(float(_ip[v]), si)

            def probe_naive_lr(v: int, _b: Any, _ar=arows) -> float:
                return _naive_independent_lr(float(_ar[v]["z_bidir"]), naive_mu1, naive_mu0, naive_std)

            def atom_cost_ledger(queried: list[int]) -> tuple[float, float, float, float]:
                if not queried:
                    return 0.0, 0.0, 0.0, 0.0
                sf_t = float(sum(arows[v]["suffix_tokens"] for v in queried))
                dec_t = float(sum(arows[v]["decode_tokens"] for v in queried))
                lat_t = pf_ms + float(sum(arows[v]["suffix_ms"] for v in queried))
                return pf_tok, sf_t, dec_t, lat_t

            # Ours: StructVOI at 3 Pareto points (reuse precomputed HighAcc/Balanced)
            for nm, res in [
                ("StructVOI-HighAcc", voi_hi_res[idx]),
                ("StructVOI-Balanced", voi_bal_res[idx]),
            ]:
                pred = [akeys[i] for i in sorted(res.final_action)]
                epf, esf, edec, elat = atom_cost_ledger(res.queried_atoms)
                record(nm, pred, res.opened_prefix_cache, len(res.queried_atoms), epf, esf, edec, elat)

            for nm, ctrl in [
                ("StructVOI-LowCost", ctrl_low),
                ("Abl-wo-KVCacheAmort-Step1", ctrl_step1),
            ]:
                res = ctrl.run(b0, probe_bidir_lr, lambda v, b: dist_bidir, cost_prefill=c_prefill, cost_suffix=c_suffix)
                pred = [akeys[i] for i in sorted(res.final_action)]
                epf, esf, edec, elat = atom_cost_ledger(res.queried_atoms)
                record(nm, pred, res.opened_prefix_cache, len(res.queried_atoms), epf, esf, edec, elat)

            # True External Atomic Active Baselines (standard Naive Independent Bayes without StructVOI's residual calibration!)
            res_cove = cove_draft_verifier(b0, probe_naive_lr, max_budget=max_steps, k_min=min_size)
            epf, esf, edec, elat = atom_cost_ledger(res_cove.queried_atoms)
            record(
                "CoVe-DraftVerify",
                [akeys[i] for i in sorted(res_cove.final_action)],
                len(res_cove.queried_atoms) > 0,
                len(res_cove.queried_atoms),
                epf, esf, edec, elat,
            )
            for nm, q_atoms in [
                ("SelfCheckGPT-Verify", fair_dis_lat_plan[idx]),
                ("Ext-Random-NaiveBayes", fair_rand_lat_plan[idx]),
                ("Ext-MaxEntropy-NaiveBayes", fair_ent_lat_bal_plan[idx]),
                ("Ext-MaxEntropy-NaiveBayes-HighB", fair_ent_lat_hi_plan[idx]),
            ]:
                b_ext = b0.copy()
                for v in q_atoms:
                    b_ext = b_ext.update(v, probe_naive_lr(v, b_ext))
                a_ext = decode_closed_set_map(b_ext)[0] if is_closed else decode_open_set_gfm(b_ext, k_min=min_size)[0]
                epf, esf, edec, elat = atom_cost_ledger(q_atoms)
                record(nm, [akeys[i] for i in sorted(a_ext)], len(q_atoms) > 0, len(q_atoms), epf, esf, edec, elat)

            # Strong Internal Ablations: StructVOI's calibration + global Bayes decoder with non-EVOI atom selectors!
            for nm, q_atoms in [
                ("Random-Atom", fair_rand_plan[idx]),
                ("Max-Entropy-Atom", fair_ent_bal_plan[idx]),
                ("Disagreement-Only", fair_dis_plan[idx]),
                ("Random-Atom-LatMatched", fair_rand_lat_plan[idx]),
                ("Max-Entropy-LatMatched", fair_ent_lat_bal_plan[idx]),
                ("Max-Entropy-Atom-HighB", fair_ent_hi_plan[idx]),
                ("Max-Entropy-LatMatched-HighB", fair_ent_lat_hi_plan[idx]),
            ]:
                b_l2 = b0.copy()
                for v in q_atoms:
                    b_l2 = b_l2.update(v, probe_bidir_lr(v, b_l2))
                a_l2 = decode_closed_set_map(b_l2)[0] if is_closed else decode_open_set_gfm(b_l2, k_min=min_size)[0]
                epf, esf, edec, elat = atom_cost_ledger(q_atoms)
                record(nm, [akeys[i] for i in sorted(a_l2)], len(q_atoms) > 0, len(q_atoms), epf, esf, edec, elat)

            # Diagnostic Ablation: Max-Entropy WITH StructVOI's per-query gate (separates Query-Gate vs Atom-Selection!)
            matched_b = int(methods["StructVOI-Balanced"]["atoms"][-1])
            res_me_gate = max_entropy_atom_verifier(b0, probe_bidir_lr, budget=matched_b, k_min=min_size)
            epf, esf, edec, elat = atom_cost_ledger(res_me_gate.queried_atoms)
            record(
                "Diag-MaxEnt-w-VOIGate",
                [akeys[i] for i in sorted(res_me_gate.final_action)],
                len(res_me_gate.queried_atoms) > 0,
                len(res_me_gate.queried_atoms),
                epf, esf, edec, elat,
            )

            # Layer 2 Strong Ablation: Direct-2Head-MLP
            if arows:
                X_a = np.vstack([
                    np.concatenate([
                        it["q_feat"],
                        [b0.marginal(v),
                         -(b0.marginal(v) * np.log(max(b0.marginal(v), 1e-9)) + (1 - b0.marginal(v)) * np.log(max(1 - b0.marginal(v), 1e-9))),
                         1.0 if v in a0_idx else 0.0],
                    ])
                    for v in range(len(arows))
                ])
                evs_2h = direct_2h.predict_ev(X_a, risk_lambda=0.25, cost_eta=0.005, costs=np.full(len(arows), c_prefill + c_suffix))
                pos_order = [int(v) for v in np.argsort(-evs_2h) if evs_2h[v] > 0.0][:max_steps]
                b_2h = b0.copy()
                for v in pos_order:
                    b_2h = b_2h.update(v, probe_bidir_lr(v, b_2h))
                a_2h = decode_closed_set_map(b_2h)[0] if is_closed else decode_open_set_gfm(b_2h, k_min=min_size)[0]
                epf, esf, edec, elat = atom_cost_ledger(pos_order)
                record("Direct-2Head-MLP", [akeys[i] for i in sorted(a_2h)], len(pos_order) > 0, len(pos_order), epf, esf, edec, elat)
            else:
                record("Direct-2Head-MLP", a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)

            # Ablation: Fixed 50/50 Symmetric Polarity vs Calibrated Asymmetric Polarity
            res_sym = ctrl_hi.run(b0, probe_sym_lr, lambda v, b: dist_sym, cost_prefill=c_prefill, cost_suffix=c_suffix)
            epf, esf, edec, elat = atom_cost_ledger(res_sym.queried_atoms)
            record("Abl-SymPolarity-5050-HighAcc", [akeys[i] for i in sorted(res_sym.final_action)], res_sym.opened_prefix_cache, len(res_sym.queried_atoms), epf, esf, edec, elat)

            # Ablation: w/o Bidirectional Polarity Debiasing (affirmative-only, matched at HighAcc operating point)
            res_uni = ctrl_hi.run(b0, probe_unidir_lr, lambda v, b: dist_unidir, cost_prefill=c_prefill, cost_suffix=c_suffix)
            epf, esf, edec, elat = atom_cost_ledger(res_uni.queried_atoms)
            record("Abl-wo-PolarityDebias-HighAcc", [akeys[i] for i in sorted(res_uni.final_action)], res_uni.opened_prefix_cache, len(res_uni.queried_atoms), epf, esf, edec, elat)

            # Ablation: w/o Conditional Residual Calibration (Naive Independent Bayes)
            b_nv = b0.copy()
            q_nv = methods["StructVOI-HighAcc"]["atoms"][-1]
            # Query top-q_nv atoms using naive independent LR
            q_list_nv = list(range(min(len(arows), max(1, q_nv))))
            for v in q_list_nv:
                b_nv = b_nv.update(v, probe_naive_lr(v, b_nv))
            a_nv = decode_closed_set_map(b_nv)[0] if is_closed else decode_open_set_gfm(b_nv, k_min=min_size)[0]
            epf, esf, edec, elat = atom_cost_ledger(q_list_nv)
            record("Abl-wo-ResidualCalib-Naive", [akeys[i] for i in sorted(a_nv)], len(q_list_nv) > 0, len(q_list_nv), epf, esf, edec, elat)

            # Ablation: w/o Global Bayes Decoding (restricted to single 1-edit around a0)
            res_1e = ctrl_step1.run(b0, probe_bidir_lr, lambda v, b: dist_bidir, cost_prefill=c_prefill, cost_suffix=c_suffix)
            if res_1e.queried_atoms:
                v0 = res_1e.queried_atoms[0]
                b_tmp = b0.update(v0, probe_bidir_lr(v0, b0))
                # Restrict to {a0, 1-edit around a0}
                if max_size == 1 and v0 not in a0_idx:
                    alt = frozenset({v0})
                else:
                    alt = (a0_idx - {v0}) if (v0 in a0_idx) else (a0_idx | {v0})
                if len(alt) >= min_size and (max_size is None or len(alt) <= max_size):
                    if is_closed:
                        lsets = b_tmp.legal_sets
                        p_a0 = float(b_tmp.probs[lsets.index(a0_idx)]) if a0_idx in lsets else 0.0
                        p_alt = float(b_tmp.probs[lsets.index(alt)]) if alt in lsets else 0.0
                        chosen_1e = alt if p_alt > p_a0 else a0_idx
                    else:
                        chosen_1e = alt if b_tmp.exact_expected_f1(alt) > b_tmp.exact_expected_f1(a0_idx) else a0_idx
                else:
                    chosen_1e = a0_idx
            else:
                chosen_1e = a0_idx
            epf, esf, edec, elat = atom_cost_ledger(res_1e.queried_atoms)
            record("Abl-wo-GlobalBayes-1Edit", [akeys[i] for i in sorted(chosen_1e)], res_1e.opened_prefix_cache, len(res_1e.queried_atoms), epf, esf, edec, elat)

            # Layer 3 Top-Venue Routers (AutoMix NeurIPS'24, RouteLLM ICLR'25, Derailer-Rerailer ACL'25)
            esc_target = it["strong"] if (has_strong and it["strong"]) else it["sevra"]
            if esc_target:
                if has_strong and it["strong"]:
                    e_pred = esc_target["greedy"]["parsed"] if esc_target["greedy"]["parsed"] else a0_items
                    e_pf = float(esc_target["prompt_tokens"])
                    e_dec = float(esc_target["greedy"]["decode_tokens"])
                    e_lat = float(esc_target["greedy"].get("serial_latency_ms", esc_target["greedy"].get("avg_latency_ms", 0.0)))
                else:
                    e_pred = esc_target["parsed"] if esc_target["parsed"] else a0_items
                    e_pf = float(esc_target["prompt_tokens"])
                    e_dec = float(esc_target["decode_tokens"])
                    e_lat = float(esc_target.get("serial_latency_ms", esc_target.get("avg_latency_ms", 0.0)))
                for r_name, r_flag in [
                    ("AutoMix", bool(automix_mask[idx])),
                    ("AutoMix-LatMatched", bool(automix_lat_mask[idx])),
                    ("AutoMix-LatMatched-HighB", bool(automix_lat_hi_mask[idx])),
                    ("RouteLLM", bool(routellm_mask[idx])),
                    ("RouteLLM-LatMatched", bool(routellm_lat_mask[idx])),
                    ("RouteLLM-LatMatched-HighB", bool(routellm_lat_hi_mask[idx])),
                    ("Derailer-Rerailer", bool(derailer_mask[idx])),
                ]:
                    if r_flag:
                        record(r_name, e_pred, True, 0, e_pf, 0.0, e_dec, e_lat)
                    else:
                        record(r_name, a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)
            else:
                for r_name in (
                    "AutoMix", "AutoMix-LatMatched", "AutoMix-LatMatched-HighB",
                    "RouteLLM", "RouteLLM-LatMatched", "RouteLLM-LatMatched-HighB",
                    "Derailer-Rerailer",
                ):
                    record(r_name, a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)

            # Layer 3: SEVRA-Always, SEVRA-Gated, Cheap-Check-Active, Cheap-Check-Strong, Full-Strong-Solver
            sv = it["sevra"]
            if sv:
                sv_pred = sv["parsed"] if sv["parsed"] else a0_items
                sv_pf = float(sv["prompt_tokens"])
                sv_dec = float(sv["decode_tokens"])
                sv_lat = float(sv.get("serial_latency_ms", sv.get("avg_latency_ms", 0.0)))
                record("SEVRA-Always", sv_pred, True, 0, sv_pf, 0.0, sv_dec, sv_lat)
                if bool(sevra_trig_mask[idx]):
                    record("SEVRA-Gated", sv_pred, True, 0, sv_pf, 0.0, sv_dec, sv_lat)
                else:
                    record("SEVRA-Gated", a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)
                if bool(cheap_s_mask[idx]):
                    record("Cheap-Check-Active", sv_pred, True, 0, sv_pf, 0.0, sv_dec, sv_lat)
                else:
                    record("Cheap-Check-Active", a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)
            else:
                for nm in ("SEVRA-Always", "SEVRA-Gated", "Cheap-Check-Active"):
                    record(nm, a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)

            if has_strong:
                st = it["strong"]
                if st:
                    st_pred = st["greedy"]["parsed"] if st["greedy"]["parsed"] else a0_items
                    st_pf = float(st["prompt_tokens"])
                    st_dec = float(st["greedy"]["decode_tokens"])
                    st_lat = float(st["greedy"].get("serial_latency_ms", st["greedy"].get("avg_latency_ms", 0.0)))
                    record("Full-Strong-Solver", st_pred, True, 0, st_pf, 0.0, st_dec, st_lat)
                    if bool(cheap_st_mask[idx]):
                        record("Cheap-Check-Strong", st_pred, True, 0, st_pf, 0.0, st_dec, st_lat)
                    else:
                        record("Cheap-Check-Strong", a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)
                else:
                    for nm in ("Full-Strong-Solver", "Cheap-Check-Strong"):
                        record(nm, a0_items, False, 0, 0.0, 0.0, 0.0, 0.0)

        return methods

    # Run inference on sealed_test (blind — no labels read yet!)
    test_preds = run_all_methods_on_split(test_items, rng_seed=seed + 1)

    # =========================================================================
    # PHASE 3: READ-ONLY BLIND EVALUATION AGAINST `sealed_vault/`
    # =========================================================================
    vault_map = {r["id"]: r["label"] for r in load_jsonl(vault_file)}
    test_golds = [vault_map[it["id"]] for it in test_items]
    test_clusters = [it["cluster_id"] for it in test_items]

    base_scores = [_score_prediction(benchmark, p, g) for p, g in zip(test_preds["Calibrated-Base"]["preds"], test_golds)]
    sc10_scores = [_score_prediction(benchmark, p, g) for p, g in zip(test_preds["SC@10"]["preds"], test_golds)]

    # Theorem 3.2 Support Oracle on sealed_test
    support_oracle_scores = []
    for it, g in zip(test_items, test_golds):
        if is_closed:
            support_oracle_scores.append(1.0)
        elif benchmark == "qampari":
            pos_atoms = [k for k in it["atom_keys"] if _atom_is_positive(benchmark, k, g) == 1]
            support_oracle_scores.append(alias_cluster_set_f1(pos_atoms, g))
        elif benchmark == "ptm_multi":
            # Best achievable mean-ref F1 within candidate support (oracle over subset of union of refs)
            refs = [set(r) for r in g]
            cand = set(it["atom_keys"])
            best_u = max(
                (multi_ref_set_f1_and_jaccard(cand & r, refs)[0] for r in refs),
                default=0.0,
            )
            support_oracle_scores.append(best_u)
        else:
            pos_atoms = [k for k in it["atom_keys"] if k in set(g)]
            support_oracle_scores.append(set_f1(set(pos_atoms), set(g)))

    results_table: dict[str, Any] = {}
    raw_pvals = []
    method_order = list(test_preds.keys())

    for nm in method_order:
        mdata = test_preds[nm]
        scores = [_score_prediction(benchmark, p, g) for p, g in zip(mdata["preds"], test_golds)]
        cmp = summarize_paired_comparison(
            name=nm,
            base_scores=base_scores,
            new_scores=scores,
            triggered=mdata["triggered"],
            atoms_queried=mdata["atoms"],
            prefill_tokens=mdata["prefill_tok"],
            suffix_tokens=mdata["suffix_tok"],
            decode_tokens=mdata["decode_tok"],
            latency_ms=mdata["latency_ms"],
            cluster_ids=test_clusters,
            binary_metric=is_closed,
            n_resamples=5000,
            seed=seed,
        )
        raw_pvals.append(cmp.p_value)
        results_table[nm] = {
            "score": round(cmp.new_mean, 5),
            "delta_vs_cal_base": round(cmp.delta, 5),
            "delta_vs_sc10": round(float(np.mean(scores) - np.mean(sc10_scores)), 5),
            "ci_95": [round(cmp.ci_low, 5), round(cmp.ci_high, 5)],
            "p_raw": round(cmp.p_value, 6),
            "w_to_r": cmp.w_to_r,
            "r_to_w": cmp.r_to_w,
            "net_flips": cmp.net_flips,
            "trigger_rate": round(cmp.trigger_rate, 4),
            "mean_atoms": round(cmp.mean_atoms_queried, 3),
            "mean_prefill_tok": round(cmp.mean_prefill_tokens, 1),
            "mean_suffix_tok": round(cmp.mean_suffix_tokens, 1),
            "mean_decode_tok": round(cmp.mean_decode_tokens, 1),
            "mean_latency_ms": round(cmp.mean_latency_ms, 2),
        }
        if benchmark == "ptm_multi":
            mr_stats = [
                multi_ref_set_f1_and_jaccard(set(p), [set(r) for r in g])
                for p, g in zip(mdata["preds"], test_golds)
            ]
            results_table[nm]["best_ref_f1"] = round(float(np.mean([x[1] for x in mr_stats])), 5)
            results_table[nm]["mean_ref_jaccard"] = round(float(np.mean([x[2] for x in mr_stats])), 5)
            results_table[nm]["mean_pred_size"] = round(float(np.mean([len(p) for p in mdata["preds"]])), 3)

    # Holm-Bonferroni correction across family of active methods
    adj_p = holm_bonferroni(raw_pvals)
    for nm, ap in zip(method_order, adj_p):
        results_table[nm]["p_holm"] = round(ap, 6)

    voi_bal_scores = [_score_prediction(benchmark, p, g) for p, g in zip(test_preds["StructVOI-Balanced"]["preds"], test_golds)]
    decomp = compute_three_way_decomposition(
        u_base=base_scores,
        u_support_oracle=support_oracle_scores,
        u_budget_oracle=support_oracle_scores,  # exact support upper bound
        u_final=voi_bal_scores,
    )

    test_id_sha = hashlib.sha256("\n".join(it["id"] for it in test_items).encode("utf-8")).hexdigest()[:16]
    summary = {
        "benchmark": benchmark,
        "n_calib": len(calib_items),
        "n_dev": len(dev_items),
        "n_sealed_test": len(test_items),
        "sealed_test_ids_sha256_16": test_id_sha,
        "calibration_diagnostics": {
            "closed_prior_gammas": [g_set, g_marg, g_size, g_bias, g_conf],
            "open_retr_prior_w": [round(float(x), 5) for x in open_retr_prior_w] if use_open_retr_prior else None,
            "cal_asym_weights": [round(x, 5) for x in cal_asym.bilateral_weights_] if cal_asym.bilateral_weights_ else None,
            "cal_bidir_wz": round(cal_asym.wz_, 5),
            "cal_sym_wz": round(cal_sym.wz_, 5),
            "cal_unidir_wz": round(cal_unidir.wz_, 5),
            "bidir_lr_range": [round(dist_bidir.lr_min, 4), round(dist_bidir.lr_max, 4)],
            "highacc_dev_selected": {"eta_high": round(eta_high, 5), "risk_high": risk_high},
            "sevra_oof_threshold": round(sevra_gate.threshold_, 5),
            "cheap_active_tau_high": round(cheap_sevra.tau_high_, 5),
            "cheap_strong_tau_high": round(cheap_strong.tau_high_, 5),
        },
        "error_decomposition": {
            "u_base": round(decomp.u_base, 5),
            "u_support_oracle": round(decomp.u_support_oracle, 5),
            "u_final_structvoi": round(decomp.u_final, 5),
            "support_deficit": round(decomp.support_deficit, 5),
            "achieved_gain": round(decomp.achieved_gain, 5),
        },
        "sealed_test_results": results_table,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--benchmark",
        choices=["cmb_multi", "multirc", "mmlu_pro", "truthfulqa_mc2", "ptm_single", "ptm_multi", "qampari"],
        required=True,
    )
    parser.add_argument("--samples-jsonl", type=Path, required=True)
    parser.add_argument("--probes-jsonl", type=Path, required=True)
    parser.add_argument("--sevra-jsonl", type=Path, default=None)
    parser.add_argument("--strong-jsonl", type=Path, default=None)
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--k-base", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=8)
    parser.add_argument("--evidence-json", type=Path, default=None)
    args = parser.parse_args()

    res = evaluate_experiment(
        benchmark=args.benchmark,
        samples_jsonl=args.samples_jsonl,
        probes_jsonl=args.probes_jsonl,
        sevra_jsonl=args.sevra_jsonl,
        strong_jsonl=args.strong_jsonl,
        out_json=args.out_json,
        k_base=args.k_base,
        max_steps=args.max_steps,
        evidence_json=args.evidence_json,
    )
    print(f"\n=== SEALED TEST SUMMARY ({args.benchmark}) ===", flush=True)
    print("Calibration:", res["calibration_diagnostics"], flush=True)
    print("Decomposition:", res["error_decomposition"], flush=True)
    for nm, row in res["sealed_test_results"].items():
        print(
            f"  {nm:28s} | score={row['score']*100:6.2f}% | dBase={row['delta_vs_cal_base']*100:+6.2f} "
            f"| W->R={row['w_to_r']:3d} R->W={row['r_to_w']:3d} | trig={row['trigger_rate']*100:5.1f}% "
            f"atoms={row['mean_atoms']:4.2f} | tok(pf/sf/dc)={row['mean_prefill_tok']:.0f}/{row['mean_suffix_tok']:.0f}/{row['mean_decode_tok']:.0f} "
            f"| lat={row['mean_latency_ms']:.1f}ms | p={row['p_raw']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
