"""Comprehensive unit & theorem tests for StructVOI v5 rebuttal optimizations."""

from __future__ import annotations

import itertools

import numpy as np

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import (
    AdaptiveStepRecord,
    ConditionalResidualCalibrator,
    SequentialProbeCalibrator,
    VerifierDistribution,
)
from structvoi.core.decoder import (
    decode_closed_set_map,
    decode_closed_set_risk_adjusted,
    decode_open_set_gfm,
    decode_open_set_gfm_risk_adjusted,
)
from structvoi.core.evoi import (
    StructVOIController,
    exact_constrained_f1_evoi,
    exact_em_evoi,
    exact_f1_evoi,
    exact_f1_evoi_batch,
)
from structvoi.core.multistep import (
    exact_em_pair_simultaneous_evoi,
    exact_em_two_step_adaptive_values,
    exact_finite_horizon_em_dp,
)
from structvoi.eval.blind_eval import (
    analyze_harmful_flips,
    compute_budget_limited_oracle_closed,
    compute_budget_limited_oracle_open,
    compute_selective_abstention_curve,
    compute_two_draft_oracle_analysis,
)


def _all_legal_sets(m: int, min_size: int = 2) -> list[frozenset[int]]:
    out = []
    for k in range(min_size, m + 1):
        for comb in itertools.combinations(range(m), k):
            out.append(frozenset(comb))
    return out


def _set_f1(a: frozenset[int], y: frozenset[int]) -> float:
    if not a and not y:
        return 1.0
    if not a or not y:
        return 0.0
    return 2.0 * len(a & y) / (len(a) + len(y))


def test_risk_adjusted_em_evoi_matches_bruteforce_decoder_all_steps_and_lambdas() -> None:
    """Exact match (< 1e-12) between anchored risk-adjusted EM EVOI and risk-adjusted decoder at t=0 & t>=1."""
    rng = np.random.default_rng(101)
    m = 5
    legal_sets = _all_legal_sets(m, min_size=2)
    probs = rng.dirichlet(np.ones(len(legal_sets)))
    belief = ClosedSetBelief([f"opt_{i}" for i in range(m)], legal_sets, probs)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.1, sigma1=1.0, mu0=-0.9, sigma0=1.0, n_bins=41)

    # Test BOTH t=0 anchor (argmax b) AND arbitrary multi-step anchor (NOT argmax b!)
    a_map, _ = decode_closed_set_map(belief)
    # Pick a non-MAP anchor (e.g., second or fifth ranked set)
    order = np.argsort(-belief.probs)
    a_non_map = legal_sets[int(order[2])]
    assert a_non_map != a_map

    for anc in (a_map, a_non_map):
        for lam in (0.0, 0.2, 0.6, 1.5):
            _, prior_risk_val, _ = decode_closed_set_risk_adjusted(
                belief, anchor_action=anc, risk_lambda=lam
            )
            for v in range(m):
                pv = belief.marginal(v)
                exp_post = 0.0
                for i in range(dist.num_bins):
                    pz = pv * float(dist.w1[i]) + (1.0 - pv) * float(dist.w0[i])
                    if pz <= 0.0:
                        continue
                    post_b = belief.update(v, float(dist.lr[i]))
                    _, post_risk_val, _ = decode_closed_set_risk_adjusted(
                        post_b, anchor_action=anc, risk_lambda=lam
                    )
                    exp_post += pz * post_risk_val
                brute = max(0.0, exp_post - prior_risk_val)
                closed = exact_em_evoi(belief, v, dist, risk_lambda=lam, anchor_action=anc)
                assert abs(closed - brute) < 1e-12, f"Mismatch lam={lam}, anc={anc}: {closed} vs {brute}"


def test_risk_adjusted_f1_evoi_matches_2_to_m_bruteforce_all_steps_and_lambdas() -> None:
    """Exact match (< 1e-12) between anchored Set-F1 EVOI (single & batch) and 2^m brute-force risk-adjusted decoder."""
    rng = np.random.default_rng(202)
    m = 5
    marginals = rng.uniform(0.12, 0.88, size=m)
    belief = OpenSetBelief([f"h_{i}" for i in range(m)], marginals)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.3, sigma1=1.0, mu0=-1.0, sigma0=1.0, n_bins=31)

    a_opt, _ = decode_open_set_gfm(belief, k_min=1)
    # Arbitrary non-optimal anchor from an earlier step
    a_earlier = frozenset({0, 3}) if frozenset({0, 3}) != a_opt else frozenset({1, 4})

    for anc in (a_opt, a_earlier):
        for lam in (0.0, 0.15, 0.45):
            _, prior_risk_val, _ = decode_open_set_gfm_risk_adjusted(
                belief, anchor_action=anc, risk_lambda=lam, k_min=1
            )
            batch_vals = exact_f1_evoi_batch(
                belief, list(range(m)), [dist] * m, risk_lambda=lam, k_min=1, anchor_action=anc
            )
            for v in range(m):
                pv = belief.marginal(v)
                exp_post = 0.0
                for i in range(dist.num_bins):
                    pz = pv * float(dist.w1[i]) + (1.0 - pv) * float(dist.w0[i])
                    if pz <= 0.0:
                        continue
                    post_b = belief.update(v, float(dist.lr[i]))
                    _, post_risk_val, _ = decode_open_set_gfm_risk_adjusted(
                        post_b, anchor_action=anc, risk_lambda=lam, k_min=1
                    )
                    exp_post += pz * post_risk_val
                brute = max(0.0, exp_post - prior_risk_val)
                single = exact_f1_evoi(
                    belief, v, dist, risk_lambda=lam, k_min=1, anchor_action=anc
                )
                assert abs(single - brute) < 1e-12, f"Single F1 mismatch lam={lam}: {single} vs {brute}"
                assert abs(batch_vals[v] - brute) < 1e-12, f"Batch F1 mismatch lam={lam}: {batch_vals[v]} vs {brute}"


def test_constrained_f1_evoi_dispatches_and_matches_bruteforce_independent_sets() -> None:
    """When incompat_edges is non-empty, exact_f1_evoi uses exact constrained MWIS (not unconstrained Top-k)."""
    rng = np.random.default_rng(303)
    m = 5
    marginals = np.array([0.85, 0.80, 0.55, 0.45, 0.25], dtype=np.float64)
    incompat = [(0, 1), (2, 3)]
    belief = OpenSetBelief([f"h{i}" for i in range(m)], marginals, incompat_edges=incompat)
    dist = VerifierDistribution.from_binary_channel(tpr=0.82, fpr=0.18)

    # Enumerate all legal non-empty independent sets
    legal_indep = []
    for mask in range(1, 1 << m):
        s = frozenset(i for i in range(m) if mask & (1 << i))
        if all(not (u in s and v in s) for u, v in incompat):
            legal_indep.append(s)

    def exact_indep_val(b: OpenSetBelief) -> float:
        return max(b.exact_expected_f1(s) for s in legal_indep)

    prior_v = exact_indep_val(belief)
    for v in range(m):
        pv = belief.marginal(v)
        exp_post = 0.0
        for i in range(dist.num_bins):
            pz = pv * float(dist.w1[i]) + (1.0 - pv) * float(dist.w0[i])
            post_b = belief.update(v, float(dist.lr[i]))
            exp_post += pz * exact_indep_val(post_b)
        brute = max(0.0, exp_post - prior_v)
        got = exact_f1_evoi(belief, v, dist, risk_lambda=0.0, k_min=1)
        got_direct = exact_constrained_f1_evoi(belief, v, dist, risk_lambda=0.0, k_min=1)
        assert abs(got - brute) < 1e-12
        assert abs(got_direct - brute) < 1e-12


def test_controller_risk_aware_decoder_matches_penalty_threshold() -> None:
    """When risk_lambda > 0, StructVOIController uses penalty-aware switching rule (not ordinary MAP)."""
    legal = [frozenset({0, 1}), frozenset({0, 2}), frozenset({1, 2})]
    # Initial belief: a0 = {0, 1} with prob 0.48, runner-up {0, 2} with prob 0.42
    belief = ClosedSetBelief(["A", "B", "C"], legal, np.array([0.48, 0.42, 0.10]))
    dist = VerifierDistribution.from_binary_channel(tpr=0.85, fpr=0.15)

    # Suppose probing atom 1 returns moderate negative LR = 0.78:
    # New unnormalized probs: {0,1}: 0.48*0.78 = 0.3744, {0,2}: 0.42, {1,2}: 0.078
    # Ratio p({0,2}) / p({0,1}) = 0.42 / 0.3744 = 1.1218
    # Ordinary MAP switches to {0,2} (1.1218 > 1.0),
    # Risk-aware decoder with risk_lambda=0.30 MUST stay at {0,1} (1.1218 < 1.30)!
    ctrl_risk = StructVOIController(risk_lambda=0.30, cost_eta=0.0, max_steps=1, risk_aware_decode=True)
    ctrl_map = StructVOIController(risk_lambda=0.30, cost_eta=0.0, max_steps=1, risk_aware_decode=False)

    res_risk = ctrl_risk.run(belief, lambda v, b: 0.78, lambda v, b: dist, cost_prefill=0.0, cost_suffix=0.0)
    res_map = ctrl_map.run(belief, lambda v, b: 0.78, lambda v, b: dist, cost_prefill=0.0, cost_suffix=0.0)

    assert res_risk.queried_atoms == [1]
    assert res_risk.final_action == frozenset({0, 1})
    assert res_risk.unpenalized_action == frozenset({0, 2})
    assert res_map.final_action == frozenset({0, 2})


def test_martingale_alignment_and_continuous_discrete_consistency() -> None:
    """Martingale-aligned calibrator enforces E_P0[lr_cont] == 1 and exact bin-mean fidelity."""
    rng = np.random.default_rng(404)
    n = 4000
    p_base = rng.beta(1.5, 3.0, size=n)  # Skewed priors
    z_sig = rng.normal(0.0, 1.3, size=n)
    logits = np.log(p_base / (1.0 - p_base)) + 1.1 * z_sig
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
    z_probe = z_sig + 0.6 * np.log(p_base / (1.0 - p_base)) + 0.9 + rng.normal(0.0, 0.4, size=n)

    cal = ConditionalResidualCalibrator(
        l2_reg=1e-2, n_bins=20, use_exact_prior_offset=True, enforce_martingale_lr=True, n_prior_strata=3
    ).fit(p_base, z_probe, y)

    audit = cal.audit_calibration(p_base, z_probe, y, use_raw_p_as_prior=True)
    # Continuous model-implied E_P0[lr_cont] == 1 to machine precision!
    assert abs(audit["model_E_P0_lr"] - 1.0) < 1e-10
    # Quadrature bin ratios match continuous P0-weighted bin means with zero S0/S1 distortion!
    assert audit["quadrature_bin_max_rel_discrepancy"] < 1e-7
    # Empirical held-out / sample E_P0[lr] close to 1
    assert 0.85 <= audit["empirical_E_P0_lr"] <= 1.15
    # Posterior NLL strictly improves over prior NLL
    assert audit["post_nll"] < audit["prior_nll"] - 0.05
    # Prior strata channels exist and stay valid
    d_lo = cal.get_verifier_distribution(p_prior=0.10)
    d_hi = cal.get_verifier_distribution(p_prior=0.85)
    assert abs(float(np.sum(d_lo.w0 * d_lo.lr)) - 1.0) < 1e-12
    assert abs(float(np.sum(d_hi.w0 * d_hi.lr)) - 1.0) < 1e-12


def test_sequential_probe_calibrator_detects_correlated_step_overconfidence() -> None:
    """When step-2/step-3 probes share correlated verifier errors, SequentialProbeCalibrator tempers tau_t < 1."""
    rng = np.random.default_rng(505)
    # Create synthetic adaptive step records where step 0 is calibrated (tau=1.0),
    # while step 1 & step 2 have redundant/overconfident raw log-LRs (true scale ~ 0.45 and 0.25)
    p_base = rng.uniform(0.2, 0.8, size=1200)
    z = rng.normal(0.0, 1.5, size=1200)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(np.log(p_base / (1.0 - p_base)) + 1.0 * z))))
    base_cal = ConditionalResidualCalibrator(l2_reg=1e-2, use_exact_prior_offset=True).fit(p_base, z, y)

    recs_cal: list[AdaptiveStepRecord] = []
    recs_test: list[AdaptiveStepRecord] = []
    true_scales = {0: 1.0, 1: 0.40, 2: 0.20}
    for split_recs, n_per_step in ((recs_cal, 400), (recs_test, 400)):
        for st, sc in true_scales.items():
            pb = rng.uniform(0.25, 0.75, size=n_per_step)
            raw_llr = rng.normal(0.0, 2.0, size=n_per_step)
            logits = np.log(pb / (1.0 - pb)) + sc * raw_llr
            ys = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits)))
            for i in range(n_per_step):
                split_recs.append(
                    AdaptiveStepRecord(
                        step=st,
                        p_before=float(pb[i]),
                        p_initial=float(pb[i]),
                        base_log_lr=float(raw_llr[i]),
                        y_true=int(ys[i]),
                    )
                )

    seq_cal = SequentialProbeCalibrator(base_cal, max_steps=3, l2_shrink_to_one=0.01).fit_from_step_records(recs_cal)
    assert seq_cal.step_taus_[0] > seq_cal.step_taus_[1] > seq_cal.step_taus_[2]
    assert seq_cal.step_taus_[2] < 0.45

    audit = seq_cal.audit_adaptive_steps(recs_test)
    # Tempered NLL and ECE must strictly beat untempered on step 2 and step 3+!
    assert audit["buckets"]["step_2"]["tempered_post_nll"] < audit["buckets"]["step_2"]["untempered_post_nll"] - 0.02
    assert audit["buckets"]["step_3_plus"]["tempered_post_nll"] < audit["buckets"]["step_3_plus"]["untempered_post_nll"] - 0.05
    assert audit["buckets"]["step_3_plus"]["tempered_post_ece"] < audit["buckets"]["step_3_plus"]["untempered_post_ece"]

    # Also test cross-probe shared query-level bias debiasing (gamma_t > 0)
    recs_bias_cal: list[AdaptiveStepRecord] = []
    recs_bias_test: list[AdaptiveStepRecord] = []
    for split_recs, n_q in ((recs_bias_cal, 500), (recs_bias_test, 500)):
        for _ in range(n_q):
            shared_b = float(rng.normal(0.0, 1.5))
            prev_s = []
            for st in range(3):
                pb = float(rng.uniform(0.3, 0.7))
                yv = int(rng.uniform() < pb)
                # Signal + strong shared query-level verifier bias
                raw_llr = 1.2 * (2 * yv - 1) + shared_b + float(rng.normal(0.0, 0.5))
                split_recs.append(
                    AdaptiveStepRecord(
                        step=st,
                        p_before=pb,
                        p_initial=pb,
                        base_log_lr=raw_llr,
                        y_true=yv,
                        mean_prev_log_lr=float(np.mean(prev_s)) if prev_s else 0.0,
                    )
                )
                prev_s.append(raw_llr)
    seq_bias = SequentialProbeCalibrator(base_cal, max_steps=3, l2_shrink_to_one=0.01).fit_from_step_records(recs_bias_cal)
    assert seq_bias.step_gammas_[0] == 0.0
    assert seq_bias.step_gammas_[1] > 0.25 and seq_bias.step_gammas_[2] > 0.35
    b_audit = seq_bias.audit_adaptive_steps(recs_bias_test)
    assert b_audit["buckets"]["step_2"]["tempered_post_nll"] < b_audit["buckets"]["step_2"]["untempered_post_nll"] - 0.08
    assert b_audit["buckets"]["step_3_plus"]["tempered_post_nll"] < b_audit["buckets"]["step_3_plus"]["untempered_post_nll"] - 0.10


def test_multistep_exact_2step_matches_dp_and_beats_heuristic_on_complementarity_and_redundancy() -> None:
    """Exact 2-step adaptive EM matches exact DP to 1e-12, detects 2-atom complementarity, and prices redundancy."""
    # 1. Exact agreement between 2-step adaptive EM and exact finite-horizon DP (max_steps=2, full bins)
    rng = np.random.default_rng(606)
    m = 4
    legal = _all_legal_sets(m, min_size=2)
    probs = rng.dirichlet(np.ones(len(legal)))
    belief = ClosedSetBelief(["A", "B", "C", "D"], legal, probs)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.2, sigma1=1.0, mu0=-0.9, sigma0=1.0, n_bins=11)

    for lam in (0.0, 0.25):
        a0, _ = decode_closed_set_map(belief)
        g2 = exact_em_two_step_adaptive_values(
            belief, list(range(m)), lambda v, b: dist, lambda v, b: dist,
            cost_suffix=0.05, cost_eta=0.20, risk_lambda=lam, anchor_action=a0,
        )
        dp_plan = exact_finite_horizon_em_dp(
            belief, list(range(m)), lambda st: (lambda v, b: dist),
            cost_prefill=0.20, cost_suffix=0.05, cost_eta=0.20, max_steps=2,
            risk_lambda=lam, anchor_action=a0, compress_bins=None,
        )
        best_2step_net = max(g2.values()) - 0.20 * (0.20 + 0.05)
        # If best 2-step net > 0, DP net value must match identically!
        if best_2step_net > 0:
            assert abs(dp_plan.optimal_net_value_after_prefill - best_2step_net) < 1e-12
            assert dp_plan.should_open_cache is True

    # 2. Exact 2-atom simultaneous EVOI matches brute-force 2-atom expectation
    for u, v in ((0, 1), (1, 3)):
        sim_val = exact_em_pair_simultaneous_evoi(belief, u, v, dist, dist, risk_lambda=0.2)
        a0, _ = decode_closed_set_map(belief)
        _, v0, _ = decode_closed_set_risk_adjusted(belief, anchor_action=a0, risk_lambda=0.2)
        exp_p = 0.0
        for i in range(dist.num_bins):
            pu = belief.marginal(u)
            p_zi = pu * float(dist.w1[i]) + (1.0 - pu) * float(dist.w0[i])
            b_i = belief.update(u, float(dist.lr[i]))
            pv_i = b_i.marginal(v)
            for j in range(dist.num_bins):
                p_zj = pv_i * float(dist.w1[j]) + (1.0 - pv_i) * float(dist.w0[j])
                b_ij = b_i.update(v, float(dist.lr[j]))
                _, vij, _ = decode_closed_set_risk_adjusted(b_ij, anchor_action=a0, risk_lambda=0.2)
                exp_p += p_zi * p_zj * vij
        assert abs(sim_val - max(0.0, exp_p - v0)) < 1e-12

    # 3. Complementarity Witness: 1-step EVOI == 0 for ALL atoms, yet 2-step exact lookahead & DP > 0!
    # Legal sets: {0, 1} has prob 0.72, {2, 3} has prob 0.28 (differ on 4 atoms!).
    # Binary verifier tpr=0.70, fpr=0.30 -> lr in [0.4286, 2.3333].
    # 1 probe alone: 0.72 * 0.4286 = 0.3086 > 0.28 -> CANNOT flip in 1 step! EVOI_1 == 0 for all atoms!
    # 2 probes (e.g. atom 0 negative AND atom 2 positive): 0.28 * 2.3333 = 0.6533 > 0.3086 -> FLIPS!
    comp_belief = ClosedSetBelief(
        ["A", "B", "C", "D"], [frozenset({0, 1}), frozenset({2, 3})], np.array([0.72, 0.28])
    )
    comp_dist = VerifierDistribution.from_binary_channel(tpr=0.70, fpr=0.30)
    for v in range(4):
        assert exact_em_evoi(comp_belief, v, comp_dist) == 0.0

    ctrl_1step = StructVOIController(cost_eta=0.05, max_steps=2, lookahead_mode="discounted_1step")
    ctrl_2step = StructVOIController(cost_eta=0.05, max_steps=2, lookahead_mode="exact_2step")
    ctrl_dp = StructVOIController(cost_eta=0.05, max_steps=2, lookahead_mode="exact_dp", dp_compress_bins=None)

    # True answer is {2, 3}: atom 0/1 give negative lr[0], atom 2/3 give positive lr[1]
    def comp_probe(v: int, _b: ClosedSetBelief) -> float:
        return float(comp_dist.lr[0] if v in (0, 1) else comp_dist.lr[1])

    r1 = ctrl_1step.run(comp_belief, comp_probe, lambda v, b: comp_dist, cost_prefill=0.2, cost_suffix=0.05)
    r2 = ctrl_2step.run(comp_belief, comp_probe, lambda v, b: comp_dist, cost_prefill=0.2, cost_suffix=0.05)
    rdp = ctrl_dp.run(comp_belief, comp_probe, lambda v, b: comp_dist, cost_prefill=0.2, cost_suffix=0.05)

    assert not r1.opened_prefix_cache  # Blind to 2-atom complementarity!
    assert r2.opened_prefix_cache and r2.final_action == frozenset({2, 3})
    assert rdp.opened_prefix_cache and rdp.final_action == frozenset({2, 3})

    # 4. Redundancy Witness: {0, 1} prob 0.55 vs {2, 3} prob 0.45 with strong oracle-like channel tpr=0.95, fpr=0.05
    # All 4 atoms split the exact same pair! After probing atom 0, remaining EVOI is tiny (~0.02),
    # whereas Eq. (9) sums e_0 + 0.85 * e_1 ≈ 1.85 * e_0 (massively overestimating!).
    red_belief = ClosedSetBelief(
        ["A", "B", "C", "D"], [frozenset({0, 1}), frozenset({2, 3})], np.array([0.55, 0.45])
    )
    red_dist = VerifierDistribution.from_binary_channel(tpr=0.95, fpr=0.05)
    e1_red = exact_em_evoi(red_belief, 0, red_dist)
    g2_red = exact_em_two_step_adaptive_values(
        red_belief, [0, 1, 2, 3], lambda v, b: red_dist, lambda v, b: red_dist,
        cost_suffix=0.05, cost_eta=1.0,
    )
    heuristic_sum = e1_red + 0.85 * e1_red
    assert g2_red[0] < 0.70 * heuristic_sum  # Exact 2-step exposes huge redundancy!


def test_two_draft_oracle_budget_oracle_harmful_flips_and_abstention() -> None:
    """Verify 2-draft oracle analysis, exact T-step budget oracle, harmful flip breakdown, & abstention curve."""
    # 1. Two-draft oracle exceeds max(mean(weak), mean(strong)) when drafts succeed on different examples!
    weak = [1, 1, 0, 0, 0, 0]       # mean 2/6 = 0.333
    strong = [0, 0, 1, 1, 0, 0]     # mean 2/6 = 0.333 -> 2-draft oracle = 4/6 = 0.667!
    method = [1, 0, 1, 1, 1, 1]     # mean 5/6 = 0.833 (fixes BOTH cases where both drafts were wrong!)
    td = compute_two_draft_oracle_analysis(weak, strong, method, binary_metric=True, n_resamples=500)
    assert abs(td.two_draft_oracle_mean - 4.0 / 6.0) < 1e-12
    assert td.both_drafts_wrong_count == 2
    assert td.both_drafts_wrong_fixed_count == 2
    assert abs(td.both_drafts_wrong_recovery_rate - 1.0) < 1e-12
    assert td.w_to_r_vs_strong == 3 and td.r_to_w_vs_strong == 0

    # 2. Exact T-step budget-limited oracle (Closed-Set & Open-Set)
    legal = _all_legal_sets(4, min_size=2)
    probs = np.full(len(legal), 0.02)
    probs[legal.index(frozenset({0, 1}))] = 0.60
    probs[legal.index(frozenset({0, 2}))] = 0.25
    probs[legal.index(frozenset({2, 3}))] = 0.03
    b_cl = ClosedSetBelief(["A", "B", "C", "D"], legal, probs)
    # Gold = {2, 3} differs from {0, 1} on {0, 1, 2, 3} and from {0, 2} on {0, 3}:
    # Revealing just atom 0 (y_0 = 0) eliminates BOTH {0, 1} and {0, 2}, making {2, 3} win in 1 step!
    assert compute_budget_limited_oracle_closed(b_cl, frozenset({2, 3}), budget=0) == 0.0
    assert compute_budget_limited_oracle_closed(b_cl, frozenset({2, 3}), budget=1) == 1.0

    # Open-set budget oracle must be monotonically non-decreasing in T and bounded by support oracle
    b_op = OpenSetBelief([f"h{i}" for i in range(6)], np.array([0.85, 0.70, 0.35, 0.30, 0.25, 0.15]))
    gold_op = frozenset({0, 2, 4})
    u0 = compute_budget_limited_oracle_open(b_op, gold_op, budget=0, k_min=1)
    u1 = compute_budget_limited_oracle_open(b_op, gold_op, budget=1, k_min=1)
    u3 = compute_budget_limited_oracle_open(b_op, gold_op, budget=3, k_min=1)
    assert u0 <= u1 + 1e-12 and u1 <= u3 + 1e-12 and u3 <= 1.0 + 1e-12

    # 3. Harmful-flip error-type breakdown & incompatibility check
    hb = analyze_harmful_flips(
        base_preds=[{"A", "B"}, {"A", "B"}, {"A", "B"}, {"A"}],
        final_preds=[{"A", "B", "C"}, {"A"}, {"A", "C"}, {"A", "B"}],
        golds=[{"A", "B"}, {"A", "B"}, {"A", "B"}, {"A", "B"}],
        base_scores=[1.0, 1.0, 1.0, 0.0],
        final_scores=[0.0, 0.0, 0.0, 1.0],
        incompat_name_pairs=[("A", "C")],
    )
    assert hb.n_harmful_flips == 3
    assert hb.false_inclusion_only == 1
    assert hb.false_exclusion_only == 1
    assert hb.mixed_inclusion_and_exclusion == 1
    assert hb.incompatibility_violations == 2

    # 4. Selective abstention curve: higher expected utility must yield higher realized utility
    curve = compute_selective_abstention_curve(
        expected_utilities=[0.95, 0.90, 0.85, 0.40, 0.30, 0.20],
        realized_scores=[1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        coverage_targets=(1.0, 0.5),
    )
    assert abs(curve[0]["realized_utility_accepted"] - 0.5) < 1e-12
    assert abs(curve[1]["realized_utility_accepted"] - 1.0) < 1e-12


def test_noncollapsible_prior_slope_fixes_jensen_tilt_and_preserves_echo_collapse() -> None:
    """Verify Upgrade A: free beta_p >= 1 fixes logistic non-collapsibility distortion while preserving echo collapse."""
    rng = np.random.default_rng(20261227)
    n_cal, n_te = 4000, 4000

    # DGP where marginal prior P(Y=1 | p) == p is well-calibrated, and conditional signal z is strong:
    # Under logit P(Y=1 | p, z) = beta_true * logit(p) + 2.2 * z, beta_true > 1 restores marginal calibration!
    def sample_dgp(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        lp_true = rng.normal(0.0, 1.6, size=n)
        z = rng.normal(0.0, 1.0, size=n)
        # True conditional model with strong verifier signal w_z = 2.2
        w_z = 2.2
        beta_true = float(np.sqrt(1.0 + (np.pi / 8.0) * (w_z ** 2)))  # ~ 1.70
        y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(beta_true * lp_true + w_z * z))))
        p_marg = 1.0 / (1.0 + np.exp(-lp_true))  # Calibrated marginal prior!
        return p_marg, z, y

    p_c, z_c, y_c = sample_dgp(n_cal)
    p_t, z_t, y_t = sample_dgp(n_te)

    cal_fixed = ConditionalResidualCalibrator(
        l2_reg=0.01, use_exact_prior_offset=True, enforce_martingale_lr=True, fit_noncollapsible_prior_slope=False
    ).fit(p_c, z_c, y_c)
    cal_nc = ConditionalResidualCalibrator(
        l2_reg=0.01, use_exact_prior_offset=True, enforce_martingale_lr=True, fit_noncollapsible_prior_slope=True, n_prior_strata=3
    ).fit(p_c, z_c, y_c)

    assert cal_nc.prior_slope_beta_ > 1.35, f"Expected beta_p > 1.35, got {cal_nc.prior_slope_beta_}"
    aud_fixed = cal_fixed.audit_calibration(p_t, z_t, y_t, use_raw_p_as_prior=True)
    aud_nc = cal_nc.audit_calibration(p_t, z_t, y_t, use_raw_p_as_prior=True)
    assert aud_nc["post_nll"] < aud_fixed["post_nll"] - 0.01
    assert aud_nc["post_ece"] < aud_fixed["post_ece"] - 0.01
    # High-prior stratum E_P0[LR] must no longer collapse << 1
    high_fixed = aud_fixed["prior_strata"][-1]["empirical_E_P0_lr"]
    high_nc = aud_nc["prior_strata"][-1]["empirical_E_P0_lr"]
    assert abs(high_nc - 1.0) < abs(high_fixed - 1.0)

    # Echo-chamber collapse guarantee: zero orthogonal signal => delta_beta_p == 0 and uninformative dist!
    z_echo = 0.9 * np.log(p_c / (1.0 - p_c)) + rng.normal(0.0, 1.0, size=n_cal)
    y_echo = rng.binomial(1, p_c)
    cal_echo = ConditionalResidualCalibrator(
        l2_reg=0.05, use_exact_prior_offset=True, fit_noncollapsible_prior_slope=True
    ).fit(p_c, z_echo, y_echo)
    assert cal_echo.wz_ < 0.05
    if cal_echo.wz_ < 1e-3:
        assert cal_echo.delta_beta_p_ == 0.0


def test_exact_fbeta_evoi_matches_2_to_m_bruteforce_for_asymmetric_beta_and_lambda() -> None:
    """Verify exact Set-F_beta decoder & EVOI match 2^m brute force to <1e-11 for beta=0.5, 2.0 and lambda>=0."""
    m = 5
    marginals = np.array([0.82, 0.58, 0.41, 0.25, 0.14], dtype=np.float64)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.3, sigma1=1.0, mu0=-1.1, sigma0=1.0, n_bins=9)
    all_sets = [
        frozenset(i for i in range(m) if (mask & (1 << i)))
        for mask in range(1, 1 << m)
    ]

    def exact_fbeta(a: frozenset[int], y: frozenset[int], beta: float) -> float:
        if not a and not y:
            return 1.0
        if not a or not y:
            return 0.0
        b2 = beta * beta
        return (1.0 + b2) * len(a & y) / (b2 * len(y) + len(a))

    def brute_u_risk(marg: np.ndarray, a: frozenset[int], anc: frozenset[int], beta: float, rl: float) -> float:
        pen = rl * (1.0 - exact_fbeta(a, anc, beta))
        tot = 0.0
        for mask in range(1 << m):
            prob = 1.0
            y = frozenset(i for i in range(m) if (mask & (1 << i)))
            for i in range(m):
                prob *= marg[i] if i in y else (1.0 - marg[i])
            tot += prob * (exact_fbeta(a, y, beta) - pen * exact_fbeta(anc, y, beta))
        return tot

    for beta in (0.5, 2.0):
        belief = OpenSetBelief([f"h{i}" for i in range(m)], marginals, f_beta=beta)
        anc, _ = decode_open_set_gfm(belief, k_min=1)
        for rl in (0.0, 0.20):
            dec_a, dec_u, _ = decode_open_set_gfm_risk_adjusted(belief, anchor_action=anc, risk_lambda=rl, k_min=1)
            bf_prior = max(brute_u_risk(marginals, a, anc, beta, rl) for a in all_sets)
            assert abs(dec_u - bf_prior) < 1e-11

            batch_e = exact_f1_evoi_batch(belief, list(range(m)), [dist] * m, risk_lambda=rl, k_min=1, anchor_action=anc)
            for v in range(m):
                p_v = marginals[v]
                exp_post = 0.0
                for b in range(dist.num_bins):
                    pz = p_v * dist.w1[b] + (1.0 - p_v) * dist.w0[b]
                    if pz <= 0:
                        continue
                    b_post = belief.update(v, float(dist.lr[b]))
                    exp_post += pz * max(brute_u_risk(b_post.marginals, a, anc, beta, rl) for a in all_sets)
                bf_evoi = max(0.0, exp_post - bf_prior)
                sc_evoi = exact_f1_evoi(belief, v, dist, risk_lambda=rl, k_min=1, anchor_action=anc)
                assert abs(sc_evoi - bf_evoi) < 1e-11
                assert abs(batch_e[v] - bf_evoi) < 1e-11


def test_heterogeneous_atom_suffix_costs_selects_higher_net_value_atom() -> None:
    """Verify StructVOIController optimizes exact EVOI(v) - eta * c_v under heterogeneous per-atom costs."""
    legal = _all_legal_sets(3, min_size=1)
    # Atoms 0 and 1 have IDENTICAL symmetric belief & EVOI, but atom 1 costs 10x less to verify!
    probs = np.zeros(len(legal))
    probs[legal.index(frozenset({0}))] = 0.45
    probs[legal.index(frozenset({1}))] = 0.45
    probs[legal.index(frozenset({2}))] = 0.10
    belief = ClosedSetBelief(["A", "B", "C"], legal, probs)
    dist = VerifierDistribution.from_binary_channel(tpr=0.85, fpr=0.15)
    ctrl = StructVOIController(risk_lambda=0.0, cost_eta=0.10, max_steps=1)
    res = ctrl.run(
        belief,
        probe_lr_fn=lambda v, b: float(dist.lr[1]),
        verifier_dist_fn=lambda v, b: dist,
        cost_prefill=0.0,
        cost_suffix=0.5,
        atom_suffix_costs=[1.0, 0.1, 1.0],
    )
    assert res.opened_prefix_cache
    assert res.queried_atoms == [1]
    assert abs(res.suffix_cost_paid - 0.1) < 1e-12
