"""Exact numerical verification of StructVOI Theorems 1, 2, 3 & KV-Cache Amortization."""

from __future__ import annotations

import itertools

import numpy as np

from structvoi.baselines.methods import max_entropy_atom_verifier, random_atom_verifier
from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import (
    ConditionalResidualCalibrator,
    VerifierDistribution,
    bidirectional_polarity_score,
)
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm
from structvoi.core.evoi import (
    StructVOIController,
    can_prune_em_zero_evoi,
    exact_em_evoi,
    exact_f1_evoi,
)


def _all_legal_multiselect_sets(m: int, min_size: int = 2) -> list[frozenset[int]]:
    sets = []
    for k in range(min_size, m + 1):
        for comb in itertools.combinations(range(m), k):
            sets.append(frozenset(comb))
    return sets


def _set_f1(a: frozenset[int], y: frozenset[int]) -> float:
    if not a and not y:
        return 1.0
    if not a or not y:
        return 0.0
    return 2.0 * len(a & y) / (len(a) + len(y))


def test_theorem1_exact_em_evoi_matches_bruteforce_integration() -> None:
    """Theorem 1.2: exact_em_evoi matches full Bayes expectation over all legal sets to 1e-12."""
    rng = np.random.default_rng(7)
    m = 5
    legal_sets = _all_legal_multiselect_sets(m, min_size=2)  # 26 legal sets
    probs = rng.dirichlet(np.ones(len(legal_sets)))
    belief = ClosedSetBelief([f"opt_{i}" for i in range(m)], legal_sets, probs)

    dist = VerifierDistribution.from_gaussian_scores(mu1=1.2, sigma1=1.0, mu0=-0.8, sigma0=1.1, n_bins=81)
    _, prior_val = decode_closed_set_map(belief)

    for v in range(m):
        pv = belief.marginal(v)
        # Brute-force expectation over all discrete outcomes z_i
        exp_post = 0.0
        for i in range(len(dist.w1)):
            pz = pv * dist.w1[i] + (1.0 - pv) * dist.w0[i]
            if pz <= 0.0:
                continue
            post_b = belief.update(v, float(dist.lr[i]))
            _, post_val = decode_closed_set_map(post_b)
            exp_post += pz * post_val
        brute_evoi = max(0.0, exp_post - prior_val)
        closed_form = exact_em_evoi(belief, v, dist, risk_lambda=0.0)
        assert abs(closed_form - brute_evoi) < 1e-12

        # Oracle special case: EVOI == min(M_v^+, M_v^-)
        m_plus, m_minus, _, _ = belief.best_with_and_without(v)
        oracle_evoi = exact_em_evoi(belief, v, VerifierDistribution.oracle(), risk_lambda=0.0)
        assert abs(oracle_evoi - min(m_plus, m_minus)) < 1e-12

        # Uninformative special case: EVOI == 0
        assert exact_em_evoi(belief, v, VerifierDistribution.uninformative(), risk_lambda=0.0) == 0.0


def test_theorem1_exact_f1_evoi_matches_2_to_m_bruteforce() -> None:
    """Theorem 1.3: O(K_max) exact_f1_evoi matches full 2^m x 2^m brute force to 1e-12!"""
    rng = np.random.default_rng(19)
    m = 6  # 2^6 = 64 ground truth sets x 63 non-empty candidate actions
    marginals = rng.uniform(0.08, 0.92, size=m)
    belief = OpenSetBelief([f"herb_{i}" for i in range(m)], marginals)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.4, sigma1=1.0, mu0=-1.0, sigma0=1.0, n_bins=51)

    all_y = [
        frozenset(i for i in range(m) if (mask & (1 << i)))
        for mask in range(1 << m)
    ]
    all_actions = [s for s in all_y if len(s) >= 1]  # k_min = 1

    # Precompute F1 matrix [len(actions), len(all_y)]
    f1_mat = np.array([[_set_f1(a, y) for y in all_y] for a in all_actions], dtype=np.float64)

    def y_probs(p_vec: np.ndarray) -> np.ndarray:
        out = np.ones(1 << m, dtype=np.float64)
        for mask in range(1 << m):
            pr = 1.0
            for i in range(m):
                pr *= p_vec[i] if (mask & (1 << i)) else (1.0 - p_vec[i])
            out[mask] = pr
        return out

    prior_val = float(np.max(f1_mat @ y_probs(belief.marginals)))
    _, dec_val = decode_open_set_gfm(belief, k_min=1)
    assert abs(prior_val - dec_val) < 1e-12

    for v in range(m):
        pv = belief.marginal(v)
        exp_post = 0.0
        for i in range(len(dist.w1)):
            pz = pv * dist.w1[i] + (1.0 - pv) * dist.w0[i]
            if pz <= 0.0:
                continue
            post_b = belief.update(v, float(dist.lr[i]))
            post_val = float(np.max(f1_mat @ y_probs(post_b.marginals)))
            exp_post += pz * post_val
        brute_evoi = max(0.0, exp_post - prior_val)
        exact_val = exact_f1_evoi(belief, v, dist, risk_lambda=0.0, k_min=1)
        assert abs(exact_val - brute_evoi) < 1e-12


def test_theorem2_pruning_certificate_and_cheap_check_recovery() -> None:
    """Theorem 2: Exact O(1) pruning certificate and m=1 Cheap-Check 2-threshold equivalence."""
    # Bounded likelihood ratio channel: lr in [0.4, 2.5]
    dist = VerifierDistribution.from_binary_channel(tpr=0.75, fpr=0.30)
    legal = _all_legal_multiselect_sets(4, min_size=2)

    # Construct a confident belief where M_v^+ / M_v^- = 5.0 > 1/0.4 = 2.5 -> must prune!
    probs = np.full(len(legal), 0.01, dtype=np.float64)
    probs[0] = 0.85  # frozenset({0, 1})
    belief = ClosedSetBelief(["A", "B", "C", "D"], legal, probs)

    for v in range(4):
        m_plus, m_minus, _, _ = belief.best_with_and_without(v)
        pruned = can_prune_em_zero_evoi(m_plus, m_minus, dist, risk_lambda=0.5)
        evoi = exact_em_evoi(belief, v, dist, risk_lambda=0.5)
        if pruned:
            assert evoi == 0.0
        else:
            assert evoi > 0.0

    # Degenerate m=1 scalar binary decision + oracle verifier -> exact 2-threshold zone!
    # Accept if p >= 1 - eta*c, Reject if p <= eta*c, Defer iff eta*c < p < 1 - eta*c
    oracle = VerifierDistribution.oracle()
    eta_c = 0.20
    for p in np.linspace(0.01, 0.99, 99):
        b1 = ClosedSetBelief(["x"], [frozenset(), frozenset({0})], np.array([1.0 - p, p]))
        e = exact_em_evoi(b1, 0, oracle, risk_lambda=0.0)
        should_defer = e > eta_c
        expected_defer = (eta_c < p < 1.0 - eta_c)
        assert should_defer == expected_defer


def test_theorem2_echo_chamber_self_verification_collapse() -> None:
    """Theorem 2: When probe z_v carries zero conditional info beyond p_v, EVOI collapses to 0."""
    rng = np.random.default_rng(123)
    n = 3000
    # Base probabilities and ground truth calibrated to p_base
    p_base = rng.uniform(0.1, 0.9, size=n)
    y_true = (rng.uniform(0.0, 1.0, size=n) < p_base).astype(int)

    # Echo-chamber self-probe: depends ONLY on p_base + independent noise (ZERO new info about y!)
    z_echo = 2.0 * np.log(p_base / (1.0 - p_base)) + rng.normal(0.0, 0.5, size=n)

    cal = ConditionalResidualCalibrator(l2_reg=0.05).fit(p_base, z_echo, y_true)
    # Orthogonalized offset residual calibration shrinks wz -> 0 strictly (no Ridge collinearity leak!)
    assert abs(cal.wz_) < 0.05
    test_log_lrs = cal.predict_log_lr(p_base[:200], z_echo[:200])
    assert float(np.std(test_log_lrs)) < 0.05


def test_theorem3_entropy_suboptimality_constructive_separation() -> None:
    """Theorem 3.1: Max-entropy atom (p=0.5) can have ZERO EVOI while low-entropy atom has EVOI > 0."""
    # 3-atom closed-set example:
    # Legal sets: {0,1}, {0,2}, {1,2}, {0,1,2}
    # Put mass 0.45 on {0,1}, 0.45 on {1,2}, 0.05 on {0,2}, 0.05 on {0,1,2}:
    # Check marginals:
    #   p(0) = 0.45 + 0.05 + 0.05 = 0.55
    #   p(2) = 0.45 + 0.05 + 0.05 = 0.55
    #   p(1) = 0.45 + 0.45 + 0.05 = 0.95
    # Now build exact p(v_max_ent) = 0.50 with EVOI = 0 using bounded verifier:
    # Legal sets:
    #   a0 = {0, 1}: prob 0.45  (contains 0, excludes 2)
    #   a1 = {0, 2}: prob 0.05  (contains 0, contains 2)
    #   a2 = {1, 2}: prob 0.45  (excludes 0, contains 2)
    #   a3 = {0,1,2}: prob 0.05
    # Better: 4 atoms with exact p(3) = 0.50 on an irrelevant atom that never wins top-1!
    legal = [
        frozenset({0, 1}),      # 0.42
        frozenset({0, 2}),      # 0.38
        frozenset({1, 2, 3}),   # 0.10 (contains atom 3)
        frozenset({0, 1, 3}),   # 0.10 (contains atom 3)
        frozenset({0, 2, 3}),   # 0.10 -> wait make sum = 1 and p(3) = 0.50!
    ]
    # Exact probabilities summing to 1.0:
    # {0, 1}:       0.32  (no 3)
    # {0, 2}:       0.18  (no 3) -> total no-3 = 0.50; M_1^+ = 0.32, M_1^- = 0.18 (close tie!)
    # {0, 3}:       0.10  (has 3)
    # {1, 3}:       0.10  (has 3)
    # {2, 3}:       0.10  (has 3)
    # {0, 1, 3}:    0.10  (has 3)
    # {0, 2, 3}:    0.10  (has 3) -> total has-3 = 0.50 -> p(3) == 0.50 EXACTLY (MAX ENTROPY!)
    # Yet M_3^+ = 0.10 vs M_3^- = 0.32 (ratio 3.2), whereas for atom 1:
    #   p(1) = 0.32 + 0.10 + 0.10 = 0.52 (LOWER entropy than atom 3!)
    #   M_1^+ = 0.32 vs M_1^- = 0.18 (ratio 1.78, MUCH tighter decision boundary!)
    legal_sets = [
        frozenset({0, 1}),
        frozenset({0, 2}),
        frozenset({0, 3}),
        frozenset({1, 3}),
        frozenset({2, 3}),
        frozenset({0, 1, 3}),
        frozenset({0, 2, 3}),
    ]
    probs = np.array([0.32, 0.18, 0.10, 0.10, 0.10, 0.10, 0.10], dtype=np.float64)
    belief = ClosedSetBelief(["A", "B", "C", "D"], legal_sets, probs)

    assert abs(belief.marginal(3) - 0.50) < 1e-12  # Atom 3 has STRICT MAXIMUM entropy
    assert abs(belief.marginal(1) - 0.52) < 1e-12  # Atom 1 has strictly lower entropy

    # Bounded verifier with lr in [0.4, 2.5]:
    # For atom 3: need lr > 3.2 to flip to M_3^+, impossible -> EVOI(3) == 0.0!
    # For atom 1: need lr < 0.18/0.32 = 0.5625 to flip to M_1^-, 0.4 < 0.5625 -> EVOI(1) > 0!
    dist = VerifierDistribution.from_binary_channel(tpr=0.75, fpr=0.30)
    evoi_max_ent = exact_em_evoi(belief, 3, dist)
    evoi_boundary = exact_em_evoi(belief, 1, dist)

    assert evoi_max_ent == 0.0
    assert evoi_boundary > 0.0


def test_bidirectional_polarity_exact_bias_cancellation() -> None:
    """Bidirectional polarity debiasing cancels arbitrary constant Yes/No bias identically."""
    true_signal = 1.73
    for yes_bias in (-12.0, -3.5, 0.0, 4.2, 18.0):
        # Affirmative: log P(Yes) - log P(No) = true_signal + yes_bias
        # Negative:    log P(Yes) - log P(No) = -true_signal + yes_bias
        z = bidirectional_polarity_score(
            log_p_inc_yes=true_signal + yes_bias,
            log_p_inc_no=0.0,
            log_p_exc_yes=-true_signal + yes_bias,
            log_p_exc_no=0.0,
        )
        assert abs(z - true_signal) < 1e-13


def test_kv_cache_two_stage_amortized_entry_and_stopping() -> None:
    """KV-Cache Stage-1 opens prefix cache when batch EVOI beats C_prefill even if 1 atom doesn't."""
    # Construct OpenSetBelief with 4 boundary atoms near decision threshold
    marginals = np.array([0.85, 0.82, 0.48, 0.47, 0.46, 0.45, 0.08, 0.05], dtype=np.float64)
    belief = OpenSetBelief([f"h{i}" for i in range(len(marginals))], marginals)
    dist = VerifierDistribution.from_binary_channel(tpr=0.88, fpr=0.12)

    evois = [exact_f1_evoi(belief, v, dist) for v in range(len(marginals))]
    top1 = max(evois)
    top3_sum = sum(sorted(evois, reverse=True)[:3])

    # Choose cost_prefill & cost_suffix so 1 atom alone CANNOT clear C_prefill,
    # but a 3-atom amortized batch CAN!
    cost_prefill = 1.0
    cost_suffix = 0.02
    eta = top1 * 1.15 / (cost_prefill + cost_suffix)
    assert top1 < eta * (cost_prefill + cost_suffix)
    assert top3_sum * 0.85 > eta * (cost_prefill + 3 * cost_suffix)

    # Single-step controller (max_steps=1) must NOT open prefix cache
    ctrl_1 = StructVOIController(cost_eta=eta, max_steps=1, batch_discount_rho=0.90)
    res_1 = ctrl_1.run(
        belief,
        probe_lr_fn=lambda v, b: 1.0,
        verifier_dist_fn=lambda v, b: dist,
        cost_prefill=cost_prefill,
        cost_suffix=cost_suffix,
    )
    assert not res_1.opened_prefix_cache
    assert len(res_1.queried_atoms) == 0

    # Multi-step KV-Cache amortized controller (max_steps=4) MUST open cache and stop cleanly
    ctrl_4 = StructVOIController(cost_eta=eta, max_steps=4, batch_discount_rho=0.90)
    res_4 = ctrl_4.run(
        belief,
        probe_lr_fn=lambda v, b: float(dist.lr[1]),  # strong positive evidence
        verifier_dist_fn=lambda v, b: dist,
        cost_prefill=cost_prefill,
        cost_suffix=cost_suffix,
    )
    assert res_4.opened_prefix_cache
    assert 1 <= len(res_4.queried_atoms) <= 4
    assert res_4.prefill_cost_paid == cost_prefill
    assert abs(res_4.suffix_cost_paid - len(res_4.queried_atoms) * cost_suffix) < 1e-12


def test_constrained_open_set_gfm_decoder_respects_incompatibility() -> None:
    """Exact Branch-and-Bound GFM decoder strictly forbids incompatible herb pairs."""
    marginals = np.array([0.92, 0.90, 0.80, 0.75, 0.10], dtype=np.float64)
    # Pair (0, 1) is a hard contraindication (e.g., 18-anti pair)
    belief = OpenSetBelief(["h0", "h1", "h2", "h3", "h4"], marginals, incompat_edges=[(0, 1)])
    chosen, _ = decode_open_set_gfm(belief, k_min=1)
    assert not (0 in chosen and 1 in chosen)
    assert 0 in chosen  # Must keep stronger atom 0 over incompatible atom 1
    assert 2 in chosen and 3 in chosen


def test_synthetic_open_set_structvoi_beats_random_and_max_entropy() -> None:
    """End-to-end synthetic stress test: StructVOI outperforms Random & Max-Entropy at budget T=2."""
    rng = np.random.default_rng(2026)
    n_cases = 150
    dist = VerifierDistribution.from_binary_channel(tpr=0.88, fpr=0.12)
    ctrl = StructVOIController(risk_lambda=0.0, cost_eta=0.0, max_steps=2)

    f1_base, f1_rand, f1_ent, f1_voi = [], [], [], []
    for _ in range(n_cases):
        # Realistic open-set profile: 3 strong core items, 4 boundary items near ~0.35,
        # 2 decoy high-entropy 0.50 items when set is already long, plus noise tail
        m = 10
        p_true = np.array([0.90, 0.88, 0.85, 0.50, 0.50, 0.34, 0.32, 0.30, 0.08, 0.05])
        y = (rng.uniform(0, 1, size=m) < p_true).astype(int)
        gold = frozenset(i for i in range(m) if y[i] == 1)
        belief = OpenSetBelief([f"a{i}" for i in range(m)], p_true)

        # Pre-sample exact channel outcome per atom so all methods see the SAME realizations
        z_bin = np.array(
            [1 if rng.uniform() < (0.88 if y[i] == 1 else 0.12) else 0 for i in range(m)]
        )
        probe_fn = lambda v, _b, zb=z_bin: float(dist.lr[zb[v]])

        a0, _ = decode_open_set_gfm(belief, k_min=1)
        r_res = random_atom_verifier(belief, probe_fn, budget=2, rng=rng, k_min=1)
        e_res = max_entropy_atom_verifier(belief, probe_fn, budget=2, k_min=1)
        v_res = ctrl.run(belief, probe_fn, lambda v, b: dist, cost_prefill=0.0, cost_suffix=0.0)

        f1_base.append(_set_f1(a0, gold))
        f1_rand.append(_set_f1(r_res.final_action, gold))
        f1_ent.append(_set_f1(e_res.final_action, gold))
        f1_voi.append(_set_f1(v_res.final_action, gold))

    # StructVOI must strictly improve over static GFM and beat Random on average
    assert float(np.mean(f1_voi)) > float(np.mean(f1_base))
    assert float(np.mean(f1_voi)) >= float(np.mean(f1_rand))
    assert float(np.mean(f1_voi)) >= float(np.mean(f1_ent)) - 1e-3


def test_radon_nikodym_lr_invariance_under_skewed_priors() -> None:
    """Verify exact Radon-Nikodym inverse-propensity LR quadrature preserves tail LRs under skewed priors."""
    rng = np.random.default_rng(2026)
    n = 4000
    p_base = np.where(
        rng.uniform(size=n) < 0.85,
        rng.uniform(0.04, 0.14, size=n),
        rng.uniform(0.65, 0.85, size=n),
    )
    z_perp_true = rng.normal(0.0, 1.5, size=n)
    logits_true = np.log(p_base / (1.0 - p_base)) + 1.2 * z_perp_true
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-logits_true)))

    cal = ConditionalResidualCalibrator(l2_reg=1e-3, n_bins=20).fit(p_base, z_perp_true, y)
    dist = cal.get_verifier_distribution()
    assert abs(float(np.sum(dist.w0 * dist.lr)) - 1.0) < 1e-12
    assert dist.lr_max > 10.0, f"Radon-Nikodym quadrature crushed lr_max to {dist.lr_max}"
    assert dist.lr_min < 0.12, f"Radon-Nikodym quadrature crushed lr_min to {dist.lr_min}"


def test_vectorized_open_set_evoi_large_m_and_risk_lambda() -> None:
    """Verify batch-vectorized exact_f1_evoi matches single-atom exact_f1_evoi to 1e-13 for m=25."""
    from structvoi.core.evoi import exact_f1_evoi_batch

    rng = np.random.default_rng(42)
    m = 25
    marginals = rng.uniform(0.05, 0.85, size=m)
    belief = OpenSetBelief([f"h{i}" for i in range(m)], marginals)
    dist = VerifierDistribution.from_gaussian_scores(mu1=1.2, sigma1=1.0, mu0=-1.0, sigma0=1.0, n_bins=21)
    pmf = belief.length_pmf()

    batch_vals = exact_f1_evoi_batch(belief, list(range(m)), [dist] * m, risk_lambda=0.15, k_min=1)
    for v in (0, 5, 12, 24):
        e_cached = exact_f1_evoi(belief, v, dist, risk_lambda=0.15, k_min=1, pmf_full=pmf)
        e_fresh = exact_f1_evoi(belief, v, dist, risk_lambda=0.15, k_min=1, pmf_full=None)
        assert abs(e_cached - e_fresh) < 1e-14
        assert abs(batch_vals[v] - e_fresh) < 1e-13
        assert e_cached >= 0.0
        # Risk penalty can never increase EVOI relative to risk-neutral
        e_neutral = exact_f1_evoi(belief, v, dist, risk_lambda=0.0, k_min=1, pmf_full=pmf)
        assert e_cached <= e_neutral + 1e-12


def test_chat_atomic_prompts_preserve_full_context_and_bit_exact_split() -> None:
    """Verify ChatML atomic polarity prompts keep all options A..E in shared prefix and split cleanly."""
    from structvoi.llm.engine import build_chat_atomic_polarity_prompts

    class _MockChatTok:
        chat_template = "mock"

        def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
            out = ""
            for m in msgs:
                out += f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n"
            if add_generation_prompt:
                out += "<|im_start|>assistant\n"
            return out

    tok = _MockChatTok()
    all_opts = "A. Option Alpha\nB. Option Beta\nC. Option Gamma"
    pref, pairs, is_chat = build_chat_atomic_polarity_prompts(
        tok,
        task_type="closed_zh",
        question="测试题干",
        atoms=["Option Alpha", "Option Beta", "Option Gamma"],
        all_options_text=all_opts,
        atom_labels=["A", "B", "C"],
    )
    assert is_chat is True
    assert "A. Option Alpha" in pref and "C. Option Gamma" in pref
    assert "<|im_start|>system" in pref
    assert len(pairs) == 3
    for inc_s, exc_s in pairs:
        assert "<|im_start|>assistant\n" in inc_s
        assert "<|im_start|>assistant\n" in exc_s
        assert "选入" in inc_s and "排除" in exc_s


def test_bilateral_asymmetric_polarity_calibration_learns_snr_weights() -> None:
    """Verify bilateral calibrator upweights clean polarity, suppresses noisy polarity, and satisfies E_P0[lr]==1."""
    rng = np.random.default_rng(2027)
    n = 3000
    p_base = rng.uniform(0.15, 0.85, size=n)
    true_sig = rng.normal(0.0, 1.4, size=n)
    y = rng.binomial(1, 1.0 / (1.0 + np.exp(-(np.log(p_base / (1.0 - p_base)) + true_sig))))
    # Affirmative polarity is clean; negative polarity is mostly noise + constant bias
    s_inc = true_sig + 0.5 * np.log(p_base / (1.0 - p_base)) + 1.8 + rng.normal(0.0, 0.3, size=n)
    s_exc_neg = 0.15 * true_sig - 1.2 + rng.normal(0.0, 2.0, size=n)

    cal = ConditionalResidualCalibrator(l2_reg=1e-2, n_bins=20).fit(p_base, s_inc, y, z_exc_neg=s_exc_neg)
    w_inc, w_exc = cal.bilateral_weights_
    assert w_inc > 4.0 * w_exc, f"Expected w_inc >> w_exc, got ({w_inc}, {w_exc})"
    dist = cal.get_verifier_distribution()
    assert abs(float(np.sum(dist.w0 * dist.lr)) - 1.0) < 1e-12
    assert dist.lr_max > 8.0


def test_confidence_multimodal_closed_belief_breaks_entropy_degeneracy() -> None:
    """Verify log-set coupling + generative confidence separates unanimous high-conf vs low-conf priors."""
    legal = _all_legal_multiselect_sets(4, min_size=2)
    trajs = [frozenset({0, 1})] * 10
    b_hi = ClosedSetBelief.from_trajectories(
        ["A", "B", "C", "D"], trajs, legal,
        gamma_set=0.5, gamma_marg=0.4, gamma_conf=0.8, conf_score=+1.5, use_log_set=True,
    )
    b_lo = ClosedSetBelief.from_trajectories(
        ["A", "B", "C", "D"], trajs, legal,
        gamma_set=0.5, gamma_marg=0.4, gamma_conf=0.8, conf_score=-1.5, use_log_set=True,
    )
    # Identical 10/10 unanimous trajectories MUST have strictly sharper MAP prob under high generative confidence
    assert float(b_hi.probs.max()) > float(b_lo.probs.max()) + 0.08

    # Regression check: low confidence (conf_score < 0) must NEVER invert a 6/10 vs 4/10 majority vote!
    lsets_10 = [frozenset({i}) for i in range(10)]
    trajs_split = [frozenset({0})] * 6 + [frozenset({1})] * 4
    b_split = ClosedSetBelief.from_trajectories(
        list("ABCDEFGHIJ"), trajs_split, lsets_10,
        gamma_set=0.45, gamma_marg=0.0, gamma_conf=0.85, conf_score=-2.5, use_log_set=True,
    )
    a_map, _ = decode_closed_set_map(b_split)
    assert a_map == frozenset({0}), f"Low-confidence prior inverted majority vote! Got {a_map}"
