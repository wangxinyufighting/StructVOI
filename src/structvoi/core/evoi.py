"""Exact Structured EVOI (Theorems 1-3) & KV-Cache Two-Stage Amortized Controller."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import VerifierDistribution
from structvoi.core.decoder import (
    decode_closed_set_map,
    decode_closed_set_risk_adjusted,
    decode_open_set_gfm,
    decode_open_set_gfm_risk_adjusted,
)


def hockey_stick_divergence(
    dist: VerifierDistribution,
    gamma: float,
    direction: Literal["p0_vs_p1", "p1_vs_p0"] = "p0_vs_p1",
) -> float:
    """Exact Hockey-Stick f-divergence E_gamma(P || Q) = integral (P(z) - gamma Q(z))_+ dz."""
    g = float(gamma)
    if direction == "p0_vs_p1":
        return float(np.sum(np.maximum(0.0, dist.w0 - g * dist.w1)))
    if direction == "p1_vs_p0":
        return float(np.sum(np.maximum(0.0, dist.w1 - g * dist.w0)))
    raise ValueError(f"Unknown direction: {direction}")


def _weighted_best_with_and_without(
    belief: ClosedSetBelief,
    v: int,
    anchor_action: frozenset[int] | None,
    risk_lambda: float,
) -> tuple[float, float]:
    """Return (tilde_M_v^+, tilde_M_v^-) where tilde_b(a) scales `anchor_action` by (1 + risk_lambda)."""
    tm_plus = 0.0
    tm_minus = 0.0
    scale = 1.0 + max(0.0, float(risk_lambda))
    for i, s in enumerate(belief.legal_sets):
        pi = float(belief.probs[i])
        if scale > 1.0 and anchor_action is not None and s == anchor_action:
            pi *= scale
        if v in s:
            if pi > tm_plus:
                tm_plus = pi
        else:
            if pi > tm_minus:
                tm_minus = pi
    return tm_plus, tm_minus


def can_prune_em_zero_evoi(
    m_plus: float,
    m_minus: float,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
) -> bool:
    """Theorem 2.3 Exact O(1) Zero-EVOI Pruning Certificate for Closed-Set EM.

    Returns True iff EVOI^(lambda)(v | b) == 0 identically (no need to integrate).
    When called with pre-weighted (tilde_M_v^+, tilde_M_v^-), pass risk_lambda=0.0.
    """
    if m_plus <= 0.0 or m_minus <= 0.0:
        return True
    if m_plus >= m_minus:
        # Need ess_inf l(z) < m_minus / ((1 + lambda) * m_plus)
        thresh = m_minus / ((1.0 + risk_lambda) * m_plus)
        return dist.lr_min >= thresh - 1e-15
    else:
        # Need ess_sup l(z) > (1 + lambda) * m_minus / m_plus
        thresh = (1.0 + risk_lambda) * m_minus / m_plus
        return dist.lr_max <= thresh + 1e-15


def exact_em_evoi(
    belief: ClosedSetBelief,
    v: int,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
    anchor_action: frozenset[int] | None = None,
) -> float:
    """Theorem 1.2 Exact Closed-Form EM EVOI via Hockey-Stick Divergence (exact for all steps t >= 0).

    Matches the risk-adjusted EM utility anchored to `anchor_action` a_0:
        U_lambda(a, Y; a_0) = I(a == Y) - lambda * I(Y == a_0 and a != a_0)
    and exact Bayes-optimal risk-adjusted decoder `decode_closed_set_risk_adjusted`.

    Defining tilde_b(a) = (1 + lambda) * b(a_0) for a == a_0 else b(a), and
    tilde_M_v^+ = max_{v in a} tilde_b(a), tilde_M_v^- = max_{v not in a} tilde_b(a):
      - If tilde_M_v^+ >= tilde_M_v^-:  tilde_M_v^- * E_{tilde_M_v^+ / tilde_M_v^-}(P_0 || P_1)
      - If tilde_M_v^- >  tilde_M_v^+:  tilde_M_v^+ * E_{tilde_M_v^- / tilde_M_v^+}(P_1 || P_0).
    At step t=0 (anchor_action is None -> a_0 = argmax b), this reduces identically to the
    initial-step formula M_v^- * E_{(1+lambda) M_v^+ / M_v^-}(P_0 || P_1).
    """
    if risk_lambda <= 0.0:
        m_plus, m_minus, _, _ = belief.best_with_and_without(v)
        tm_plus, tm_minus = m_plus, m_minus
    else:
        anc = decode_closed_set_map(belief)[0] if anchor_action is None else anchor_action
        tm_plus, tm_minus = _weighted_best_with_and_without(belief, v, anc, risk_lambda)

    if can_prune_em_zero_evoi(tm_plus, tm_minus, dist, risk_lambda=0.0):
        return 0.0

    if tm_plus >= tm_minus:
        gamma = tm_plus / tm_minus
        return float(tm_minus * hockey_stick_divergence(dist, gamma, direction="p0_vs_p1"))
    else:
        gamma = tm_minus / tm_plus
        return float(tm_plus * hockey_stick_divergence(dist, gamma, direction="p1_vs_p0"))


def exact_constrained_f1_evoi(
    belief: OpenSetBelief,
    v: int,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
    anchor_action: frozenset[int] | None = None,
) -> float:
    """Exact Set-F1 EVOI when pairwise incompatibility constraints exist (uses Branch-and-Bound per bin).

    Note: Top-k order invariance (Theorem 1.3) applies under cardinality-only constraints and does
    not in general survive pairwise incompatibility graphs. When `belief.incompat_edges` is non-empty,
    this function evaluates the exact constrained risk-adjusted decoder over every quadrature bin.
    """
    if belief.num_atoms == 0:
        return 0.0
    if dist.lr_min >= 1.0 - 1e-12 and dist.lr_max <= 1.0 + 1e-12:
        return 0.0

    anc = (
        decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)[0]
        if (risk_lambda > 0.0 and anchor_action is None)
        else anchor_action
    )
    _, prior_val, _ = decode_open_set_gfm_risk_adjusted(
        belief, anchor_action=anc, risk_lambda=risk_lambda, k_min=k_min, k_max=k_max
    )
    p_v = float(belief.marginals[v])
    exp_post = 0.0
    for i in range(len(dist.w1)):
        pz = p_v * float(dist.w1[i]) + (1.0 - p_v) * float(dist.w0[i])
        if pz <= 0.0:
            continue
        post_b = belief.update(v, float(dist.lr[i]))
        _, post_val, _ = decode_open_set_gfm_risk_adjusted(
            post_b, anchor_action=anc, risk_lambda=risk_lambda, k_min=k_min, k_max=k_max
        )
        exp_post += pz * post_val
    return max(0.0, float(exp_post - prior_val))


def _precompute_f1_risk_index_plan(
    k_list: list[int],
    k0: int,
    n_in: int,
    n_out: int,
    v_in_anc: bool,
    risk_lambda: float,
    f_beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute flat index arrays for branch-1 (v not in a) and branch-2 (v in a) once per atom class.

    Eliminates inner Python loops across k=1..m in `exact_f1_evoi_batch`, yielding ~10x speedup
    for open-set m=25..50 while remaining bit-identical (< 1e-14). Supports general Set-F_beta.
    """
    b1_rows, b1_js, b1_rs, b1_pens = [], [], [], []
    b2_rows, b2_js, b2_rs, b2_pens = [], [], [], []
    rl = float(risk_lambda)
    b2 = float(f_beta) ** 2
    num_b = 1.0 + b2
    v_add = 1 if v_in_anc else 0

    for row, k in enumerate(k_list):
        inv_denom = num_b / (k + b2 * k0)
        j_lo = max(0, k - n_out)
        j_hi = min(k, n_in)
        if j_lo <= j_hi:
            js = np.arange(j_lo, j_hi + 1, dtype=np.int64)
            b1_rows.append(np.full(js.shape, row, dtype=np.int64))
            b1_js.append(js)
            b1_rs.append(k - js)
            b1_pens.append(rl * (1.0 - js * inv_denom))

        km1 = k - 1
        jo_lo = max(0, km1 - n_out)
        jo_hi = min(km1, n_in)
        if jo_lo <= jo_hi:
            jos = np.arange(jo_lo, jo_hi + 1, dtype=np.int64)
            b2_rows.append(np.full(jos.shape, row, dtype=np.int64))
            b2_js.append(jos)
            b2_rs.append(km1 - jos)
            b2_pens.append(rl * (1.0 - (jos + v_add) * inv_denom))

    empty_i = np.empty(0, dtype=np.int64)
    empty_f = np.empty(0, dtype=np.float64)
    return (
        np.concatenate(b1_rows) if b1_rows else empty_i,
        np.concatenate(b1_js) if b1_js else empty_i,
        np.concatenate(b1_rs) if b1_rs else empty_i,
        np.concatenate(b1_pens) if b1_pens else empty_f,
        np.concatenate(b2_rows) if b2_rows else empty_i,
        np.concatenate(b2_js) if b2_js else empty_i,
        np.concatenate(b2_rs) if b2_rs else empty_i,
        np.concatenate(b2_pens) if b2_pens else empty_f,
    )


def _build_f1_risk_adjusted_lines(
    v: int,
    p_v: float,
    marginals: np.ndarray,
    w1_mat: np.ndarray,
    w0_mat: np.ndarray,
    k_list: list[int],
    k_compute: list[int],
    lo_k: int,
    anc: frozenset[int],
    risk_lambda: float,
    sort_order: list[int],
    plan_cache: dict[bool, tuple[np.ndarray, ...]] | None = None,
    f_beta: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact (alpha, beta) envelope lines for edit-proportional risk-adjusted Set-F1 EVOI.

    Under U_{F1,lambda}(a, Y; a_0) = F1(a, Y) - lambda * (1 - F1(a, a_0)) * F1(a_0, Y),
    strict conditional order invariance holds independently inside I\\{v} = a_0\\{v} and
    O\\{v} = (V\\a_0)\\{v} for every cardinality k, overlap j = |a cap a_0|, and realization z_v.
    Thus all 2^m subsets collapse with ZERO approximation error to at most 2*K_max*(|a_0|+1) + 1 lines.
    """
    k0 = len(anc)
    in_oth = [u for u in sort_order if u != v and u in anc]
    out_oth = [u for u in sort_order if u != v and u not in anc]
    n_in = len(in_oth)
    n_out = len(out_oth)
    v_in_anc = v in anc

    p_all_others_zero: float | None = None
    if lo_k == 0 or k0 == 0:
        others = [u for u in range(len(marginals)) if u != v]
        p_all_others_zero = float(np.prod(1.0 - marginals[others])) if others else 1.0

    if k0 == 0:
        assert p_all_others_zero is not None
        anc_alpha = 0.0
        anc_beta = (1.0 - p_v) * p_all_others_zero
    else:
        row_k0 = k_compute.index(k0)
        anc_idx = list(anc)
        anc_alpha = p_v * float(np.sum(w1_mat[row_k0, anc_idx]))
        anc_beta = (1.0 - p_v) * float(np.sum(w0_mat[row_k0, anc_idx]))

    alpha_blocks: list[np.ndarray] = []
    beta_blocks: list[np.ndarray] = []

    if lo_k == 0:
        assert p_all_others_zero is not None
        pen0 = 0.0 if k0 == 0 else float(risk_lambda)
        alpha_blocks.append(np.array([-pen0 * anc_alpha], dtype=np.float64))
        beta_blocks.append(np.array([(1.0 - p_v) * p_all_others_zero - pen0 * anc_beta], dtype=np.float64))

    if k_list:
        k_len = len(k_list)
        w1_sub = w1_mat[:k_len]
        w0_sub = w0_mat[:k_len]
        cs1_in = np.zeros((k_len, n_in + 1), dtype=np.float64)
        cs0_in = np.zeros((k_len, n_in + 1), dtype=np.float64)
        if n_in > 0:
            cs1_in[:, 1:] = np.cumsum(w1_sub[:, in_oth], axis=1)
            cs0_in[:, 1:] = np.cumsum(w0_sub[:, in_oth], axis=1)

        cs1_out = np.zeros((k_len, n_out + 1), dtype=np.float64)
        cs0_out = np.zeros((k_len, n_out + 1), dtype=np.float64)
        if n_out > 0:
            cs1_out[:, 1:] = np.cumsum(w1_sub[:, out_oth], axis=1)
            cs0_out[:, 1:] = np.cumsum(w0_sub[:, out_oth], axis=1)

        if plan_cache is not None and v_in_anc in plan_cache:
            b1_rows, b1_js, b1_rs, b1_pens, b2_rows, b2_js, b2_rs, b2_pens = plan_cache[v_in_anc]
        else:
            plan = _precompute_f1_risk_index_plan(k_list, k0, n_in, n_out, v_in_anc, risk_lambda, f_beta=f_beta)
            if plan_cache is not None:
                plan_cache[v_in_anc] = plan
            b1_rows, b1_js, b1_rs, b1_pens, b2_rows, b2_js, b2_rs, b2_pens = plan

        om_pv = 1.0 - p_v
        if b1_rows.size > 0:
            alpha_blocks.append(p_v * (cs1_in[b1_rows, b1_js] + cs1_out[b1_rows, b1_rs]) - b1_pens * anc_alpha)
            beta_blocks.append(om_pv * (cs0_in[b1_rows, b1_js] + cs0_out[b1_rows, b1_rs]) - b1_pens * anc_beta)
        if b2_rows.size > 0:
            alpha_blocks.append(
                p_v * (w1_sub[b2_rows, v] + cs1_in[b2_rows, b2_js] + cs1_out[b2_rows, b2_rs]) - b2_pens * anc_alpha
            )
            beta_blocks.append(
                om_pv * (w0_sub[b2_rows, v] + cs0_in[b2_rows, b2_js] + cs0_out[b2_rows, b2_rs]) - b2_pens * anc_beta
            )

    if not alpha_blocks:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return np.concatenate(alpha_blocks), np.concatenate(beta_blocks)


def exact_f1_evoi(
    belief: OpenSetBelief,
    v: int,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
    pmf_full: np.ndarray | None = None,
    anchor_action: frozenset[int] | None = None,
) -> float:
    """Theorem 1.3 Exact Set-F1 EVOI over all 2^m Subsets (exact for all risk_lambda >= 0).

    Under independent marginals and cardinality-only constraints:
      - When risk_lambda == 0: Poisson-Binomial order invariance collapses 2^m actions to at most
        2 * K_max + 1 pre-sorted candidates.
      - When risk_lambda > 0: edit-proportional risk-adjusted Set-F1 utility
        F1(a, Y) - lambda * (1 - F1(a, a_0)) * F1(a_0, Y) preserves exact order invariance within
        a_0\\{v} and (V\\a_0)\\{v}, collapsing 2^m actions to at most 2*K_max*(|a_0|+1) + 1 candidates
        matching `decode_open_set_gfm_risk_adjusted` identically.
      - When pairwise incompatibility constraints exist: dispatches to exact constrained
        Branch-and-Bound quadrature (`exact_constrained_f1_evoi`).
    """
    m = belief.num_atoms
    if m == 0:
        return 0.0
    if dist.lr_min >= 1.0 - 1e-12 and dist.lr_max <= 1.0 + 1e-12:
        return 0.0
    if belief.incompat_edges:
        return exact_constrained_f1_evoi(
            belief,
            v,
            dist,
            risk_lambda=risk_lambda,
            k_min=k_min,
            k_max=k_max,
            anchor_action=anchor_action,
        )

    hi_k = m if k_max is None else min(m, int(k_max))
    lo_k = max(0, min(int(k_min), hi_k))
    p_v = float(belief.marginals[v])

    anc: frozenset[int] | None = None
    if risk_lambda > 0.0:
        anc = (
            decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)[0]
            if anchor_action is None
            else anchor_action
        )

    k_start = max(1, lo_k)
    k_list = list(range(k_start, hi_k + 1)) if k_start <= hi_k else []
    need_extra_k0 = anc is not None and len(anc) >= 1 and len(anc) not in k_list
    k_compute = k_list + ([len(anc)] if need_extra_k0 and anc is not None else [])

    w1_mat = np.zeros((0, m), dtype=np.float64)
    w0_mat = np.zeros((0, m), dtype=np.float64)
    if k_compute:
        w1_mat, w0_mat = belief.conditional_gfm_weight_matrices(v, k_compute, pmf_full=pmf_full)

    if risk_lambda > 0.0 and anc is not None:
        sort_order = sorted(range(m), key=lambda u: -float(belief.marginals[u]))
        alpha_arr, beta_arr = _build_f1_risk_adjusted_lines(
            v=v,
            p_v=p_v,
            marginals=belief.marginals,
            w1_mat=w1_mat,
            w0_mat=w0_mat,
            k_list=k_list,
            k_compute=k_compute,
            lo_k=lo_k,
            anc=anc,
            risk_lambda=risk_lambda,
            sort_order=sort_order,
            f_beta=belief.f_beta,
        )
        if alpha_arr.size == 0:
            return 0.0
    else:
        others = [u for u in range(m) if u != v]
        others_sorted = sorted(others, key=lambda u: -float(belief.marginals[u]))
        n_oth = len(others_sorted)

        alpha_blocks: list[np.ndarray] = []
        beta_blocks: list[np.ndarray] = []

        if lo_k == 0:
            p_all_others_zero = float(np.prod(1.0 - belief.marginals[others])) if others else 1.0
            alpha_blocks.append(np.array([0.0], dtype=np.float64))
            beta_blocks.append(np.array([(1.0 - p_v) * p_all_others_zero], dtype=np.float64))

        if k_list:
            k_arr = np.asarray(k_list, dtype=np.int64)
            w1_sub = w1_mat[: len(k_list)]
            w0_sub = w0_mat[: len(k_list)]
            if n_oth > 0:
                cs1 = np.cumsum(w1_sub[:, others_sorted], axis=1)
                cs0 = np.cumsum(w0_sub[:, others_sorted], axis=1)
            else:
                cs1 = np.zeros((len(k_arr), 0), dtype=np.float64)
                cs0 = np.zeros((len(k_arr), 0), dtype=np.float64)

            m_mask = k_arr <= n_oth
            if np.any(m_mask):
                m_rows = np.nonzero(m_mask)[0]
                m_cols = k_arr[m_mask] - 1
                alpha_blocks.append(p_v * cs1[m_rows, m_cols])
                beta_blocks.append((1.0 - p_v) * cs0[m_rows, m_cols])

            p_mask = (k_arr - 1) <= n_oth
            if np.any(p_mask):
                p_rows = np.nonzero(p_mask)[0]
                p_ks = k_arr[p_mask]
                u1_plus = w1_sub[p_rows, v].copy()
                u0_plus = w0_sub[p_rows, v].copy()
                gt1 = p_ks >= 2
                if np.any(gt1):
                    u1_plus[gt1] += cs1[p_rows[gt1], p_ks[gt1] - 2]
                    u0_plus[gt1] += cs0[p_rows[gt1], p_ks[gt1] - 2]
                alpha_blocks.append(p_v * u1_plus)
                beta_blocks.append((1.0 - p_v) * u0_plus)

        if not alpha_blocks:
            return 0.0
        alpha_arr = np.concatenate(alpha_blocks)
        beta_arr = np.concatenate(beta_blocks)

    prior_max = float(np.max(alpha_arr + beta_arr))
    post_matrix = alpha_arr[:, None] * dist.w1[None, :] + beta_arr[:, None] * dist.w0[None, :]
    expected_post = float(np.sum(np.max(post_matrix, axis=0)))
    return max(0.0, expected_post - prior_max)


def exact_f1_evoi_batch(
    belief: OpenSetBelief,
    atoms: list[int],
    dists: list[VerifierDistribution],
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
    anchor_action: frozenset[int] | None = None,
) -> list[float]:
    """Batch-vectorized Theorem 1.3 Exact Set-F1 EVOI for all candidate atoms simultaneously."""
    m = belief.num_atoms
    if m == 0 or not atoms:
        return [0.0] * len(atoms)
    if belief.incompat_edges:
        return [
            exact_constrained_f1_evoi(
                belief,
                v,
                d,
                risk_lambda=risk_lambda,
                k_min=k_min,
                k_max=k_max,
                anchor_action=anchor_action,
            )
            for v, d in zip(atoms, dists)
        ]

    active_pos = [
        i for i, d in enumerate(dists)
        if not (d.lr_min >= 1.0 - 1e-12 and d.lr_max <= 1.0 + 1e-12)
    ]
    out = [0.0] * len(atoms)
    if not active_pos:
        return out

    hi_k = m if k_max is None else min(m, int(k_max))
    lo_k = max(0, min(int(k_min), hi_k))
    k_start = max(1, lo_k)
    k_list = list(range(k_start, hi_k + 1)) if k_start <= hi_k else []

    anc: frozenset[int] | None = None
    if risk_lambda > 0.0:
        anc = (
            decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)[0]
            if anchor_action is None
            else anchor_action
        )

    need_extra_k0 = anc is not None and len(anc) >= 1 and len(anc) not in k_list
    k_compute = k_list + ([len(anc)] if need_extra_k0 and anc is not None else [])
    k_arr = np.asarray(k_list, dtype=np.int64)

    act_atoms = [atoms[i] for i in active_pos]
    if k_compute:
        w1_all, w0_all = belief.batch_conditional_gfm_weight_matrices(act_atoms, k_compute)
    else:
        w1_all = np.zeros((len(act_atoms), 0, m), dtype=np.float64)
        w0_all = np.zeros((len(act_atoms), 0, m), dtype=np.float64)

    sort_order = sorted(range(m), key=lambda u: -float(belief.marginals[u]))
    n_oth = m - 1
    m_mask = k_arr <= n_oth
    m_rows = np.nonzero(m_mask)[0]
    m_cols = k_arr[m_mask] - 1
    p_mask = (k_arr - 1) <= n_oth
    p_rows = np.nonzero(p_mask)[0]
    p_ks = k_arr[p_mask]
    gt1 = p_ks >= 2
    plan_cache: dict[bool, tuple[np.ndarray, ...]] = {}

    for local_i, orig_i in enumerate(active_pos):
        v = atoms[orig_i]
        dist = dists[orig_i]
        p_v = float(belief.marginals[v])

        if risk_lambda > 0.0 and anc is not None:
            alpha_arr, beta_arr = _build_f1_risk_adjusted_lines(
                v=v,
                p_v=p_v,
                marginals=belief.marginals,
                w1_mat=w1_all[local_i],
                w0_mat=w0_all[local_i],
                k_list=k_list,
                k_compute=k_compute,
                lo_k=lo_k,
                anc=anc,
                risk_lambda=risk_lambda,
                sort_order=sort_order,
                plan_cache=plan_cache,
                f_beta=belief.f_beta,
            )
            if alpha_arr.size == 0:
                continue
        else:
            others_sorted = [u for u in sort_order if u != v]
            alpha_blocks: list[np.ndarray] = []
            beta_blocks: list[np.ndarray] = []

            if lo_k == 0:
                p_all_others_zero = float(np.prod(1.0 - belief.marginals[others_sorted])) if others_sorted else 1.0
                alpha_blocks.append(np.array([0.0], dtype=np.float64))
                beta_blocks.append(np.array([(1.0 - p_v) * p_all_others_zero], dtype=np.float64))

            if len(k_arr) > 0:
                w1_mat = w1_all[local_i, : len(k_list)]
                w0_mat = w0_all[local_i, : len(k_list)]
                if n_oth > 0:
                    cs1 = np.cumsum(w1_mat[:, others_sorted], axis=1)
                    cs0 = np.cumsum(w0_mat[:, others_sorted], axis=1)
                else:
                    cs1 = np.zeros((len(k_arr), 0), dtype=np.float64)
                    cs0 = np.zeros((len(k_arr), 0), dtype=np.float64)

                if len(m_rows) > 0:
                    alpha_blocks.append(p_v * cs1[m_rows, m_cols])
                    beta_blocks.append((1.0 - p_v) * cs0[m_rows, m_cols])

                if len(p_rows) > 0:
                    u1_plus = w1_mat[p_rows, v].copy()
                    u0_plus = w0_mat[p_rows, v].copy()
                    if np.any(gt1):
                        u1_plus[gt1] += cs1[p_rows[gt1], p_ks[gt1] - 2]
                        u0_plus[gt1] += cs0[p_rows[gt1], p_ks[gt1] - 2]
                    alpha_blocks.append(p_v * u1_plus)
                    beta_blocks.append((1.0 - p_v) * u0_plus)

            if not alpha_blocks:
                continue
            alpha_arr = np.concatenate(alpha_blocks)
            beta_arr = np.concatenate(beta_blocks)

        prior_max = float(np.max(alpha_arr + beta_arr))
        post_matrix = alpha_arr[:, None] * dist.w1[None, :] + beta_arr[:, None] * dist.w0[None, :]
        expected_post = float(np.sum(np.max(post_matrix, axis=0)))
        out[orig_i] = max(0.0, expected_post - prior_max)

    return out


@dataclass
class StructVOIResult:
    """Complete auditable trace of a StructVOI sequential verification run."""

    initial_action: frozenset[int]
    final_action: frozenset[int]
    initial_expected_utility: float
    final_expected_utility: float
    opened_prefix_cache: bool
    queried_atoms: list[int] = field(default_factory=list)
    step_evois: list[float] = field(default_factory=list)
    step_lrs: list[float] = field(default_factory=list)
    stage1_amortized_net_value: float = 0.0
    total_cost: float = 0.0
    prefill_cost_paid: float = 0.0
    suffix_cost_paid: float = 0.0
    final_risk_adjusted_utility: float = 0.0
    unpenalized_action: frozenset[int] = field(default_factory=frozenset)
    unpenalized_expected_utility: float = 0.0
    cpu_controller_ms: float = 0.0
    final_belief: ClosedSetBelief | OpenSetBelief | None = None


class StructVOIController:
    """KV-Cache Two-Stage Amortized Structured EVOI Controller.

    Explicitly models Transformer prefix caching economics:
      C(k atoms) = C_prefill(x) + k * c_suffix  (with c_suffix << C_prefill).

    All risk-adjusted EVOI calculations (steps t = 0..T_max-1) and final structured
    decoding are anchored consistently to the initial unverified action a_0 under
    U_lambda(a, Y; a_0) = U(a, Y) - lambda * U(a_0, Y) * I(a != a_0).

    Stage 1 (Amortized Entry Gate):
      Supports either:
        - "discounted_1step": sum_{j=1}^k rho^(j-1) EVOI_{(j)}(b_0) - eta*(C_prefill + k*c_suffix)
        - "exact_2step": exact adaptive 2-step closed-set EM lookahead (+ discounted tail if T_max > 2)
        - "exact_dp": exact finite-horizon dynamic programming (small closed-set m <= 6, T <= 4)
    Stage 2 (Sunk-Prefill Sequential Verification Loop):
      Once the KV-Cache is resident, verifies the highest-value unqueried atom until
      marginal value <= eta * c_suffix or t == T_max, then decodes with the matching
      penalty-aware risk-adjusted Bayes decision rule.
    """

    def __init__(
        self,
        risk_lambda: float = 0.0,
        cost_eta: float = 0.0,
        max_steps: int = 5,
        batch_discount_rho: float = 0.85,
        k_min: int = 1,
        k_max: int | None = None,
        risk_aware_decode: bool = True,
        lookahead_mode: Literal["discounted_1step", "exact_2step", "exact_dp"] = "discounted_1step",
        dp_compress_bins: int | None = 7,
    ) -> None:
        self.risk_lambda = float(risk_lambda)
        self.cost_eta = float(cost_eta)
        self.max_steps = int(max_steps)
        self.batch_discount_rho = float(np.clip(batch_discount_rho, 0.0, 1.0))
        self.k_min = int(k_min)
        self.k_max = k_max
        self.risk_aware_decode = bool(risk_aware_decode)
        self.lookahead_mode = lookahead_mode
        self.dp_compress_bins = dp_compress_bins

    def _compute_atom_evoi(
        self,
        belief: ClosedSetBelief | OpenSetBelief,
        v: int,
        dist: VerifierDistribution,
        pmf_full: np.ndarray | None = None,
        anchor_action: frozenset[int] | None = None,
    ) -> float:
        if isinstance(belief, ClosedSetBelief):
            return exact_em_evoi(
                belief, v, dist, risk_lambda=self.risk_lambda, anchor_action=anchor_action
            )
        return exact_f1_evoi(
            belief,
            v,
            dist,
            risk_lambda=self.risk_lambda,
            k_min=self.k_min,
            k_max=self.k_max,
            pmf_full=pmf_full,
            anchor_action=anchor_action,
        )

    def _compute_pool_evois(
        self,
        belief: ClosedSetBelief | OpenSetBelief,
        atoms: list[int],
        verifier_dist_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], VerifierDistribution],
        anchor_action: frozenset[int] | None = None,
    ) -> list[float]:
        if isinstance(belief, ClosedSetBelief):
            return [
                exact_em_evoi(
                    belief,
                    v,
                    verifier_dist_fn(v, belief),
                    risk_lambda=self.risk_lambda,
                    anchor_action=anchor_action,
                )
                for v in atoms
            ]
        dists = [verifier_dist_fn(v, belief) for v in atoms]
        return exact_f1_evoi_batch(
            belief,
            atoms,
            dists,
            risk_lambda=self.risk_lambda,
            k_min=self.k_min,
            k_max=self.k_max,
            anchor_action=anchor_action,
        )

    def _decode(
        self,
        belief: ClosedSetBelief | OpenSetBelief,
        anchor_action: frozenset[int] | None = None,
    ) -> tuple[frozenset[int], float, float]:
        """Return (action, risk_adjusted_expected_utility, raw_expected_utility)."""
        lam = self.risk_lambda if self.risk_aware_decode else 0.0
        if isinstance(belief, ClosedSetBelief):
            return decode_closed_set_risk_adjusted(belief, anchor_action=anchor_action, risk_lambda=lam)
        return decode_open_set_gfm_risk_adjusted(
            belief, anchor_action=anchor_action, risk_lambda=lam, k_min=self.k_min, k_max=self.k_max
        )

    def _decode_unpenalized(
        self, belief: ClosedSetBelief | OpenSetBelief
    ) -> tuple[frozenset[int], float]:
        if isinstance(belief, ClosedSetBelief):
            return decode_closed_set_map(belief)
        return decode_open_set_gfm(belief, k_min=self.k_min, k_max=self.k_max)

    def stage1_amortized_net_value(
        self,
        atom_evois: list[float],
        cost_prefill: float,
        cost_suffix: float,
        atom_costs: list[float] | None = None,
    ) -> tuple[float, int]:
        """Compute Stage-1 KV-Cache amortized batch net value and optimal planned batch k*.

        Supports both uniform scalar `cost_suffix` and heterogeneous per-atom `atom_costs`.
        """
        if not atom_evois or self.max_steps <= 0:
            return -float("inf"), 0
        if atom_costs is None:
            pairs = sorted(((e, float(cost_suffix)) for e in atom_evois), key=lambda x: -x[0])[: self.max_steps]
        else:
            pairs = sorted(
                ((float(e), float(c)) for e, c in zip(atom_evois, atom_costs)),
                key=lambda x: -(x[0] - self.cost_eta * x[1]),
            )[: self.max_steps]
        best_net = -float("inf")
        best_k = 0
        cum_val = 0.0
        cum_suffix_cost = 0.0
        discount = 1.0
        for k, (ek, ck) in enumerate(pairs, start=1):
            if ek <= 0.0:
                break
            cum_val += discount * ek
            cum_suffix_cost += ck
            discount *= self.batch_discount_rho
            total_c = cost_prefill + cum_suffix_cost
            net = cum_val - self.cost_eta * total_c
            if net > best_net:
                best_net = net
                best_k = k
        return best_net, best_k

    def run(
        self,
        initial_belief: ClosedSetBelief | OpenSetBelief,
        probe_lr_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], float],
        verifier_dist_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], VerifierDistribution],
        cost_prefill: float = 1.0,
        cost_suffix: float = 0.05,
        candidate_atoms: list[int] | None = None,
        step_probe_lr_fn: Callable[[int, ClosedSetBelief | OpenSetBelief, int], float] | None = None,
        step_verifier_dist_fn: Callable[[int, ClosedSetBelief | OpenSetBelief, int], VerifierDistribution] | None = None,
        atom_suffix_costs: Sequence[float] | dict[int, float] | None = None,
    ) -> StructVOIResult:
        """Run full Two-Stage KV-Cache Amortized StructVOI loop."""
        t_ctrl_start = time.perf_counter()
        belief = initial_belief.copy()
        a0, u0 = self._decode_unpenalized(belief)
        pool = (
            list(range(belief.num_atoms))
            if candidate_atoms is None
            else list(candidate_atoms)
        )

        if self.max_steps <= 0 or not pool:
            return StructVOIResult(
                initial_action=a0,
                final_action=a0,
                initial_expected_utility=u0,
                final_expected_utility=u0,
                opened_prefix_cache=False,
                final_risk_adjusted_utility=u0,
                unpenalized_action=a0,
                unpenalized_expected_utility=u0,
                cpu_controller_ms=(time.perf_counter() - t_ctrl_start) * 1000.0,
                final_belief=belief,
            )

        def _dist_at_step(step_idx: int) -> Callable[[int, ClosedSetBelief | OpenSetBelief], VerifierDistribution]:
            if step_verifier_dist_fn is not None:
                return lambda v, b, _s=step_idx: step_verifier_dist_fn(v, b, _s)
            return verifier_dist_fn

        def _lr_at_step(v: int, b: ClosedSetBelief | OpenSetBelief, step_idx: int) -> float:
            if step_probe_lr_fn is not None:
                return float(step_probe_lr_fn(v, b, step_idx))
            return float(probe_lr_fn(v, b))

        # Optional exact DP / exact 2-step lookahead for Closed-Set EM
        use_exact_dp = self.lookahead_mode == "exact_dp" and isinstance(belief, ClosedSetBelief)
        use_exact_2step = (
            self.lookahead_mode == "exact_2step"
            and isinstance(belief, ClosedSetBelief)
            and self.max_steps >= 2
            and len(pool) >= 2
        )

        if use_exact_dp:
            from structvoi.core.multistep import run_exact_dp_em_controller

            return run_exact_dp_em_controller(
                belief=belief,
                anchor_action=a0,
                initial_u0=u0,
                pool=pool,
                lr_at_step_fn=_lr_at_step,
                dist_at_step_fn=_dist_at_step,
                cost_prefill=cost_prefill,
                cost_suffix=cost_suffix,
                cost_eta=self.cost_eta,
                max_steps=self.max_steps,
                risk_lambda=self.risk_lambda,
                risk_aware_decode=self.risk_aware_decode,
                compress_bins=self.dp_compress_bins,
                t_ctrl_start=t_ctrl_start,
            )

        def _atom_cost(v: int) -> float:
            if atom_suffix_costs is None:
                return float(cost_suffix)
            if isinstance(atom_suffix_costs, dict):
                return float(atom_suffix_costs.get(v, cost_suffix))
            return float(atom_suffix_costs[v])

        # Stage 1: Evaluate all unqueried atoms and decide whether to pay Prefill cost
        init_evois = self._compute_pool_evois(belief, pool, _dist_at_step(0), anchor_action=a0)
        pool_costs = [_atom_cost(v) for v in pool] if atom_suffix_costs is not None else None
        best_net, _ = self.stage1_amortized_net_value(
            init_evois, cost_prefill=cost_prefill, cost_suffix=cost_suffix, atom_costs=pool_costs
        )
        lookahead_first_scores: dict[int, float] | None = None
        if use_exact_2step:
            from structvoi.core.multistep import exact_em_two_step_adaptive_values

            two_step_vals = exact_em_two_step_adaptive_values(
                belief=belief,
                atoms=pool,
                dist_step0_fn=_dist_at_step(0),
                dist_step1_fn=_dist_at_step(1),
                cost_suffix=cost_suffix,
                cost_eta=self.cost_eta,
                risk_lambda=self.risk_lambda,
                anchor_action=a0,
            )
            lookahead_first_scores = {v: two_step_vals[v] - self.cost_eta * _atom_cost(v) for v in pool}
            best_2step_net = max(lookahead_first_scores.values()) - self.cost_eta * cost_prefill
            # If max_steps == 2, exact 2-step adaptive net value IS exact (replaces heuristic Eq. 9!).
            # If max_steps > 2, take the maximum of exact 2-step adaptive net value and discounted tail.
            if self.max_steps == 2:
                best_net = best_2step_net
            else:
                best_net = max(best_net, best_2step_net)

        if best_net <= 0.0:
            return StructVOIResult(
                initial_action=a0,
                final_action=a0,
                initial_expected_utility=u0,
                final_expected_utility=u0,
                opened_prefix_cache=False,
                stage1_amortized_net_value=best_net,
                final_risk_adjusted_utility=u0,
                unpenalized_action=a0,
                unpenalized_expected_utility=u0,
                cpu_controller_ms=(time.perf_counter() - t_ctrl_start) * 1000.0,
                final_belief=belief,
            )

        # Stage 2: Prefix KV-Cache is now resident (cost_prefill is sunk)
        queried: set[int] = set()
        queried_order: list[int] = []
        step_evois: list[float] = []
        step_lrs: list[float] = []
        prefill_paid = float(cost_prefill)
        suffix_paid = 0.0

        current_evois = {v: e for v, e in zip(pool, init_evois)}

        for step in range(self.max_steps):
            rem_pool = [v for v in pool if v not in queried]
            if not rem_pool:
                break

            if step == 0 and lookahead_first_scores is not None:
                best_v = max(rem_pool, key=lambda v: lookahead_first_scores[v])
                best_c = _atom_cost(best_v)
                best_evoi = lookahead_first_scores[best_v] + self.cost_eta * best_c
                if best_evoi <= 0.0:
                    break
            else:
                if step > 0:
                    rem_vals = self._compute_pool_evois(
                        belief, rem_pool, _dist_at_step(step), anchor_action=a0
                    )
                    current_evois = {v: e for v, e in zip(rem_pool, rem_vals)}
                if not current_evois:
                    break

                # In exact_2step mode with >= 2 steps remaining, also check 2-step complementarity
                if (
                    use_exact_2step
                    and isinstance(belief, ClosedSetBelief)
                    and (self.max_steps - step) >= 2
                    and len(rem_pool) >= 2
                ):
                    from structvoi.core.multistep import exact_em_two_step_adaptive_values

                    two_vals = exact_em_two_step_adaptive_values(
                        belief=belief,
                        atoms=rem_pool,
                        dist_step0_fn=_dist_at_step(step),
                        dist_step1_fn=_dist_at_step(step + 1),
                        cost_suffix=cost_suffix,
                        cost_eta=self.cost_eta,
                        risk_lambda=self.risk_lambda,
                        anchor_action=a0,
                    )
                    best_v = max(rem_pool, key=lambda v: two_vals[v] - self.cost_eta * _atom_cost(v))
                    best_c = _atom_cost(best_v)
                    best_evoi = two_vals[best_v]
                else:
                    best_v = max(rem_pool, key=lambda v: current_evois[v] - self.cost_eta * _atom_cost(v))
                    best_c = _atom_cost(best_v)
                    best_evoi = current_evois[best_v]

                # Stop as soon as marginal value no longer beats this atom's suffix cost
                if best_evoi <= 0.0 or (step > 0 and best_evoi <= self.cost_eta * best_c):
                    break

            lr = _lr_at_step(best_v, belief, step)
            belief = belief.update(best_v, lr)
            queried.add(best_v)
            queried_order.append(best_v)
            step_evois.append(best_evoi)
            step_lrs.append(lr)
            suffix_paid += float(best_c)

        af, uf_risk, uf_raw = self._decode(belief, anchor_action=a0)
        a_unpen, u_unpen = self._decode_unpenalized(belief)
        return StructVOIResult(
            initial_action=a0,
            final_action=af,
            initial_expected_utility=u0,
            final_expected_utility=uf_raw,
            opened_prefix_cache=True,
            queried_atoms=queried_order,
            step_evois=step_evois,
            step_lrs=step_lrs,
            stage1_amortized_net_value=best_net,
            total_cost=prefill_paid + suffix_paid,
            prefill_cost_paid=prefill_paid,
            suffix_cost_paid=suffix_paid,
            final_risk_adjusted_utility=uf_risk,
            unpenalized_action=a_unpen,
            unpenalized_expected_utility=u_unpen,
            cpu_controller_ms=(time.perf_counter() - t_ctrl_start) * 1000.0,
            final_belief=belief,
        )
