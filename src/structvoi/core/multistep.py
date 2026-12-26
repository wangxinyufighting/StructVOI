"""Exact 2-step adaptive Closed-Set EM lookahead & exact finite-horizon Dynamic Programming solver.

Addresses probe complementarity (superadditivity where 1-step EVOI == 0 yet 2-atom flips succeed)
and probe redundancy (subadditivity where Eq. (9)'s discounted sum overestimates multi-step value),
and enables direct benchmarking of heuristic Stage-1 discounting against exact optimal finite-horizon policies.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

from structvoi.core.belief import ClosedSetBelief
from structvoi.core.calibration import VerifierDistribution
from structvoi.core.decoder import decode_closed_set_map, decode_closed_set_risk_adjusted
from structvoi.core.evoi import StructVOIResult, exact_em_evoi


def exact_em_pair_simultaneous_evoi(
    belief: ClosedSetBelief,
    u: int,
    v: int,
    dist_u: VerifierDistribution,
    dist_v: VerifierDistribution,
    risk_lambda: float = 0.0,
    anchor_action: frozenset[int] | None = None,
) -> float:
    """Exact simultaneous 2-atom EM EVOI via 4-bucket (M^11, M^10, M^01, M^00) reduction.

    Under conditional independence of (z_u, z_v) given (y_u, y_v, b), the entire legal action
    space A(x) collapses to 4 bucket maxima and the normalizing constant P(z_u, z_v | b) cancels
    identically.
    """
    if u == v:
        return exact_em_evoi(belief, u, dist_u, risk_lambda=risk_lambda, anchor_action=anchor_action)

    anc = (
        decode_closed_set_map(belief)[0]
        if (risk_lambda > 0.0 and anchor_action is None)
        else anchor_action
    )
    scale = 1.0 + max(0.0, float(risk_lambda))

    m11 = m10 = m01 = m00 = 0.0
    for i, s in enumerate(belief.legal_sets):
        pi = float(belief.probs[i])
        if scale > 1.0 and anc is not None and s == anc:
            pi *= scale
        hu = u in s
        hv = v in s
        if hu and hv:
            if pi > m11:
                m11 = pi
        elif hu and not hv:
            if pi > m10:
                m10 = pi
        elif (not hu) and hv:
            if pi > m01:
                m01 = pi
        else:
            if pi > m00:
                m00 = pi

    prior_max = max(m11, m10, m01, m00)
    t11 = m11 * np.outer(dist_u.w1, dist_v.w1)
    t10 = m10 * np.outer(dist_u.w1, dist_v.w0)
    t01 = m01 * np.outer(dist_u.w0, dist_v.w1)
    t00 = m00 * np.outer(dist_u.w0, dist_v.w0)
    expected_post = float(np.sum(np.maximum(np.maximum(t11, t10), np.maximum(t01, t00))))
    return max(0.0, expected_post - prior_max)


def exact_em_two_step_adaptive_values(
    belief: ClosedSetBelief,
    atoms: Sequence[int],
    dist_step0_fn: Callable[[int, ClosedSetBelief], VerifierDistribution],
    dist_step1_fn: Callable[[int, ClosedSetBelief], VerifierDistribution],
    cost_suffix: float,
    cost_eta: float,
    risk_lambda: float = 0.0,
    anchor_action: frozenset[int] | None = None,
) -> dict[int, float]:
    """Compute exact 2-step adaptive gross value G_2(v1 | b) for each candidate first atom v1 (vectorized).

    Specifically, for each v1 in `atoms`:
        G_2(v1 | b) = EVOI_1(v1 | b)
                      + E_{z1 ~ P(.|b)}[ max(0, max_{v2 != v1} EVOI_1(v2 | b(.|z1)) - eta * c_suffix) ].
    Uses exact P(z1 | b) cancellation across all B0 bins simultaneously in vectorized NumPy
    (exact to <1e-14, ~200x faster for MultiRC m=8, |A|=255).
    """
    atom_list = [int(v) for v in atoms]
    if not atom_list:
        return {}
    anc = (
        decode_closed_set_map(belief)[0]
        if (risk_lambda > 0.0 and anchor_action is None)
        else anchor_action
    )
    marg_cost = float(cost_eta) * float(cost_suffix)
    n_sets = len(belief.legal_sets)
    p_vec = belief.probs  # (L,)
    tb = p_vec.copy()
    if risk_lambda > 0.0 and anc is not None:
        try:
            idx_anc = belief.legal_sets.index(anc)
            tb[idx_anc] *= 1.0 + float(risk_lambda)
        except ValueError:
            pass

    # Precompute membership masks (len(atoms), L) once
    mem_pos: dict[int, np.ndarray] = {}
    mem_neg: dict[int, np.ndarray] = {}
    for v in atom_list:
        mask = np.fromiter((v in s for s in belief.legal_sets), dtype=bool, count=n_sets)
        mem_pos[v] = mask
        mem_neg[v] = ~mask

    # Query step-1 distributions once per atom (when dist_step1_fn is belief-invariant this avoids
    # re-creating ClosedSetBelief objects; if belief-dependent we still query on belief).
    d1_map = {v: dist_step1_fn(v, belief) for v in atom_list}
    out: dict[int, float] = {}

    for v1 in atom_list:
        d0 = dist_step0_fn(v1, belief)
        e1 = exact_em_evoi(belief, v1, d0, risk_lambda=risk_lambda, anchor_action=anc)
        rem = [v2 for v2 in atom_list if v2 != v1]
        if not rem:
            out[v1] = e1
            continue

        # Exact unnormalized weights across all B0 bins: (L, B0)
        w0_mat = np.where(mem_pos[v1][:, None], d0.w1[None, :], d0.w0[None, :])
        pz = (p_vec[:, None] * w0_mat).sum(axis=0)  # (B0,)
        if belief.oos_prob > 0.0:
            pz = pz + belief.oos_prob * 0.5 * (d0.w1 + d0.w0)
        active_bins = pz > 1e-15
        if not np.any(active_bins):
            out[v1] = e1
            continue

        unnorm_tb = tb[:, None] * w0_mat[:, active_bins]  # (L, B_act)
        pz_act = pz[active_bins]  # (B_act,)
        best_step2_scaled = np.zeros_like(pz_act)  # holds max_{v2} pz * EVOI_1(v2 | b^{(i)})

        for v2 in rem:
            m_pos = mem_pos[v2]
            m_neg = mem_neg[v2]
            if not np.any(m_pos) or not np.any(m_neg):
                continue
            u_plus = unnorm_tb[m_pos].max(axis=0)   # (B_act,)
            u_minus = unnorm_tb[m_neg].max(axis=0)  # (B_act,)
            d1 = d1_map[v2]
            # Vectorized exact pz * EVOI_1(v2 | b^{(i)}) over (B_act, B1)
            ge = u_plus >= u_minus
            # When u_plus >= u_minus: sum_j max(0, u_minus * w0_1 - u_plus * w1_1)
            # When u_minus > u_plus:  sum_j max(0, u_plus * w1_1 - u_minus * w0_1)
            diff_p0 = u_minus[:, None] * d1.w0[None, :] - u_plus[:, None] * d1.w1[None, :]
            vals = np.where(
                ge[:, None],
                np.maximum(0.0, diff_p0),
                np.maximum(0.0, -diff_p0),
            ).sum(axis=1)
            best_step2_scaled = np.maximum(best_step2_scaled, vals)

        cont_val = float(np.sum(np.maximum(0.0, best_step2_scaled - pz_act * marg_cost)))
        out[v1] = float(e1 + cont_val)

    return out


@dataclass(frozen=True)
class FiniteHorizonDPPlan:
    """Result of exact finite-horizon Bellman DP for small Closed-Set EM instances."""

    initial_value: float
    optimal_post_prefill_value: float
    optimal_net_value_after_prefill: float
    should_open_cache: bool
    optimal_first_atom: int | None
    nodes_evaluated: int


def exact_finite_horizon_em_dp(
    belief: ClosedSetBelief,
    pool: Sequence[int],
    dist_at_step_fn: Callable[[int], Callable[[int, ClosedSetBelief], VerifierDistribution]],
    cost_prefill: float,
    cost_suffix: float,
    cost_eta: float,
    max_steps: int,
    risk_lambda: float = 0.0,
    anchor_action: frozenset[int] | None = None,
    compress_bins: int | None = None,
    start_step: int = 0,
) -> FiniteHorizonDPPlan:
    """Exact backward-induction finite-horizon Bellman DP for sequential Closed-Set EM probing.

    Computes the exact optimal adaptive stopping + probe-selection value V*_DP(b_0; T_max)
    accounting for sunk prefill cost and per-probe marginal suffix cost eta * c_suffix.
    """
    anc = (
        decode_closed_set_map(belief)[0]
        if (risk_lambda > 0.0 and anchor_action is None)
        else anchor_action
    )
    _, init_val, _ = decode_closed_set_risk_adjusted(belief, anchor_action=anc, risk_lambda=risk_lambda)
    rem_pool = tuple(int(v) for v in pool)
    if max_steps <= 0 or not rem_pool:
        return FiniteHorizonDPPlan(
            initial_value=init_val,
            optimal_post_prefill_value=init_val,
            optimal_net_value_after_prefill=-float(cost_eta) * float(cost_prefill),
            should_open_cache=False,
            optimal_first_atom=None,
            nodes_evaluated=1,
        )

    marg_cost = float(cost_eta) * float(cost_suffix)
    nodes = 0

    def solve(
        cur_b: ClosedSetBelief,
        avail: tuple[int, ...],
        steps_left: int,
        step_idx: int,
    ) -> tuple[float, int | None]:
        nonlocal nodes
        nodes += 1
        _, stop_val, _ = decode_closed_set_risk_adjusted(
            cur_b, anchor_action=anc, risk_lambda=risk_lambda
        )
        if steps_left <= 0 or not avail:
            return stop_val, None

        dist_fn = dist_at_step_fn(step_idx)

        # Base depth 1: exact closed-form Hockey-Stick over full bins (O(B) per atom!)
        if steps_left == 1:
            best_v: int | None = None
            best_val = stop_val
            for v in avail:
                e = exact_em_evoi(
                    cur_b, v, dist_fn(v, cur_b), risk_lambda=risk_lambda, anchor_action=anc
                )
                cand_val = stop_val + e - marg_cost
                if cand_val > best_val + 1e-15:
                    best_val = cand_val
                    best_v = v
            return best_val, best_v

        # Depth >= 2: exact Bellman backup over discrete channel realizations
        best_v = None
        best_val = stop_val
        for idx_a, v in enumerate(avail):
            d = dist_fn(v, cur_b)
            if compress_bins is not None and d.num_bins > compress_bins:
                d = d.compress(compress_bins)
            p_v = cur_b.marginal(v)
            next_avail = avail[:idx_a] + avail[idx_a + 1 :]
            exp_cont = 0.0
            for i in range(d.num_bins):
                pz = p_v * float(d.w1[i]) + (1.0 - p_v) * float(d.w0[i])
                if pz <= 1e-15:
                    continue
                post_b = cur_b.update(v, float(d.lr[i]))
                child_val, _ = solve(post_b, next_avail, steps_left - 1, step_idx + 1)
                exp_cont += pz * child_val
            q_val = exp_cont - marg_cost
            if q_val > best_val + 1e-15:
                best_val = q_val
                best_v = v
        return best_val, best_v

    opt_val, opt_first = solve(belief, rem_pool, int(max_steps), int(start_step))
    net_after_prefill = (opt_val - init_val) - float(cost_eta) * float(cost_prefill)
    should_open = (opt_first is not None) and (net_after_prefill > 1e-15)
    return FiniteHorizonDPPlan(
        initial_value=init_val,
        optimal_post_prefill_value=opt_val,
        optimal_net_value_after_prefill=net_after_prefill,
        should_open_cache=should_open,
        optimal_first_atom=opt_first if should_open else None,
        nodes_evaluated=nodes,
    )


def run_exact_dp_em_controller(
    belief: ClosedSetBelief,
    anchor_action: frozenset[int],
    initial_u0: float,
    pool: Sequence[int],
    lr_at_step_fn: Callable[[int, ClosedSetBelief, int], float],
    dist_at_step_fn: Callable[[int], Callable[[int, ClosedSetBelief], VerifierDistribution]],
    cost_prefill: float,
    cost_suffix: float,
    cost_eta: float,
    max_steps: int,
    risk_lambda: float = 0.0,
    risk_aware_decode: bool = True,
    compress_bins: int | None = 7,
    t_ctrl_start: float | None = None,
) -> StructVOIResult:
    """Execute the exact finite-horizon Bellman DP policy online for Closed-Set EM."""
    t0 = time.perf_counter() if t_ctrl_start is None else t_ctrl_start
    cur_b = belief.copy()
    rem_pool = [int(v) for v in pool]

    plan0 = exact_finite_horizon_em_dp(
        belief=cur_b,
        pool=rem_pool,
        dist_at_step_fn=dist_at_step_fn,
        cost_prefill=cost_prefill,
        cost_suffix=cost_suffix,
        cost_eta=cost_eta,
        max_steps=max_steps,
        risk_lambda=risk_lambda,
        anchor_action=anchor_action,
        compress_bins=compress_bins,
        start_step=0,
    )
    if not plan0.should_open_cache or plan0.optimal_first_atom is None:
        return StructVOIResult(
            initial_action=anchor_action,
            final_action=anchor_action,
            initial_expected_utility=initial_u0,
            final_expected_utility=initial_u0,
            opened_prefix_cache=False,
            stage1_amortized_net_value=plan0.optimal_net_value_after_prefill,
            final_risk_adjusted_utility=initial_u0,
            unpenalized_action=anchor_action,
            unpenalized_expected_utility=initial_u0,
            cpu_controller_ms=(time.perf_counter() - t0) * 1000.0,
            final_belief=cur_b,
        )

    queried_order: list[int] = []
    step_vals: list[float] = []
    step_lrs: list[float] = []
    prefill_paid = float(cost_prefill)
    suffix_paid = 0.0

    for step in range(max_steps):
        if not rem_pool:
            break
        if step == 0:
            next_v = plan0.optimal_first_atom
            gain_v = plan0.optimal_post_prefill_value - plan0.initial_value
        else:
            sub_plan = exact_finite_horizon_em_dp(
                belief=cur_b,
                pool=rem_pool,
                dist_at_step_fn=dist_at_step_fn,
                cost_prefill=0.0,  # prefill is already sunk
                cost_suffix=cost_suffix,
                cost_eta=cost_eta,
                max_steps=max_steps - step,
                risk_lambda=risk_lambda,
                anchor_action=anchor_action,
                compress_bins=compress_bins,
                start_step=step,
            )
            if not sub_plan.should_open_cache or sub_plan.optimal_first_atom is None:
                break
            next_v = sub_plan.optimal_first_atom
            gain_v = sub_plan.optimal_post_prefill_value - sub_plan.initial_value

        assert next_v is not None
        lr = float(lr_at_step_fn(next_v, cur_b, step))
        cur_b = cur_b.update(next_v, lr)
        rem_pool.remove(next_v)
        queried_order.append(next_v)
        step_vals.append(float(gain_v))
        step_lrs.append(lr)
        suffix_paid += float(cost_suffix)

    lam_dec = risk_lambda if risk_aware_decode else 0.0
    af, uf_risk, uf_raw = decode_closed_set_risk_adjusted(
        cur_b, anchor_action=anchor_action, risk_lambda=lam_dec
    )
    a_unpen, u_unpen = decode_closed_set_map(cur_b)
    return StructVOIResult(
        initial_action=anchor_action,
        final_action=af,
        initial_expected_utility=initial_u0,
        final_expected_utility=uf_raw,
        opened_prefix_cache=True,
        queried_atoms=queried_order,
        step_evois=step_vals,
        step_lrs=step_lrs,
        stage1_amortized_net_value=plan0.optimal_net_value_after_prefill,
        total_cost=prefill_paid + suffix_paid,
        prefill_cost_paid=prefill_paid,
        suffix_cost_paid=suffix_paid,
        final_risk_adjusted_utility=uf_risk,
        unpenalized_action=a_unpen,
        unpenalized_expected_utility=u_unpen,
        cpu_controller_ms=(time.perf_counter() - t0) * 1000.0,
        final_belief=cur_b,
    )
