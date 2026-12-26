"""Exact Bayes-optimal structured decoders for Closed-Set EM and Open-Set Set-F1."""

from __future__ import annotations

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief

import numpy as np


def decode_closed_set_map(belief: ClosedSetBelief) -> tuple[frozenset[int], float]:
    """Exact MAP structured decision over legal action space A(x)."""
    idx = int(np.argmax(belief.probs))
    return belief.legal_sets[idx], float(belief.probs[idx])


def decode_closed_set_risk_adjusted(
    belief: ClosedSetBelief,
    anchor_action: frozenset[int] | None = None,
    risk_lambda: float = 0.0,
) -> tuple[frozenset[int], float, float]:
    """Exact Bayes-optimal risk-adjusted EM decoder matching Theorem 1.2 for all lambda >= 0.

    Maximizes E_b[U_lambda(a, Y; a_0)] where:
        U_lambda(a, Y; a_0) = I(a == Y) - lambda * I(Y == a_0 and a != a_0).
    Thus switches from anchor `a_0` to `a_best = argmax_{a != a_0} b(a)` iff
        b(a_best) > (1 + lambda) * b(a_0).

    Returns:
        (chosen_action, expected_risk_adjusted_utility, expected_raw_em_utility).
    """
    a_map, p_map = decode_closed_set_map(belief)
    if risk_lambda <= 0.0 or anchor_action is None:
        return a_map, p_map, p_map

    try:
        idx_anc = belief.legal_sets.index(anchor_action)
    except ValueError:
        return a_map, p_map, p_map

    p_anc = float(belief.probs[idx_anc])
    if a_map == anchor_action:
        return anchor_action, p_anc, p_anc

    # Compare switching to a_map vs retaining anchor_action under penalty (1 + lambda)
    if p_map > (1.0 + risk_lambda) * p_anc + 1e-15:
        return a_map, float(p_map - risk_lambda * p_anc), p_map
    return anchor_action, p_anc, p_anc


def _max_weight_independent_set_exact(
    weights: np.ndarray, k: int, incompat_edges: list[tuple[int, int]]
) -> tuple[frozenset[int] | None, float]:
    """Exact Branch-and-Bound max-weight independent set of exact size k.

    For open-set prescriptions (m <= 60) with sparse contraindication edges,
    this runs in sub-millisecond time while guaranteeing exact global optimality.
    """
    m = weights.shape[0]
    if k == 0:
        return frozenset(), 0.0
    if k > m:
        return None, -1.0

    # Order nodes by descending weight for tightest upper bounds
    order = np.argsort(-weights)
    w_sorted = weights[order]
    inv_pos = {int(orig): pos for pos, orig in enumerate(order)}

    adj = [0] * m  # bitmask of incompatible neighbors in sorted index space
    for u, v in incompat_edges:
        if u in inv_pos and v in inv_pos and u != v:
            pu, pv = inv_pos[u], inv_pos[v]
            adj[pu] |= 1 << pv
            adj[pv] |= 1 << pu

    # Prefix sums of top remaining weights for fast optimistic bound
    best_val = -1.0
    best_mask = -1

    def dfs(pos: int, picked: int, cur_val: float, chosen_mask: int, forbidden_mask: int) -> None:
        nonlocal best_val, best_mask
        need = k - picked
        if need == 0:
            if cur_val > best_val:
                best_val = cur_val
                best_mask = chosen_mask
            return
        if pos + need > m:
            return

        # Tight optimistic upper bound: sum of next `need` non-forbidden items
        ub = cur_val
        cnt = 0
        idx = pos
        while cnt < need and idx < m:
            if not (forbidden_mask & (1 << idx)):
                ub += float(w_sorted[idx])
                cnt += 1
            idx += 1
        if cnt < need or ub <= best_val + 1e-12:
            return

        # Branch 1: take `pos` if not forbidden
        if not (forbidden_mask & (1 << pos)):
            dfs(
                pos + 1,
                picked + 1,
                cur_val + float(w_sorted[pos]),
                chosen_mask | (1 << pos),
                forbidden_mask | adj[pos],
            )
        # Branch 2: skip `pos`
        dfs(pos + 1, picked, cur_val, chosen_mask, forbidden_mask)

    dfs(0, 0, 0.0, 0, 0)
    if best_mask < 0:
        return None, -1.0
    chosen = frozenset(int(order[i]) for i in range(m) if (best_mask & (1 << i)))
    return chosen, float(best_val)


def decode_open_set_gfm(
    belief: OpenSetBelief,
    k_min: int = 1,
    k_max: int | None = None,
) -> tuple[frozenset[int], float]:
    """Exact Bayes-optimal Set-F1 decoder (GFM) over all 2^m subsets (with optional constraints).

    By exact Poisson-Binomial order invariance (Theorem 1.3), when unconstrained,
    the optimal size-k set is strictly Top-k by marginal probability p_u.
    When pairwise incompatibility edges exist, uses exact Branch-and-Bound per size k.
    """
    m = belief.num_atoms
    if m == 0:
        return frozenset(), 1.0 if k_min == 0 else 0.0

    hi_k = m if k_max is None else min(m, int(k_max))
    lo_k = max(0, min(int(k_min), hi_k))

    best_set: frozenset[int] = frozenset()
    best_val = -1.0
    sorted_idx = np.argsort(-belief.marginals)

    if lo_k == 0:
        val0 = float(belief.length_pmf()[0])
        best_set, best_val = frozenset(), val0

    has_constraints = len(belief.incompat_edges) > 0
    k_range = list(range(max(1, lo_k), hi_k + 1))
    w_map = belief.exact_gfm_weights_all_k(k_range) if k_range else {}
    for k in k_range:
        w = w_map[k]
        if not has_constraints:
            top_k = sorted_idx[:k]
            val = float(np.sum(w[top_k]))
            if val > best_val:
                best_val = val
                best_set = frozenset(int(u) for u in top_k)
        else:
            cand, val = _max_weight_independent_set_exact(w, k, belief.incompat_edges)
            if cand is not None and val > best_val:
                best_val = val
                best_set = cand

    return best_set, float(best_val)


def decode_open_set_gfm_risk_adjusted(
    belief: OpenSetBelief,
    anchor_action: frozenset[int] | None = None,
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
) -> tuple[frozenset[int], float, float]:
    """Exact Bayes-optimal edit-proportional risk-adjusted Set-F1 decoder matching anchored Set-F1 EVOI.

    Maximizes E_b[U_{F1,lambda}(a, Y; a_0)] where:
        U_{F1,lambda}(a, Y; a_0) = F1(a, Y) - lambda * (1 - F1(a, a_0)) * F1(a_0, Y).
    For any subset a of size k, 1 - F1(a, a_0) = 1 - 2|a cap a_0| / (k + |a_0|), which is
    purely additive per atom in a_0:
        E_b[U_{F1,lambda}(a, Y; a_0)] = -lambda * u_anc
                                        + sum_{u in a} [ w_u(k) + (2*lambda*u_anc / (k + |a_0|)) * I(u in a_0) ].
    Hence exact global maximization over all 2^m subsets remains O(K_max * m) unconstrained and
    uses the exact Branch-and-Bound MWIS solver when `belief.incompat_edges` is non-empty!

    Returns:
        (chosen_action, expected_risk_adjusted_utility, expected_raw_f1_utility).
    """
    if risk_lambda <= 0.0 or anchor_action is None:
        a_opt, u_opt = decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)
        return a_opt, u_opt, u_opt

    m = belief.num_atoms
    if m == 0:
        u0 = 1.0 if k_min == 0 else 0.0
        return frozenset(), u0, u0

    hi_k = m if k_max is None else min(m, int(k_max))
    lo_k = max(0, min(int(k_min), hi_k))
    u_anc = belief.exact_expected_f1(anchor_action)
    k0 = len(anchor_action)
    anc_list = [u for u in anchor_action if 0 <= u < m]

    best_set: frozenset[int] = frozenset()
    best_risk_val = -float("inf")
    best_raw_val = 0.0

    if lo_k == 0:
        val0 = float(belief.length_pmf()[0])
        pen0 = 0.0 if k0 == 0 else float(risk_lambda) * u_anc
        best_set = frozenset()
        best_risk_val = val0 - pen0
        best_raw_val = val0

    has_constraints = len(belief.incompat_edges) > 0
    k_range = list(range(max(1, lo_k), hi_k + 1))
    w_map = belief.exact_gfm_weights_all_k(k_range) if k_range else {}

    b2 = float(belief.f_beta) ** 2
    num_b = 1.0 + b2
    for k in k_range:
        w = w_map[k]
        w_adj = w.copy()
        bonus = (num_b * float(risk_lambda) * u_anc) / (k + b2 * k0)
        if anc_list:
            w_adj[anc_list] += bonus
        if not has_constraints:
            top_k = np.argsort(-w_adj, kind="stable")[:k]
            risk_val = float(np.sum(w_adj[top_k])) - float(risk_lambda) * u_anc
            raw_val = float(np.sum(w[top_k]))
            if risk_val > best_risk_val + 1e-15:
                best_risk_val = risk_val
                best_raw_val = raw_val
                best_set = frozenset(int(u) for u in top_k)
        else:
            cand, val_adj = _max_weight_independent_set_exact(w_adj, k, belief.incompat_edges)
            if cand is not None:
                risk_val = float(val_adj) - float(risk_lambda) * u_anc
                raw_val = float(sum(w[u] for u in cand))
                if risk_val > best_risk_val + 1e-15:
                    best_risk_val = risk_val
                    best_raw_val = raw_val
                    best_set = cand

    return best_set, float(best_risk_val), float(best_raw_val)
