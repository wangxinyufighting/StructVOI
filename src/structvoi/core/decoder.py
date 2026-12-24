"""Exact Bayes-optimal structured decoders for Closed-Set EM and Open-Set Set-F1."""

from __future__ import annotations

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief

import numpy as np


def decode_closed_set_map(belief: ClosedSetBelief) -> tuple[frozenset[int], float]:
    """Exact MAP structured decision over legal action space A(x)."""
    idx = int(np.argmax(belief.probs))
    return belief.legal_sets[idx], float(belief.probs[idx])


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
