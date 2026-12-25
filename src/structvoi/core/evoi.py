"""Exact Structured EVOI (Theorems 1-3) & KV-Cache Two-Stage Amortized Controller."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import VerifierDistribution
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm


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


def can_prune_em_zero_evoi(
    m_plus: float,
    m_minus: float,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
) -> bool:
    """Theorem 2.3 Exact O(1) Zero-EVOI Pruning Certificate for Closed-Set EM.

    Returns True iff EVOI^(lambda)(v | b) == 0 identically (no need to integrate).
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
) -> float:
    """Theorem 1.2 Exact Closed-Form EM EVOI via Hockey-Stick Divergence.

    For v in a*(b) (M_v^+ >= M_v^-):
        EVOI^(lambda)(v | b) = M_v^- * E_{(1+lambda) * M_v^+ / M_v^-}(P_0 || P_1)
    For v not in a*(b) (M_v^- > M_v^+):
        EVOI^(lambda)(v | b) = M_v^+ * E_{(1+lambda) * M_v^- / M_v^+}(P_1 || P_0).
    """
    m_plus, m_minus, _, _ = belief.best_with_and_without(v)
    if can_prune_em_zero_evoi(m_plus, m_minus, dist, risk_lambda=risk_lambda):
        return 0.0

    if m_plus >= m_minus:
        gamma = (1.0 + risk_lambda) * (m_plus / m_minus)
        return float(m_minus * hockey_stick_divergence(dist, gamma, direction="p0_vs_p1"))
    else:
        gamma = (1.0 + risk_lambda) * (m_minus / m_plus)
        return float(m_plus * hockey_stick_divergence(dist, gamma, direction="p1_vs_p0"))


def exact_f1_evoi(
    belief: OpenSetBelief,
    v: int,
    dist: VerifierDistribution,
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
    pmf_full: np.ndarray | None = None,
) -> float:
    """Theorem 1.3 Exact Polynomial-Time Set-F1 EVOI over all 2^m Subsets.

    Uses exact Poisson-Binomial order invariance: for EVERY cardinality k and EVERY
    verifier realization z_v, the optimal set excluding v is Top-k(V \\ {v}) and the
    optimal set including v is {v} U Top-(k-1)(V \\ {v}).

    Thus the exponential 2^m maximization collapses EXACTLY to at most 2 * K_max
    pre-sorted candidate actions.
    """
    m = belief.num_atoms
    if m == 0:
        return 0.0
    if dist.lr_min >= 1.0 - 1e-12 and dist.lr_max <= 1.0 + 1e-12:
        return 0.0

    hi_k = m if k_max is None else min(m, int(k_max))
    lo_k = max(0, min(int(k_min), hi_k))
    p_v = float(belief.marginals[v])

    # Pre-sort V \ {v} descending by marginal probability (strictly invariant to z_v!)
    others = [u for u in range(m) if u != v]
    others_sorted = sorted(others, key=lambda u: -float(belief.marginals[u]))
    n_oth = len(others_sorted)

    alpha_blocks: list[np.ndarray] = []
    beta_blocks: list[np.ndarray] = []

    if lo_k == 0:
        p_all_others_zero = float(np.prod(1.0 - belief.marginals[others])) if others else 1.0
        alpha_blocks.append(np.array([0.0], dtype=np.float64))
        beta_blocks.append(np.array([(1.0 - p_v) * p_all_others_zero], dtype=np.float64))

    k_start = max(1, lo_k)
    if k_start <= hi_k:
        k_arr = np.arange(k_start, hi_k + 1, dtype=np.int64)
        w1_mat, w0_mat = belief.conditional_gfm_weight_matrices(v, k_arr, pmf_full=pmf_full)

        if n_oth > 0:
            cs1 = np.cumsum(w1_mat[:, others_sorted], axis=1)  # (K, m-1)
            cs0 = np.cumsum(w0_mat[:, others_sorted], axis=1)  # (K, m-1)
        else:
            cs1 = np.zeros((len(k_arr), 0), dtype=np.float64)
            cs0 = np.zeros((len(k_arr), 0), dtype=np.float64)

        # Candidate 1: a_k^{(-v)} = Top-k(V \ {v}) for all k <= n_oth
        m_mask = k_arr <= n_oth
        if np.any(m_mask):
            m_rows = np.nonzero(m_mask)[0]
            m_cols = k_arr[m_mask] - 1
            alpha_blocks.append(p_v * cs1[m_rows, m_cols])
            beta_blocks.append((1.0 - p_v) * cs0[m_rows, m_cols])

        # Candidate 2: a_k^{(+v)} = {v} U Top-(k-1)(V \ {v}) for all k - 1 <= n_oth
        p_mask = (k_arr - 1) <= n_oth
        if np.any(p_mask):
            p_rows = np.nonzero(p_mask)[0]
            p_ks = k_arr[p_mask]
            u1_plus = w1_mat[p_rows, v].copy()
            u0_plus = w0_mat[p_rows, v].copy()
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
    prior_vals = alpha_arr + beta_arr
    best_prior_idx = int(np.argmax(prior_vals))

    if risk_lambda <= 0.0:
        # Exact EVOI = sum_i max_a (alpha_a * w1_i + beta_a * w0_i) - max_a (alpha_a + beta_a)
        post_matrix = alpha_arr[:, None] * dist.w1[None, :] + beta_arr[:, None] * dist.w0[None, :]
        expected_post = float(np.sum(np.max(post_matrix, axis=0)))
        return max(0.0, expected_post - float(prior_vals[best_prior_idx]))

    # Risk-adjusted EVOI: penalize negative utility delta branch by (1 + risk_lambda)
    d_alpha = alpha_arr - alpha_arr[best_prior_idx]  # p_v * delta_1(a)
    d_beta = beta_arr - beta_arr[best_prior_idx]     # (1 - p_v) * delta_0(a)

    adj_alpha = np.where(d_alpha >= 0.0, d_alpha, (1.0 + risk_lambda) * d_alpha)
    adj_beta = np.where(d_beta >= 0.0, d_beta, (1.0 + risk_lambda) * d_beta)

    adv_matrix = adj_alpha[:, None] * dist.w1[None, :] + adj_beta[:, None] * dist.w0[None, :]
    best_adv = np.maximum(0.0, np.max(adv_matrix, axis=0))
    return float(np.sum(best_adv))


def exact_f1_evoi_batch(
    belief: OpenSetBelief,
    atoms: list[int],
    dists: list[VerifierDistribution],
    risk_lambda: float = 0.0,
    k_min: int = 1,
    k_max: int | None = None,
) -> list[float]:
    """Batch-vectorized Theorem 1.3 Exact Set-F1 EVOI for all candidate atoms simultaneously (~15x faster!)."""
    m = belief.num_atoms
    if m == 0 or not atoms:
        return [0.0] * len(atoms)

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
    k_arr = np.arange(k_start, hi_k + 1, dtype=np.int64) if k_start <= hi_k else np.array([], dtype=np.int64)

    act_atoms = [atoms[i] for i in active_pos]
    if len(k_arr) > 0:
        w1_all, w0_all = belief.batch_conditional_gfm_weight_matrices(act_atoms, k_arr)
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

    for local_i, orig_i in enumerate(active_pos):
        v = atoms[orig_i]
        dist = dists[orig_i]
        p_v = float(belief.marginals[v])
        others_sorted = [u for u in sort_order if u != v]

        alpha_blocks: list[np.ndarray] = []
        beta_blocks: list[np.ndarray] = []

        if lo_k == 0:
            p_all_others_zero = float(np.prod(1.0 - belief.marginals[others_sorted])) if others_sorted else 1.0
            alpha_blocks.append(np.array([0.0], dtype=np.float64))
            beta_blocks.append(np.array([(1.0 - p_v) * p_all_others_zero], dtype=np.float64))

        if len(k_arr) > 0:
            w1_mat = w1_all[local_i]
            w0_mat = w0_all[local_i]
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
        prior_vals = alpha_arr + beta_arr
        best_prior_idx = int(np.argmax(prior_vals))

        if risk_lambda <= 0.0:
            post_matrix = alpha_arr[:, None] * dist.w1[None, :] + beta_arr[:, None] * dist.w0[None, :]
            expected_post = float(np.sum(np.max(post_matrix, axis=0)))
            out[orig_i] = max(0.0, expected_post - float(prior_vals[best_prior_idx]))
        else:
            d_alpha = alpha_arr - alpha_arr[best_prior_idx]
            d_beta = beta_arr - beta_arr[best_prior_idx]
            adj_alpha = np.where(d_alpha >= 0.0, d_alpha, (1.0 + risk_lambda) * d_alpha)
            adj_beta = np.where(d_beta >= 0.0, d_beta, (1.0 + risk_lambda) * d_beta)
            adv_matrix = adj_alpha[:, None] * dist.w1[None, :] + adj_beta[:, None] * dist.w0[None, :]
            out[orig_i] = float(np.sum(np.maximum(0.0, np.max(adv_matrix, axis=0))))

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


class StructVOIController:
    """KV-Cache Two-Stage Amortized Structured EVOI Controller.

    Explicitly models Transformer prefix caching economics:
      C(k atoms) = C_prefill(x) + k * c_suffix  (with c_suffix << C_prefill).

    Stage 1 (Amortized Entry Gate):
      Decides whether opening the prefix KV-Cache for problem x pays off across a
      planned batch of up to T_max boundary atoms:
        max_{1 <= k <= T_max} [ sum_{j=1}^k rho^(j-1) EVOI_{(j)}(b_0) - eta*(C_prefill + k*c_suffix) ] > 0.
    Stage 2 (Sunk-Prefill Sequential Verification Loop):
      Once the KV-Cache is resident, greedily verifies the highest-EVOI unqueried atom
      until max_v EVOI^(lambda)(v | b_{t-1}) <= eta * c_suffix or t == T_max.
    """

    def __init__(
        self,
        risk_lambda: float = 0.0,
        cost_eta: float = 0.0,
        max_steps: int = 5,
        batch_discount_rho: float = 0.85,
        k_min: int = 1,
        k_max: int | None = None,
    ) -> None:
        self.risk_lambda = float(risk_lambda)
        self.cost_eta = float(cost_eta)
        self.max_steps = int(max_steps)
        self.batch_discount_rho = float(np.clip(batch_discount_rho, 0.0, 1.0))
        self.k_min = int(k_min)
        self.k_max = k_max

    def _compute_atom_evoi(
        self,
        belief: ClosedSetBelief | OpenSetBelief,
        v: int,
        dist: VerifierDistribution,
        pmf_full: np.ndarray | None = None,
    ) -> float:
        if isinstance(belief, ClosedSetBelief):
            return exact_em_evoi(belief, v, dist, risk_lambda=self.risk_lambda)
        return exact_f1_evoi(
            belief,
            v,
            dist,
            risk_lambda=self.risk_lambda,
            k_min=self.k_min,
            k_max=self.k_max,
            pmf_full=pmf_full,
        )

    def _compute_pool_evois(
        self,
        belief: ClosedSetBelief | OpenSetBelief,
        atoms: list[int],
        verifier_dist_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], VerifierDistribution],
    ) -> list[float]:
        if isinstance(belief, ClosedSetBelief):
            return [
                exact_em_evoi(belief, v, verifier_dist_fn(v, belief), risk_lambda=self.risk_lambda)
                for v in atoms
            ]
        dists = [verifier_dist_fn(v, belief) for v in atoms]
        return exact_f1_evoi_batch(
            belief, atoms, dists,
            risk_lambda=self.risk_lambda, k_min=self.k_min, k_max=self.k_max,
        )

    def _decode(self, belief: ClosedSetBelief | OpenSetBelief) -> tuple[frozenset[int], float]:
        if isinstance(belief, ClosedSetBelief):
            return decode_closed_set_map(belief)
        return decode_open_set_gfm(belief, k_min=self.k_min, k_max=self.k_max)

    def stage1_amortized_net_value(
        self,
        atom_evois: list[float],
        cost_prefill: float,
        cost_suffix: float,
    ) -> tuple[float, int]:
        """Compute Stage-1 KV-Cache amortized batch net value and optimal planned batch k*."""
        if not atom_evois or self.max_steps <= 0:
            return -float("inf"), 0
        sorted_e = sorted(atom_evois, reverse=True)[: self.max_steps]
        best_net = -float("inf")
        best_k = 0
        cum_val = 0.0
        discount = 1.0
        for k, ek in enumerate(sorted_e, start=1):
            if ek <= 0.0:
                break
            cum_val += discount * ek
            discount *= self.batch_discount_rho
            total_c = cost_prefill + k * cost_suffix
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
    ) -> StructVOIResult:
        """Run full Two-Stage KV-Cache Amortized StructVOI loop."""
        belief = initial_belief.copy()
        a0, u0 = self._decode(belief)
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
            )

        # Stage 1: Evaluate all unqueried atoms and decide whether to pay Prefill cost
        init_evois = self._compute_pool_evois(belief, pool, verifier_dist_fn)
        best_net, _ = self.stage1_amortized_net_value(
            init_evois, cost_prefill=cost_prefill, cost_suffix=cost_suffix
        )
        if best_net <= 0.0:
            return StructVOIResult(
                initial_action=a0,
                final_action=a0,
                initial_expected_utility=u0,
                final_expected_utility=u0,
                opened_prefix_cache=False,
                stage1_amortized_net_value=best_net,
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
            if step > 0:
                rem_pool = [v for v in pool if v not in queried]
                if not rem_pool:
                    break
                rem_vals = self._compute_pool_evois(belief, rem_pool, verifier_dist_fn)
                current_evois = {v: e for v, e in zip(rem_pool, rem_vals)}
            if not current_evois:
                break

            best_v = max(current_evois, key=lambda v: current_evois[v])
            best_evoi = current_evois[best_v]

            # Stop as soon as marginal EVOI no longer beats suffix cost
            # (step == 0 already cleared Stage 1, but also ensure best_evoi > 0)
            if best_evoi <= 0.0 or (step > 0 and best_evoi <= self.cost_eta * cost_suffix):
                break

            lr = float(probe_lr_fn(best_v, belief))
            belief = belief.update(best_v, lr)
            queried.add(best_v)
            queried_order.append(best_v)
            step_evois.append(best_evoi)
            step_lrs.append(lr)
            suffix_paid += float(cost_suffix)

        af, uf = self._decode(belief)
        return StructVOIResult(
            initial_action=a0,
            final_action=af,
            initial_expected_utility=u0,
            final_expected_utility=uf,
            opened_prefix_cache=True,
            queried_atoms=queried_order,
            step_evois=step_evois,
            step_lrs=step_lrs,
            stage1_amortized_net_value=best_net,
            total_cost=prefill_paid + suffix_paid,
            prefill_cost_paid=prefill_paid,
            suffix_cost_paid=suffix_paid,
        )
