"""Layer 1, Layer 2, and Layer 3 Baselines for fair 3-track comparison against StructVOI."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPRegressor

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm


def _set_f1(a: frozenset[int], b: frozenset[int]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return 2.0 * inter / (len(a) + len(b))


# =============================================================================
# Layer 1: Zero-Additional-Verification Aggregation Baselines
# =============================================================================


def sc_majority_vote(trajectories: Sequence[frozenset[int]]) -> frozenset[int]:
    """Standard Self-Consistency majority vote over full sets."""
    if not trajectories:
        return frozenset()
    counts: dict[frozenset[int], int] = {}
    for t in trajectories:
        counts[t] = counts.get(t, 0) + 1
    return max(counts, key=lambda s: (counts[s], -len(s)))


def cisc_confidence_weighted_vote(
    trajectories: Sequence[frozenset[int]],
    confidences: Sequence[float],
    temperature: float = 1.0,
) -> frozenset[int]:
    """CISC / CWV (ACL 2025 Findings): temperature-scaled confidence-weighted set voting."""
    if not trajectories:
        return frozenset()
    c = np.asarray(confidences, dtype=np.float64) / max(float(temperature), 1e-6)
    c -= c.max()
    w = np.exp(c)
    w /= w.sum()
    scores: dict[frozenset[int], float] = {}
    for t, wi in zip(trajectories, w):
        scores[t] = scores.get(t, 0.0) + float(wi)
    return max(scores, key=lambda s: scores[s])


def cw_set_mbr(
    trajectories: Sequence[frozenset[int]],
    confidences: Sequence[float] | None = None,
    temperature: float = 1.0,
) -> frozenset[int]:
    """Confidence-Weighted Minimum Bayes Risk decoding over sampled sets under Set-F1."""
    if not trajectories:
        return frozenset()
    if confidences is None:
        w = np.ones(len(trajectories), dtype=np.float64) / len(trajectories)
    else:
        c = np.asarray(confidences, dtype=np.float64) / max(float(temperature), 1e-6)
        c -= c.max()
        w = np.exp(c)
        w /= w.sum()
    unique_cands = list(dict.fromkeys(trajectories))
    best_cand = unique_cands[0]
    best_score = -1.0
    for cand in unique_cands:
        score = sum(float(wi) * _set_f1(cand, t) for t, wi in zip(trajectories, w))
        if score > best_score:
            best_score = score
            best_cand = cand
    return best_cand


def static_gfm(
    belief: OpenSetBelief, k_min: int = 1, k_max: int | None = None
) -> frozenset[int]:
    """Static GFM plug-in Bayes-optimal Set-F1 decoder (zero verification)."""
    a, _ = decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)
    return a


# =============================================================================
# Layer 2: Non-EVOI Atomic Probing Strategies (Matched-Budget Ablations)
# =============================================================================


@dataclass
class AtomicBaselineResult:
    initial_action: frozenset[int]
    final_action: frozenset[int]
    queried_atoms: list[int]


def _decode_any(
    belief: ClosedSetBelief | OpenSetBelief, k_min: int = 1, k_max: int | None = None
) -> frozenset[int]:
    if isinstance(belief, ClosedSetBelief):
        return decode_closed_set_map(belief)[0]
    return decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)[0]


def random_atom_verifier(
    initial_belief: ClosedSetBelief | OpenSetBelief,
    probe_lr_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], float],
    budget: int,
    rng: np.random.Generator,
    k_min: int = 1,
    k_max: int | None = None,
) -> AtomicBaselineResult:
    """Layer 2 Baseline: Verify `budget` uniformly random atoms with identical Bayes updates."""
    belief = initial_belief.copy()
    a0 = _decode_any(belief, k_min=k_min, k_max=k_max)
    m = belief.num_atoms
    n_q = min(max(0, int(budget)), m)
    chosen = [int(i) for i in rng.choice(m, size=n_q, replace=False)] if n_q > 0 else []
    for v in chosen:
        lr = float(probe_lr_fn(v, belief))
        belief = belief.update(v, lr)
    af = _decode_any(belief, k_min=k_min, k_max=k_max)
    return AtomicBaselineResult(initial_action=a0, final_action=af, queried_atoms=chosen)


def max_entropy_atom_verifier(
    initial_belief: ClosedSetBelief | OpenSetBelief,
    probe_lr_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], float],
    budget: int,
    k_min: int = 1,
    k_max: int | None = None,
) -> AtomicBaselineResult:
    """Layer 2 Baseline: Verify `budget` atoms with highest marginal entropy (closest to p=0.5)."""
    belief = initial_belief.copy()
    a0 = _decode_any(belief, k_min=k_min, k_max=k_max)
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
        lr = float(probe_lr_fn(best_v, belief))
        belief = belief.update(best_v, lr)
        used.add(best_v)
        queried.append(best_v)
    af = _decode_any(belief, k_min=k_min, k_max=k_max)
    return AtomicBaselineResult(initial_action=a0, final_action=af, queried_atoms=queried)


def disagreement_only_verifier(
    initial_belief: ClosedSetBelief | OpenSetBelief,
    trajectories: Sequence[frozenset[int]],
    probe_lr_fn: Callable[[int, ClosedSetBelief | OpenSetBelief], float],
    budget: int,
    k_min: int = 1,
    k_max: int | None = None,
) -> AtomicBaselineResult:
    """Layer 2 / DDRG-style Baseline: Restrict atomic verification strictly to disagreed atoms."""
    belief = initial_belief.copy()
    a0 = _decode_any(belief, k_min=k_min, k_max=k_max)
    if not trajectories:
        return AtomicBaselineResult(a0, a0, [])

    # Atoms that appear in some but not all trajectories
    k_traj = len(trajectories)
    counts = np.zeros(belief.num_atoms, dtype=int)
    for t in trajectories:
        for v in t:
            if 0 <= v < belief.num_atoms:
                counts[v] += 1
    disagreed = [v for v in range(belief.num_atoms) if 0 < counts[v] < k_traj]
    # Rank disagreed atoms by vote closeness to 0.5
    disagreed.sort(key=lambda v: abs(counts[v] / k_traj - 0.5))
    chosen = disagreed[: max(0, int(budget))]
    for v in chosen:
        lr = float(probe_lr_fn(v, belief))
        belief = belief.update(v, lr)
    af = _decode_any(belief, k_min=k_min, k_max=k_max)
    return AtomicBaselineResult(initial_action=a0, final_action=af, queried_atoms=chosen)


class DirectTwoHeadGate:
    """Layer 2 Strong Ablation Baseline: Direct 2-head MLP predicting (E[gain], E[harm]).

    Crucial ablation testing whether closed-form StructVOI beats directly regressing
    expected utility gain and expected utility harm with a learned neural gate.
    """

    def __init__(self, hidden_dim: int = 32, seed: int = 42) -> None:
        self.gain_model = MLPRegressor(
            hidden_layer_sizes=(hidden_dim, hidden_dim),
            activation="relu",
            alpha=1e-2,
            max_iter=300,
            random_state=seed,
        )
        self.harm_model = MLPRegressor(
            hidden_layer_sizes=(hidden_dim, hidden_dim),
            activation="relu",
            alpha=1e-2,
            max_iter=300,
            random_state=seed + 1,
        )
        self.fitted_ = False

    def fit(self, X: np.ndarray, delta_u: np.ndarray) -> "DirectTwoHeadGate":
        gain = np.maximum(0.0, delta_u)
        harm = np.maximum(0.0, -delta_u)
        self.gain_model.fit(X, gain)
        self.harm_model.fit(X, harm)
        self.fitted_ = True
        return self

    def predict_ev(
        self, X: np.ndarray, risk_lambda: float = 0.0, cost_eta: float = 0.0, costs: np.ndarray | None = None
    ) -> np.ndarray:
        assert self.fitted_, "DirectTwoHeadGate must be fitted first"
        g_hat = np.maximum(0.0, self.gain_model.predict(X))
        h_hat = np.maximum(0.0, self.harm_model.predict(X))
        c = np.zeros_like(g_hat) if costs is None else np.asarray(costs, dtype=np.float64)
        return g_hat - (1.0 + risk_lambda) * h_hat - cost_eta * c


# =============================================================================
# Layer 3: 2026 SOTA Selective Verification Controllers (SEVRA & Cheap-Check)
# =============================================================================


class SEVRARecoverabilityGate:
    """SEVRA (arXiv:2606.19808) whole-answer RecoverabilityGate with 5-Fold OOF calibration.

    Predicts P(active_verify improves a0 | x_features) and selects threshold tau by
    lexicographic objective: maximize net utility gain, break ties by lower trigger rate
    and lower R->W harm.
    """

    def __init__(self, n_splits: int = 5, c_reg: float = 1.0) -> None:
        self.n_splits = int(n_splits)
        self.c_reg = float(c_reg)
        self.model_: LogisticRegression | None = None
        self.threshold_: float = 0.5

    def fit_oof_and_calibrate(
        self,
        X: np.ndarray,
        u_base: np.ndarray,
        u_active: np.ndarray,
        groups: np.ndarray,
        risk_lambda: float = 0.0,
        cost_eta: float = 0.0,
        active_costs: np.ndarray | None = None,
    ) -> "SEVRARecoverabilityGate":
        delta = np.asarray(u_active, dtype=np.float64) - np.asarray(u_base, dtype=np.float64)
        y_recov = (delta > 1e-12).astype(int)
        costs = np.ones_like(delta) if active_costs is None else np.asarray(active_costs, dtype=np.float64)

        if len(np.unique(y_recov)) < 2:
            self.model_ = None
            self.threshold_ = 1.1  # Never trigger if no recoverable examples
            return self

        unique_groups = np.unique(groups)
        n_eff = min(self.n_splits, len(unique_groups))
        oof_scores = np.zeros(len(y_recov), dtype=np.float64)

        if n_eff >= 2:
            gkf = GroupKFold(n_splits=n_eff)
            for tr, va in gkf.split(X, y_recov, groups):
                if len(np.unique(y_recov[tr])) < 2:
                    oof_scores[va] = float(np.mean(y_recov[tr]))
                    continue
                clf = LogisticRegression(C=self.c_reg, max_iter=500)
                clf.fit(X[tr], y_recov[tr])
                oof_scores[va] = clf.predict_proba(X[va])[:, 1]
        else:
            clf = LogisticRegression(C=self.c_reg, max_iter=500)
            clf.fit(X, y_recov)
            oof_scores = clf.predict_proba(X)[:, 1]

        # Calibrate threshold tau on OOF predictions
        cand_taus = np.unique(np.concatenate([[0.0, 1.01], np.quantile(oof_scores, np.linspace(0, 1, 51))]))
        best_obj = -float("inf")
        best_tau = 1.01
        for tau in cand_taus:
            trig = oof_scores >= tau
            gain = np.sum(np.maximum(0.0, delta[trig]))
            harm = np.sum(np.maximum(0.0, -delta[trig]))
            cost = np.sum(costs[trig])
            obj = (gain - (1.0 + risk_lambda) * harm - cost_eta * cost) / len(delta)
            if obj > best_obj + 1e-12 or (abs(obj - best_obj) <= 1e-12 and tau > best_tau):
                best_obj = obj
                best_tau = float(tau)

        self.threshold_ = best_tau
        self.model_ = LogisticRegression(C=self.c_reg, max_iter=500)
        self.model_.fit(X, y_recov)
        return self

    def should_verify(self, X: np.ndarray) -> np.ndarray:
        if self.model_ is None:
            return np.zeros(X.shape[0], dtype=bool)
        probs = self.model_.predict_proba(X)[:, 1]
        return probs >= self.threshold_


class CheapCheckDualThreshold:
    """When to Trust the Cheap Check (ICML 2026 Spotlight, arXiv:2602.17633).

    Implements the optimal two-threshold policy (tau_low, tau_high) on a scalar cheap
    confidence score s(x):
      - s >= tau_high: accept initial answer a_0 directly (0 extra calls)
      - s <= tau_low:  reject a_0 and defer/regenerate (strong action)
      - tau_low < s < tau_high: uncertain zone -> defer to strong verifier
    In structured revision evaluation, both reject and defer invoke the configured
    strong verification action; thresholds are calibrated on OOF to optimize risk-adjusted utility.
    """

    def __init__(self) -> None:
        self.tau_low_: float = 0.0
        self.tau_high_: float = 1.0

    def fit_calibrate(
        self,
        cheap_scores: np.ndarray,
        u_base: np.ndarray,
        u_strong: np.ndarray,
        risk_lambda: float = 0.0,
        cost_eta: float = 0.0,
        strong_costs: np.ndarray | None = None,
    ) -> "CheapCheckDualThreshold":
        s = np.asarray(cheap_scores, dtype=np.float64)
        delta = np.asarray(u_strong, dtype=np.float64) - np.asarray(u_base, dtype=np.float64)
        costs = np.ones_like(delta) if strong_costs is None else np.asarray(strong_costs, dtype=np.float64)

        grid = np.unique(np.concatenate([[-1e9, 1e9], np.quantile(s, np.linspace(0, 1, 41))]))
        best_obj = -float("inf")
        best_pair = (float(grid[0]), float(grid[0]))
        for i, t_lo in enumerate(grid):
            for t_hi in grid[i:]:
                # Defer/revise whenever score < t_hi (t_lo distinguishes hard-reject vs defer)
                trig = s < t_hi
                gain = np.sum(np.maximum(0.0, delta[trig]))
                harm = np.sum(np.maximum(0.0, -delta[trig]))
                cost = np.sum(costs[trig])
                obj = (gain - (1.0 + risk_lambda) * harm - cost_eta * cost) / len(delta)
                if obj > best_obj + 1e-12:
                    best_obj = obj
                    best_pair = (float(t_lo), float(t_hi))

        self.tau_low_, self.tau_high_ = best_pair
        return self

    def decide(self, cheap_scores: np.ndarray) -> np.ndarray:
        """Returns boolean mask: True -> invoke strong verifier/action, False -> accept a_0."""
        s = np.asarray(cheap_scores, dtype=np.float64)
        return s < self.tau_high_
