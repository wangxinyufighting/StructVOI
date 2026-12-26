"""Bidirectional polarity debiasing, martingale-aligned residual calibration, & sequential step tempering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Literal, Sequence

import numpy as np
from scipy.optimize import brentq, minimize
from scipy.special import expit as sigmoid


def _logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


def _binary_nll(probs: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    yv = np.asarray(y, dtype=np.float64)
    return float(-np.mean(yv * np.log(p) + (1.0 - yv) * np.log(1.0 - p)))


def _binary_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    p = np.asarray(probs, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if p.size == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        if b < n_bins - 1:
            mask = (p >= edges[b]) & (p < edges[b + 1])
        else:
            mask = (p >= edges[b]) & (p <= edges[b + 1])
        cnt = int(np.sum(mask))
        if cnt > 0:
            ece += (cnt / p.size) * abs(float(np.mean(p[mask])) - float(np.mean(yv[mask])))
    return float(ece)


def _binary_auc(scores: np.ndarray, y: np.ndarray) -> float:
    s = np.asarray(scores, dtype=np.float64)
    yv = np.asarray(y, dtype=np.int64)
    n_pos = int(np.sum(yv == 1))
    n_neg = int(np.sum(yv == 0))
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    sorted_s = s[order]
    i = 0
    n = len(s)
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_rank
        i = j
    sum_pos_ranks = float(np.sum(ranks[yv == 1]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _solve_martingale_shift(
    prior_logits: np.ndarray,
    raw_log_lrs: np.ndarray,
    clip_lim: float = 12.0,
) -> float:
    """Solve unique scalar shift delta* so model-implied E_{P0}[exp(log_lr + delta*)] == 1.

    Using Radon-Nikodym weights w1_i = q_i / pi_i and w0_i = (1 - q_i) / (1 - pi_i) where
    q_i(delta) = sigmoid(prior_logit_i + clip(raw_log_lr_i + delta)):
        S1(delta) - S0(delta) = sum_i [q_i(delta)/pi_i - (1 - q_i(delta))/(1 - pi_i)] = 0
    is strictly increasing in delta and guarantees:
      1. Continuous online likelihood ratio satisfies E_{P0}[lr_cont] == 1 to machine precision;
      2. Every quadrature bin ratio w1_b / w0_b equals the exact P0-conditional mean of lr_cont
         in bin b with zero S0/S1 rescaling distortion.
    """
    pi = np.clip(sigmoid(prior_logits), 1e-4, 1.0 - 1e-4)
    inv_pi = 1.0 / pi
    inv_1m_pi = 1.0 / (1.0 - pi)
    lp_eff = _logit(pi, eps=1e-4)

    def residual(delta: float) -> float:
        llr = np.clip(raw_log_lrs + delta, -clip_lim, clip_lim)
        q = sigmoid(lp_eff + llr)
        return float(np.sum(q * inv_pi) - np.sum((1.0 - q) * inv_1m_pi))

    lo, hi = -clip_lim, clip_lim
    f_lo, f_hi = residual(lo), residual(hi)
    if abs(f_lo) < 1e-12:
        return lo
    if abs(f_hi) < 1e-12:
        return hi
    if f_lo * f_hi > 0.0:
        return 0.0
    return float(brentq(residual, lo, hi, xtol=1e-12, rtol=1e-12, maxiter=100))


def bidirectional_polarity_score(
    log_p_inc_yes: float,
    log_p_inc_no: float,
    log_p_exc_yes: float,
    log_p_exc_no: float,
) -> float:
    """Symmetrized bidirectional polarity log-odds score.

    z_v = 0.5 * [(log P_inc(Yes) - log P_inc(No)) - (log P_exc(Yes) - log P_exc(No))].
    Any constant Yes/No surface-token bias delta cancels identically:
    (s_true + delta) - (-s_true + delta) = 2 * s_true.
    """
    fwd = float(log_p_inc_yes) - float(log_p_inc_no)
    rev = float(log_p_exc_yes) - float(log_p_exc_no)
    return 0.5 * (fwd - rev)


@dataclass(frozen=True)
class VerifierDistribution:
    """Discrete calibrated quadrature model for P(z | y_v=1) and P(z | y_v=0).

    Guarantees exact normalization sum(w1) == 1, sum(w0) == 1, and exact
    likelihood ratios lr_i = w1_i / w0_i so that E_{P0}[lr] == 1 to machine precision.
    Optionally stores bin edges and continuous P0-weighted bin representatives `bin_rep_lr`
    for direct continuous-to-discrete alignment auditing.
    """

    w1: np.ndarray  # P(bin i | y_v = 1)
    w0: np.ndarray  # P(bin i | y_v = 0)
    lr: np.ndarray  # w1 / w0
    bin_edges: np.ndarray | None = None
    bin_rep_lr: np.ndarray | None = None

    def __post_init__(self) -> None:
        w1 = np.asarray(self.w1, dtype=np.float64)
        w0 = np.asarray(self.w0, dtype=np.float64)
        if w1.shape != w0.shape or w1.ndim != 1 or w1.size == 0:
            raise ValueError("w1 and w0 must be non-empty 1D arrays of equal length")
        if np.any(w1 < 0) or np.any(w0 < 0):
            raise ValueError("weights must be non-negative")
        s1, s0 = float(w1.sum()), float(w0.sum())
        if s1 <= 0 or s0 <= 0:
            raise ValueError("weights must sum to positive mass")
        w1 = w1 / s1
        w0 = w0 / s0
        with np.errstate(divide="ignore", invalid="ignore"):
            lr = np.where(w0 > 0, w1 / w0, np.inf)
        object.__setattr__(self, "w1", w1)
        object.__setattr__(self, "w0", w0)
        object.__setattr__(self, "lr", lr)

    @property
    def lr_min(self) -> float:
        mask = (self.w0 > 0) | (self.w1 > 0)
        return float(np.min(self.lr[mask]))

    @property
    def lr_max(self) -> float:
        mask = (self.w0 > 0) | (self.w1 > 0)
        return float(np.max(self.lr[mask]))

    @property
    def num_bins(self) -> int:
        return int(self.w1.size)

    def compress(self, max_bins: int) -> "VerifierDistribution":
        """Merge adjacent LR-sorted bins down to <= `max_bins` preserving exact Bayes consistency.

        By Jensen's inequality on convex EVOI functionals, merging adjacent bins produces a
        conservative Blackwell-garbled channel (still satisfying sum(w1)=sum(w0)=1, E_P0[lr]=1)
        suitable for fast exact finite-horizon DP while preserving extreme tail bins.
        """
        k = int(max_bins)
        if k <= 0 or self.num_bins <= k:
            return self
        order = np.argsort(self.lr)
        w1_s = self.w1[order]
        w0_s = self.w0[order]
        if k == 1:
            return VerifierDistribution.uninformative()

        # Keep the two extreme tail bins (min LR and max LR) intact when k >= 3,
        # and split interior bins evenly by combined probability mass.
        groups: list[list[int]] = []
        if k >= 3 and self.num_bins >= 3:
            groups.append([0])
            interior = list(range(1, self.num_bins - 1))
            n_mid = k - 2
            chunks = np.array_split(interior, n_mid)
            for ch in chunks:
                if len(ch) > 0:
                    groups.append([int(i) for i in ch])
            groups.append([self.num_bins - 1])
        else:
            chunks = np.array_split(np.arange(self.num_bins), k)
            for ch in chunks:
                if len(ch) > 0:
                    groups.append([int(i) for i in ch])

        new_w1 = np.array([float(np.sum(w1_s[g])) for g in groups], dtype=np.float64)
        new_w0 = np.array([float(np.sum(w0_s[g])) for g in groups], dtype=np.float64)
        return VerifierDistribution(w1=new_w1, w0=new_w0, lr=np.ones_like(new_w1))

    @classmethod
    def oracle(cls) -> "VerifierDistribution":
        """Perfect noiseless oracle verifier."""
        return cls(
            w1=np.array([0.0, 1.0], dtype=np.float64),
            w0=np.array([1.0, 0.0], dtype=np.float64),
            lr=np.array([0.0, np.inf], dtype=np.float64),
        )

    @classmethod
    def uninformative(cls) -> "VerifierDistribution":
        """Completely uninformative echo-chamber verifier (lr == 1 everywhere)."""
        return cls(
            w1=np.array([1.0], dtype=np.float64),
            w0=np.array([1.0], dtype=np.float64),
            lr=np.array([1.0], dtype=np.float64),
        )

    @classmethod
    def from_binary_channel(cls, tpr: float, fpr: float) -> "VerifierDistribution":
        """Binary symmetric/asymmetric channel with P(z=1|y=1)=tpr, P(z=1|y=0)=fpr."""
        tpr = float(np.clip(tpr, 0.0, 1.0))
        fpr = float(np.clip(fpr, 0.0, 1.0))
        w1 = np.array([1.0 - tpr, tpr], dtype=np.float64)
        w0 = np.array([1.0 - fpr, fpr], dtype=np.float64)
        return cls(w1=w1, w0=w0, lr=np.ones(2, dtype=np.float64))

    @classmethod
    def from_gaussian_scores(
        cls,
        mu1: float,
        sigma1: float,
        mu0: float,
        sigma0: float,
        n_bins: int = 201,
    ) -> "VerifierDistribution":
        """High-accuracy discrete quadrature of two Gaussian score distributions."""
        lo = min(mu0 - 6.0 * sigma0, mu1 - 6.0 * sigma1)
        hi = max(mu0 + 6.0 * sigma0, mu1 + 6.0 * sigma1)
        grid = np.linspace(lo, hi, n_bins)
        w1 = np.exp(-0.5 * ((grid - mu1) / sigma1) ** 2) / sigma1
        w0 = np.exp(-0.5 * ((grid - mu0) / sigma0) ** 2) / sigma0
        w1 /= w1.sum()
        w0 /= w0.sum()
        return cls(w1=w1, w0=w0, lr=np.ones_like(w1))


class ConditionalResidualCalibrator:
    """Orthogonalized offset residual calibrator with exact martingale LR alignment.

    Upgrades (v5):
      1. Optional exact unit prior offset (`use_exact_prior_offset=True`) for pre-calibrated
         ClosedSetBelief marginals so calibration offset matches `belief.update(v, lr)` identically.
      2. Exact continuous martingale alignment (`enforce_martingale_lr=True`): solves unique
         intercept shift delta* such that S1(delta*) == S0(delta*), guaranteeing:
           - Continuous online LR satisfies E_{P0}[lr_cont] == 1 to machine precision;
           - Discrete quadrature bin LRs w1_b/w0_b match continuous P0-conditional bin means
             with zero S0/S1 scaling mismatch.
      3. Optional empirical Radon-Nikodym bin estimation (`bin_estimation_mode="empirical_rn"`)
         using actual calibration labels y_i alongside continuous representatives.
      4. Optional prior-confidence stratified channels (`n_prior_strata > 1`) testing & adapting
         to heteroscedastic verifier quality across prior confidence regimes.
      5. Comprehensive held-out calibration auditor (`audit_calibration`).
    """

    def __init__(
        self,
        l2_reg: float = 1e-2,
        n_bins: int = 15,
        enforce_nonneg_wz: bool = True,
        laplace_smooth: float = 0.5,
        use_exact_prior_offset: bool = False,
        enforce_martingale_lr: bool = True,
        bin_estimation_mode: Literal["model_rn", "empirical_rn"] = "model_rn",
        n_prior_strata: int = 1,
        strata_shrink_n: float = 100.0,
        fit_noncollapsible_prior_slope: bool = True,
        l2_prior_slope: float = 0.02,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.n_bins = int(n_bins)
        self.enforce_nonneg_wz = bool(enforce_nonneg_wz)
        self.laplace_smooth = float(laplace_smooth)
        self.use_exact_prior_offset = bool(use_exact_prior_offset)
        self.enforce_martingale_lr = bool(enforce_martingale_lr)
        self.bin_estimation_mode = bin_estimation_mode
        self.n_prior_strata = max(1, int(n_prior_strata))
        self.strata_shrink_n = float(strata_shrink_n)
        self.fit_noncollapsible_prior_slope = bool(fit_noncollapsible_prior_slope)
        self.l2_prior_slope = float(l2_prior_slope)

        self.prior_params_: np.ndarray | None = None
        self.ortho_params_: np.ndarray | None = None
        self.ortho_exc_params_: np.ndarray | None = None
        self.post_params_: np.ndarray | None = None
        self.delta_beta_p_: float = 0.0
        self.martingale_shift_no_ev_: float = 0.0
        self.martingale_shift_with_ev_: float = 0.0
        self.use_bilateral_: bool = False
        self.use_evidence_term_: bool = False
        self.global_dist_no_ev_: VerifierDistribution | None = None
        self.global_dist_with_ev_: VerifierDistribution | None = None
        self.prior_strata_edges_: np.ndarray | None = None
        self.strata_dists_no_ev_: list[VerifierDistribution] = []
        self.strata_dists_with_ev_: list[VerifierDistribution] = []

    @staticmethod
    def _fit_logistic(
        X: np.ndarray,
        y: np.ndarray,
        l2_reg: float | np.ndarray,
        offset: np.ndarray | None = None,
        nonneg_cols: Sequence[int] = (),
        col_bounds: dict[int, tuple[float | None, float | None]] | None = None,
    ) -> np.ndarray:
        n, d = X.shape
        off = np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
        if np.ndim(l2_reg) == 0:
            reg_vec = np.full(d, float(l2_reg), dtype=np.float64)
            reg_vec[0] = 0.0
        else:
            reg_vec = np.asarray(l2_reg, dtype=np.float64).copy()
            reg_vec[0] = 0.0

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = np.clip(off + X @ w, -30.0, 30.0)
            probs = sigmoid(logits)
            nll = -np.mean(
                y * np.log(np.clip(probs, 1e-12, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
            )
            loss = float(nll + 0.5 * np.sum(reg_vec * w * w))
            grad = (X.T @ (probs - y)) / n + reg_vec * w
            return loss, grad

        bounds: list[tuple[float | None, float | None]] = [(None, None)] * d
        for col in nonneg_cols:
            bounds[col] = (0.0, None)
        if col_bounds:
            for col, bnd in col_bounds.items():
                bounds[col] = bnd

        res = minimize(
            loss_and_grad,
            x0=np.zeros(d, dtype=np.float64),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        return res.x.astype(np.float64)

    def _orthogonalize(self, lp: np.ndarray, z: np.ndarray) -> np.ndarray:
        assert self.ortho_params_ is not None
        return z - (self.ortho_params_[0] + self.ortho_params_[1] * lp)

    def _orthogonalize_exc(self, lp: np.ndarray, z_exc_neg: np.ndarray) -> np.ndarray:
        assert self.ortho_exc_params_ is not None
        return z_exc_neg - (self.ortho_exc_params_[0] + self.ortho_exc_params_[1] * lp)

    def _raw_log_lr_unshifted(
        self,
        p_base: Sequence[float] | np.ndarray | float,
        z_probe: Sequence[float] | np.ndarray | float,
        has_evidence: Sequence[int] | np.ndarray | int | None = None,
        z_exc_neg: Sequence[float] | np.ndarray | float | None = None,
    ) -> np.ndarray:
        assert self.prior_params_ is not None and self.post_params_ is not None
        p_arr = np.atleast_1d(np.asarray(p_base, dtype=np.float64))
        z_arr = np.atleast_1d(np.asarray(z_probe, dtype=np.float64))
        lp = _logit(p_arr)
        prior_off = self.prior_params_[0] + self.prior_params_[1] * lp
        nc_term = self.delta_beta_p_ * prior_off
        z_perp = self._orthogonalize(lp, z_arr)

        if self.use_bilateral_:
            assert z_exc_neg is not None, "Bilateral calibrator requires z_exc_neg"
            ze_arr = np.atleast_1d(np.asarray(z_exc_neg, dtype=np.float64))
            ze_perp = self._orthogonalize_exc(lp, ze_arr)
            if self.use_evidence_term_:
                ev = (
                    np.zeros_like(z_arr)
                    if has_evidence is None
                    else np.atleast_1d(np.asarray(has_evidence, dtype=np.float64))
                )
                return (
                    self.post_params_[0]
                    + self.post_params_[1] * z_perp
                    + self.post_params_[2] * ze_perp
                    + self.post_params_[3] * ev * z_perp
                    + self.post_params_[4] * ev * ze_perp
                    + nc_term
                )
            return (
                self.post_params_[0]
                + self.post_params_[1] * z_perp
                + self.post_params_[2] * ze_perp
                + nc_term
            )
        if self.use_evidence_term_:
            ev = (
                np.zeros_like(z_arr)
                if has_evidence is None
                else np.atleast_1d(np.asarray(has_evidence, dtype=np.float64))
            )
            return (
                self.post_params_[0]
                + self.post_params_[1] * z_perp
                + self.post_params_[2] * ev * z_perp
                + nc_term
            )
        return self.post_params_[0] + self.post_params_[1] * z_perp + nc_term

    def fit(
        self,
        p_base: Sequence[float] | np.ndarray,
        z_probe: Sequence[float] | np.ndarray,
        y_true: Sequence[int] | np.ndarray,
        has_evidence: Sequence[int] | np.ndarray | None = None,
        z_exc_neg: Sequence[float] | np.ndarray | None = None,
    ) -> "ConditionalResidualCalibrator":
        p = np.asarray(p_base, dtype=np.float64)
        z = np.asarray(z_probe, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        lp = _logit(p)

        # 1. Fit or fix calibrated prior offset eta_prior(p_v)
        X_prior = np.column_stack([np.ones_like(lp), lp])
        if self.use_exact_prior_offset:
            self.prior_params_ = np.array([0.0, 1.0], dtype=np.float64)
        else:
            self.prior_params_ = self._fit_logistic(
                X_prior, y, l2_reg=self.l2_reg, nonneg_cols=(1,)
            )
        prior_offset = X_prior @ self.prior_params_

        # 2. OLS orthogonalization: z_perp = z - E[z | logit(p_v)]
        self.ortho_params_, *_ = np.linalg.lstsq(X_prior, z, rcond=None)
        z_perp = self._orthogonalize(lp, z)

        has_ev_multi = has_evidence is not None and len(np.unique(has_evidence)) > 1
        self.use_evidence_term_ = has_ev_multi

        # 3. Fit residual logistic parameters with FIXED prior offset
        if z_exc_neg is not None:
            ze = np.asarray(z_exc_neg, dtype=np.float64)
            self.use_bilateral_ = True
            self.ortho_exc_params_, *_ = np.linalg.lstsq(X_prior, ze, rcond=None)
            ze_perp = self._orthogonalize_exc(lp, ze)
            if has_ev_multi:
                ev = np.asarray(has_evidence, dtype=np.float64)
                X_res = np.column_stack([np.ones_like(z_perp), z_perp, ze_perp, ev * z_perp, ev * ze_perp])
            else:
                X_res = np.column_stack([np.ones_like(z_perp), z_perp, ze_perp])
            nonneg: Sequence[int] = (1, 2) if self.enforce_nonneg_wz else ()
        else:
            self.use_bilateral_ = False
            self.ortho_exc_params_ = None
            ze = None
            if has_ev_multi:
                ev = np.asarray(has_evidence, dtype=np.float64)
                X_res = np.column_stack([np.ones_like(z_perp), z_perp, ev * z_perp])
            else:
                X_res = np.column_stack([np.ones_like(z_perp), z_perp])
            nonneg = (1,) if self.enforce_nonneg_wz else ()

        # 3. Fit residual logistic parameters with optional non-collapsibility de-attenuation
        #    slope delta_beta_p = (beta_p - 1) >= 0. By Jensen's inequality on the logistic link,
        #    adding informative signal z_perp with calibrated marginal prior requires beta_p >= 1
        #    so E[P(Y=1|p,z)|p] == p and E_{P0}[LR|p] == 1 pointwise across prior strata.
        if self.fit_noncollapsible_prior_slope:
            X_fit = np.column_stack([X_res, prior_offset])
            reg_vec = np.full(X_fit.shape[1], self.l2_reg, dtype=np.float64)
            reg_vec[0] = 0.0
            reg_vec[-1] = self.l2_prior_slope
            col_bnds = {X_fit.shape[1] - 1: (0.0, 2.0)}
            full_w = self._fit_logistic(
                X_fit, y, l2_reg=reg_vec, offset=prior_offset, nonneg_cols=nonneg, col_bounds=col_bnds
            )
            self.post_params_ = full_w[:-1].copy()
            self.delta_beta_p_ = float(full_w[-1])
            # Exact Echo-Chamber Collapse guarantee: if verifier has zero orthogonal probe signal,
            # disallow prior sharpening so an uninformative verifier produces LR == 1 identically.
            if self.wz_ < 1e-3:
                self.delta_beta_p_ = 0.0
                self.post_params_ = self._fit_logistic(
                    X_res, y, l2_reg=self.l2_reg, offset=prior_offset, nonneg_cols=nonneg
                )
        else:
            self.delta_beta_p_ = 0.0
            self.post_params_ = self._fit_logistic(
                X_res, y, l2_reg=self.l2_reg, offset=prior_offset, nonneg_cols=nonneg
            )

        # 4. Solve exact continuous martingale intercept shift delta* so E_{P0}[lr_cont] == 1
        self.martingale_shift_no_ev_ = 0.0
        self.martingale_shift_with_ev_ = 0.0
        if self.enforce_martingale_lr:
            if self.use_evidence_term_:
                ev = np.asarray(has_evidence, dtype=np.float64)
                m0 = ev < 0.5
                m1 = ev >= 0.5
                if np.any(m0):
                    raw0 = self._raw_log_lr_unshifted(
                        p[m0], z[m0], np.zeros(m0.sum()), ze[m0] if ze is not None else None
                    )
                    self.martingale_shift_no_ev_ = _solve_martingale_shift(prior_offset[m0], raw0)
                if np.any(m1):
                    raw1 = self._raw_log_lr_unshifted(
                        p[m1], z[m1], np.ones(m1.sum()), ze[m1] if ze is not None else None
                    )
                    self.martingale_shift_with_ev_ = _solve_martingale_shift(prior_offset[m1], raw1)
            else:
                raw_all = self._raw_log_lr_unshifted(p, z, None, ze)
                shift = _solve_martingale_shift(prior_offset, raw_all)
                self.martingale_shift_no_ev_ = shift
                self.martingale_shift_with_ev_ = shift

        # 5. Build exact martingale-aligned empirical VerifierDistribution(s)
        if self.use_evidence_term_:
            ev = np.asarray(has_evidence, dtype=np.float64)
            mask0 = ev < 0.5
            mask1 = ev >= 0.5
            self.global_dist_no_ev_ = self._build_empirical_dist(
                p[mask0], z[mask0], y[mask0], np.zeros(mask0.sum()),
                ze[mask0] if ze is not None else None,
            )
            self.global_dist_with_ev_ = self._build_empirical_dist(
                p[mask1], z[mask1], y[mask1], np.ones(mask1.sum()),
                ze[mask1] if ze is not None else None,
            )
        else:
            dist = self._build_empirical_dist(p, z, y, None, ze)
            self.global_dist_no_ev_ = dist
            self.global_dist_with_ev_ = dist

        # 6. Optional prior-confidence stratified channels (heteroscedastic verifier modeling)
        self.prior_strata_edges_ = None
        self.strata_dists_no_ev_ = []
        self.strata_dists_with_ev_ = []
        if self.n_prior_strata > 1 and len(y) >= 2 * self.n_prior_strata:
            p_cal_all = self.predict_prior_prob(p)
            qs = np.linspace(0.0, 1.0, self.n_prior_strata + 1)
            s_edges = np.unique(np.quantile(p_cal_all, qs))
            if len(s_edges) >= 3:
                self.prior_strata_edges_ = s_edges
                n_s = len(s_edges) - 1
                if self.use_evidence_term_:
                    ev = np.asarray(has_evidence, dtype=np.float64)
                    self.strata_dists_no_ev_ = self._build_stratified_dists(
                        p[ev < 0.5], z[ev < 0.5], y[ev < 0.5], np.zeros(int(np.sum(ev < 0.5))),
                        ze[ev < 0.5] if ze is not None else None,
                        self.global_dist_no_ev_, s_edges, n_s,
                    )
                    self.strata_dists_with_ev_ = self._build_stratified_dists(
                        p[ev >= 0.5], z[ev >= 0.5], y[ev >= 0.5], np.ones(int(np.sum(ev >= 0.5))),
                        ze[ev >= 0.5] if ze is not None else None,
                        self.global_dist_with_ev_, s_edges, n_s,
                    )
                else:
                    s_dists = self._build_stratified_dists(
                        p, z, y, None, ze, self.global_dist_no_ev_, s_edges, n_s
                    )
                    self.strata_dists_no_ev_ = s_dists
                    self.strata_dists_with_ev_ = s_dists
        return self

    def _build_stratified_dists(
        self,
        p: np.ndarray,
        z: np.ndarray,
        y: np.ndarray,
        ev: np.ndarray | None,
        ze: np.ndarray | None,
        global_dist: VerifierDistribution | None,
        s_edges: np.ndarray,
        n_s: int,
    ) -> list[VerifierDistribution]:
        if global_dist is None or global_dist.bin_edges is None or len(y) == 0:
            return [global_dist or VerifierDistribution.uninformative()] * n_s
        p_cal = self.predict_prior_prob(p)
        s_ids = np.clip(np.digitize(p_cal, s_edges[1:-1]), 0, n_s - 1)
        out: list[VerifierDistribution] = []
        for s in range(n_s):
            smask = s_ids == s
            n_sub = int(np.sum(smask))
            if n_sub < 20 or np.all(y[smask] == 0) or np.all(y[smask] == 1):
                out.append(global_dist)
                continue
            sub_dist = self._build_empirical_dist(
                p[smask], z[smask], y[smask],
                ev[smask] if ev is not None else None,
                ze[smask] if ze is not None else None,
                fixed_edges=global_dist.bin_edges,
            )
            if sub_dist.num_bins == global_dist.num_bins:
                # Empirical Bayes shrinkage toward global distribution when stratum is small
                lam_s = n_sub / (n_sub + self.strata_shrink_n)
                w1 = lam_s * sub_dist.w1 + (1.0 - lam_s) * global_dist.w1
                w0 = lam_s * sub_dist.w0 + (1.0 - lam_s) * global_dist.w0
                out.append(
                    VerifierDistribution(
                        w1=w1, w0=w0, lr=np.ones_like(w1), bin_edges=global_dist.bin_edges
                    )
                )
            else:
                out.append(sub_dist)
        return out

    @property
    def wz_(self) -> float:
        """Learned conditional residual probe slope w_z (or sum w_inc + w_exc when bilateral)."""
        assert self.post_params_ is not None
        if self.use_bilateral_:
            return float(self.post_params_[1] + self.post_params_[2])
        return float(self.post_params_[1])

    @property
    def prior_slope_beta_(self) -> float:
        """Learned non-collapsibility conditional prior slope beta_p = 1 + delta_beta_p >= 1."""
        return float(1.0 + self.delta_beta_p_)

    @property
    def bilateral_weights_(self) -> tuple[float, float] | None:
        """Return (w_inc, w_exc) when fitted in calibrated asymmetric bilateral polarity mode."""
        if not self.use_bilateral_ or self.post_params_ is None:
            return None
        return float(self.post_params_[1]), float(self.post_params_[2])

    def predict_prior_prob(self, p_base: Sequence[float] | np.ndarray) -> np.ndarray:
        assert self.prior_params_ is not None, "Calibrator must be fitted first"
        lp = _logit(p_base)
        return sigmoid(self.prior_params_[0] + self.prior_params_[1] * lp)

    def predict_log_lr(
        self,
        p_base: Sequence[float] | np.ndarray | float,
        z_probe: Sequence[float] | np.ndarray | float,
        has_evidence: Sequence[int] | np.ndarray | int | None = None,
        z_exc_neg: Sequence[float] | np.ndarray | float | None = None,
    ) -> np.ndarray:
        """Return exact orthogonalized, martingale-aligned conditional residual log-likelihood ratio."""
        raw = self._raw_log_lr_unshifted(p_base, z_probe, has_evidence=has_evidence, z_exc_neg=z_exc_neg)
        if self.use_evidence_term_:
            ev = (
                np.zeros_like(raw)
                if has_evidence is None
                else np.atleast_1d(np.asarray(has_evidence, dtype=np.float64))
            )
            shift = np.where(ev >= 0.5, self.martingale_shift_with_ev_, self.martingale_shift_no_ev_)
        else:
            shift = self.martingale_shift_no_ev_
        return np.clip(raw + shift, -12.0, 12.0)

    def predict_lr(
        self,
        p_base: float,
        z_probe: float,
        has_evidence: int = 0,
        z_exc_neg: float | None = None,
    ) -> float:
        return float(np.exp(self.predict_log_lr(p_base, z_probe, has_evidence, z_exc_neg=z_exc_neg)[0]))

    def _build_empirical_dist(
        self,
        p: np.ndarray,
        z: np.ndarray,
        y: np.ndarray,
        ev: np.ndarray | None,
        ze: np.ndarray | None = None,
        fixed_edges: np.ndarray | None = None,
    ) -> VerifierDistribution:
        if len(y) == 0 or np.all(y == 0) or np.all(y == 1):
            return VerifierDistribution.uninformative()

        log_lrs = self.predict_log_lr(p, z, ev, z_exc_neg=ze)
        if self.use_bilateral_:
            wz_eff = abs(float(self.post_params_[1])) + abs(float(self.post_params_[2]))
        else:
            wz_eff = abs(float(self.post_params_[1]))
            if self.use_evidence_term_ and ev is not None and np.mean(ev) > 0.5:
                wz_eff = abs(float(self.post_params_[1] + self.post_params_[2]))
        if wz_eff < 1e-3 or np.std(log_lrs) < 1e-4:
            return VerifierDistribution.uninformative()

        if fixed_edges is not None:
            edges = np.asarray(fixed_edges, dtype=np.float64)
        else:
            if self.n_bins >= 15 and len(y) >= 400:
                q_grid = np.array(
                    [
                        0.0, 0.005, 0.015, 0.03, 0.06, 0.10, 0.16, 0.23, 0.31, 0.40,
                        0.50, 0.60, 0.69, 0.77, 0.84, 0.90, 0.94, 0.97, 0.985, 0.995, 1.0,
                    ],
                    dtype=np.float64,
                )
            else:
                n_eff_bins = max(2, min(self.n_bins, int(np.sqrt(len(y)))))
                q_grid = np.linspace(0.0, 1.0, n_eff_bins + 1)
            edges = np.unique(np.quantile(log_lrs, q_grid))
            if len(edges) < 3:
                return VerifierDistribution.uninformative()

        bin_ids = np.clip(np.digitize(log_lrs, edges[1:-1]), 0, len(edges) - 2)
        k_bins = len(edges) - 1
        w0 = np.zeros(k_bins, dtype=np.float64)
        w1 = np.zeros(k_bins, dtype=np.float64)
        rep_lr = np.ones(k_bins, dtype=np.float64)

        p_priors = np.clip(self.predict_prior_prob(p), 1e-4, 1.0 - 1e-4)
        p_posts = sigmoid(_logit(p_priors, eps=1e-4) + log_lrs)
        inv_w1_mod = p_posts / p_priors
        inv_w0_mod = (1.0 - p_posts) / (1.0 - p_priors)
        lrs_cont = np.exp(log_lrs)

        if self.bin_estimation_mode == "empirical_rn":
            # Inverse-propensity empirical weights using actual labels y_i,
            # clipped at [0.05, 0.95] for Horvitz-Thompson variance control,
            # with small Laplace shrinkage toward model weights for empty tail bins.
            pi_ht = np.clip(p_priors, 0.05, 0.95)
            emp_w1 = y / pi_ht
            emp_w0 = (1.0 - y) / (1.0 - pi_ht)
            eps_m = max(1e-6, self.laplace_smooth / max(len(y), 1))
            for b in range(k_bins):
                mask = bin_ids == b
                w1[b] = float(np.sum(emp_w1[mask])) + eps_m * (float(np.sum(inv_w1_mod[mask])) + 1e-6)
                w0[b] = float(np.sum(emp_w0[mask])) + eps_m * (float(np.sum(inv_w0_mod[mask])) + 1e-6)
                denom_b = float(np.sum(inv_w0_mod[mask]))
                rep_lr[b] = float(np.sum(inv_w0_mod[mask] * lrs_cont[mask]) / denom_b) if denom_b > 0 else 1.0
        else:
            for b in range(k_bins):
                mask = bin_ids == b
                w1[b] = float(np.sum(inv_w1_mod[mask])) + 1e-12
                w0[b] = float(np.sum(inv_w0_mod[mask])) + 1e-12
                denom_b = float(np.sum(inv_w0_mod[mask]))
                rep_lr[b] = float(np.sum(inv_w0_mod[mask] * lrs_cont[mask]) / denom_b) if denom_b > 0 else 1.0

        w1 /= w1.sum()
        w0 /= w0.sum()
        return VerifierDistribution(
            w1=w1, w0=w0, lr=np.ones(k_bins, dtype=np.float64), bin_edges=edges, bin_rep_lr=rep_lr
        )

    def get_verifier_distribution(
        self,
        has_evidence: int = 0,
        p_prior: float | None = None,
    ) -> VerifierDistribution:
        if p_prior is not None and self.prior_strata_edges_ is not None:
            strata = self.strata_dists_with_ev_ if has_evidence else self.strata_dists_no_ev_
            if strata:
                p_cal = float(np.atleast_1d(self.predict_prior_prob(p_prior))[0])
                s_idx = int(np.clip(np.digitize(p_cal, self.prior_strata_edges_[1:-1]), 0, len(strata) - 1))
                return strata[s_idx]
        if has_evidence and self.global_dist_with_ev_ is not None:
            return self.global_dist_with_ev_
        if self.global_dist_no_ev_ is not None:
            return self.global_dist_no_ev_
        return VerifierDistribution.uninformative()

    def audit_calibration(
        self,
        p_base: Sequence[float] | np.ndarray,
        z_probe: Sequence[float] | np.ndarray,
        y_true: Sequence[int] | np.ndarray,
        has_evidence: Sequence[int] | np.ndarray | None = None,
        z_exc_neg: Sequence[float] | np.ndarray | None = None,
        use_raw_p_as_prior: bool = False,
    ) -> dict[str, Any]:
        """Audit continuous LR martingale validity, quadrature fidelity, and prior-stratified quality."""
        p = np.asarray(p_base, dtype=np.float64)
        z = np.asarray(z_probe, dtype=np.float64)
        y = np.asarray(y_true, dtype=np.float64)
        if len(y) == 0:
            return {"n": 0}

        log_lrs = self.predict_log_lr(p, z, has_evidence=has_evidence, z_exc_neg=z_exc_neg)
        lrs = np.exp(log_lrs)
        p_prior = np.clip(p, 1e-4, 1.0 - 1e-4) if use_raw_p_as_prior else np.clip(self.predict_prior_prob(p), 1e-4, 1.0 - 1e-4)
        p_post = sigmoid(_logit(p_prior, eps=1e-4) + log_lrs)

        # Model-implied E_P0[lr] and actual-label Horvitz-Thompson empirical E_P0[lr]
        inv_w0_mod = (1.0 - p_post) / (1.0 - p_prior)
        model_e_p0_lr = float(np.sum(inv_w0_mod * lrs) / np.sum(inv_w0_mod))

        pi_ht = np.clip(p_prior, 0.05, 0.95)
        neg_mask = y < 0.5
        if np.any(neg_mask):
            w0_emp = 1.0 / (1.0 - pi_ht[neg_mask])
            emp_e_p0_lr = float(np.sum(w0_emp * lrs[neg_mask]) / np.sum(w0_emp))
        else:
            emp_e_p0_lr = float("nan")

        # Continuous vs discrete quadrature bin LR discrepancy
        dist = self.get_verifier_distribution(has_evidence=0)
        bin_max_rel_err = 0.0
        if dist.bin_rep_lr is not None and dist.num_bins == len(dist.bin_rep_lr):
            pop = (dist.w0 > 1e-8) & (dist.bin_rep_lr > 1e-8)
            if np.any(pop):
                bin_max_rel_err = float(
                    np.max(np.abs(dist.lr[pop] - dist.bin_rep_lr[pop]) / np.maximum(dist.bin_rep_lr[pop], 1e-8))
                )

        # Prior-confidence tertile stratification (checks heteroscedastic verifier quality)
        tertile_edges = np.quantile(p_prior, [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0])
        strata_report: list[dict[str, Any]] = []
        for s_idx, label in enumerate(("low_prior", "mid_prior", "high_prior")):
            lo_e, hi_e = float(tertile_edges[s_idx]), float(tertile_edges[s_idx + 1])
            sm = (p_prior >= lo_e) & (p_prior < hi_e if s_idx < 2 else p_prior <= hi_e)
            if int(np.sum(sm)) == 0:
                continue
            neg_s = sm & (y < 0.5)
            emp_e0_s = (
                float(np.sum((1.0 / (1.0 - pi_ht[neg_s])) * lrs[neg_s]) / np.sum(1.0 / (1.0 - pi_ht[neg_s])))
                if np.any(neg_s)
                else float("nan")
            )
            strata_report.append(
                {
                    "stratum": label,
                    "n": int(np.sum(sm)),
                    "mean_prior": float(np.mean(p_prior[sm])),
                    "lr_auc": _binary_auc(log_lrs[sm], y[sm]),
                    "mean_abs_log_lr": float(np.mean(np.abs(log_lrs[sm]))),
                    "prior_nll": _binary_nll(p_prior[sm], y[sm]),
                    "post_nll": _binary_nll(p_post[sm], y[sm]),
                    "post_ece": _binary_ece(p_post[sm], y[sm]),
                    "empirical_E_P0_lr": emp_e0_s,
                }
            )

        return {
            "n": int(len(y)),
            "prior_nll": _binary_nll(p_prior, y),
            "post_nll": _binary_nll(p_post, y),
            "delta_nll": _binary_nll(p_post, y) - _binary_nll(p_prior, y),
            "prior_brier": float(np.mean((p_prior - y) ** 2)),
            "post_brier": float(np.mean((p_post - y) ** 2)),
            "prior_ece": _binary_ece(p_prior, y),
            "post_ece": _binary_ece(p_post, y),
            "lr_auc": _binary_auc(log_lrs, y),
            "model_E_P0_lr": model_e_p0_lr,
            "empirical_E_P0_lr": emp_e_p0_lr,
            "quadrature_bin_max_rel_discrepancy": bin_max_rel_err,
            "martingale_shift": float(self.martingale_shift_no_ev_),
            "prior_strata": strata_report,
        }


@dataclass
class AdaptiveStepRecord:
    """Single adaptively selected probe event during a sequential verification rollout."""

    step: int  # 0-indexed step (0 = first probe, 1 = second probe, ...)
    p_before: float  # Updated belief marginal P_{b_t}(y_v = 1) right before probe v_t
    p_initial: float  # Initial belief marginal P_{b_0}(y_v = 1)
    base_log_lr: float  # Untempered conditional residual log-LR from base calibrator
    y_true: int  # Ground-truth binary atom label
    mean_prev_log_lr: float = 0.0  # Running mean of earlier probe log-LRs on the same query


class SequentialProbeCalibrator:
    """Step-aware sequential likelihood tempering & cross-probe query-bias debiasing.

    When multiple atomic probes on the same query share correlated verifier errors (violating
    strict conditional independence across sequential steps t = 1, 2, ...), multiplying full
    untempered likelihood ratios causes both (i) magnitude overconfidence and (ii) compounding
    of shared query-level verifier bias.

    This calibrator fits step parameters (tau_t, gamma_t) strictly on out-of-fold adaptive
    rollout trajectories from `calib_train`:
        log l_seq(v_t; step=t, H_{t-1}) = clip(tau_t * log l_base(v_t) - gamma_t * mean(log l_{<t}) + delta_t*, -12, 12)
    where gamma_0 = 0, gamma_t >= 0 cancels shared additive query-level verifier error across
    probes on the same question, delta_t* enforces exact E_{P0}[l_seq(.; t)] == 1 at every
    step t, and matched step-specific `VerifierDistribution`s Q_t drive step-t EVOI!
    """

    def __init__(
        self,
        base_calibrator: ConditionalResidualCalibrator,
        max_steps: int = 8,
        l2_shrink_to_one: float = 0.05,
        enforce_monotone_decay: bool = True,
        min_step_samples: int = 15,
    ) -> None:
        self.base_calibrator = base_calibrator
        self.max_steps = int(max_steps)
        self.l2_shrink_to_one = float(l2_shrink_to_one)
        self.enforce_monotone_decay = bool(enforce_monotone_decay)
        self.min_step_samples = int(min_step_samples)

        self.step_taus_: list[float] = [1.0] * self.max_steps
        self.step_gammas_: list[float] = [0.0] * self.max_steps
        self.step_shifts_: list[float] = [0.0] * self.max_steps
        self.step_dists_: list[VerifierDistribution] = [
            base_calibrator.get_verifier_distribution(has_evidence=0)
        ] * self.max_steps
        self.fitted_: bool = False

    def fit_from_step_records(
        self,
        records: Sequence[AdaptiveStepRecord],
        calib_p_all: Sequence[float] | np.ndarray | None = None,
        calib_base_log_lrs: Sequence[float] | np.ndarray | None = None,
    ) -> "SequentialProbeCalibrator":
        """Fit step-aware tempering tau_t, cross-probe bias cancellation gamma_t, and shifts delta_t*."""
        if not records:
            self.fitted_ = True
            return self

        # Group records by step (pooling tail steps >= last populated bucket)
        by_step: dict[int, list[AdaptiveStepRecord]] = {}
        for rec in records:
            s = min(int(rec.step), self.max_steps - 1)
            by_step.setdefault(s, []).append(rec)

        raw_taus = np.ones(self.max_steps, dtype=np.float64)
        raw_gammas = np.zeros(self.max_steps, dtype=np.float64)
        for s in range(self.max_steps):
            recs_s = by_step.get(s, [])
            if len(recs_s) < self.min_step_samples:
                tail_recs = [r for k, lst in by_step.items() if k >= s for r in lst]
                if len(tail_recs) < self.min_step_samples:
                    raw_taus[s] = raw_taus[s - 1] if s > 0 else 1.0
                    raw_gammas[s] = raw_gammas[s - 1] if s > 0 else 0.0
                    continue
                recs_s = tail_recs

            p_bef = np.clip(np.array([r.p_before for r in recs_s], dtype=np.float64), 1e-4, 1.0 - 1e-4)
            lp_bef = _logit(p_bef, eps=1e-4)
            llrs = np.array([r.base_log_lr for r in recs_s], dtype=np.float64)
            prev_m = np.array([r.mean_prev_log_lr for r in recs_s], dtype=np.float64)
            ys = np.array([r.y_true for r in recs_s], dtype=np.float64)
            use_gamma = (s > 0) and (float(np.std(prev_m)) > 1e-4)

            if use_gamma:
                def obj_g(x: np.ndarray) -> float:
                    tau, gam, b_s = float(x[0]), float(x[1]), float(x[2])
                    logits = np.clip(lp_bef + tau * llrs - gam * prev_m + b_s, -30.0, 30.0)
                    probs = sigmoid(logits)
                    nll = -float(np.mean(
                        ys * np.log(np.clip(probs, 1e-12, 1.0))
                        + (1.0 - ys) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
                    ))
                    reg = 0.5 * self.l2_shrink_to_one * ((tau - 1.0) ** 2 + gam ** 2 + b_s ** 2)
                    return nll + reg

                res = minimize(
                    obj_g,
                    x0=np.array([1.0, 0.0, 0.0]),
                    method="L-BFGS-B",
                    bounds=[(0.0, 1.5), (0.0, 1.5), (-2.0, 2.0)],
                )
                raw_taus[s] = float(res.x[0])
                raw_gammas[s] = float(res.x[1])
            else:
                def obj_s(x: np.ndarray) -> float:
                    tau, b_s = float(x[0]), float(x[1])
                    logits = np.clip(lp_bef + tau * llrs + b_s, -30.0, 30.0)
                    probs = sigmoid(logits)
                    nll = -float(np.mean(
                        ys * np.log(np.clip(probs, 1e-12, 1.0))
                        + (1.0 - ys) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
                    ))
                    reg = 0.5 * self.l2_shrink_to_one * ((tau - 1.0) ** 2 + b_s ** 2)
                    return nll + reg

                res = minimize(obj_s, x0=np.array([1.0, 0.0]), method="L-BFGS-B", bounds=[(0.0, 1.5), (-2.0, 2.0)])
                raw_taus[s] = float(res.x[0])
                raw_gammas[s] = 0.0

        # Enforce monotonically non-increasing tempering only when gamma_s == 0 (pure attenuation regime);
        # when cross-probe debiasing gamma_s > 0 cancels shared noise, conditional SNR can increase!
        if self.enforce_monotone_decay and float(np.max(raw_gammas)) < 0.05:
            for s in range(1, self.max_steps):
                raw_taus[s] = min(raw_taus[s], raw_taus[s - 1])

        self.step_taus_ = [float(t) for t in raw_taus]
        self.step_gammas_ = [float(g) for g in raw_gammas]

        # Build exact martingale shifts & step-specific VerifierDistributions
        if calib_p_all is not None and calib_base_log_lrs is not None and len(calib_p_all) > 0:
            p_ref = np.clip(np.asarray(calib_p_all, dtype=np.float64), 1e-4, 1.0 - 1e-4)
            lp_ref = _logit(p_ref, eps=1e-4)
            llr_ref = np.asarray(calib_base_log_lrs, dtype=np.float64)
        else:
            p_ref = np.clip(np.array([r.p_before for r in records], dtype=np.float64), 1e-4, 1.0 - 1e-4)
            lp_ref = _logit(p_ref, eps=1e-4)
            llr_ref = np.array([r.base_log_lr for r in records], dtype=np.float64)

        self.step_shifts_ = []
        self.step_dists_ = []
        for s in range(self.max_steps):
            tau_s = self.step_taus_[s]
            gam_s = self.step_gammas_[s]
            recs_s = by_step.get(s, [])
            if len(recs_s) >= self.min_step_samples:
                p_s = np.clip(np.array([r.p_before for r in recs_s], dtype=np.float64), 1e-4, 1.0 - 1e-4)
                lp_s = _logit(p_s, eps=1e-4)
                llr_s = (
                    tau_s * np.array([r.base_log_lr for r in recs_s], dtype=np.float64)
                    - gam_s * np.array([r.mean_prev_log_lr for r in recs_s], dtype=np.float64)
                )
            else:
                p_s = p_ref
                lp_s = lp_ref
                llr_s = tau_s * llr_ref

            if tau_s < 1e-3 or float(np.std(llr_s)) < 1e-4:
                self.step_shifts_.append(0.0)
                self.step_dists_.append(VerifierDistribution.uninformative())
                continue

            delta_s = _solve_martingale_shift(lp_s, llr_s)
            self.step_shifts_.append(delta_s)
            if len(recs_s) >= max(self.min_step_samples, 60):
                self.step_dists_.append(self._build_tempered_dist(p_s, lp_s, llr_s + delta_s))
            else:
                self.step_dists_.append(self._build_tempered_dist(p_ref, lp_ref, tau_s * llr_ref + delta_s))

        self.fitted_ = True
        return self

    def _build_tempered_dist(
        self,
        p_priors: np.ndarray,
        lp_priors: np.ndarray,
        tempered_log_lrs: np.ndarray,
    ) -> VerifierDistribution:
        llrs = np.clip(tempered_log_lrs, -12.0, 12.0)
        if len(llrs) < 4 or float(np.std(llrs)) < 1e-4:
            return VerifierDistribution.uninformative()
        n_bins = self.base_calibrator.n_bins
        if n_bins >= 15 and len(llrs) >= 400:
            q_grid = np.array(
                [
                    0.0, 0.005, 0.015, 0.03, 0.06, 0.10, 0.16, 0.23, 0.31, 0.40,
                    0.50, 0.60, 0.69, 0.77, 0.84, 0.90, 0.94, 0.97, 0.985, 0.995, 1.0,
                ],
                dtype=np.float64,
            )
        else:
            n_eff = max(2, min(n_bins, int(np.sqrt(len(llrs)))))
            q_grid = np.linspace(0.0, 1.0, n_eff + 1)
        edges = np.unique(np.quantile(llrs, q_grid))
        if len(edges) < 3:
            return VerifierDistribution.uninformative()

        bin_ids = np.clip(np.digitize(llrs, edges[1:-1]), 0, len(edges) - 2)
        k_bins = len(edges) - 1
        p_posts = sigmoid(lp_priors + llrs)
        inv_w1 = p_posts / p_priors
        inv_w0 = (1.0 - p_posts) / (1.0 - p_priors)
        lrs_cont = np.exp(llrs)
        w1 = np.zeros(k_bins, dtype=np.float64)
        w0 = np.zeros(k_bins, dtype=np.float64)
        rep = np.ones(k_bins, dtype=np.float64)
        for b in range(k_bins):
            mask = bin_ids == b
            w1[b] = float(np.sum(inv_w1[mask])) + 1e-12
            w0[b] = float(np.sum(inv_w0[mask])) + 1e-12
            d0 = float(np.sum(inv_w0[mask]))
            rep[b] = float(np.sum(inv_w0[mask] * lrs_cont[mask]) / d0) if d0 > 0 else 1.0
        w1 /= w1.sum()
        w0 /= w0.sum()
        return VerifierDistribution(w1=w1, w0=w0, lr=np.ones(k_bins), bin_edges=edges, bin_rep_lr=rep)

    def predict_step_log_lr(
        self,
        step: int,
        p_base: float,
        z_probe: float,
        has_evidence: int = 0,
        z_exc_neg: float | None = None,
        prev_base_log_lrs: Sequence[float] = (),
    ) -> float:
        s = min(max(0, int(step)), self.max_steps - 1)
        base_llr = float(
            self.base_calibrator.predict_log_lr(p_base, z_probe, has_evidence=has_evidence, z_exc_neg=z_exc_neg)[0]
        )
        mean_prev = float(np.mean(prev_base_log_lrs)) if prev_base_log_lrs else 0.0
        return float(
            np.clip(
                self.step_taus_[s] * base_llr - self.step_gammas_[s] * mean_prev + self.step_shifts_[s],
                -12.0,
                12.0,
            )
        )

    def predict_step_lr(
        self,
        step: int,
        p_base: float,
        z_probe: float,
        has_evidence: int = 0,
        z_exc_neg: float | None = None,
        prev_base_log_lrs: Sequence[float] = (),
    ) -> float:
        return float(
            np.exp(
                self.predict_step_log_lr(
                    step, p_base, z_probe, has_evidence=has_evidence, z_exc_neg=z_exc_neg, prev_base_log_lrs=prev_base_log_lrs
                )
            )
        )

    def get_step_verifier_distribution(self, step: int) -> VerifierDistribution:
        s = min(max(0, int(step)), self.max_steps - 1)
        return self.step_dists_[s]

    def audit_adaptive_steps(self, records: Sequence[AdaptiveStepRecord]) -> dict[str, Any]:
        """Audit calibration on held-out adaptively selected probes broken down by step (1, 2, 3+)."""
        buckets: dict[str, list[AdaptiveStepRecord]] = {"step_1": [], "step_2": [], "step_3_plus": [], "all_steps": list(records)}
        for r in records:
            if r.step == 0:
                buckets["step_1"].append(r)
            elif r.step == 1:
                buckets["step_2"].append(r)
            else:
                buckets["step_3_plus"].append(r)

        report: dict[str, Any] = {
            "step_taus": list(self.step_taus_),
            "step_gammas": list(self.step_gammas_),
            "step_shifts": list(self.step_shifts_),
            "buckets": {},
        }
        for name, recs in buckets.items():
            if not recs:
                report["buckets"][name] = {"n": 0}
                continue
            p_bef = np.clip(np.array([r.p_before for r in recs], dtype=np.float64), 1e-4, 1.0 - 1e-4)
            lp_bef = _logit(p_bef, eps=1e-4)
            ys = np.array([r.y_true for r in recs], dtype=np.float64)
            raw_llrs = np.array([r.base_log_lr for r in recs], dtype=np.float64)
            temp_llrs = np.array(
                [
                    np.clip(
                        self.step_taus_[min(r.step, self.max_steps - 1)] * r.base_log_lr
                        - self.step_gammas_[min(r.step, self.max_steps - 1)] * r.mean_prev_log_lr
                        + self.step_shifts_[min(r.step, self.max_steps - 1)],
                        -12.0,
                        12.0,
                    )
                    for r in recs
                ],
                dtype=np.float64,
            )
            p_post_raw = sigmoid(lp_bef + raw_llrs)
            p_post_temp = sigmoid(lp_bef + temp_llrs)

            pi_ht = np.clip(p_bef, 0.05, 0.95)
            neg = ys < 0.5
            if np.any(neg):
                w0_e = 1.0 / (1.0 - pi_ht[neg])
                e0_raw = float(np.sum(w0_e * np.exp(raw_llrs[neg])) / np.sum(w0_e))
                e0_temp = float(np.sum(w0_e * np.exp(temp_llrs[neg])) / np.sum(w0_e))
            else:
                e0_raw = e0_temp = float("nan")

            report["buckets"][name] = {
                "n": int(len(recs)),
                "prior_nll": _binary_nll(p_bef, ys),
                "untempered_post_nll": _binary_nll(p_post_raw, ys),
                "tempered_post_nll": _binary_nll(p_post_temp, ys),
                "untempered_post_brier": float(np.mean((p_post_raw - ys) ** 2)),
                "tempered_post_brier": float(np.mean((p_post_temp - ys) ** 2)),
                "untempered_post_ece": _binary_ece(p_post_raw, ys),
                "tempered_post_ece": _binary_ece(p_post_temp, ys),
                "untempered_empirical_E_P0_lr": e0_raw,
                "tempered_empirical_E_P0_lr": e0_temp,
            }
        return report
