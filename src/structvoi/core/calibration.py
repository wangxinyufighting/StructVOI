"""Bidirectional polarity debiasing & conditional residual likelihood-ratio calibration."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit as sigmoid


def _logit(p: np.ndarray | float, eps: float = 1e-6) -> np.ndarray:
    pc = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(pc / (1.0 - pc))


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
    """

    w1: np.ndarray  # P(bin i | y_v = 1)
    w0: np.ndarray  # P(bin i | y_v = 0)
    lr: np.ndarray  # w1 / w0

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
    """Orthogonalized offset residual calibrator for LLM Solver-Verifier Self-Correlation.

    Avoids Ridge collinearity leakage between base prior p_v and correlated probe z_v:
      1. Fits calibrated prior offset:  eta_prior(p_v) = a0 + a1 * logit(p_v)
      2. Orthogonalizes probe score against base prior:
         z_perp = z_v - (g0 + g1 * logit(p_v))
      3. Fits stagewise residual logistic model with FIXED prior offset eta_prior:
         logit P_post(y=1 | p_v, z_v) = eta_prior(p_v) + b0 + w_z * z_perp [+ w_ev * ev * z_perp]
      4. Exact conditional residual log-likelihood ratio:
         log l_hat(z_v | p_v) = b0 + w_z * z_perp [+ w_ev * ev * z_perp].

    When same-model self-probing is an echo chamber (z_v = f(p_v) + independent noise),
    z_perp is pure noise orthogonal to y_true, so w_z -> 0 and log l_hat -> 0 identically!
    """

    def __init__(
        self,
        l2_reg: float = 1e-2,
        n_bins: int = 15,
        enforce_nonneg_wz: bool = True,
        laplace_smooth: float = 0.5,
    ) -> None:
        self.l2_reg = float(l2_reg)
        self.n_bins = int(n_bins)
        self.enforce_nonneg_wz = bool(enforce_nonneg_wz)
        self.laplace_smooth = float(laplace_smooth)

        self.prior_params_: np.ndarray | None = None
        self.ortho_params_: np.ndarray | None = None
        self.ortho_exc_params_: np.ndarray | None = None
        self.post_params_: np.ndarray | None = None  # [b0, w_z, ...] or [b0, w_inc, w_exc, ...]
        self.use_bilateral_: bool = False
        self.use_evidence_term_: bool = False
        self.global_dist_no_ev_: VerifierDistribution | None = None
        self.global_dist_with_ev_: VerifierDistribution | None = None

    @staticmethod
    def _fit_logistic(
        X: np.ndarray,
        y: np.ndarray,
        l2_reg: float,
        offset: np.ndarray | None = None,
        nonneg_cols: Sequence[int] = (),
    ) -> np.ndarray:
        n, d = X.shape
        off = np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)

        def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
            logits = np.clip(off + X @ w, -30.0, 30.0)
            probs = sigmoid(logits)
            reg_w = w.copy()
            reg_w[0] = 0.0
            nll = -np.mean(
                y * np.log(np.clip(probs, 1e-12, 1.0))
                + (1.0 - y) * np.log(np.clip(1.0 - probs, 1e-12, 1.0))
            )
            loss = float(nll + 0.5 * l2_reg * np.dot(reg_w, reg_w))
            grad = (X.T @ (probs - y)) / n + l2_reg * reg_w
            return loss, grad

        bounds = [(None, None)] * d
        for col in nonneg_cols:
            bounds[col] = (0.0, None)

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

        # 1. Fit calibrated prior offset eta_prior(p_v)
        X_prior = np.column_stack([np.ones_like(lp), lp])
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

        self.post_params_ = self._fit_logistic(
            X_res, y, l2_reg=self.l2_reg, offset=prior_offset, nonneg_cols=nonneg
        )

        # 4. Build empirical calibrated VerifierDistribution over residual log-LRs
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
        return self

    @property
    def wz_(self) -> float:
        """Learned conditional residual probe slope w_z (or sum w_inc + w_exc when bilateral)."""
        assert self.post_params_ is not None
        if self.use_bilateral_:
            return float(self.post_params_[1] + self.post_params_[2])
        return float(self.post_params_[1])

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
        """Return exact orthogonalized conditional residual log-likelihood ratio."""
        assert self.prior_params_ is not None and self.post_params_ is not None
        p_arr = np.atleast_1d(np.asarray(p_base, dtype=np.float64))
        z_arr = np.atleast_1d(np.asarray(z_probe, dtype=np.float64))
        lp = _logit(p_arr)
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
                log_lr = (
                    self.post_params_[0]
                    + self.post_params_[1] * z_perp
                    + self.post_params_[2] * ze_perp
                    + self.post_params_[3] * ev * z_perp
                    + self.post_params_[4] * ev * ze_perp
                )
            else:
                log_lr = (
                    self.post_params_[0]
                    + self.post_params_[1] * z_perp
                    + self.post_params_[2] * ze_perp
                )
        elif self.use_evidence_term_:
            ev = (
                np.zeros_like(z_arr)
                if has_evidence is None
                else np.atleast_1d(np.asarray(has_evidence, dtype=np.float64))
            )
            log_lr = (
                self.post_params_[0]
                + self.post_params_[1] * z_perp
                + self.post_params_[2] * ev * z_perp
            )
        else:
            log_lr = self.post_params_[0] + self.post_params_[1] * z_perp
        return np.clip(log_lr, -12.0, 12.0)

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

        # Construct exact Bayes-consistent Radon-Nikodym quadrature directly from
        # calibrated conditional residual log-LRs:
        #   w1_i = q_i / pi_i,   w0_i = (1 - q_i) / (1 - pi_i)
        # Satisfies w1_i / w0_i == exp(log_lr_i) IDENTICALLY for every sample i
        # regardless of prior skew pi_i, and E[w1_i] == E[w0_i] == 1 so E_{P0}[lr] == 1!
        # Tail-preserving quantile grid retains strong verifier confidence extremes.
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
        p_priors = np.clip(self.predict_prior_prob(p), 1e-4, 1.0 - 1e-4)
        p_posts = sigmoid(_logit(p_priors) + log_lrs)
        inv_w1 = p_posts / p_priors
        inv_w0 = (1.0 - p_posts) / (1.0 - p_priors)
        for b in range(k_bins):
            mask = bin_ids == b
            w1[b] = float(np.sum(inv_w1[mask])) + 1e-6
            w0[b] = float(np.sum(inv_w0[mask])) + 1e-6

        w1 /= w1.sum()
        w0 /= w0.sum()
        return VerifierDistribution(w1=w1, w0=w0, lr=np.ones(k_bins, dtype=np.float64))

    def get_verifier_distribution(self, has_evidence: int = 0) -> VerifierDistribution:
        if has_evidence and self.global_dist_with_ev_ is not None:
            return self.global_dist_with_ev_
        if self.global_dist_no_ev_ is not None:
            return self.global_dist_no_ev_
        return VerifierDistribution.uninformative()
