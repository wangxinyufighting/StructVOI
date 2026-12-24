"""Independent read-only blind evaluator: metrics, 3-way error decomposition, & statistical tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from scipy.stats import binomtest


def set_em(pred: set[str] | frozenset[str], gold: set[str] | frozenset[str]) -> float:
    return 1.0 if set(pred) == set(gold) else 0.0


def set_f1(pred: set[str] | frozenset[str], gold: set[str] | frozenset[str]) -> float:
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    inter = len(p & g)
    return 2.0 * inter / (len(p) + len(g))


def set_jaccard(pred: set[str] | frozenset[str], gold: set[str] | frozenset[str]) -> float:
    p, g = set(pred), set(gold)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    return len(p & g) / len(p | g)


def multi_ref_set_f1_and_jaccard(
    pred: set[str] | frozenset[str],
    refs: Sequence[set[str] | frozenset[str]],
) -> tuple[float, float, float]:
    """Return (mean_ref_f1, best_ref_f1, mean_ref_jaccard) for multi-reference prescriptions.

    Explicitly reports Jaccard alongside mean Set-F1 to detect union-merging inflation.
    """
    if not refs:
        return 0.0, 0.0, 0.0
    f1s = [set_f1(pred, r) for r in refs]
    jacs = [set_jaccard(pred, r) for r in refs]
    return float(np.mean(f1s)), float(np.max(f1s)), float(np.mean(jacs))


def alias_cluster_set_f1(
    pred: Sequence[str],
    gold_alias_clusters: Sequence[Sequence[str]],
) -> float:
    """Official QAMPARI-style alias-cluster Set-F1.

    Each gold entity is represented by a set of accepted surface aliases.
    Multiple predicted surface forms matching the same gold cluster count as 1 TP
    (preventing duplicate-alias gaming).
    """
    norm_pred = list(dict.fromkeys(p.strip().lower() for p in pred if p.strip()))
    if not norm_pred and not gold_alias_clusters:
        return 1.0
    if not norm_pred or not gold_alias_clusters:
        return 0.0

    cluster_sets = [{a.strip().lower() for a in cl if a.strip()} for cl in gold_alias_clusters]
    matched_clusters: set[int] = set()
    matched_preds = 0
    for p in norm_pred:
        hit = False
        for cid, aliases in enumerate(cluster_sets):
            if p in aliases:
                matched_clusters.add(cid)
                hit = True
        if hit:
            matched_preds += 1

    tp = len(matched_clusters)
    precision = tp / len(norm_pred)
    recall = tp / len(cluster_sets)
    if precision + recall == 0.0:
        return 0.0
    return 2.0 * precision * recall / (precision + recall)


@dataclass(frozen=True)
class ThreeWayErrorDecomposition:
    """Theorem 3.2 Exact Non-Overlapping Decomposition of Structured Utility Gap.

    Exact telescoping identity:
      (u_max - u_base) = support_deficit + budget_deficit
                         + verifier_calibration_noise_gap + achieved_gain
      (u_max - u_final) = support_deficit + budget_deficit + verifier_calibration_noise_gap.
    """

    u_max: float
    u_base: float
    u_support_oracle: float
    u_budget_oracle: float
    u_final: float
    total_base_gap: float
    residual_final_gap: float
    support_deficit: float
    budget_deficit: float
    verifier_calibration_noise_gap: float
    achieved_gain: float


def compute_three_way_decomposition(
    u_base: Sequence[float],
    u_support_oracle: Sequence[float],
    u_budget_oracle: Sequence[float],
    u_final: Sequence[float],
    u_max: float = 1.0,
) -> ThreeWayErrorDecomposition:
    """Compute exact mean non-overlapping gap decomposition across a dataset."""
    mb = float(np.mean(u_base))
    ms = float(np.mean(u_support_oracle))
    mk = float(np.mean(u_budget_oracle))
    mf = float(np.mean(u_final))
    return ThreeWayErrorDecomposition(
        u_max=float(u_max),
        u_base=mb,
        u_support_oracle=ms,
        u_budget_oracle=mk,
        u_final=mf,
        total_base_gap=float(u_max) - mb,
        residual_final_gap=float(u_max) - mf,
        support_deficit=float(u_max) - ms,
        budget_deficit=ms - mk,
        verifier_calibration_noise_gap=mk - mf,
        achieved_gain=mf - mb,
    )


def exact_mcnemar_pvalue(base_hits: Sequence[int], new_hits: Sequence[int]) -> float:
    """Exact two-sided McNemar test on paired binary outcomes."""
    b = np.asarray(base_hits, dtype=int)
    n = np.asarray(new_hits, dtype=int)
    w_to_r = int(np.sum((b == 0) & (n == 1)))
    r_to_w = int(np.sum((b == 1) & (n == 0)))
    discordant = w_to_r + r_to_w
    if discordant == 0:
        return 1.0
    return float(binomtest(min(w_to_r, r_to_w), discordant, p=0.5, alternative="two-sided").pvalue)


def paired_sign_flip_pvalue(
    base_scores: Sequence[float],
    new_scores: Sequence[float],
    cluster_ids: Sequence[int] | None = None,
    n_resamples: int = 10000,
    seed: int = 20261224,
) -> float:
    """Cluster-aware two-sided paired permutation (random sign-flip) test."""
    diffs = np.asarray(new_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    if cluster_ids is not None:
        cids = np.asarray(cluster_ids)
        unique_c = np.unique(cids)
        unit_diffs = np.array([np.sum(diffs[cids == c]) for c in unique_c], dtype=np.float64)
    else:
        unit_diffs = diffs

    obs = abs(float(np.sum(unit_diffs)))
    if obs <= 1e-15:
        return 1.0

    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_resamples, unit_diffs.shape[0]))
    perm_stats = np.abs(signs @ unit_diffs)
    return float((1 + np.sum(perm_stats >= obs - 1e-15)) / (n_resamples + 1))


def cluster_paired_bootstrap_ci(
    base_scores: Sequence[float],
    new_scores: Sequence[float],
    cluster_ids: Sequence[int] | None = None,
    n_resamples: int = 10000,
    alpha: float = 0.05,
    seed: int = 20261224,
) -> tuple[float, float, float]:
    """Cluster-paired bootstrap mean difference and (1-alpha) confidence interval."""
    diffs = np.asarray(new_scores, dtype=np.float64) - np.asarray(base_scores, dtype=np.float64)
    point = float(np.mean(diffs))

    if cluster_ids is None:
        n = diffs.shape[0]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n, size=(n_resamples, n))
        boot = np.mean(diffs[idx], axis=1)
    else:
        cids = np.asarray(cluster_ids)
        unique_c = np.unique(cids)
        c_sums = np.array([np.sum(diffs[cids == c]) for c in unique_c], dtype=np.float64)
        c_cnts = np.array([np.sum(cids == c) for c in unique_c], dtype=np.float64)
        n_c = unique_c.shape[0]
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, n_c, size=(n_resamples, n_c))
        boot = np.sum(c_sums[idx], axis=1) / np.sum(c_cnts[idx], axis=1)

    lo = float(np.quantile(boot, alpha / 2.0))
    hi = float(np.quantile(boot, 1.0 - alpha / 2.0))
    return point, lo, hi


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    m = len(p)
    if m == 0:
        return []
    order = np.argsort(p)
    adj = np.zeros(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, float(p[idx]) * (m - rank))
        running_max = max(running_max, val)
        adj[idx] = running_max
    return [float(x) for x in adj]


@dataclass
class PairedComparisonResult:
    name: str
    n: int
    base_mean: float
    new_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    w_to_r: int
    r_to_w: int
    net_flips: int
    trigger_rate: float
    mean_atoms_queried: float
    mean_prefill_tokens: float
    mean_suffix_tokens: float
    mean_decode_tokens: float
    mean_latency_ms: float


def summarize_paired_comparison(
    name: str,
    base_scores: Sequence[float],
    new_scores: Sequence[float],
    triggered: Sequence[bool],
    atoms_queried: Sequence[int],
    prefill_tokens: Sequence[float],
    suffix_tokens: Sequence[float],
    decode_tokens: Sequence[float],
    latency_ms: Sequence[float],
    cluster_ids: Sequence[int] | None = None,
    binary_metric: bool = False,
    n_resamples: int = 10000,
    seed: int = 20261224,
) -> PairedComparisonResult:
    b = np.asarray(base_scores, dtype=np.float64)
    n = np.asarray(new_scores, dtype=np.float64)
    point, lo, hi = cluster_paired_bootstrap_ci(
        b, n, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed
    )
    if binary_metric and cluster_ids is None:
        pval = exact_mcnemar_pvalue((b > 0.5).astype(int), (n > 0.5).astype(int))
    else:
        pval = paired_sign_flip_pvalue(
            b, n, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed
        )
    w_to_r = int(np.sum(n > b + 1e-12))
    r_to_w = int(np.sum(n < b - 1e-12))
    return PairedComparisonResult(
        name=name,
        n=int(len(b)),
        base_mean=float(np.mean(b)),
        new_mean=float(np.mean(n)),
        delta=point,
        ci_low=lo,
        ci_high=hi,
        p_value=pval,
        w_to_r=w_to_r,
        r_to_w=r_to_w,
        net_flips=w_to_r - r_to_w,
        trigger_rate=float(np.mean(triggered)),
        mean_atoms_queried=float(np.mean(atoms_queried)),
        mean_prefill_tokens=float(np.mean(prefill_tokens)),
        mean_suffix_tokens=float(np.mean(suffix_tokens)),
        mean_decode_tokens=float(np.mean(decode_tokens)),
        mean_latency_ms=float(np.mean(latency_ms)),
    )
