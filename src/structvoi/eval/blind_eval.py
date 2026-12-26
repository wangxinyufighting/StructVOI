"""Independent read-only blind evaluator: metrics, 3-way error decomposition, & statistical tests."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import itertools
import numpy as np
from scipy.stats import binomtest

from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm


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


@dataclass(frozen=True)
class TwoDraftOracleAnalysis:
    """Exact input-dependent 2-draft routing oracle & paired comparisons against Full-Strong / Router."""

    n: int
    weak_mean: float
    strong_mean: float
    two_draft_oracle_mean: float
    method_mean: float
    both_drafts_wrong_count: int
    both_drafts_wrong_fixed_count: int
    both_drafts_wrong_recovery_rate: float
    method_exceeds_max_draft_count: int
    method_exceeds_max_draft_rate: float
    delta_vs_strong: float
    ci_95_vs_strong: tuple[float, float]
    p_vs_strong: float
    w_to_r_vs_strong: int
    r_to_w_vs_strong: int
    delta_vs_two_draft_oracle: float
    best_router_mean: float | None = None
    delta_vs_best_router: float | None = None
    ci_95_vs_best_router: tuple[float, float] | None = None
    p_vs_best_router: float | None = None


def compute_two_draft_oracle_analysis(
    weak_scores: Sequence[float],
    strong_scores: Sequence[float],
    method_scores: Sequence[float],
    best_router_scores: Sequence[float] | None = None,
    cluster_ids: Sequence[int] | None = None,
    binary_metric: bool = True,
    n_resamples: int = 5000,
    seed: int = 20261224,
) -> TwoDraftOracleAnalysis:
    """Compute the true input-dependent 2-draft oracle ceiling & paired intervals vs Full-Strong.

    Note: The true ceiling for input-dependent routing between fixed weak and strong drafts is
    E[max(U_weak(x), U_strong(x))], NOT max(E[U_weak], E[U_strong]).
    """
    w = np.asarray(weak_scores, dtype=np.float64)
    s = np.asarray(strong_scores, dtype=np.float64)
    m = np.asarray(method_scores, dtype=np.float64)
    n = int(len(m))
    oracle = np.maximum(w, s)

    if binary_metric:
        both_wrong = (w < 0.5) & (s < 0.5)
        both_wrong_fixed = both_wrong & (m > 0.5)
    else:
        both_wrong = oracle < 1.0 - 1e-12
        both_wrong_fixed = m > oracle + 1e-12

    bw_cnt = int(np.sum(both_wrong))
    bw_fix = int(np.sum(both_wrong_fixed))
    exceed_cnt = int(np.sum(m > oracle + 1e-12))

    d_st, lo_st, hi_st = cluster_paired_bootstrap_ci(
        s, m, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed
    )
    if binary_metric and cluster_ids is None:
        p_st = exact_mcnemar_pvalue((s > 0.5).astype(int), (m > 0.5).astype(int))
    else:
        p_st = paired_sign_flip_pvalue(
            s, m, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed
        )

    w2r_st = int(np.sum(m > s + 1e-12))
    r2w_st = int(np.sum(m < s - 1e-12))

    br_mean: float | None = None
    d_br: float | None = None
    ci_br: tuple[float, float] | None = None
    p_br: float | None = None
    if best_router_scores is not None:
        br = np.asarray(best_router_scores, dtype=np.float64)
        br_mean = float(np.mean(br))
        d_br, lo_br, hi_br = cluster_paired_bootstrap_ci(
            br, m, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed + 1
        )
        ci_br = (lo_br, hi_br)
        if binary_metric and cluster_ids is None:
            p_br = exact_mcnemar_pvalue((br > 0.5).astype(int), (m > 0.5).astype(int))
        else:
            p_br = paired_sign_flip_pvalue(
                br, m, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed + 1
            )

    return TwoDraftOracleAnalysis(
        n=n,
        weak_mean=float(np.mean(w)),
        strong_mean=float(np.mean(s)),
        two_draft_oracle_mean=float(np.mean(oracle)),
        method_mean=float(np.mean(m)),
        both_drafts_wrong_count=bw_cnt,
        both_drafts_wrong_fixed_count=bw_fix,
        both_drafts_wrong_recovery_rate=float(bw_fix / bw_cnt) if bw_cnt > 0 else 0.0,
        method_exceeds_max_draft_count=exceed_cnt,
        method_exceeds_max_draft_rate=float(exceed_cnt / n) if n > 0 else 0.0,
        delta_vs_strong=d_st,
        ci_95_vs_strong=(lo_st, hi_st),
        p_vs_strong=p_st,
        w_to_r_vs_strong=w2r_st,
        r_to_w_vs_strong=r2w_st,
        delta_vs_two_draft_oracle=float(np.mean(m) - np.mean(oracle)),
        best_router_mean=br_mean,
        delta_vs_best_router=d_br,
        ci_95_vs_best_router=ci_br,
        p_vs_best_router=p_br,
    )


def compute_budget_limited_oracle_closed(
    belief: ClosedSetBelief,
    gold_indices: frozenset[int],
    budget: int,
) -> float:
    """Exact T-step budget-limited noiseless oracle EM utility for Closed-Set tasks.

    Returns the highest EM achievable by revealing the exact ground-truth binary indicator
    y_v in {0, 1} for up to `budget` atoms v in V(x) and decoding with exact MAP.
    """
    if budget <= 0 or belief.num_atoms == 0:
        a0, _ = decode_closed_set_map(belief)
        return 1.0 if a0 == gold_indices else 0.0

    a0, _ = decode_closed_set_map(belief)
    if a0 == gold_indices:
        return 1.0

    # If gold is not even in legal_sets, no atomic conditioning can select it
    if gold_indices not in belief.legal_sets:
        return 0.0

    # Revealing T atoms eliminates all sets disagreeing with gold on those T atoms.
    # For EM == 1, we need a subset Q of size <= budget such that every competitor s with
    # b(s) >= b(gold) (or winning tie-break) differs from gold on at least one v in Q.
    g_idx = belief.legal_sets.index(gold_indices)
    g_prob = float(belief.probs[g_idx])
    competitors = [
        i
        for i, s in enumerate(belief.legal_sets)
        if i != g_idx and (float(belief.probs[i]) > g_prob - 1e-15)
    ]
    if not competitors:
        return 1.0

    m = belief.num_atoms
    eff_b = min(int(budget), m)
    # Precompute bitmask of competitors eliminated by probing atom v
    elim_masks = []
    for v in range(m):
        in_g = v in gold_indices
        mask = 0
        for bit, c_idx in enumerate(competitors):
            if (v in belief.legal_sets[c_idx]) != in_g:
                mask |= 1 << bit
        elim_masks.append(mask)
    full_mask = (1 << len(competitors)) - 1

    # Exact subset hitting-set check (m <= 10 for closed-set)
    for k in range(1, eff_b + 1):
        for comb in itertools.combinations(range(m), k):
            cov = 0
            for v in comb:
                cov |= elim_masks[v]
            if cov == full_mask:
                return 1.0
    return 0.0


def compute_budget_limited_oracle_open(
    belief: OpenSetBelief,
    gold_indices: frozenset[int],
    budget: int,
    k_min: int = 1,
    k_max: int | None = None,
    gold_extra_missed: int = 0,
) -> float:
    """Budget-limited noiseless oracle Set-F1 utility for Open-Set tasks (exact for small m, greedy-exact for large m).

    Reveals exact truth y_v in {0, 1} (setting marginal p_v -> 1-1e-12 or 1e-12) for at most
    `budget` atoms in V(x) and evaluates the resulting GFM-decoded set against true gold
    (accounting for `gold_extra_missed` gold atoms absent from candidate support V(x)).
    """
    def _eval_f1_idx(pred_idx: frozenset[int]) -> float:
        tp = len(pred_idx & gold_indices)
        denom = len(pred_idx) + len(gold_indices) + int(gold_extra_missed)
        if denom == 0:
            return 1.0
        return 2.0 * tp / denom

    a0, _ = decode_open_set_gfm(belief, k_min=k_min, k_max=k_max)
    best_u = _eval_f1_idx(a0)
    m = belief.num_atoms
    eff_b = min(max(0, int(budget)), m)
    if eff_b == 0:
        return best_u

    # Exact search when C(m, eff_b) <= 60, else fast greedy-exact sequential oracle
    import math
    if math.comb(m, eff_b) <= 60:
        for comb in itertools.combinations(range(m), eff_b):
            b_tmp = belief.copy()
            for v in comb:
                b_tmp.marginals[v] = 1.0 - 1e-12 if (v in gold_indices) else 1e-12
            af, _ = decode_open_set_gfm(b_tmp, k_min=k_min, k_max=k_max)
            u = _eval_f1_idx(af)
            if u > best_u:
                best_u = u
        return float(best_u)

    # Greedy sequential oracle selection (restricts each step to top-10 most miscalibrated atoms
    # when m > 12 for 5-10x faster runtime on large open-set pools while staying near-exact)
    cur_b = belief.copy()
    used: set[int] = set()
    for _ in range(eff_b):
        rem = [v for v in range(m) if v not in used]
        if not rem:
            break
        if len(rem) > 10:
            rem.sort(
                key=lambda v: -abs((1.0 if v in gold_indices else 0.0) - float(cur_b.marginals[v]))
            )
            cand_vs = rem[:10]
        else:
            cand_vs = rem
        best_v = -1
        best_step_u = best_u
        best_next_b = None
        for v in cand_vs:
            cand_b = cur_b.copy()
            cand_b.marginals[v] = 1.0 - 1e-12 if (v in gold_indices) else 1e-12
            af, _ = decode_open_set_gfm(cand_b, k_min=k_min, k_max=k_max)
            u = _eval_f1_idx(af)
            if u > best_step_u + 1e-12:
                best_step_u = u
                best_v = v
                best_next_b = cand_b
        if best_v < 0:
            best_v = max(
                cand_vs,
                key=lambda v: abs((1.0 if v in gold_indices else 0.0) - float(cur_b.marginals[v])),
            )
            cur_b.marginals[best_v] = 1.0 - 1e-12 if (best_v in gold_indices) else 1e-12
            used.add(best_v)
            af, _ = decode_open_set_gfm(cur_b, k_min=k_min, k_max=k_max)
            best_u = max(best_u, _eval_f1_idx(af))
        else:
            assert best_next_b is not None
            cur_b = best_next_b
            used.add(best_v)
            best_u = best_step_u
    return float(best_u)


@dataclass(frozen=True)
class HarmfulFlipBreakdown:
    """Error-type decomposition of harmful flips (R->W or utility drop) for clinical/safety auditing."""

    n_total: int
    n_harmful_flips: int
    harmful_flip_rate: float
    false_inclusion_only: int
    false_exclusion_only: int
    mixed_inclusion_and_exclusion: int
    wrong_cardinality_count: int
    incompatibility_violations: int
    mean_utility_loss_on_harm: float


def analyze_harmful_flips(
    base_preds: Sequence[set[str] | frozenset[str] | Sequence[str]],
    final_preds: Sequence[set[str] | frozenset[str] | Sequence[str]],
    golds: Sequence[set[str] | frozenset[str] | Sequence[str]],
    base_scores: Sequence[float],
    final_scores: Sequence[float],
    incompat_name_pairs: Sequence[tuple[str, str]] = (),
) -> HarmfulFlipBreakdown:
    """Classify every harmful flip (final_score < base_score) by concrete error mechanism."""
    n = len(base_scores)
    harm_cnt = 0
    fp_only = 0
    fn_only = 0
    mixed = 0
    card_err = 0
    incompat_viol = 0
    losses: list[float] = []

    incompat_norm = {(min(a, b), max(a, b)) for a, b in incompat_name_pairs}

    for bp, fp, g, bs, fs in zip(base_preds, final_preds, golds, base_scores, final_scores):
        s_fp = set(fp)
        if incompat_norm:
            for u, v in incompat_norm:
                if u in s_fp and v in s_fp:
                    incompat_viol += 1
                    break
        if float(fs) < float(bs) - 1e-12:
            harm_cnt += 1
            losses.append(float(bs) - float(fs))
            s_bp = set(bp)
            s_g = set(g)
            added = s_fp - s_bp
            removed = s_bp - s_fp
            bad_add = len(added - s_g) > 0
            bad_rem = len(removed & s_g) > 0
            if bad_add and bad_rem:
                mixed += 1
            elif bad_add:
                fp_only += 1
            elif bad_rem:
                fn_only += 1
            if len(s_fp) != len(s_g):
                card_err += 1

    return HarmfulFlipBreakdown(
        n_total=n,
        n_harmful_flips=harm_cnt,
        harmful_flip_rate=float(harm_cnt / n) if n > 0 else 0.0,
        false_inclusion_only=fp_only,
        false_exclusion_only=fn_only,
        mixed_inclusion_and_exclusion=mixed,
        wrong_cardinality_count=card_err,
        incompatibility_violations=incompat_viol,
        mean_utility_loss_on_harm=float(np.mean(losses)) if losses else 0.0,
    )


def compute_selective_abstention_curve(
    expected_utilities: Sequence[float],
    realized_scores: Sequence[float],
    coverage_targets: Sequence[float] = (1.0, 0.9, 0.8, 0.7, 0.5),
) -> list[dict[str, float]]:
    """Selective prediction / human-review deferral curve ranked by posterior expected utility E_b[U(a*, Y)]."""
    conf = np.asarray(expected_utilities, dtype=np.float64)
    sc = np.asarray(realized_scores, dtype=np.float64)
    n = len(sc)
    if n == 0:
        return []
    order = np.argsort(-conf, kind="mergesort")
    sc_s = sc[order]
    conf_s = conf[order]
    curve: list[dict[str, float]] = []
    for cov in coverage_targets:
        k = max(1, min(n, int(round(float(cov) * n))))
        curve.append(
            {
                "target_coverage": float(cov),
                "actual_coverage": float(k / n),
                "min_expected_utility_threshold": float(conf_s[k - 1]),
                "mean_expected_utility_accepted": float(np.mean(conf_s[:k])),
                "realized_utility_accepted": float(np.mean(sc_s[:k])),
                "selective_risk": float(1.0 - np.mean(sc_s[:k])),
            }
        )
    return curve
