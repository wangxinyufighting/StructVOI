# StructVOI v5 Algorithmic & Methodological Upgrades (Peer-Review Revision)

**Branch**: `feat/structvoi-v5-rebuttal-optimizations`  
**Base Commit**: `d541726` (`main`)

This document maps each technical and methodological weakness raised in peer review to the concrete algorithmic upgrade implemented on this branch, along with exact numerical verification (`tests/test_v5_optimizations.py`) and controlled validation benchmarks (`scripts/run_v5_rebuttal_benchmarks.py`).

---

## 1. Exact Risk-Adjusted Decoding & Multi-Step Anchored EVOI Consistency

### Reviewer Finding
Theorem 1's risk-adjusted EM EVOI assumed a penalty-aware switching rule after observing a probe, whereas Algorithm 1 / `StructVOIController` used $\lambda$ only for probe selection/stopping and returned ordinary MAP ($\lambda = 0$). Furthermore, at steps $t \ge 1$, EVOI did not stay anchored to the initial unverified decision $a_0$.

### Algorithmic Upgrade (`core/decoder.py`, `core/evoi.py`)
1. **Closed-Set EM (`decode_closed_set_risk_adjusted`, `exact_em_evoi`)**:
   - Anchored to initial unverified action $a_0$ across **all** sequential steps $t = 0, 1, \dots, T_{\max}$ under:
     $$U_{\text{EM},\lambda}(a, Y; a_0) = \mathbb{I}(a = Y) - \lambda \cdot \mathbb{I}(Y = a_0 \land a \neq a_0).$$
   - Exact Bayes-optimal decoder switches to $a_{\text{best}} = \arg\max_{a \neq a_0} b_T(a)$ **iff** $b_T(a_{\text{best}}) > (1 + \lambda)\,b_T(a_0)$.
   - Defining $\tilde{b}_t(a) = (1+\lambda)b_t(a_0)$ for $a = a_0$ else $b_t(a)$, the exact multi-step Hockey-Stick formula holds at **every** step $t \ge 0$ with $O(1)$ zero-EVOI pruning and matches brute-force risk-adjusted decoding to $< 10^{-12}$.
2. **Open-Set Set-F1 (`decode_open_set_gfm_risk_adjusted`, `exact_f1_evoi`, `exact_f1_evoi_batch`)**:
   - Uses exact **edit-proportional** risk-adjusted Set-F1 utility anchored to $a_0$:
     $$U_{\text{F1},\lambda}(a, Y; a_0) = F_1(a, Y) - \lambda\big(1 - F_1(a, a_0)\big) F_1(a_0, Y).$$
   - Because $1 - F_1(a, a_0) = 1 - \frac{2|a \cap a_0|}{|a| + |a_0|}$ is additive per atom in $a_0$ at fixed cardinality $k$, exact risk-adjusted decoding over all $2^m$ subsets stays $O(K_{\max} m)$ unconstrained (and works identically with exact Branch-and-Bound MWIS under incompatibility edges!).
   - In EVOI integration, conditional order invariance holds independently inside $a_0 \setminus \{v\}$ and $(\mathcal{V} \setminus a_0) \setminus \{v\}$, collapsing $2^m$ actions with zero approximation error ($< 10^{-12}$) to at most $2 K_{\max}(|a_0| + 1) + 1$ lines.
   - When `belief.incompat_edges` is non-empty, `exact_f1_evoi` now explicitly dispatches to `exact_constrained_f1_evoi` (exact Branch-and-Bound per quadrature bin) rather than silently ignoring constraints.

### Empirical Verification (Benchmark 1, $N = 1{,}500$)
- At $\lambda = 0.50$: exact risk-aware decoding reduces $R \to W$ flips from **71 $\to$ 56 (-21.1%)**, slightly increases EM (`50.60%` $\to$ `50.67%`), and gains `+0.57` pts in realized risk-adjusted utility.
- At $\lambda = 1.00$: legacy MAP disagrees on **7.3%** of queries; exact risk-aware decoding cuts $R \to W$ flips from **67 $\to$ 39 (-41.8%)** and improves realized risk-adjusted utility by **`+1.80` pts** (`0.4620` $\to$ `0.4800`).

---

## 2. Martingale-Aligned Continuous/Discrete LR & Sequential Cross-Probe Debiasing

### Reviewer Finding
1. Defining discrete bin LRs as normalized $w_1^{(b)}/w_0^{(b)}$ guarantees $\mathbb{E}_{P_0}[\ell_{\text{bin}}]=1$ by construction, but does not validate or align the continuous online LR $\hat{\ell}_{\text{cont}}$, nor specify bin representatives or reconcile the marginal calibration offset with the joint prior's actual marginals.
2. Pooled single-step calibration does not establish conditional independence or calibration on adaptively selected probes after step 1.

### Algorithmic Upgrade (`core/calibration.py`)
1. **Exact Prior-Offset Consistency (`use_exact_prior_offset=True`)**: For pre-calibrated `ClosedSetBelief` marginals, fixes $\eta_{\text{prior}}(p_v) \equiv \operatorname{logit}(p_v)$ ($a_0 = 0, a_1 = 1$), eliminating offset mismatch with `ClosedSetBelief.update(v, lr)`.
2. **Exact Continuous Martingale Alignment (`enforce_martingale_lr=True`)**: Solves the unique scalar shift $\delta^*$ via Brent root-finding (`_solve_martingale_shift`) such that $S_1(\delta^*) = S_0(\delta^*)$. This guarantees simultaneously:
   - Continuous online $\hat{\ell}_{\text{cont}}$ satisfies $\widehat{\mathbb{E}}_{P_0}^{\text{mod}}[\hat{\ell}_{\text{cont}}] \equiv 1$ to $< 10^{-10}$;
   - Every discrete quadrature bin ratio $w_1^{(b)}/w_0^{(b)}$ equals the exact $P_0$-weighted mean of $\hat{\ell}_{\text{cont}}$ inside bin $b$ (`quadrature_bin_max_rel_discrepancy < 1e-7`, zero $S_0/S_1$ distortion), with explicit `bin_edges` and `bin_rep_lr` stored in `VerifierDistribution`.
   - Also supports optional empirical-label Radon-Nikodym bins (`bin_estimation_mode="empirical_rn"`) and prior-confidence stratified channels (`n_prior_strata > 1`).
3. **Sequential Step Tempering & Cross-Probe Query-Bias Debiasing (`SequentialProbeCalibrator`)**:
   - Fits per-step $(\tau_t, \gamma_t, \delta_t^*)$ on K-fold OOF adaptive rollout trajectories from `calib_train`:
     $$\log\hat{\ell}_{\text{seq}}(v_t; t, \mathcal{H}_{t-1}) = \operatorname{clip}\!\big(\tau_t \log\hat{\ell}(v_t) - \gamma_t\,\bar{\ell}_{<t} + \delta_t^*,\; -12, +12\big),$$
     canceling shared additive query-level verifier bias across probes on the same question while building matched step-specific `VerifierDistribution`s $\mathcal{Q}_t$ for EVOI.
4. **Full Held-Out Calibration & Adaptive-Step Auditors**: `audit_calibration` (including prior-tertile stratification and actual-label Horvitz-Thompson $\widehat{\mathbb{E}}_{P_0}^{\text{emp}}[\hat{\ell}]$) and `audit_adaptive_steps` (broken down by Step 1, Step 2, Step 3+).

### Empirical Verification (Benchmark 2, Intra-Query Error Correlation $\rho_{\text{err}} = 0.65$, $N = 1{,}000$)
- Learned cross-probe debiasing weights $\gamma_t = [0.00, 0.54, 0.82, 0.78]$.
- Step-2 held-out NLL: **`0.3904` $\to$ `0.3401` (-12.9%)**; Step-3+ NLL: **`0.3313` $\to$ `0.2669` (-19.4%)**; All-step ECE: **`0.0374` $\to$ `0.0276` (-26.4%)**.
- Downstream Closed-Set EM jumped from **`60.60%` $\to$ `63.80%` (+3.20 pts)** at virtually identical atom count (`3.96` vs `3.98`).

---

## 3. Exact 2-Step Adaptive EM Lookahead & Finite-Horizon Dynamic Programming

### Reviewer Finding
Eq. (9)'s discounted sum $\sum_{j=1}^k \rho^{j-1} e_{(j)}$ is a heuristic built from initial 1-step scores; probe complementarity (superadditivity) or redundancy (subadditivity) can make it inaccurate. A small-state comparison against an optimal finite-horizon policy is needed.

### Algorithmic Upgrade (`core/multistep.py`, `core/evoi.py`)
1. `exact_em_pair_simultaneous_evoi`: Exact 4-bucket $(M^{11}, M^{10}, M^{01}, M^{00})$ 2-atom EM EVOI.
2. `exact_em_two_step_adaptive_values`: Exact 2-step adaptive Closed-Set EM lookahead ($G_2(v_1 \mid b) = \operatorname{EVOI}_1(v_1 \mid b) + \mathbb{E}_{z_1}[\max(0, \max_{v_2 \neq v_1} \operatorname{EVOI}_1(v_2 \mid b(\cdot \mid z_1)) - \eta c_{\text{suffix}})]$). Detects 2-atom complementarity even when every 1-step EVOI is identically 0, and accurately discounts redundant probes.
3. `exact_finite_horizon_em_dp` & `run_exact_dp_em_controller`: Exact backward-induction Bellman DP policy for small closed-set instances, integrated directly into `StructVOIController(lookahead_mode="exact_2step" | "exact_dp")`.

### Empirical Verification (Benchmark 3, $m = 4, T = 3, N = 500$)
- `Base EM`: `54.40%`
- `Eq. (9) Discounted 1-Step (rho=0.85)`: `65.40%` EM, net utility `0.6121`, CPU `0.10 ms`
- **`Exact 2-Step Adaptive Lookahead`**: **`68.00%` EM (+2.60 pts)**, **highest net utility `0.6168`**, CPU `0.78 ms`
- **`Exact Finite-Horizon DP (T=3)`**: **`67.80%` EM (+2.40 pts)**, net utility `0.6127`, CPU `2.48 ms`

---

## 4. Methodological, Latency, & Diagnostic Upgrades (`eval/blind_eval.py`, `llm/engine.py`, `baselines/methods.py`, `scripts/gpu5_evaluate.py`)

1. **True Input-Dependent 2-Draft Oracle & Paired Full-Strong Intervals** (`compute_two_draft_oracle_analysis`): Reports $\mathbb{E}[\max(U_{\text{weak}}, U_{\text{strong}})]$, exact count/fraction of `both_drafts_wrong_fixed` (genuine beyond-draft combinatorial synthesis), and cluster-paired bootstrap 95% CIs & permutation $p$-values directly against `Full-Strong-Solver` and best evaluated router.
2. **Complete End-to-End Realized Latency Accounting & Same-Sequence Cache Ablation**:
   - Tracks `mean_base_draft_ms` (`0.0` for `Full-Strong`), `mean_cpu_controller_ms`, `tokenization_ms`, `mean_latency_ms` (verifier GPU), and `mean_e2e_latency_ms`.
   - Adds `PrefixCachedAtomicVerifier.probe_atoms_uncached_same_sequence(...)` and `Abl-Uncached-SameProbes-{Bal,High}` running the **identical** probe sequence to isolate pure KV-Cache speedup cleanly (separating it from `Abl-Step1-NoMultiStepAmort`).
3. **Strong-Model Sampling Baseline** (`strong_model_sampling_baseline`): Adds `Strong-SC@3` and `Strong-CISC@3` when strong-model trajectories are available.
4. **Actual $T$-Step Budget-Limited Oracle & Controlled Within-Task Support Sweep**:
   - Replaces the previous `u_budget_oracle = u_support_oracle` placeholder in `gpu5_evaluate.py` with exact `compute_budget_limited_oracle_closed` / `compute_budget_limited_oracle_open`.
   - Benchmark 4 sweeps candidate coverage $\gamma \in [20\%, 100\%]$ within a **single fixed open-set task** ($N=500, T=3$), cleanly isolating `support_deficit` (`71.4%` $\to$ `0.0%`), `budget_deficit` (`0.9%` $\to$ `4.4%`), `verifier_gap`, and `achieved_gain` (`+3.74` $\to$ `+7.42` pts).
5. **Deployment Safety Audits & Case Export**: Adds `analyze_harmful_flips` (false inclusion, false exclusion, mixed swap, cardinality error, contraindication violation), `compute_selective_abstention_curve` (ranked by posterior $\mathbb{E}_{b_T}[U(a_T, Y)]$), and `--export-cases-jsonl` for full per-example verification.
