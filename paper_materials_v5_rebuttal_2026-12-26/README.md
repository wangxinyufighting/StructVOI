# StructVOI v5 Paper Revision & Rebuttal Kit (2026-12-26)

This directory contains all verified v5 experimental results, camera-ready LaTeX tables, flat CSV datasets, lossless JSON summaries, and gzipped per-example traces from the 15 cached GPU server tracks (`sealed_vault/` blind evaluation) plus controlled synthetic stress tests, ready for direct paper revision.

## Directory Contents

| File / Folder | Description |
| :--- | :--- |
| `V5_SERVER_EVAL_REPORT.md` | Complete 6-table human-readable v4-vs-v5 evaluation & reviewer audit report |
| `V5_REBUTTAL_UPGRADES.md` | Technical summary of all v5 algorithmic upgrades & mathematical guarantees |
| `latex_tables_v5.tex` | Programmatically generated LaTeX tables (`Tables V5-1` through `V5-7`) ready to paste into the manuscript/appendix |
| `data_tables/v5_all_methods_15tracks.csv` | Every evaluated baseline & StructVOI variant across all 15 tracks (scores, CIs, Holm p-values, flips, tokens, verifier & E2E latencies) |
| `data_tables/v5_vs_v4_and_ablations.csv` | Head-to-head v4 vs. v5, `1Step` vs. `Exact-2Step`, and `wo-RiskAwareDecode` ablations |
| `data_tables/v5_two_draft_oracle_and_strong_paired.csv` | True input-dependent 2-draft oracle, both-drafts-wrong synthesis recovery, `Strong-SC@3/10`, `Strong-CISC@3/10`, and paired CIs vs. `Full-Strong` & `Best-Router` |
| `data_tables/v5_latency_and_same_seq_cache.csv` | Decomposed E2E latency (`Base 10-Draft + CPU Ctrl + Verifier GPU`) & same-sequence cached vs. uncached analytical KV-cache bound (`2.56×–7.39×`) |
| `data_tables/v5_calibration_and_adaptive_steps.csv` | Held-out channel calibration (`β_p`, `Prior→Post NLL`, `Prior→Post ECE`, `E_P0[LR]` across Low/Mid/High strata) and adaptive `Step 1 / 2 / 3+` audit |
| `data_tables/v5_decomposition_harmful_abstention.csv` | True $T$-step budget-oracle 3-way error decomposition, harmful-flip breakdown (`+Inc/-Exc/Mix`), & selective abstention curve (`100%/80%/50%`) |
| `data_tables/ptm_real_within_task_support_sweep.csv` | Controlled within-task support-coverage sweep on real `PTM-Single T2 (3B->4B)` (`25%/50%/75%/100%` retained gold support) |
| `data_tables/json/` | Full lossless JSON summaries (`v5_primary/`, `v5_abl_1step/`, `v5_abl_no_nc/`, `ptm_real_support_sweep.json`, `v5_synthetic_stress_benchmarks.json`) |
| `data_tables/cases_gz/` | Gzipped per-example predictions & decomposed latencies for all 15 sealed-test tracks (addresses Reviewer Q3 directly) |
| `data_tables/manifests/protocol_freeze.json` | Updated SHA-256 protocol freeze manifest (`72b75af7fbb694df...`, 21 source files) |

---

## Reviewer Critique -> Paper Revision Checklist

Use this mapping directly when revising the paper:

1. **Risk-Adjusted Objective vs. Deployed Decoder (`Algorithm 1` & `Theorem 1`)**
   - **Code & Math Fixed:** `decode_closed_set_risk_adjusted`, `decode_open_set_gfm_risk_adjusted`, and multi-step `a_0`-anchored `exact_em_evoi` / `exact_f1_evoi` now align the EVOI objective and deployed decoder identically for all $\lambda \ge 0$ (verified against $2^m$ brute force to $<10^{-11}$).
   - **Paper Edit:** Update Algorithm 1's return step to output the penalty-aware Bayes action $a^*_\lambda(b_T; a_0)$ and include the `wo-RiskAwareDecode` column from `Table V5-1` (e.g., `PTM-Single T1` harmful flips drop `188 -> 162`).
   - **Open-Set Constrained Set-F1:** Explicitly distinguish cardinality-only exact $O(K_{\max})$ action-family reduction from incompatibility-constrained Branch-and-Bound (`exact_constrained_f1_evoi`, no polynomial worst-case claim).

2. **Verifier Channel Calibration, Logistic Non-Collapsibility Fix (`β_p ≥ 1`), & Adaptive Multi-Step Calibration (Reviewer Q1)**
   - **Code & Math Fixed:** `use_exact_prior_offset=True` removes double-offset bias; `fit_noncollapsible_prior_slope=True` (`β_p ≥ 1.0`, preserving exact echo-chamber collapse when $w_z < 10^{-3}$) eliminates the Jensen's-inequality low/high-prior `E_P0[LR]` distortion (fixing `MultiRC 1.7B` from `1.39/0.96/0.41` to `1.06/1.03/0.93` and cutting `MultiRC` ECE by `60%–65%` to `0.016–0.017`, strictly below `prior_ece`); `n_prior_strata=3` models heteroscedastic verifier SNR across prior regimes.
   - **Real-Data Finding (`Table V5-4`):** Across 15 tracks, `post_ece <= prior_ece` holds on `10/15` tracks (all MultiRC, all MMLU-Pro, both PTM-Single, TQA 1.7B & T1), Steps 2 & 3+ stay well-calibrated (`MultiRC` Step-3+ `ECE = 0.015–0.017`, `PTM-Single` Step-3+ `ECE = 0.007–0.008`), and our zero-leakage `DEV` sequential gate confirms extra per-step tempering is unnecessary on real Qwen3-4B probes (while `Table V5-7` shows `SequentialProbeCalibrator` cuts Step-3+ NLL from `0.331` to `0.267` under correlated synthetic noise, $\rho=0.65$).

3. **Transparent Attribution: Stage-1 Prefill-Amortized Gating vs. Stage-2 Atom Selection & Multi-Step Planning**
   - **Honest Framing (`Table V5-1` & `Table V5-6`):** Explicitly expose `Diag-ME+VOIGate` (same Stage-1 gate & atom count) and `MaxEnt-HiB` right inside Table V5-1:
     - On `HighAcc` with matched atom counts, v5.1 beats or ties `MaxEnt-HiB` on **14/15 tracks** (13 wins, 1 tie, 1 loss; mean `+0.47 pt`, including `TQA 3B +1.15`, `MMLU 1.7B +0.88`, `PTM T1 +0.81`, `MultiRC 3B +0.74`).
     - On `Balanced`, `exact_2step` adds `+1.6` to `+6.9 pts` over Eq. (9) `1Step`; vs `Diag-ME+VOIGate`, v5.1 wins clearly on open-set `PTM-Single` (`+0.76` on T1, `+0.16` on T2) and `MultiRC` (`+0.50`) while converging on small-$m$ unconstrained `CMB`/`MMLU-Pro` (`+0.08 pt` mean across all 15 tracks). Credit the big latency-matched win over global `Max-Entropy-LatMatched` transparently to **Stage-1 Prefill-Amortized Query Gating + Non-Collapsible Calibration**, and credit **Stage-2 EVOI** where the decision boundary departs from $p=0.5$ or costs/constraints are heterogeneous (`OpenSetBelief.f_beta`, `atom_suffix_costs`, `exact_constrained_f1_evoi`).

4. **Router-Ceiling Claim -> Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired CIs vs. `Full-Strong` (Reviewer Q3)**
   - **Paper Edit (CRITICAL):** Remove any claim that $\max(\text{Weak}, \text{Strong})$ is a ceiling for input-dependent routers. Instead report `Table V5-2`:
     - True input-dependent 2-draft oracle $\mathbb{E}[\max(U_{\text{weak}}, U_{\text{strong}})]$;
     - Fraction of examples where **both** weak and strong drafts fail yet StructVOI synthesizes the exact correct set (`MultiRC 3B->4B`: **62/300 = 20.7%**, `CMB 3B->4B`: **69/475 = 14.5%**, `TruthfulQA 3B->4B`: **24/170 = 14.1%** — reaching `36.02%`, exceeding even the 2-draft oracle `34.87%`!);
     - Paired cluster-bootstrap 95% CIs & $p$-values directly against `Full-Strong` (`CMB 3B->4B`: `+5.12 [+1.37, +9.10], p=0.0096`; `MultiRC 1.7B->4B`: `+1.75`; `TQA 3B->4B`: `+4.21`) and `Best-Router` (`CMB 3B->4B`: `+3.50, p=0.0478`), plus `Strong-SC@3/10` and `Strong-CISC@3/10` — and explicitly disclose that on single-select `MMLU-Pro` (`-4.25` / `-5.62`) and open-set `PTM-Single` (`-0.91`), `Full-Strong` remains stronger.
   - **Iterative Evaluation Disclosure:** Disclose clearly that these 15 cached tracks were evaluated iteratively across v1–v5.1 while maintaining `calib_train`/`dev` model selection (`protocol_freeze.json` now records full UTC timestamps and version history).

5. **Realized E2E Latency & Same-Sequence KV-Cache Ablation**
   - **Paper Edit:** Report `Table V5-3` transparently: every exported case in `cases_gz/` now includes `base_draft_ms`, `cpu_ctrl_ms`, `verifier_ms`, and `e2e_ms` reconciling to `<= 0.001 ms`. Explicitly distinguish single-query `serial_latency_ms` (`TruthfulQA`, `MMLU-Pro`) from batch-amortized `avg_latency_ms` (`CMB`, `MultiRC`, `PTM`) and label `Uncached Same-Seq` (`2.56×–7.39×`) explicitly as the analytical prefill bound (`2*pf+sf`) pending a dedicated idle-GPU run of `probe_atoms_uncached_same_sequence`.

6. **Scoping Claims ("Exact", "Zero Harm", "Zero Contamination") & Open-Set Support Sweep (Reviewer Q4)**
   - **Paper Edit:**
     - Scope *"exact"* to one-step/two-step Bayes EVOI under the stated conditional channel model;
     - Replace *"zero harm"* with *"nonnegative expected Bayes utility under a calibrated channel, paired with empirical harmful-flip reduction & error-type breakdown (`Table 5`)"*;
     - Replace *"zero contamination"* with *"zero split/retrieval leakage under cluster-level deduplication and KB auditing (pretraining exposure outside scope)"*;
     - Replace the cross-task phase-transition claim with `Table V5-5` (controlled within-task `PTM-Single T2` support sweep fixing task, solver, verifier, Set-F1, and $T=8$), showing exact support deficit (`88.9% -> 53.8%`), budget deficit (`0.0% -> 2.2%`), and verifier noise gap (`6.8% -> 26.2%`).
     - Narrow Table 5 *"ranks first"* to *"ranks first among the evaluated baselines"* and explicitly discuss `Full-Strong 18.63%` vs `StructVOI 17.95%` (`p=0.1848`) on `PTM-Single T2`.
     - Cite and properly contrast Waegeman et al. (exact GFM without independence), factorized GFM, multi-label utility confidence, atomic calibration studies, and SEVRA's verify-and-repair adaptation.
