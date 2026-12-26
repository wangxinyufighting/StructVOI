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
| `data_tables/v5_latency_and_same_seq_cache.csv` | Decomposed E2E latency (`Base 10-Draft + CPU Ctrl + Verifier GPU`) & exact same-sequence cached vs. uncached KV-cache speedup (`2.65×–7.29×`) |
| `data_tables/v5_calibration_and_adaptive_steps.csv` | Held-out channel calibration (`Prior/Post NLL`, `ECE`, `Emp E_P0[LR]`, `Bin Rel Err ~ 1e-13`) and adaptive `Step 1 / 2 / 3+` audit |
| `data_tables/v5_decomposition_harmful_abstention.csv` | True $T$-step budget-oracle 3-way error decomposition, harmful-flip breakdown (`+Inc/-Exc/Mix`), & selective abstention curve (`100%/80%/50%`) |
| `data_tables/ptm_real_within_task_support_sweep.csv` | Controlled within-task support-coverage sweep on real `PTM-Single T2 (3B->4B)` (`25%/50%/75%/100%` retained gold support) |
| `data_tables/json/` | Full lossless JSON summaries (`v5_primary/`, `v5_abl_1step/`, `v5_abl_noseq/`, `ptm_real_support_sweep.json`, `v5_synthetic_stress_benchmarks.json`) |
| `data_tables/cases_gz/` | Gzipped per-example predictions & decomposed latencies for all 15 sealed-test tracks (addresses Reviewer Q3 directly) |
| `data_tables/manifests/protocol_freeze.json` | Updated SHA-256 protocol freeze manifest (`72b75af7fbb694df...`, 21 source files) |

---

## Reviewer Critique -> Paper Revision Checklist

Use this mapping directly when revising the paper:

1. **Risk-Adjusted Objective vs. Deployed Decoder (`Algorithm 1` & `Theorem 1`)**
   - **Code & Math Fixed:** `decode_closed_set_risk_adjusted`, `decode_open_set_gfm_risk_adjusted`, and multi-step `a_0`-anchored `exact_em_evoi` / `exact_f1_evoi` now align the EVOI objective and deployed decoder identically for all $\lambda \ge 0$ (verified against $2^m$ brute force to $<10^{-11}$).
   - **Paper Edit:** Update Algorithm 1's return step to output the penalty-aware Bayes action $a^*_\lambda(b_T; a_0)$ and include the `wo-RiskAwareDecode` column from `Table V5-1` (e.g., `PTM-Single T1` harmful flips drop `188 -> 162`).
   - **Open-Set Constrained Set-F1:** Explicitly distinguish cardinality-only exact $O(K_{\max})$ action-family reduction from incompatibility-constrained Branch-and-Bound (`exact_constrained_f1_evoi`, no polynomial worst-case claim).

2. **Verifier Channel Calibration, Continuous-vs-Discrete LR, & Adaptive Multi-Step Calibration (Reviewer Q1)**
   - **Code & Math Fixed:** `use_exact_prior_offset=True` removes double-offset bias on pre-calibrated `ClosedSetBelief`; Brent root-finding (`enforce_martingale_lr=True`) enforces exact continuous $\widehat{\mathbb{E}}_{P_0}[\hat{\ell}_{\text{cont}}] = 1$ and aligns bin representatives to `<2.3e-12` relative error.
   - **Real-Data Finding (`Table V5-4`):** Across all 15 tracks, `Post ECE = 0.7%–4.9%`, `Emp E_P0[LR] ≈ 0.84–1.12`, and Steps 2 & 3+ do NOT exhibit calibration collapse (`PTM-Single T2` Step-3+ `n=4546`, `ECE=0.011`). Our zero-leakage `DEV` sequential gate confirms that extra per-step tempering parameters are unnecessary on real Qwen3-4B probes (while synthetic stress test `v5_synthetic_stress_benchmarks.json` / `Table V5-7` shows `SequentialProbeCalibrator` cuts Step-3+ NLL from `0.331` to `0.267` and lifts EM from `60.6%` to `63.8%` when cross-probe noise is strongly correlated, $\rho=0.65$).

3. **Multi-Step Planning Beyond Eq. (9) Heuristic**
   - **Code & Data (`Table V5-1` & `Table V5-6`):** Vectorized `exact_2step` closed-set lookahead improves `StructVOI-Balanced` by **+1.6 to +6.1 pts** over Eq. (9) `1Step` across `TruthfulQA`, `MMLU-Pro`, and `MultiRC`; `Table V5-6` compares Eq. (9), exact 2-step, and exact finite-horizon DP on small-state complementarity & redundancy benchmarks.

4. **Router-Ceiling Claim -> Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired CIs vs. `Full-Strong` (Reviewer Q3)**
   - **Paper Edit (CRITICAL):** Remove any claim that $\max(\text{Weak}, \text{Strong})$ is a ceiling for input-dependent routers. Instead report `Table V5-2`:
     - True input-dependent 2-draft oracle $\mathbb{E}[\max(U_{\text{weak}}, U_{\text{strong}})]$;
     - Fraction of examples where **both** weak and strong drafts fail yet StructVOI synthesizes the exact correct set (`MultiRC 3B->4B`: **72/300 = 24.0%**, `CMB 3B->4B`: **76/475 = 16.0%**, `TruthfulQA 3B->4B`: **24/170 = 14.1%**);
     - Paired cluster-bootstrap 95% CIs & $p$-values directly against `Full-Strong` (`CMB 3B->4B`: `+5.25 [+1.39, +9.25], p=0.0106`) and `Best-Router` (`+3.62, p=0.0462`), plus `Strong-SC@3/10` and `Strong-CISC@3/10`.
   - **Reconciliation Check:** Explicitly state which cross-model tracks enter any summary count and align exact HighAcc margins (e.g., `5.4` vs `5.7` points) with the revised v5 table numbers.

5. **Realized E2E Latency & Same-Sequence KV-Cache Ablation**
   - **Paper Edit:** Replace the old probe-varying cache ablation with `Table V5-3` (`Uncached Same-Seq` holds the queried atom sequence identical, isolating **2.65×–7.29×** KV-cache speedup). Clearly report `E2E = Base 10-Draft + CPU Ctrl + Verifier GPU` and explicitly note single-query `serial_latency_ms` (`TruthfulQA`, `MMLU-Pro`) vs. batch-amortized `avg_latency_ms` (`CMB`, `MultiRC`, `PTM`).

6. **Scoping Claims ("Exact", "Zero Harm", "Zero Contamination") & Open-Set Support Sweep (Reviewer Q4)**
   - **Paper Edit:**
     - Scope *"exact"* to one-step/two-step Bayes EVOI under the stated conditional channel model;
     - Replace *"zero harm"* with *"nonnegative expected Bayes utility under a calibrated channel, paired with empirical harmful-flip reduction & error-type breakdown (`Table 5`)"*;
     - Replace *"zero contamination"* with *"zero split/retrieval leakage under cluster-level deduplication and KB auditing (pretraining exposure outside scope)"*;
     - Replace the cross-task phase-transition claim with `Table V5-5` (controlled within-task `PTM-Single T2` support sweep fixing task, solver, verifier, Set-F1, and $T=8$), showing exact support deficit (`88.9% -> 53.8%`), budget deficit (`0.0% -> 2.2%`), and verifier noise gap (`6.8% -> 26.2%`).
     - Narrow Table 5 *"ranks first"* to *"ranks first among the evaluated baselines"* and explicitly discuss `Full-Strong 18.63%` vs `StructVOI 17.95%` (`p=0.1848`) on `PTM-Single T2`.
     - Cite and properly contrast Waegeman et al. (exact GFM without independence), factorized GFM, multi-label utility confidence, atomic calibration studies, and SEVRA's verify-and-repair adaptation.
