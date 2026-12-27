# StructVOI v5.1 Paper Revision & Rebuttal Kit (2026-12-26)

This directory contains all verified v5.1 experimental results, camera-ready LaTeX tables, flat CSV datasets, lossless JSON summaries, and gzipped per-example traces from the 15 cached GPU server tracks (`sealed_vault/` evaluation) plus controlled synthetic stress tests. Every summary number in this README is computed **programmatically** from the JSON/CSV artifacts (zero manual transcription).

## Directory Contents

| File / Folder | Description |
| :--- | :--- |
| `V5_SERVER_EVAL_REPORT.md` | Complete 9-table human-readable v4-vs-v5.1 evaluation, 2×2 decoupled Upgrade-A ablation, paired audits, and DEV partial-verification diagnostics |
| `V5_REBUTTAL_UPGRADES.md` | Technical summary of all v5/v5.1 algorithmic upgrades & mathematical guarantees |
| `latex_tables_v5.tex` | Programmatically generated LaTeX tables (`Tables V5-1` through `V5-9`) ready to paste into the manuscript/appendix |
| `data_tables/v5_all_methods_15tracks.csv` | Every evaluated baseline & StructVOI variant across all 15 tracks (scores, CIs, Holm p-values, flips, tokens, verifier & E2E latencies) |
| `data_tables/v5_vs_v4_and_ablations.csv` | Head-to-head v4 vs. v5.1, `1Step` vs. `Exact-2Step`, `Diag-ME+VOIGate`, `MaxEnt-HiB`, and `wo-RiskAwareDecode` ablations |
| `data_tables/v5_upgrade_a_2x2_decoupled_ablation.csv` | Complete 2×2 decoupled Upgrade-A factorial (`no_nc`, `β_p-only`, `3-strata-only`, `v5.1 full`) across all 15 tracks |
| `data_tables/v5_paired_statistical_audits.csv` | Paired cluster-bootstrap 95% CIs & permutation $p$-values (5,000 resamples) for risk-matched `Diag-ME`, `Diag-Random`, `ME-Lat`, `2-Draft Oracle`, & `1step→2step` DiD |
| `data_tables/v5_dev_partial_verification_diagnostic.csv` | DEV-only `0 < k_i < m` partial-verification breakdown, EVOI-vs-MaxEnt atom-set Jaccard overlap, & Same-$k_i$ Subset Oracle |
| `data_tables/v5_two_draft_oracle_and_strong_paired.csv` | True input-dependent 2-draft oracle, beyond-both-drafts synthesis, `Strong-SC@3/10`, `Strong-CISC@3/10`, and paired CIs vs. `Full-Strong` & `Best-Router` |
| `data_tables/v5_latency_and_same_seq_cache.csv` | Decomposed E2E latency (`Base 10-Draft + CPU Ctrl + Verifier GPU`) & same-sequence cached vs. uncached analytical KV-cache bound (`2.56×–7.39×`) |
| `data_tables/v5_calibration_and_adaptive_steps.csv` | Held-out channel calibration (`β_p`, `Prior→Post NLL`, `Prior→Post ECE`, `E_P0[LR]` across Low/Mid/High strata) and adaptive `Step 1 / 2 / 3+` audit |
| `data_tables/v5_decomposition_harmful_abstention.csv` | True $T$-step budget-oracle 3-way error decomposition, harmful-flip breakdown (`+Inc/-Exc/Mix`), & selective abstention curve (`100%/80%/50%`) |
| `data_tables/ptm_real_within_task_support_sweep.csv` | Controlled within-task support-coverage sweep on real `PTM-Single T2 (3B->4B)` (`25%/50%/75%/100%` retained gold support) |
| `data_tables/json/` | Full lossless JSON summaries (`v5_primary/`, `v5_abl_1step/`, `v5_abl_no_nc/`, `v5_abl_beta_only/`, `v5_abl_strata_only/`, `v5_debt_paired_audits.json`, `ptm_real_support_sweep.json`, `v5_synthetic_stress_benchmarks.json`) |
| `data_tables/cases_gz/` | Gzipped per-example predictions & fully decomposed latencies (`e2e == base + cpu + verifier`, `max_err <= 0.001 ms`) for all 15 tracks |
| `data_tables/manifests/protocol_freeze.json` | SHA-256 freeze manifest covering `src/**/*.py` (`99359ca33bf38f23...`, 21 files) and `scripts/gpu5_evaluate.py` (`751540d3b4d835ab...`) with UTC timestamp & history |

---

## Machine-Verified Audit Summary & Paper Revision Checklist

1. **Honest Attribution of Gains: Cross-Query Prefill-Amortized Allocation vs. Within-Query Atom Ordering (CRITICAL)**
   Across all 15 tracks (`Table V5-9` & `v5_dev_partial_verification_diagnostic.csv`), decomposing StructVOI's empirical margin against Max-Entropy yields a clean structural picture:
   - **Within-query atom order only (`Balanced` & `HighAcc` vs. per-query `Diag-ME` with IDENTICAL gate, atom count $k_i$, and risk-aware decoder $\lambda$):**
     - `Balanced − Diag-ME(MAP)`: mean **`+0.002 pt`** (`7/1/7` W/T/L; controller adds `11.9 ms` CPU / `+11.6 ms` E2E).
     - `Balanced − Diag-ME(Risk-Matched)`: mean **`+0.036 pt`** (`4/10/1`, `1/0` $p<0.05$).
     - `HighAcc − Diag-ME(Risk-Matched)`: mean **`+0.060 pt`** (`4/10/1`, `1/0` $p<0.05$).
     - **Why Closed-Set EM = 0.00 pt while Open-Set Set-F1 is Strictly Positive (DEV Partial-Verification Diagnostic):** On closed-set EM tasks (`m=4–10`), `StructVOI` and `Diag-ME(Risk)` select `91%–100%` identical atom sets on partial queries (or probe all `k=m` atoms on `62%–98%` of `MultiRC`/`TQA` queries), yielding exact `0.00 pt` difference on 10/13 closed-set tracks — while BOTH strongly beat risk-matched `Diag-Random` (`HighAcc − Diag-Rand(Risk)`: mean **`+0.69 pt`**, `11/2/2`, `5` tracks $p<0.05$, up to **`+4.08 pt, p=0.0004`** on `CMB 3B→4B`). In contrast, on large-$m$ open-set Set-F1 (`PTM-Single`, $m \approx 22$, `0%` full-pool probing), the GFM decision boundary differs sharply from $p=0.5$ (`40%–53%` atom-set Jaccard overlap), and Set-F1 EVOI beats risk-matched Max-Entropy by **`+0.56 pt (p=0.0004)`** on `PTM T1` and **`+0.21 pt (p=0.2529)`** on `PTM T2`!
   - **Cross-query budget allocation (`Balanced − Max-Entropy-Atom`, matched dataset total atoms):** mean **`+0.68 pt`** (`11/0/4`).
   - **Latency-aware prefill amortization (`Balanced − Max-Entropy-LatMatched`, matched total verifier latency):** mean **`+1.39 pt`** (`12/0/3`, **`5/15`** tracks $p<0.05$, up to **`+7.50 pt, p=0.0002`** on `MultiRC 3B→4B`).
   - **Dataset-level HighAcc controls (`HighAcc − MaxEnt-Atom-HighB` / `HighAcc − MaxEnt-LatMatched-HighB`):** mean **`+0.43 pt`** (`13/1/1`) / **`+0.54 pt`** (`13/1/1`).
   - **1-Step Eq. (9) vs. Exact 2-Step Lookahead (`13` closed-set tracks):** `StructVOI-Balanced` gains **`+1.99 pt`** (range `-0.75` to `+6.90 pt`), **while `Diag-MaxEnt-w-VOIGate` with the same extra `+1.51` atoms/query gains `+2.01 pt` — paired Difference-in-Differences = `-0.019 pt` (`3/5/5`, `0/13` $p<0.05$)**. Therefore, the real-data `1step -> 2step` jump is a **budget-expansion operating-point effect**, not lookahead ordering; true lookahead value is isolated only on synthetic `Table V5-6`.

2. **Verifier Channel Calibration & Complete 2×2 Decoupled Upgrade-A Ablation (`Table V5-8`, Reviewer Q1)**
   - **Fixed:** `fit_noncollapsible_prior_slope=True` (`β_p ≥ 1.0`, preserving exact echo-chamber collapse when $w_z < 10^{-3}$) + `n_prior_strata=3` eliminates the Jensen's-inequality low/high-prior `E_P0[LR]` tilt: on `MultiRC 3B→4B` and `1.7B→4B`, ECE drops from `0.040 → 0.016` (`-61%` vs. `no_nc`, `-38%` vs. prior `0.025`) and `0.049 → 0.017` (`-65%` vs. `no_nc`, `-44%` vs. prior `0.031`), with stratified `E_P0[LR]` restored to `1.06/1.03/0.93`.
   - **Decoupled 2×2 Ablation (`Table V5-8`, 15 tracks):**
     - `β_p-only` (`1,0` vs `0,0`): **`100%`** of ECE reduction (`0.0277 → 0.0204`), **`-73`** harmful flips (`759→686`), `+0.08` Bal / `+0.05` HighAcc.
     - `3-strata-only` (`0,1` vs `0,0`): `0` ECE change, **`-23`** harmful flips (`759→736`), `+0.11` Bal / `+0.12` HighAcc.
     - `v5.1 full` (`1,1` vs `0,0`): ECE `0.0277 → 0.0204`, **`-90`** harmful flips (`759→669`), `+0.05` Bal / **`+0.24`** HighAcc (synergistic!).
   - **Remaining Calibration Gaps Disclosed:** `post_ece > prior_ece` still occurs on **5/15** tracks (TruthfulQA-MC2 3B->4B, CMB-Multi 3B->4B, CMB-Multi 1.7B->4B, CMB-Multi 4B->4B (T1), CMB-Multi 4B+RAG (T3)). Sequential cross-probe debiasing (`SequentialProbeCalibrator`) is `OFF` on 15/15 real tracks (rejected on `DEV` on 12/12 large tracks; skipped for `n_calib=118<200` on 3 `TruthfulQA` tracks) and is supported empirically only on the correlated synthetic stress test (`Table V5-7`, $\rho=0.65$).

3. **Risk-Adjusted Anchored Decoding (`Algorithm 1` & `Theorem 1`)**
   - EVOI and the deployed decoder now match identically for all $\lambda \ge 0$ (`<1e-11` vs. $2^m$ brute force).
   - Across 15 tracks (`HighAcc` vs. `Abl-wo-RiskAwareDecode-HighAcc`), risk-aware decoding removes **`87` harmful flips** (`756 → 669`; e.g. `PTM-Single T1`: `201 → 165` vs. `wo-RiskDec`, and `188 → 165` vs. v4) with mean score delta **`+0.06 pt`** (reducing both harmful and some beneficial flips via conservatism).

4. **Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired Comparisons vs. `Full-Strong` (Reviewer Q3)**
   - **Replace router-ceiling claims** with the true input-dependent 2-draft oracle $\mathbb{E}[\max(U_w, U_s)]$ (`Table V5-2`).
   - **Paired vs. `Full-Strong` across 9 cross-scale tracks:** under Bonferroni ($\alpha = 0.0056$), **`0/9` positive** survive (`CMB 3B→4B` is `+5.12 pt, p=0.0096`, nominal $p<0.01$ only) and **`1/9` negative** survive (`MMLU-Pro 1.7B→4B` `-5.62 pt, p=0.0002`). On `PTM-Single T2`, `StructVOI-HighAcc` is `17.72%` vs. `Full-Strong` `18.63%` (`p=0.0824`) and `Strong-CISC@10` `19.38%`.
   - **TQA 3B vs. 2-Draft Oracle:** `36.02%` vs. `34.87%` is a 3/261-example margin (`+1.15 pt`, cluster-bootstrap 95% CI `[-3.83, +6.46]`, `p=0.7744`, not statistically significant); 7/9 tracks remain below the 2-draft oracle.
   - **Known Pending Experimental Debts:** (a) the 6 strongest cross-model tracks (`4B→14B/GLM-9B/Phi-4`) from v3 have not been re-run on v5.1; (b) on `MMLU-Pro T1`, DEV selected `eta_high=0.00001` (`100.0%` trigger, `5.94` atoms, `+0.00 pt` gain).

5. **Realized E2E Latency Accounting & Analytical KV-Cache Bound**
   - Every exported per-example case in `cases_gz/` now logs `base_draft_ms`, `cpu_ctrl_ms`, `verifier_ms`, and `e2e_ms` reconciling to `<= 0.001 ms`.
   - **Important Latency Caveats Disclosed:** (a) `Uncached Same-Seq` (`2.56×–7.39×`) is an **analytical prefill bound (`2 * pf_ms + sf_ms`)** because cached `probes.jsonl` logs do not contain measured `uncached_ms`; (b) `base_draft_ms` and `Full-Strong` on `CMB/MultiRC/PTM` are track-constant batch-amortized means (`4.9–8.5 ms`) mixed with serial single-query probe latencies (`prefill_ms`, `suffix_ms`), so E2E latency comparisons across methods on those tracks require a fresh serial single-query GPU timing run. A ready-to-run, GPU-idle-guarded benchmark script (`scripts/benchmark_real_gpu_latency.py`) invoking `probe_atoms_uncached_same_sequence` and `batch_size=1` serial generation is included for execution once a dedicated GPU is idle.

6. **Scoping & Open-Set Support Sweep (Reviewer Q4)**
   - Narrow *"exact"* (conditional one-step/two-step Bayes EVOI under the modeled channel), *"zero harm"* (nonnegative expected Bayes utility under calibration + empirical flip breakdown), *"zero contamination"* (zero split/retrieval leakage; pretraining exposure outside scope), and disclose iterative v1–v5.1 evaluation on the cached test splits.
   - On real `PTM-Single T2` within-task support sweep (`Table V5-5`, fixed solver/verifier/F1/$T=8$), retention `25% → 50% → 75% → 100%` yields flat realized gains (`+0.28 / +0.41 / +0.55 / +0.32` F1) because both support deficit (`53.8%`) and weak-verifier noise gap (`26.3%`) jointly cap open-set gains.
