# 04. Experimental Setup, Clean-Room Datasets, Models, Prompts & 18 Baselines

---

## 1. Zero-Contamination Clean-Room Protocol

To eliminate every source of benchmark leakage, split contamination, or post-hoc threshold snooping, all experiments adhere to an auditable 5-stage clean-room pipeline (`protocol_freeze_sha256 = 6f13bfe8deafc9ea978f756d276d49a3f2b3db4ce433560c75d5dd845b39297e`):

1. **Fresh Official Upstream Ingestion & SHA-256 Fingerprinting**: Every raw benchmark file is fetched freshly and hashed into `manifests/raw_sha256.json` and `manifests/new_benchmarks_manifest.json` (hashes listed in Table 1.1).
2. **Near-Duplicate MinHash LSH Clustering (`J >= 0.70`)**: Questions are NFKC-normalized, stripped of punctuation/whitespace, shingled into char-3grams, and clustered via deterministic 64-permutation / 16-band Blake2b MinHash LSH + exact Jaccard verification (`jaccard_threshold = 0.70`). Any two items with $J \ge 0.70$ share a `cluster_id` and **never straddle** `calib_train`, `dev`, or `sealed_test` (`seed = 20261224`).
3. **Physical Sealed Vault Label Isolation**: `sealed_test_inputs.jsonl` physically strips the `"label"` field; ground-truth labels reside exclusively in `sealed_vault/<benchmark>_sealed_test_labels.jsonl` and are read **only once** at final scoring after all model parameters, calibrators (`calib_train`), and $\eta$ operating points (`dev`) are frozen.
4. **Anti-Tuning Disjoint `FRESH [800:1600]` Blind Slices**: Beyond the primary `sealed_test[0:800]` slice, we evaluate completely untouched `sealed_test[800:1600]` slices on both `CMB-Multi` (`sha=6bc9c781e79bb162`) and `MultiRC` (`sha=d5b3ad3483b345bc`) with `4B → 14B` models to prove zero hyperparameter overfitting.
5. **Track III Leakage-Audited External Knowledge Base (`J < 0.50`)**: For matched-evidence RAG (`BAAI/bge-m3`, top-$k=3$ cosine retrieval), candidate KBs are audited against *all* `dev` and `sealed_test` queries via MinHash LSH + exact char-3gram Jaccard, purging every exact match and every entry with $J \ge 0.50$:
   - `CMB-Multi` KB: `37,405` input $\to$ **`36,737` retained** (`67` exact + `601` near-duplicate purged; `35,833` strictly low-overlap $J < 0.30$).
   - `PTM-Single` KB: `50,566` input $\to$ **`50,287` retained** (`0` exact + `279` near-duplicate purged; `50,048` strictly low-overlap $J < 0.30$).
   - Identical retrieved evidence $E(x)$ is passed to StructVOI and **every** baseline.

### Table 1.1: Master Benchmark Specifications, Split Counts & SHA-256 Audit Trail

| Benchmark | Domain / Lang | Decision Space $\mathcal{A}(x)$ | Metric | Total (Clusters) | Split `cal / dev / test` (Eval Slice) | Raw SHA-256 (Prefix) |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- |
| **CMB-Multi** (Wang et al., NAACL'24) | TCM Clinical Multi-Choice (ZH) | Closed-Set Multi-Select ($m=5$, $|a| \ge 2$, $|\mathcal{A}|=26$) | Exact Match | 5,465 (5,129) | 1,366 / 1,366 / 2,733 (`400/300/800` + `FRESH 800`) | `6539cb96d81e0672...` |
| **MultiRC** (Khashabi et al., NAACL'18) | Reading Comprehension (EN) | Closed-Set Multi-Select ($m \in [3, 8]$, $|a| \ge 1$) | Exact Match | 4,069 (509) | 1,019 / 1,021 / 2,029 (`400/300/800` + `FRESH 800`) | SuperGLUE official |
| **TruthfulQA-MC2** (Lin et al., ACL'22) | Multi-True Factuality (EN) | Closed-Set Multi-Select ($m \in [3, 7]$, $|a| \ge 1$) | Exact Match | 474 (469) | 118 / 95 / 261 (`118/95/261` full) | `23f08e230ca4ed66...` |
| **MMLU-Pro** (Wang et al., NeurIPS'24) | 14-Subject Academic QA (EN) | Non-Product Single-Choice ($m=10$, $|a|=1$) | Exact Match | 2,400 (2,337) | 600 / 600 / 1,200 (`400/300/800`) | `0e24a191921c2f45...` |
| **PTM-Single** (Yao et al., TKDE'18) | TCM Herbal Prescription (ZH) | Open-Set Union ($m \approx 15\text{--}35$, $|a| \ge 1$) | Set-F1 | 4,000 (3,997) | 1,000 / 1,000 / 2,000 (`400/300/800`) | `601683370e04ea9a...` |
| **PTM-Multi** (Yao et al., TKDE'18) | Multi-Ref TCM Prescription (ZH) | Open-Set Multi-Ref ($\ge 2$ clinical refs per syndrome) | Mean-Ref F1 + Jaccard | 1,000 (1,000) | 100 / 100 / 800 (`100/100/800` full) | `601683370e04ea9a...` |
| **QAMPARI** (Amouyal et al., EACL'23) | Open-Domain Multi-Entity (EN) | Open-Set Alias-Cluster Union ($|a| \ge 1$) | Alias-Cluster Set-F1 | 2,000 (1,991) | 500 / 500 / 1,000 (`400/300/800`) | `2d15cb441017f0bd...` / `82bc76c6aa15139b...` |

*(Full 64-char SHA-256 hashes and cluster counts are bundled in `data_tables/raw_sha256.json`, `data_tables/cleanroom_splits_summary.json`, and `data_tables/new_benchmarks_manifest.json`.)*

---

## 2. Three-Track Experimental Design & Frozen Model Matrix

We organize all 26 tracks across three orthogonal verification regimes:
- **Track I (Same-Model Closed-Book, $E = \varnothing$)**: Weak solver = Verifier (`Qwen3-4B-Instruct-2507 → Qwen3-4B-Instruct-2507`). Tests whether structured atomic verification extracts genuine information beyond $K=10$ trajectories *without* a stronger model (where model routers cannot route to a stronger solver).
- **Track II & II++ (Cross-Scale & Cross-Family Weak-to-Strong Closed-Book, $E = \varnothing$)**:
  - *Light-to-Mid* (`RTX A6000 48GB, BF16`): `Qwen2.5-3B-Instruct → Qwen3-4B-Instruct-2507` and `Qwen3-1.7B → Qwen3-4B-Instruct-2507` across `CMB-Multi`, `MultiRC`, `TruthfulQA-MC2`, `MMLU-Pro`, `PTM-Single`.
  - *Mid-to-Large & Cross-Family* (`Colab A100-40GB BF16 / L4-24GB NF4-BF16 compute`): `Qwen3-4B → Qwen2.5-14B-Instruct` (same family, 3.5× scale), `Qwen3-4B → GLM-4-9B-Chat` (cross-family ZH on `CMB-Multi`), and `Qwen3-4B → Phi-4-14B` (cross-family EN on `MultiRC` & `MultiRC FRESH [800:1600]`).
- **Track III (Matched-Evidence RAG / KB)**: Identical `BAAI/bge-m3` top-3 leakage-audited evidence $E(x)$ passed to StructVOI and all baselines (`CMB-Multi T3 RAG`, `PTM-Single T3 Same-Support`, and `PTM-Single T3 +Archive Expansion`).

### Hardware & Inference Precision Summary

| Track Group | GPU Hardware | Precision | Attention / Serving | Latency Calibration |
| :--- | :--- | :--- | :--- | :--- |
| `TruthfulQA-MC2`, `MMLU-Pro` (6 tracks) | NVIDIA RTX A6000 (48 GB, GPU 5) | Native BF16 | SDPA + `DynamicCache` LCP KV-Cache | **Matched `bs=1` `serial_latency_ms`** for `Full-Strong`, `SEVRA`, `AutoMix-Lat`, `RouteLLM-Lat`, and `StructVOI` |
| `CMB-Multi` & `MultiRC` `1.7B/3B/4B` ChatML & RAG (7 tracks) | NVIDIA RTX A6000 (48 GB, GPU 5) | Native BF16 | SDPA + `DynamicCache` LCP KV-Cache | Probes measured at `bs=1`; legacy `strong_full` logged batched `bs=24..48` ms (hence Table 3 compares against unlimited 100%-Strong ceiling!) |
| `CMB / MultiRC / PTM` `4B → 9B/14B` & `FRESH` (9 tracks) | Colab L4 (24 GB) / A100 (40 GB) | 4B BF16; 9B/14B NF4-BF16 (L4) or BF16 (A100) | SDPA + `DynamicCache` LCP KV-Cache | All verifier probes measured at `bs=1`; `Full-Strong` & `SEVRA` benchmarked for accuracy ceiling + Pareto curves |
| `PTM-Single` T1/T2 & `QAMPARI` (4 tracks) | RTX A6000 / Colab A100 (40 GB) | Native BF16 | SDPA + `DynamicCache` | Open-set Poisson-Binomial exact BLAS EVOI |

---

## 3. Exact Prompt Templates & Hyperparameters

### 3.1 Hyperparameters (Identical Across Benchmarks — Zero Per-Test Tuning)
- **Base Trajectory Sampling**: 1 greedy pass + $K = 20$ stochastic trajectories (`temperature = 0.7`, `top_p = 0.9`, `max_new_tokens = 48` for closed-set / `96` for open-set; `enable_thinking = False`); default base budget $K_{\text{base}} = 10$ (full scaling curve `SC@1, 3, 5, 10, 20` evaluated from the exact same trajectories).
- **SEVRA Active Verification**: Greedy rewrite with `max_new_tokens = 384`, concise $\le 3$-sentence instruction (`parse_valid > 99%`, `trunc < 1%`).
- **StructVOI Calibration (`calib_train` only)**:
  - Closed-set joint prior: 5 scalars $(\gamma_{\text{set}}, \gamma_{\text{marg}}, \gamma_{\text{size}}, \gamma_{\text{bias}}, \gamma_{\text{conf}})$ via L-BFGS-B (`l2 = 0.005`, smooth $\epsilon = 0.05$, log-offset $0.02$).
  - Residual calibrator: `l2_reg = 0.01`, `n_bins = 20` tail-preserving Radon-Nikodym quantile grid, `enforce_nonneg_wz = True` ($w_{\text{inc}}, w_{\text{exc}} \ge 0$).
- **StructVOI Online Controller (`dev` only)**:
  - Subadditive batch discount $\rho = 0.85$; max verification steps $T_{\max} = 8$ (multi-select / open-set) and $T_{\max} = 10$ (10-option `MMLU-Pro`).
  - Three Pareto operating points calibrated strictly on `dev` break-even distribution $\{\eta^*(x)\}_{x \in \text{dev}}$:
    - `StructVOI-LowCost`: $\lambda = 0.25$, $\eta_{\text{low}} = Q_{0.75}(\eta^*_{\text{dev}})$;
    - `StructVOI-Balanced`: $\lambda = 0.15$, $\eta_{\text{bal}} = Q_{0.45}(\eta^*_{\text{dev}})$;
    - `StructVOI-HighAcc`: $(\eta_{\text{high}}, \lambda_{\text{high}})$ selected on `dev` from $\{(Q_{0.05}, 0.05), (Q_{0.15}, 0.10), (Q_{0.25}, 0.15)\}$ maximizing $\bar{U}_{\text{dev}} - 0.008 \cdot \text{trig\_rate}_{\text{dev}}$.

### 3.2 Prompt Templates Summary (`src/structvoi/llm/prompts.py` & `engine.py`)
- **Solver Prompt (Direct Zero-Truncation Structured Format)**: System prompt enforces single-line `FINAL: A, C` (multi-select), `FINAL: X` (`MMLU-Pro`), `FINAL: 药1, 药2, ...` (`PTM`), or `FINAL: Entity 1, Entity 2, ...` (`QAMPARI`) with zero essay overhead.
- **ChatML Shared-Prefix Atomic Polarity Probes (No Draft Anchoring!)**:
  - *Shared Prefix* (`prefilled ONCE`): `system` expert role + `user` containing optional retrieved evidence $E(x)$ + question + **ALL candidate options** (for closed-set/single-choice). Crucially, the weak solver's draft $a_0$ is **never shown** to the verifier, completely eliminating sycophancy bias.
  - *Affirmative Suffix (`inc`)*: e.g., `Should candidate "B. ..." be INCLUDED in the correct answer set? Reply ONLY Yes or No:` (ZH: `请判断选项「B. ...」是否应当【选入】正确答案？只回答“是”或“否”：`).
  - *Negative Suffix (`exc`)*: e.g., `Should candidate "B. ..." be EXCLUDED from the correct answer set? Reply ONLY Yes or No:` (ZH: `请判断选项「B. ...」是否应当从正确答案中【排除】？只回答“是”或“否”：`).
  - *Token Scoring*: Exact log-sum-exp over `(" Yes", "Yes")` vs. `(" No", "No")` (EN) and `("是",)` vs. `("否",)` (ZH), requiring **only 2 next-token logit evaluations per atom**.

---

## 4. Complete 18-Baseline Taxonomy (3 Layers) & 6 Internal Ablations

### Layer 1: Zero-Additional-Verification Aggregation & Test-Time Scaling
1. **`Greedy`**: Single deterministic pass ($T = 0$).
2. **`SC@K` ($K \in \{1, 3, 5, 10, 20\}$)** (Wang et al., ICLR 2023): Majority vote (closed-set) / Set-F1 MBR (open-set) over $K$ trajectories.
3. **`Adaptive-Consistency`** (Aggarwal et al., EMNLP 2023): Sequential Dirichlet early stopping ($k_{\min}=3$, $\tau=0.95$) over `SC@20`.
4. **`CISC`** (Taubenfeld et al., ACL 2025 Findings): Temperature-scaled log-probability confidence-weighted voting.
5. **`Self-Certainty`** (Kang et al., NeurIPS 2025): Sharpened ($z$-standardized, $\alpha=2.0$) certainty-weighted Best-of-N aggregation.
6. **`CW-Set-MBR`** (Eikema & Aziz, EACL 2021; Suzgun et al., ACL 2023): Confidence-weighted Minimum Bayes Risk decoding under Set-F1.
7. **`Calibrated-Base`**: Zero-verification output $a^*(b_0)$ of StructVOI's calibrated prior (ensuring all active methods start from the **exact same calibrated baseline**!).

### Layer 2: Atomic / Claim-Level Verification Baselines
8. **`CoVe-DraftVerify`** (Dhuliawala et al., ACL 2024 Findings): Factored independent verification of every atom inside the initial draft $a_0$ (naive independent Bayes).
9. **`SelfCheckGPT-Verify`** (Manakul et al., EMNLP 2023): Disagreement-ranked atomic verification matched to `StructVOI-Balanced`'s exact global GPU latency budget (naive independent Bayes).
10. **`Ext-Random-NaiveBayes`** & **`Ext-MaxEntropy-NaiveBayes`** (`Bal` & `HighB` latency-matched): Standard external atomic probing without StructVOI's orthogonalized residual calibration.
11. **`Direct-2Head-MLP`** (Learned Neural Gate Baseline): Two-head MLP (`hidden=32`) trained on `calib_train` query+atom features to directly regress $(\hat{E}[\text{gain}], \hat{E}[\text{harm}])$ and query atoms with positive risk-adjusted expected net value.

### Layer 3: Whole-Answer Selective Verification & Weak-to-Strong Routing (2024–2026)
12. **`AutoMix`** (Aggarwal et al., NeurIPS 2024): Self-verification confidence classifier (5-fold `GroupKFold` OOF) + POMDP optimal escalation threshold; evaluated both **unlimited** (`AutoMix`) and **strictly equal-latency** (`AutoMix-LatMatched` at `Bal` ms, `AutoMix-LatMatched-HighB` at `High` ms).
13. **`RouteLLM / FrugalGPT`** (Ong et al., ICLR 2025; Chen et al., TMLR 2024): 5-fold `GroupKFold` win-probability router predicting $P(U_{\text{strong}} > U_{\text{base}} \mid x)$; evaluated both **unlimited** and **strictly equal-latency** (`RouteLLM-LatMatched`, `RouteLLM-LatMatched-HighB`).
14. **`Derailer-Rerailer`** (Wan et al., ACL 2025 Findings): Instability-based derailment detector triggering strong rerailer above `calib_train`-calibrated threshold.
15. **`SEVRA-Always` & `SEVRA-Gated`** (Dip et al., arXiv:2606.19808, 2026): Whole-answer active verification rewrite + 5-fold `GroupKFold` OOF RecoverabilityGate.
16. **`Cheap-Check-Active` & `Cheap-Check-Strong`** (Kiyani et al., ICML 2026 Spotlight, arXiv:2602.17633): Optimal scalar two-threshold deferral policy $(\tau_{\text{low}}, \tau_{\text{high}})$ calibrated on `calib_train`.
17. **`Full-Strong-Solver`**: 100% escalation to the strong LLM (`Qwen3-4B`, `GLM-4-9B`, `Qwen2.5-14B`, or `Phi-4-14B`).

### 6 Strict Internal Ablations (Sharing StructVOI's Exact Calibration & Global Bayes Decoder)
- `Int-MaxEntropy (Lat)` / `Int-MaxEntropy-HighB`: Replaces EVOI selection with global latency-matched marginal entropy while keeping StructVOI's residual calibration + global Bayes decoding.
- `Abl-SymPolarity-5050-HighAcc`: Replaces learned asymmetric bilateral weights $(w_{\text{inc}}, w_{\text{exc}})$ with fixed 50/50 averaging.
- `Abl-wo-PolarityDebias-HighAcc`: Removes negative exclusion probe (affirmative-only unidirectional probing).
- `Abl-wo-ResidualCalib-Naive`: Removes Pillar 2 orthogonalized residual calibration (uses naive independent Gaussian LR).
- `Abl-wo-GlobalBayes-1Edit`: Restricts decoding to 1-edit local flips around $a_0$ instead of global Bayes MAP/GFM.
- `Abl-wo-KVCacheAmort-Step1`: Removes Pillar 3 multi-step KV-Cache amortization (`max_steps=1` only).

---

## 5. Statistical Evaluation Protocol (`src/structvoi/eval/blind_eval.py`)

Every comparison against `Calibrated-Base` on `sealed_test` reports:
- **Cluster-Paired Bootstrap 95% CI**: `5,000` resamples at the MinHash `cluster_id` level (accounting for within-passage correlation on `MultiRC` and near-duplicate clusters across all datasets).
- **Cluster-Aware Two-Sided Paired Sign-Flip Permutation Test** (`p_raw`, `5,000` resamples, `seed = 20261224`), plus **Holm-Bonferroni** family-wise error rate adjusted $p$-values (`p_holm`) across all methods in each track.
- **Exact Flip Accounting**: Wrong-to-Right ($W \to R$), Right-to-Wrong ($R \to W$), Net Flips, Trigger Rate (%), Mean Atoms Queried, Prefill/Suffix/Decode Tokens, and Wall-Clock GPU Latency (ms).
- **Multi-Reference Anti-Union-Cheating Audit (`PTM-Multi`)**: Reports Mean-Ref Set-F1 alongside Best-Ref Set-F1, **Mean-Ref Jaccard**, and Mean Predicted Set Size so union-merging inflation is impossible to hide.
