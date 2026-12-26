# 03. Code Architecture, Systems Optimizations & Reproducibility Guide

---

## 1. Repository Structure & Equation-to-Code Traceability

Root repository: `structvoi_cleanroom/` (clean-room standalone package, zero dependency on any legacy workspace).

### 1.1 Core Package (`src/structvoi/`)

| Paper Concept / Theorem / Component | File Path | Exact Class / Function |
| :--- | :--- | :--- |
| Closed-Set Joint Belief & Monotone `sigmoid(cz)` Multimodal Prior | `src/structvoi/core/belief.py` | `ClosedSetBelief`, `ClosedSetBelief.from_trajectories()`, `ClosedSetBelief.update()` |
| Open-Set Poisson-Binomial Belief & Vectorized BLAS GFM Weights | `src/structvoi/core/belief.py` | `OpenSetBelief`, `_poisson_binomial_remove_one_batch()`, `batch_conditional_gfm_weight_matrices()` |
| Bidirectional Polarity Debiasing (Proposition) | `src/structvoi/core/calibration.py` | `bidirectional_polarity_score()` |
| Orthogonalized Asymmetric Bilateral Residual Calibration & Radon-Nikodym Quadrature | `src/structvoi/core/calibration.py` | `ConditionalResidualCalibrator`, `VerifierDistribution`, `_build_empirical_dist()` |
| Theorem 1.2 (Exact Hockey-Stick $E_\gamma$ EM EVOI) | `src/structvoi/core/evoi.py` | `hockey_stick_divergence()`, `exact_em_evoi()` |
| Theorem 2.3 ($O(1)$ Zero-EVOI Pruning Certificate) | `src/structvoi/core/evoi.py` | `can_prune_em_zero_evoi()` |
| Theorem 1.3 (Exact Polynomial $2K_{\max}$ Open-Set Set-F1 EVOI) | `src/structvoi/core/evoi.py` | `exact_f1_evoi()`, `exact_f1_evoi_batch()` |
| Pillar 3: KV-Cache Two-Stage Amortized Controller (Algorithm 2) | `src/structvoi/core/evoi.py` | `StructVOIController`, `stage1_amortized_net_value()`, `run()` |
| Exact Structured Decoders (MAP, GFM, Branch-and-Bound Contraindications) | `src/structvoi/core/decoder.py` | `decode_closed_set_map()`, `decode_open_set_gfm()`, `_max_weight_independent_set_exact()` |
| All 15 External Baselines + Direct-2Head-MLP Ablation | `src/structvoi/baselines/methods.py` | `sc_majority_vote`, `adaptive_consistency_vote`, `cisc_confidence_weighted_vote`, `self_certainty_vote`, `cw_set_mbr`, `cove_draft_verifier`, `AutoMixRouter`, `RouteLLMRouter`, `DerailerRerailerGate`, `SEVRARecoverabilityGate`, `CheapCheckDualThreshold`, `DirectTwoHeadGate` |
| Bit-Exact LCP ChatML KV-Cache Atomic Verifier | `src/structvoi/llm/engine.py` | `PrefixCachedAtomicVerifier`, `build_chat_atomic_polarity_prompts()`, `probe_atoms_with_shared_prefix()` |
| Prefill-Once + Dynamic-Compaction HF Sampler & `bs=1` Latency Calibration | `src/structvoi/llm/hf_sampler.py` | `fast_generate_batch()`, `run_hf_sampling()`, `run_hf_active_verify()` |
| Zero-Truncation Prompt Templates & Deterministic Parsers | `src/structvoi/llm/prompts.py` | `format_solver_messages()`, `format_sevra_active_verify_messages()`, `parse_generated_set()` |
| Clean-Room MinHash LSH Clustering, GroupSplit, Sealed Vault & KB Audit | `src/structvoi/data/splits.py` | `cluster_near_duplicates()`, `build_clean_room_splits()`, `audit_kb_leakage()` |
| Blind Evaluator: Set-EM, Set-F1, Alias-F1, Multi-Ref Jaccard, Thm 3.2, Stats | `src/structvoi/eval/blind_eval.py` | `compute_three_way_decomposition()`, `cluster_paired_bootstrap_ci()`, `paired_sign_flip_pvalue()`, `exact_mcnemar_pvalue()`, `holm_bonferroni()` |

### 1.2 Experiment & Paper Generation Scripts (`scripts/`)

| Script | Role |
| :--- | :--- |
| `scripts/server_fetch_and_split.py` | Ingests official `CMB-Multi`, `MultiRC`, `PTM-Single`, `PTM-Multi`, `QAMPARI`; records `raw_sha256.json`, runs MinHash LSH clustering, creates `sealed_vault/` |
| `scripts/prepare_new_benchmarks.py` | Ingests & seals `MMLU-Pro` (2,400 stratified across 14 categories) and `TruthfulQA-MC2` (474 multi-true questions); records `new_benchmarks_manifest.json` |
| `scripts/gpu5_retrieve.py` | Clean-room `BAAI/bge-m3` cosine retrieval over leakage-audited Track III KBs (`J < 0.50`) |
| `scripts/gpu5_sample_and_active.py` | Generates 1 greedy + $K=20$ base trajectories, `Full-Strong` greedy runs, and `SEVRA` active rewrites with exact `bs=1` latency calibration |
| `scripts/gpu5_probe.py` | Runs `PrefixCachedAtomicVerifier` (ChatML full-options LCP KV-Cache) across all candidate atoms |
| `scripts/gpu5_evaluate.py` | Complete clean-room blind evaluator: `calib_train` fitting $\to$ `dev` $\eta$ calibration $\to$ blind `sealed_test` inference $\to$ read-only `sealed_vault/` scoring across all 35+ methods/ablations |
| `scripts/run_gpu5_v4_suite.py` | End-to-end master runner (strict `CUDA_DEVICE_ORDER=PCI_BUS_ID`, KV-Cache equivalence smoke test, fail-fast parse sanity assertions) |
| `scripts/generate_paper_report.py` | Regenerates `docs/CLEANROOM_RESULTS.md` (5 tables) and `docs/pareto_scaling_table.csv` (757 rows) |
| `scripts/generate_paper_figures.py` | Regenerates all 4 camera-ready 300-DPI PNG figures in `docs/figures/` |

---

## 2. Key Systems & Engineering Optimizations (Appendix B Highlights)

1. **Unconditionally Stable Vectorized BLAS Open-Set EVOI (~15–25× Speedup)**:
   Naive $O(m^3 K_{\max})$ Poisson-Binomial re-convolution per atom is slow for open-set prescriptions ($m \approx 20\text{--}35$). We implement exact $O(m)$ Bernoulli removal using the **contractive forward recurrence** for $p_i \le 0.5$ ($\frac{p_i}{1-p_i} \le 1$) and **contractive backward recurrence** for $p_i > 0.5$ ($\frac{1-p_i}{p_i} < 1$), guaranteeing $<10^{-14}$ numerical error across all $p_i \in [0, 1]$, batched across all $(v, u)$ pairs into two BLAS GEMMs (`batch_conditional_gfm_weight_matrices`).
2. **Bit-Exact Token-Level LCP ChatML Prefix Caching**:
   BPE tokenizers can merge boundary characters differently when concatenating `encode(prefix) + encode(suffix)` vs. `encode(prefix + suffix)`. `PrefixCachedAtomicVerifier` encodes all $2m$ full ChatML prompts first, extracts their exact token-level Longest Common Prefix (LCP), prefills `prefix_ids` once into `DynamicCache`, and expands the cache (`_expand_dynamic_cache`) across suffix mini-batches (`suffix_batch_size=12..16`) with explicit `position_ids` and `cache_position`—compatible across both `transformers 4.x` (`key_cache/value_cache`) and `transformers 5.x` (`layers[i].keys/values`). Verified by automated uncached-forward logit-equivalence smoke test (`max_z_diff < 0.25`, typical `< 0.05` in BF16).
3. **Prefill-Once + Active-Batch Compaction Multi-Trajectory Sampling (~5.5× Speedup)**:
   `fast_generate_batch()` prefills each prompt once, calls `DynamicCache.batch_repeat_interleave(K)`, tracks exact pre-temperature token log-probabilities in-place (zero `output_scores` VRAM overhead), and dynamically compacts finished sequences via `DynamicCache.batch_select_indices(alive)` so short outputs (`FINAL: A, C`) terminate immediately without wasting decode compute.
4. **Apples-to-Apples `bs=1` Latency Calibration**:
   Offline dataset generation uses batched decoding (`bs=24..48`) for throughput, whereas online serving & `PrefixCachedAtomicVerifier` execute per query (`bs=1`). `hf_sampler.py` explicitly calibrates exact single-query (`bs=1`) wall-clock latency (`serial_latency_ms`) across 12 length-stratified prompts for both `Full-Strong-Solver` and `SEVRA`, preventing batch-amortization bias in `AutoMix-LatMatched` and `RouteLLM-LatMatched`.
5. **Bug Fixes & Verification Hardening Completed Before Final Sealed Runs**:
   - Fixed `ClosedSetBelief` low-confidence majority sign inversion by bounding confidence coupling to monotone `sigmoid(cz) > 0` (`max(0.0, conf_score)` guard + dedicated unit regression test).
   - Raised `--max-steps` from `5` to `8` (multi-select/open-set) and `10` (10-option `MMLU-Pro`) so EVOI stopping—not artificial budget truncation—governs every query.
   - Enforced `CUDA_DEVICE_ORDER=PCI_BUS_ID` before importing PyTorch so GPU indices match `nvidia-smi` deterministically.

---

## 3. Unit Test & Mathematical Verification Ledger (18/18 PASSED)

Run `pytest -v` from the repository root (`tests/test_theorems.py` + `tests/test_cleanroom_pipeline.py`):

| # | Test Name | Mathematical / Protocol Property Verified |
| :-: | :--- | :--- |
| 1 | `test_theorem1_exact_em_evoi_matches_bruteforce_integration` | Closed-form Hockey-Stick EM EVOI matches $2^m$ brute-force Bayes expectation to $<10^{-12}$; oracle $=\min(M_v^+, M_v^-)$; uninformative $=0$ |
| 2 | `test_theorem1_exact_f1_evoi_matches_2_to_m_bruteforce` | $O(K_{\max})$ Open-Set Set-F1 EVOI matches full $2^6 \times 2^6$ brute-force integration to $<10^{-12}$ |
| 3 | `test_theorem2_pruning_certificate_and_cheap_check_recovery` | $O(1)$ pruning certificate exactness (`pruned == (evoi == 0)`) + exact $m=1$ `Cheap-Check` 2-threshold equivalence |
| 4 | `test_theorem2_echo_chamber_self_verification_collapse` | Echo-chamber probe $z = 2\operatorname{logit}(p) + \epsilon$ shrinks $w_z < 0.05$ with zero collinearity leakage |
| 5 | `test_theorem3_entropy_suboptimality_constructive_separation` | Explicit 4-atom witness: $p_3 = 0.50$ has $\operatorname{EVOI}(3) = 0$ while $p_1 = 0.52$ has $\operatorname{EVOI}(1) > 0$ |
| 6 | `test_bidirectional_polarity_exact_bias_cancellation` | Constant Yes/No biases $\delta \in [-12, +18]$ cancel to $<10^{-13}$ |
| 7 | `test_kv_cache_two_stage_amortized_entry_and_stopping` | Stage-1 opens KV-Cache when 3-atom batch beats $C_{\text{prefill}}$ while 1-atom controller stays closed |
| 8 | `test_constrained_open_set_gfm_decoder_respects_incompatibility` | Exact Branch-and-Bound GFM forbids incompatible herb pairs while retaining highest-utility valid set |
| 9 | `test_synthetic_open_set_structvoi_beats_random_and_max_entropy` | End-to-end synthetic open-set stress test (`150` cases, budget $T=2$) |
| 10 | `test_radon_nikodym_lr_invariance_under_skewed_priors` | Exact $\mathbb{E}_{P_0}[\hat{\ell}] = 1$ ($<10^{-12}$) and tail preservation ($\ell_{\max} > 10, \ell_{\min} < 0.12$) under heavily skewed priors |
| 11 | `test_vectorized_open_set_evoi_large_m_and_risk_lambda` | Vectorized BLAS `exact_f1_evoi_batch` matches exact scalar `exact_f1_evoi` to $<10^{-13}$ for $m=25$ & $\lambda=0.15$ |
| 12 | `test_chat_atomic_prompts_preserve_full_context_and_bit_exact_split` | ChatML prompts preserve full comparative option context and split cleanly at sentinel |
| 13 | `test_bilateral_asymmetric_polarity_calibration_learns_snr_weights` | Bilateral calibrator upweights clean polarity ($w_{\text{inc}} > 4 w_{\text{exc}}$) and maintains $\mathbb{E}_{P_0}[\hat{\ell}] = 1$ |
| 14 | `test_confidence_multimodal_closed_belief_breaks_entropy_degeneracy` | Monotone confidence separates unanimous 10/10 priors AND never inverts 6/10 vs 4/10 majority at $c_z = -2.5$ |
| 15 | `test_cleanroom_minhash_clustering_prevents_near_duplicate_split_leak` | Near-duplicates ($J \ge 0.70$) never straddle train/dev/test; `sealed_test_inputs.jsonl` physically strips `label` |
| 16 | `test_kb_leakage_audit_removes_exact_and_near_duplicates` | Track III KB audit strictly purges exact and $J \ge 0.50$ near-duplicates of dev/test |
| 17 | `test_layer1_and_layer3_baselines_and_blind_evaluator` | End-to-end check of SC/CISC/MBR, SEVRA, Cheap-Check, Direct-2Head, Alias-F1, Multi-Ref Jaccard, Thm 3.2 identity, Holm-Bonferroni |
| 18 | `test_2024_2026_baselines_and_mmlu_pro_non_product_pruning` | Adaptive-Consistency early stop, Self-Certainty, CoVe, AutoMix, RouteLLM, Derailer-Rerailer, MMLU-Pro 10-way pruning (8/10 pruned to 0), & parsers |

---

## 4. Exact Reproduction Commands

```bash
# 1. Install package & run mathematical / clean-room unit tests (18/18 PASS)
pip install -e .
pytest -v

# 2. Ingest official benchmarks & build zero-contamination sealed splits
python scripts/server_fetch_and_split.py
python scripts/prepare_new_benchmarks.py

# 3. Build Track III leakage-audited bge-m3 matched evidence
python scripts/gpu5_retrieve.py --benchmark cmb_multi --bge-path /path/to/bge-m3 --top-k 3
python scripts/gpu5_retrieve.py --benchmark ptm_single --bge-path /path/to/bge-m3 --top-k 3

# 4. Run full v4 GPU suite (MMLU-Pro, TruthfulQA-MC2, CMB/MultiRC ChatML upgrades, PTM)
python scripts/run_gpu5_v4_suite.py --gpu-id 5

# 5. Re-evaluate any single track blindly against sealed_vault/
python scripts/gpu5_evaluate.py \
  --benchmark truthfulqa_mc2 \
  --samples-jsonl runs/truthfulqa_mc2/qwen25_3b_base/samples.jsonl \
  --probes-jsonl runs/truthfulqa_mc2/probes_chatml_4b/probes.jsonl \
  --sevra-jsonl runs/truthfulqa_mc2/sevra_3b_to_4b/sevra_active.jsonl \
  --strong-jsonl runs/truthfulqa_mc2/qwen3_4b_strong_full/strong_full.jsonl \
  --out-json runs/v4_gpu_results/tqa_t2_3b_4b.json \
  --k-base 10 --max-steps 8

# 6. Regenerate all camera-ready paper tables, CSV (757 rows), and 300-DPI figures
python scripts/generate_paper_report.py
python scripts/generate_paper_figures.py
```
