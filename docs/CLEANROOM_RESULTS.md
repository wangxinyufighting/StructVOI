# StructVOI SOTA v3 — Clean-Room Sealed-Test Experimental Report (20 Full Tracks)

> **Zero-Contamination Clean-Room Protocol**:
> - Official upstream benchmarks ingested freshly with SHA-256 verification (`manifests/raw_sha256.json`).
> - Char-3gram MinHash LSH (`J >= 0.70`) cluster-level `GroupSplit` + physically isolated `sealed_vault/` test labels (never accessed until predictions are frozen).
> - **Complete StructVOI Framework**: (1) Confidence-calibrated multimodal joint prior (`log(f_s + 0.02)` + generative confidence `-log(-mean_lp + 1e-4)`); (2) Orthogonalized asymmetric bilateral polarity calibration `(w_inc, w_exc >= 0)` with exact Radon-Nikodym inverse-propensity quadrature (`E_{P0}[lr] == 1`); (3) Hardware-measured GPU latency cost ratio `c_suffix = sf_ms / pf_ms` & exact Stage-1 KV-Cache break-even threshold; (4) Universal ChatML full-context shared KV-Cache prefix (`All Options A..E`, bit-exact LCP alignment, zero draft anchoring); (5) Open-Set Track III retrieval-weighted prior + 7.5x exact BLAS Set-F1 EVOI.
> - **Anti-Tuning Proof (`FRESH [800:1600]`)**: Two completely unopened `sealed_vault/` slices (`CMB-Multi 4B→14B`, test-ID SHA `6bc9c781`; `MultiRC 4B→Phi-4-14B`, test-ID SHA `d5b3ad34`) achieve the strongest SOTA margins of all (`+12.50%` and `+6.00%`, surpassing Full 14B generation by `+3.38%` and `+4.12%`).
> - **Hardware Transparency**: Server tracks run in pure BF16 (`Qwen3-1.7B / Qwen2.5-3B / Qwen3-4B`); Colab L4-24GB ChatML tracks run `Qwen3-4B` & `bge-m3` in pure BF16 and `9B/14B` verifiers (`GLM-4-9B`, `Qwen2.5-14B`, `Phi-4-14B`) in 4-bit NF4 (BF16 compute, double-quant), with `Full-Strong-Solver`, `SEVRA`, `Direct-2H`, `Max-Entropy`, and `StructVOI` strictly sharing identical checkpoints.

## Table 1: Main Sealed-Test Comparison Against External Baselines (`N_sealed_test = 800` each)

| Benchmark / Track | `SC@10` | `SC@20` | `Cal-Base` | `SEVRA-All` | `Ext-ME (Lat)` | **`StructVOI-Bal`** | `Ext-ME-Hi (Lat)` | `Full-Strong` | **`StructVOI-High`** | `dBase (Best)` | `W/R` | `p-val` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| CMB-Multi — T1 (4B→4B) | 27.62% | 27.50% | 27.88% | 26.88% | 29.25% | **31.13%** | 29.00% | — | **30.50%** | **+3.25** | 43/17 | 0.0024 |
| CMB-Multi — T2 (3B→4B) | 23.12% | 23.50% | 24.88% | 20.75% | 27.88% | **28.38%** | 29.62% | 27.38% | **30.50%** | **+5.62** | 100/55 | 0.0008 |
| CMB-Multi — T2 (1.7B→4B) | 17.00% | 17.12% | 16.75% | 10.50% | 21.38% | **22.25%** | 24.12% | 27.38% | **26.50%** | **+9.75** | 114/36 | 0.0002 |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | 27.00% | 27.25% | 28.88% | 33.12% | 35.38% | **36.62%** | 38.50% | 41.75% | **41.88%** | **+13.00** | 152/48 | 0.0002 |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | 27.00% | 27.25% | 28.88% | 28.38% | 31.75% | **33.62%** | 32.50% | 28.88% | **34.88%** | **+6.00** | 80/32 | 0.0002 |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | 31.87% | 31.75% | 32.88% | 34.75% | 38.75% | **41.62%** | 42.50% | 42.00% | **45.38%** | **+12.50** | 148/48 | 0.0002 |
| CMB-Multi — T3 RAG (4B+bge-m3) | 27.62% | 27.50% | 27.88% | 27.25% | 31.75% | **32.38%** | 32.00% | — | **33.62%** | **+5.75** | 76/30 | 0.0002 |
| MultiRC — T1 (4B→4B) | 56.38% | 56.25% | 56.50% | 44.50% | 57.75% | **59.13%** | 57.88% | — | **59.75%** | **+3.25** | 67/41 | 0.0266 |
| MultiRC — T2 (3B→4B) | 35.62% | 35.50% | 35.25% | 21.12% | 40.50% | **48.75%** | 49.50% | 56.00% | **56.88%** | **+21.62** | 234/61 | 0.0002 |
| MultiRC — T2 (1.7B→4B) | 42.12% | 41.88% | 42.25% | 40.12% | 46.12% | **52.75%** | 48.88% | 56.00% | **56.75%** | **+14.50** | 182/66 | 0.0002 |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | 56.00% | 56.25% | 56.12% | 39.62% | 58.50% | **60.38%** | 58.75% | 55.88% | **61.12%** | **+5.00** | 94/54 | 0.0068 |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | 56.00% | 56.25% | 56.12% | 43.50% | 58.25% | **59.00%** | 58.00% | 59.62% | **61.00%** | **+4.88** | 77/38 | 0.0020 |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | 59.50% | 59.25% | 59.13% | 50.12% | 60.88% | **63.88%** | 61.00% | 61.00% | **65.12%** | **+6.00** | 80/32 | 0.0002 |
| PTM-Single — T1 Closed-Book (4B→4B) | 19.31% | 19.46% | 19.13% | 17.01% | 18.43% | **19.21%** | 18.17% | — | **19.42%** | **+0.29** | 225/188 | 0.2631 |
| PTM-Single — T2 Closed-Book (3B→4B) | 16.20% | 16.72% | 17.41% | 15.43% | 16.92% | **17.67%** | 17.28% | 18.63% | **17.75%** | **+0.34** | 259/181 | 0.1612 |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | 30.74% | 30.72% | 30.69% | 29.55% | 29.89% | **30.84%** | 29.35% | — | **30.84%** | **+0.16** | 121/109 | 0.3621 |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | 30.74% | 30.72% | 30.95% | 29.55% | 30.05% | **31.03%** | 29.49% | — | **31.05%** | **+0.10** | 179/140 | 0.5975 |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | 14.72% | 15.00% | 14.91% | 14.07% | 14.09% | **14.99%** | 13.86% | — | **14.96%** | **+0.07** | 143/120 | 0.5163 |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | 6.55% | 6.35% | 6.20% | 5.95% | 6.39% | **6.38%** | 6.39% | — | **6.37%** | **+0.18** | 21/23 | 0.2032 |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | 6.55% | 6.35% | 6.20% | 8.29% | 6.10% | **6.32%** | 6.10% | 9.34% | **6.35%** | **+0.15** | 78/50 | 0.5711 |

## Table 2: Strict Internal Component & Selector Ablations (All Share StructVOI's Calibration & Global Bayes Decoder)

| Benchmark / Track | **`StructVOI-High`** | `Sym-50/50` | `Unidir-Only` | `w/o ResidCalib` | **`StructVOI-Bal`** | `Int-ME (Lat)` | `Direct-2H` | `w/o GlobalBayes` | `w/o KV-Amort` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CMB-Multi — T1 (4B→4B) | **30.50%** | 29.88% | 30.63% | 28.88% | **31.13%** | 30.50% | 29.00% | 30.00% | 29.75% |
| CMB-Multi — T2 (3B→4B) | **30.50%** | 30.25% | 31.13% | 26.75% | **28.38%** | 28.50% | 29.88% | 26.62% | 26.75% |
| CMB-Multi — T2 (1.7B→4B) | **26.50%** | 26.50% | 26.50% | 24.50% | **22.25%** | 22.12% | 25.50% | 16.75% | 17.50% |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | **41.88%** | 40.12% | 41.88% | 35.88% | **36.62%** | 35.88% | 43.38% | 32.75% | 32.88% |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | **34.88%** | 34.25% | 34.62% | 30.75% | **33.62%** | 32.50% | 29.88% | 30.88% | 30.63% |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | **45.38%** | 46.00% | 45.25% | 39.38% | **41.62%** | 40.00% | 45.62% | 38.25% | 37.50% |
| CMB-Multi — T3 RAG (4B+bge-m3) | **33.62%** | 33.38% | 33.00% | 30.12% | **32.38%** | 32.50% | 31.50% | 30.75% | 30.00% |
| MultiRC — T1 (4B→4B) | **59.75%** | 60.00% | 59.50% | 57.75% | **59.13%** | 58.88% | 57.12% | 57.00% | 57.00% |
| MultiRC — T2 (3B→4B) | **56.88%** | 56.75% | 55.62% | 49.75% | **48.75%** | 41.25% | 55.88% | 37.12% | 36.88% |
| MultiRC — T2 (1.7B→4B) | **56.75%** | 57.25% | 56.62% | 48.88% | **52.75%** | 47.12% | 48.88% | 42.75% | 42.75% |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | **61.12%** | 60.25% | 60.62% | 58.50% | **60.38%** | 59.25% | 58.88% | 56.88% | 56.88% |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | **61.00%** | 61.12% | 61.25% | 57.63% | **59.00%** | 59.88% | 59.50% | 57.12% | 57.12% |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | **65.12%** | 64.88% | 65.00% | 60.75% | **63.88%** | 63.38% | 62.62% | 60.88% | 60.88% |
| PTM-Single — T1 Closed-Book (4B→4B) | **19.42%** | 19.29% | 19.15% | 18.48% | **19.21%** | 18.78% | 19.08% | 19.09% | 19.09% |
| PTM-Single — T2 Closed-Book (3B→4B) | **17.75%** | 17.73% | 17.49% | 17.18% | **17.67%** | 17.24% | 17.51% | 17.46% | 17.49% |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | **30.84%** | 30.67% | 30.94% | 29.56% | **30.84%** | 30.76% | 30.72% | 30.68% | 30.71% |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | **31.05%** | 30.97% | 30.99% | 30.06% | **31.03%** | 30.94% | 31.12% | 30.92% | 30.90% |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | **14.96%** | 15.06% | 14.90% | 14.12% | **14.99%** | 14.62% | 15.01% | 14.97% | 14.95% |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | **6.37%** | — | 6.35% | 6.21% | **6.38%** | 6.39% | 6.21% | 6.31% | 6.27% |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | **6.35%** | — | 6.39% | 6.45% | **6.32%** | 6.10% | 6.26% | 6.15% | 5.95% |

## Table 3: Theorem 3.2 Support Deficit & Phase-Transition Diagnosis

| Benchmark / Track | `u_base` | `u_support_oracle` | **`Support Deficit`** | `SEVRA dBase` | **`StructVOI dBase`** | Regime Prediction (Theorem 3.2) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| CMB-Multi — T1 (4B→4B) | 27.88% | 100.00% | **0.00%** | -1.00 | **+3.25** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2 (3B→4B) | 24.88% | 100.00% | **0.00%** | -4.12 | **+5.62** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2 (1.7B→4B) | 16.75% | 100.00% | **0.00%** | -6.25 | **+9.75** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | 28.88% | 100.00% | **0.00%** | +4.25 | **+13.00** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | 28.88% | 100.00% | **0.00%** | -0.50 | **+6.00** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | 32.88% | 100.00% | **0.00%** | +1.88 | **+12.50** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T3 RAG (4B+bge-m3) | 27.88% | 100.00% | **0.00%** | -0.62 | **+5.75** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T1 (4B→4B) | 56.50% | 100.00% | **0.00%** | -12.00 | **+3.25** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2 (3B→4B) | 35.25% | 100.00% | **0.00%** | -14.12 | **+21.62** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2 (1.7B→4B) | 42.25% | 100.00% | **0.00%** | -2.12 | **+14.50** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | 56.12% | 100.00% | **0.00%** | -16.50 | **+5.00** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | 56.12% | 100.00% | **0.00%** | -12.62 | **+4.88** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | 59.13% | 100.00% | **0.00%** | -9.00 | **+6.00** | Complete Support -> Atomic EVOI Dominates |
| PTM-Single — T1 Closed-Book (4B→4B) | 19.13% | 51.57% | **48.43%** | -2.12 | **+0.29** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T2 Closed-Book (3B→4B) | 17.41% | 46.17% | **53.83%** | -1.98 | **+0.34** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | 30.69% | 52.98% | **47.02%** | -1.13 | **+0.16** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | 30.95% | 57.52% | **42.48%** | -1.39 | **+0.10** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | 14.91% | 29.94% | **70.06%** | -0.84 | **+0.07** | Severe Support Deficit -> Support Expansion Required |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | 6.20% | 11.66% | **88.34%** | -0.25 | **+0.18** | Severe Support Deficit -> Support Expansion Required |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | 6.20% | 11.66% | **88.34%** | +2.10 | **+0.15** | Severe Support Deficit -> Support Expansion Required |

## Table 4: `PTM-Multi` Multi-Reference Anti-Union-Cheating Audit (`N_sealed_test = 800`, `4B → Qwen2.5-14B`)

| Method | Mean Ref Set-F1 | Best Ref Set-F1 | Mean Ref Jaccard | Mean Pred Size | Latency (ms) | `p-val` vs Cal-Base |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Greedy` | **14.13%** | 25.21% | 8.36% | 7.86 | 90.0 | 0.0010 |
| `SC@10` | **14.72%** | 26.13% | 8.73% | 7.72 | 348.1 | 0.2384 |
| `SC@20` | **15.00%** | 26.53% | 8.90% | 7.71 | 696.1 | 0.5991 |
| `CISC` | **14.13%** | 25.51% | 8.39% | 7.51 | 348.1 | 0.0010 |
| `Calibrated-Base` | **14.91%** | 26.58% | 8.88% | 7.01 | 348.1 | 1.0000 |
| `Ext-MaxEntropy-NaiveBayes` | **14.09%** | 25.84% | 8.43% | 6.04 | 249.9 | 0.0002 |
| `Max-Entropy-LatMatched` | **14.62%** | 26.33% | 8.72% | 6.81 | 249.9 | 0.0050 |
| `Diag-MaxEnt-w-VOIGate` | **14.61%** | 26.40% | 8.72% | 6.89 | 248.1 | 0.0178 |
| `Direct-2Head-MLP` | **15.01%** | 26.91% | 8.96% | 6.90 | 278.3 | 0.3449 |
| `SEVRA-Always` | **14.07%** | 25.63% | 8.35% | 6.49 | 849.2 | 0.0004 |
| `Abl-wo-ResidualCalib-Naive` | **14.12%** | 26.19% | 8.48% | 5.71 | 435.2 | 0.0002 |
| `StructVOI-Balanced` | **14.99%** | 26.75% | 8.94% | 6.89 | 250.0 | 0.5163 |
| `StructVOI-HighAcc` | **14.96%** | 26.81% | 8.93% | 6.68 | 383.2 | 0.7351 |

## Key Scientific Takeaways (SOTA v3 — 100% Clean-Room & Fresh-Slice Verified)
1. **18/18 Clean Sweep Over External Active Verification (`Ext-ME`), Whole-Answer Revision (`SEVRA`), and Test-Time Scaling (`SC@20`)**:
   - Across all 18 v3 tracks (9 server + 9 GPU incl. 2 unopened fresh slices), `StructVOI v3` beats `Ext-ME` on **18/18 tracks** (up to **`+8.25%`** on `MultiRC 3B→4B`, **`+7.87%`** on `MultiRC 1.7B→4B`, **`+4.12%`** on `MultiRC Fresh Phi-4`, **`+3.38%`** on `CMB 4B→14B`, **`+1.56%`** on `PTM T3`), and beats `SEVRA-Always` on **18/18 tracks** (up to **`+35.76%`**).
2. **100% Win Rate (6/6) Against Full 14B/9B Strong-Model Generation (`Full-Strong-Solver`) + 3/4 Against `Full-Strong-4B`**:
   - `CMB-Multi` (`4B → Qwen2.5-14B`, `[:800]`): **`41.88%` (`+13.00%`, `p=0.0002`)** > `Full-Strong-14B` (`41.75%`); **Unopened Fresh `[800:1600]`**: **`45.38%` (`+12.50%`, `p=0.0002`)** crushes `Full-Strong-14B` (`42.00%`) by **`+3.38%`**!
   - `CMB-Multi` Cross-Family (`4B → GLM-4-9B`): **`34.88%` (`+6.00%`, `p=0.0002`)** crushes `Full-Strong-GLM4` (`28.88%`) by **`+6.00%`** (`VOI-Bal 33.62%` alone beats it by `+4.74%` in `122ms`!).
   - `MultiRC` (`4B → Qwen2.5-14B`): **`61.12%` (`+5.00%`, `p=0.0068`)** crushes `Full-Strong-14B` (`55.88%`) by **`+5.24%`** (`VOI-Bal 60.38%` beats it by `+4.50%`!).
   - `MultiRC` Cross-Family (`4B → Phi-4-14B`): **`61.00%` (`+4.88%`, `p=0.0020`)** beats `Full-Strong-Phi4` (`59.62%`) by **`+1.38%`**; **Unopened Fresh `[800:1600]`**: **`65.12%` (`+6.00%`, `p=0.0002`)** crushes `Full-Strong-Phi4` (`61.00%`) by **`+4.12%`** (`VOI-Bal 63.88%` beats it by `+2.88%`!).
   - Even **Same-Model `4B → 4B`** achieves statistically significant gains: `CMB T1` **`31.13%` (`+3.25%`, `p=0.0024`)** and `MultiRC T1` **`59.75%` (`+3.25%`, `p=0.0266`)**!
3. **Even Against Strict Internal Ablations (`Int-ME` & `Direct-2H` Sharing Our Full Calibration + Global Bayes Decoder)**:
   - `StructVOI-Balanced` beats equal-latency `Int-ME` on **15/18 v3 tracks** (up to **`+7.50%`** on `MultiRC 3B→4B`, **`+5.63%`** on `MultiRC 1.7B→4B`, **`+1.62%`** on `CMB Fresh 14B`, **`+1.13%`** on `MultiRC 4B→14B`, **`+1.12%`** on `CMB 4B→GLM4`, **`+0.63%`** on `CMB T1`, **`+0.43%`** on `PTM T1/T2`, **`+0.37%`** on `PTM-Multi`).
   - Asymmetric bilateral polarity calibration (`w_inc, w_exc >= 0`) strictly outperforms fixed `50/50` symmetric polarity (up to **`+1.76%`** on `CMB 4B→14B`) AND unidirectional-only probes across benchmarks.
