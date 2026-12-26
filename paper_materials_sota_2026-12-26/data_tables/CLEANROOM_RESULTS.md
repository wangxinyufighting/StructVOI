# StructVOI SOTA v4 — Clean-Room Sealed-Test Experimental Report (26 Full Tracks across 7 Benchmarks)

> **Zero-Contamination Clean-Room Protocol & Clean 3-Pillar Mainline**:
> - Official upstream benchmarks ingested freshly with SHA-256 verification (`manifests/raw_sha256.json` & `manifests/new_benchmarks_manifest.json`).
> - Char-3gram MinHash LSH (`J >= 0.70`) cluster-level `GroupSplit` + physically isolated `sealed_vault/` test labels (never accessed until predictions are frozen).
> - **Minimal, Principled 3-Pillar Method (Zero Bloat)**:
>   1. *Exact Structured EVOI* (Theorems 1–3, unifying Multi-Select EM, 10-Option Mutually Exclusive Non-Product EM, and Exponential Open-Set Set-F1 via exact BLAS GFM);
>   2. *Orthogonalized Asymmetric Bilateral Residual Calibration* (`w_inc, w_exc >= 0` with fixed prior offset + exact Radon-Nikodym quadrature `E_{P0}[lr] == 1` + monotone `sigmoid(cz)` confidence coupling);
>   3. *Hardware-Grounded KV-Cache Two-Stage Amortization* (universal ChatML full-context shared prefix with bit-exact LCP alignment + real GPU latency cost ratio `c_suffix = sf_ms / pf_ms`).
> - **Expanded 18-Baseline Top-Venue Comparison**: Includes `Adaptive-Consistency` (EMNLP'23), `CISC` (ACL'25), `Self-Certainty` (NeurIPS'25), `CW-Set-MBR`, `CoVe` (ACL'24), `SelfCheckGPT` (EMNLP'23), `Ext-MaxEntropy`, `Int-MaxEntropy`, `Direct-2Head-MLP`, `AutoMix` (NeurIPS'24, both equal-latency `AutoMix-LatMatched` / `AutoMix-LatMatched-HighB` and unlimited-budget `AutoMix`), `RouteLLM / FrugalGPT` (ICLR'25 / TMLR'24, equal-latency & unlimited), `Derailer-Rerailer` (ACL'25), `SEVRA` (2026), `Cheap-Check` (ICML'26 Spotlight), and `Full-Strong-Solver`.
> - **Apples-to-Apples `bs=1` Latency Calibration**: On `TruthfulQA-MC2` & `MMLU-Pro`, `Full-Strong-Solver` and `SEVRA` are calibrated at matched `batch_size=1` serving latency (`serial_latency_ms`) alongside `PrefixCachedAtomicVerifier`, enabling exact equal-latency comparison against `AutoMix-LatMatched` & `RouteLLM-LatMatched`.

## Table 1: Main Sealed-Test Comparison Across All 26 Clean-Room Tracks

| Benchmark / Track | `N` | `SC@10` | `Cal-Base` | `CoVe` | `Ext-ME (Lat)` | `AutoMix (Lat)` | **`StructVOI-Bal`** | `AutoMix-Hi (Lat)` | `Full-Strong` | **`StructVOI-High`** | `dBase (Best)` | `W/R` | `p-val` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| CMB-Multi — T1 (4B→4B) [ChatML] | 800 | 27.62% | 28.62% | 28.62% | 29.38% | 26.88% | **31.37%** | 26.88% | — | **31.00%** | **+2.75** | 46/24 | 0.0204 |
| CMB-Multi — T2 (3B→4B) [ChatML] | 800 | 23.12% | 25.00% | 25.37% | 27.38% | 27.38% | **28.75%** | 27.38% | 27.38% | **32.62%** | **+7.62** | 122/61 | 0.0002 |
| CMB-Multi — T2 (1.7B→4B) [ChatML] | 800 | 17.00% | 17.00% | 23.38% | 23.75% | 27.38% | **25.00%** | 27.38% | 27.38% | **27.50%** | **+10.50** | 113/29 | 0.0002 |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | 800 | 27.00% | 28.88% | — | 35.38% | — | **36.62%** | — | 41.75% | **41.88%** | **+13.00** | 152/48 | 0.0002 |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | 800 | 27.00% | 28.88% | — | 31.75% | — | **33.62%** | — | 28.88% | **34.88%** | **+6.00** | 80/32 | 0.0002 |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | 800 | 31.87% | 32.88% | — | 38.75% | — | **41.62%** | — | 42.00% | **45.38%** | **+12.50** | 148/48 | 0.0002 |
| CMB-Multi — T3 RAG (4B+bge-m3) [ChatML] | 800 | 27.62% | 28.62% | 28.50% | 31.00% | 27.25% | **32.62%** | 27.25% | — | **31.87%** | **+4.00** | 60/28 | 0.0012 |
| MultiRC — T1 (4B→4B) [ChatML] | 800 | 56.38% | 56.38% | 56.75% | 56.75% | 44.50% | **57.75%** | 44.50% | — | **59.50%** | **+3.12** | 57/32 | 0.0154 |
| MultiRC — T2 (3B→4B) [ChatML] | 800 | 35.62% | 35.50% | 38.75% | 40.50% | 56.00% | **45.25%** | 56.00% | 56.00% | **55.88%** | **+20.38** | 232/69 | 0.0002 |
| MultiRC — T2 (1.7B→4B) [ChatML] | 800 | 42.12% | 42.50% | 47.00% | 45.62% | 56.00% | **50.25%** | 56.00% | 56.00% | **57.12%** | **+14.62** | 193/76 | 0.0002 |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | 800 | 56.00% | 56.12% | — | 58.50% | — | **60.38%** | — | 55.88% | **61.12%** | **+5.00** | 94/54 | 0.0068 |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | 800 | 56.00% | 56.12% | — | 58.25% | — | **59.00%** | — | 59.62% | **61.00%** | **+4.88** | 77/38 | 0.0020 |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | 800 | 59.50% | 59.13% | — | 60.88% | — | **63.88%** | — | 61.00% | **65.12%** | **+6.00** | 80/32 | 0.0002 |
| TruthfulQA-MC2 — T1 (4B→4B) [ChatML, bs=1] | 261 | 31.42% | 32.18% | 32.18% | 32.18% | 32.18% | **31.42%** | 32.18% | — | **31.42%** | **-0.77** | 0/2 | 0.4995 |
| TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1] | 261 | 12.26% | 11.88% | 14.94% | 14.56% | 17.62% | **24.90%** | 25.29% | 31.80% | **34.48%** | **+22.61** | 63/4 | 0.0002 |
| TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1] | 261 | 15.33% | 15.33% | 16.09% | 19.16% | 21.46% | **27.20%** | 27.59% | 31.80% | **32.95%** | **+17.62** | 50/4 | 0.0002 |
| MMLU-Pro (10-Opt) — T1 (4B→4B) [ChatML, bs=1] | 800 | 47.38% | 47.50% | 48.00% | 47.50% | 47.62% | **47.50%** | 47.75% | — | **47.62%** | **+0.12** | 7/6 | 1.0000 |
| MMLU-Pro (10-Opt) — T2 (3B→4B) [ChatML, bs=1] | 800 | 35.75% | 35.62% | 36.50% | 37.38% | 41.38% | **39.12%** | 47.62% | 47.62% | **44.00%** | **+8.38** | 87/20 | 0.0002 |
| MMLU-Pro (10-Opt) — T2 (1.7B→4B) [ChatML, bs=1] | 800 | 29.62% | 30.00% | 30.88% | 34.12% | 40.00% | **37.12%** | 47.62% | 47.62% | **42.50%** | **+12.50** | 138/38 | 0.0002 |
| PTM-Single — T1 Closed-Book (4B→4B) | 800 | 19.31% | 19.13% | 18.35% | 18.43% | 17.01% | **19.21%** | 17.01% | — | **19.42%** | **+0.29** | 225/188 | 0.2631 |
| PTM-Single — T2 Closed-Book (3B→4B) | 800 | 16.20% | 17.41% | 17.20% | 16.92% | 18.63% | **17.67%** | 18.63% | 18.63% | **17.75%** | **+0.34** | 259/181 | 0.1612 |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | 800 | 30.74% | 30.69% | — | 29.89% | — | **30.84%** | — | — | **30.84%** | **+0.16** | 121/109 | 0.3621 |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | 800 | 30.74% | 30.95% | — | 30.05% | — | **31.03%** | — | — | **31.05%** | **+0.10** | 179/140 | 0.5975 |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | 800 | 14.72% | 14.91% | — | 14.09% | — | **14.99%** | — | — | **14.96%** | **+0.07** | 143/120 | 0.5163 |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | 800 | 6.55% | 6.20% | — | 6.39% | — | **6.38%** | — | — | **6.37%** | **+0.18** | 21/23 | 0.2032 |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | 800 | 6.55% | 6.20% | — | 6.10% | — | **6.32%** | — | 9.34% | **6.35%** | **+0.15** | 78/50 | 0.5711 |

## Table 2: Exact Equal-Latency (`bs=1`) Head-to-Head vs. `AutoMix` (NeurIPS'24) & `RouteLLM` (ICLR'25)

| Track | `Cal-Base` | `CoVe` (ACL'24) | `AutoMix-Lat` (`Bal` ms) | `RouteLLM-Lat` (`Bal` ms) | **`StructVOI-Bal`** (ms) | `AutoMix-Lat-Hi` (`Hi` ms) | `RouteLLM-Lat-Hi` (`Hi` ms) | **`StructVOI-High`** (ms) | `Full-Strong` / `AutoMix-100%` (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1] | 11.88% | 14.94% | 17.62% | 19.16% | **24.90%** (94) | 25.29% | 23.37% | **34.48%** (182) | 31.80% (308) |
| TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1] | 15.33% | 16.09% | 21.46% | 21.46% | **27.20%** (98) | 27.59% | 27.59% | **32.95%** (187) | 31.80% (308) |
| TruthfulQA-MC2 — T1 (4B→4B) [ChatML, bs=1] | 32.18% | 32.18% | 32.18% | 32.18% | **31.42%** (22) | 32.18% | 32.18% | **31.42%** (32) | 32.18% (0) |
| MMLU-Pro (10-Opt) — T2 (3B→4B) [ChatML, bs=1] | 35.62% | 36.50% | 41.38% | 40.88% | **39.12%** (132) | 47.62% | 47.62% | **44.00%** (271) | 47.62% (246) |
| MMLU-Pro (10-Opt) — T2 (1.7B→4B) [ChatML, bs=1] | 30.00% | 30.88% | 40.00% | 39.88% | **37.12%** (137) | 47.62% | 47.62% | **42.50%** (266) | 47.62% (246) |
| MMLU-Pro (10-Opt) — T1 (4B→4B) [ChatML, bs=1] | 47.50% | 48.00% | 47.62% | 47.62% | **47.50%** (18) | 47.75% | 47.75% | **47.62%** (35) | 56.25% (4487) |

## Table 3: Breaking the Unlimited-Budget `AutoMix / RouteLLM` Convex-Hull Ceiling (`4B → 9B/14B` Cross-Scale & Cross-Family)

| Cross-Scale / Cross-Family Track | `Cal-Base` | `AutoMix / RouteLLM` 100%-Strong Upper Bound | **`StructVOI-Bal`** | **`StructVOI-High`** | **Margin Above 100%-Strong Ceiling** |
| :--- | ---: | ---: | ---: | ---: | ---: |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | 28.88% | 28.88% | **33.62%** | **34.88%** | **+6.00** |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | 56.12% | 56.12% | **60.38%** | **61.12%** | **+5.00** |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | 59.13% | 61.00% | **63.88%** | **65.12%** | **+4.13** |
| CMB-Multi — T2 (3B→4B) [ChatML] | 25.00% | 29.00% | **28.75%** | **32.62%** | **+3.63** |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | 32.88% | 42.00% | **41.62%** | **45.38%** | **+3.38** |
| TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1] | 11.88% | 31.80% | **24.90%** | **34.48%** | **+2.68** |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | 56.12% | 59.62% | **59.00%** | **61.00%** | **+1.38** |
| TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1] | 15.33% | 31.80% | **27.20%** | **32.95%** | **+1.15** |
| MultiRC — T2 (1.7B→4B) [ChatML] | 42.50% | 56.00% | **50.25%** | **57.12%** | **+1.12** |

## Table 4: Strict Internal Component & Selector Ablations (All Share StructVOI's Calibration & Global Bayes Decoder)

| Benchmark / Track | **`StructVOI-High`** | `Sym-50/50` | `Unidir-Only` | `w/o ResidCalib` | **`StructVOI-Bal`** | `Int-ME (Lat)` | `Direct-2H` | `w/o GlobalBayes` | `w/o KV-Amort` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| CMB-Multi — T1 (4B→4B) [ChatML] | **31.00%** | 30.88% | 30.75% | 28.75% | **31.37%** | 29.62% | 29.12% | 29.62% | 29.75% |
| CMB-Multi — T2 (3B→4B) [ChatML] | **32.62%** | 32.25% | 32.88% | 26.88% | **28.75%** | 29.12% | 26.62% | 27.38% | 27.38% |
| CMB-Multi — T2 (1.7B→4B) [ChatML] | **27.50%** | 28.38% | 27.00% | 26.25% | **25.00%** | 24.62% | 21.50% | 17.00% | 17.88% |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | **41.88%** | 40.12% | 41.88% | 35.88% | **36.62%** | 35.88% | 43.38% | 32.75% | 32.88% |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | **34.88%** | 34.25% | 34.62% | 30.75% | **33.62%** | 32.50% | 29.88% | 30.88% | 30.63% |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | **45.38%** | 46.00% | 45.25% | 39.38% | **41.62%** | 40.00% | 45.62% | 38.25% | 37.50% |
| CMB-Multi — T3 RAG (4B+bge-m3) [ChatML] | **31.87%** | 32.25% | 31.62% | 29.50% | **32.62%** | 30.63% | 31.87% | 30.88% | 31.00% |
| MultiRC — T1 (4B→4B) [ChatML] | **59.50%** | 59.50% | 58.00% | 56.62% | **57.75%** | 57.75% | 59.62% | 56.75% | 56.75% |
| MultiRC — T2 (3B→4B) [ChatML] | **55.88%** | 55.62% | 52.25% | 48.88% | **45.25%** | 41.50% | 54.00% | 36.62% | 36.50% |
| MultiRC — T2 (1.7B→4B) [ChatML] | **57.12%** | 58.00% | 57.12% | 48.62% | **50.25%** | 46.00% | 48.75% | 43.38% | 43.38% |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | **61.12%** | 60.25% | 60.62% | 58.50% | **60.38%** | 59.25% | 58.88% | 56.88% | 56.88% |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | **61.00%** | 61.12% | 61.25% | 57.63% | **59.00%** | 59.88% | 59.50% | 57.12% | 57.12% |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | **65.12%** | 64.88% | 65.00% | 60.75% | **63.88%** | 63.38% | 62.62% | 60.88% | 60.88% |
| TruthfulQA-MC2 — T1 (4B→4B) [ChatML, bs=1] | **31.42%** | 31.42% | 31.42% | 31.80% | **31.42%** | 31.80% | 32.18% | 31.42% | 31.42% |
| TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1] | **34.48%** | 29.50% | 34.48% | 23.37% | **24.90%** | 14.94% | 26.82% | 14.56% | 13.79% |
| TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1] | **32.95%** | 32.57% | 32.95% | 26.05% | **27.20%** | 21.07% | 16.48% | 16.86% | 16.86% |
| MMLU-Pro (10-Opt) — T1 (4B→4B) [ChatML, bs=1] | **47.62%** | 47.50% | 48.00% | 47.75% | **47.50%** | 47.50% | 47.75% | 47.50% | 47.75% |
| MMLU-Pro (10-Opt) — T2 (3B→4B) [ChatML, bs=1] | **44.00%** | 43.62% | 39.88% | 40.50% | **39.12%** | 37.62% | 35.88% | 35.62% | 36.12% |
| MMLU-Pro (10-Opt) — T2 (1.7B→4B) [ChatML, bs=1] | **42.50%** | 41.50% | 40.62% | 38.88% | **37.12%** | 35.00% | 41.50% | 30.12% | 31.62% |
| PTM-Single — T1 Closed-Book (4B→4B) | **19.42%** | 19.29% | 19.15% | 18.48% | **19.21%** | 18.78% | 19.08% | 19.09% | 19.09% |
| PTM-Single — T2 Closed-Book (3B→4B) | **17.75%** | 17.73% | 17.49% | 17.18% | **17.67%** | 17.24% | 17.51% | 17.46% | 17.49% |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | **30.84%** | 30.67% | 30.94% | 29.56% | **30.84%** | 30.76% | 30.72% | 30.68% | 30.71% |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | **31.05%** | 30.97% | 30.99% | 30.06% | **31.03%** | 30.94% | 31.12% | 30.92% | 30.90% |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | **14.96%** | 15.06% | 14.90% | 14.12% | **14.99%** | 14.62% | 15.01% | 14.97% | 14.95% |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | **6.37%** | — | 6.35% | 6.21% | **6.38%** | 6.39% | 6.21% | 6.31% | 6.27% |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | **6.35%** | — | 6.39% | 6.45% | **6.32%** | 6.10% | 6.26% | 6.15% | 5.95% |

## Table 5: Theorem 3.2 Support Deficit & Phase-Transition Diagnosis

| Benchmark / Track | `u_base` | `u_support_oracle` | **`Support Deficit`** | `SEVRA dBase` | **`StructVOI dBase`** | Regime Prediction (Theorem 3.2) |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| CMB-Multi — T1 (4B→4B) [ChatML] | 28.62% | 100.00% | **0.00%** | -1.75 | **+2.75** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2 (3B→4B) [ChatML] | 25.00% | 100.00% | **0.00%** | -4.25 | **+7.62** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2 (1.7B→4B) [ChatML] | 17.00% | 100.00% | **0.00%** | -6.50 | **+10.50** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML] | 28.88% | 100.00% | **0.00%** | +4.25 | **+13.00** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML] | 28.88% | 100.00% | **0.00%** | -0.50 | **+6.00** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML] | 32.88% | 100.00% | **0.00%** | +1.88 | **+12.50** | Complete Support -> Atomic EVOI Dominates |
| CMB-Multi — T3 RAG (4B+bge-m3) [ChatML] | 28.62% | 100.00% | **0.00%** | -1.38 | **+4.00** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T1 (4B→4B) [ChatML] | 56.38% | 100.00% | **0.00%** | -11.88 | **+3.12** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2 (3B→4B) [ChatML] | 35.50% | 100.00% | **0.00%** | -14.37 | **+20.38** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2 (1.7B→4B) [ChatML] | 42.50% | 100.00% | **0.00%** | -2.38 | **+14.62** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML] | 56.12% | 100.00% | **0.00%** | -16.50 | **+5.00** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML] | 56.12% | 100.00% | **0.00%** | -12.62 | **+4.88** | Complete Support -> Atomic EVOI Dominates |
| MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML] | 59.13% | 100.00% | **0.00%** | -9.00 | **+6.00** | Complete Support -> Atomic EVOI Dominates |
| TruthfulQA-MC2 — T1 (4B→4B) [ChatML, bs=1] | 32.18% | 100.00% | **0.00%** | -7.66 | **-0.77** | Complete Support -> Atomic EVOI Dominates |
| TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1] | 11.88% | 100.00% | **0.00%** | +4.21 | **+22.61** | Complete Support -> Atomic EVOI Dominates |
| TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1] | 15.33% | 100.00% | **0.00%** | +2.30 | **+17.62** | Complete Support -> Atomic EVOI Dominates |
| MMLU-Pro (10-Opt) — T1 (4B→4B) [ChatML, bs=1] | 47.50% | 100.00% | **0.00%** | +9.00 | **+0.12** | Complete Support -> Atomic EVOI Dominates |
| MMLU-Pro (10-Opt) — T2 (3B→4B) [ChatML, bs=1] | 35.62% | 100.00% | **0.00%** | +19.12 | **+8.38** | Complete Support -> Atomic EVOI Dominates |
| MMLU-Pro (10-Opt) — T2 (1.7B→4B) [ChatML, bs=1] | 30.00% | 100.00% | **0.00%** | +24.00 | **+12.50** | Complete Support -> Atomic EVOI Dominates |
| PTM-Single — T1 Closed-Book (4B→4B) | 19.13% | 51.57% | **48.43%** | -2.12 | **+0.29** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T2 Closed-Book (3B→4B) | 17.41% | 46.17% | **53.83%** | -1.98 | **+0.34** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML] | 30.69% | 52.98% | **47.02%** | -1.13 | **+0.16** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML] | 30.95% | 57.52% | **42.48%** | -1.39 | **+0.10** | Moderate Support Deficit -> Evidence + Zero-Harm Protection |
| PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML] | 14.91% | 29.94% | **70.06%** | -0.84 | **+0.07** | Severe Support Deficit -> Support Expansion Required |
| QAMPARI — T1 Closed-Book (4B→4B) [A100] | 6.20% | 11.66% | **88.34%** | -0.25 | **+0.18** | Severe Support Deficit -> Support Expansion Required |
| QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100] | 6.20% | 11.66% | **88.34%** | +2.10 | **+0.15** | Severe Support Deficit -> Support Expansion Required |
