# StructVOI Clean-Room Sealed-Test Experimental Report

> **Zero-Contamination Protocol**: Fresh SHA-256 official benchmarks, MinHash LSH (`J >= 0.70`) cluster-level `GroupSplit`, physically isolated `sealed_vault/` labels, zero test-set tuning, GPU 5 pinned by exact UUID (`GPU-4875de95-9eaf-8f9f-75cc-20dbd3ad7714`).

## Overview Table (All Completed Benchmarks & Tracks)

| Benchmark / Track | Base (`SC@10`) | `SC@20` | `Cal-Base` | `SEVRA-All` | `SEVRA-Gate` | `Max-Ent` | `Direct-2H` | `Full-Strong` | **`StructVOI-Bal`** | **`StructVOI-High`** | `dBase (High)` | `W/R (High)` | `p-val` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| `cmb_multi/track1/qwen3_4b->qwen3_4b` | 27.62% | 27.50% | 27.88% | 26.88% | 27.00% | 28.38% | 28.00% | — | **28.38%** | **28.38%** | +0.50 | 8/4 | 0.3877 |
| `cmb_multi/track2/qwen25_3b->qwen3_4b` | 23.12% | 23.50% | 23.50% | 20.75% | 23.50% | 25.75% | 25.00% | 27.38% | **25.62%** | **28.25%** | +4.75 | 73/35 | 0.0008 |
| `cmb_multi/track2/qwen3_17b->qwen3_4b` | 17.00% | 17.12% | 17.00% | 10.50% | 17.00% | 19.38% | 22.38% | 27.38% | **19.38%** | **22.88%** | +5.88 | 67/20 | 0.0002 |
| `cmb_multi/track3/qwen3_4b->qwen3_4b` | 27.62% | 27.50% | 27.88% | 27.25% | 27.88% | 28.50% | 29.88% | — | **28.50%** | **28.88%** | +1.00 | 11/3 | 0.0620 |
| `multirc/track1/qwen3_4b->qwen3_4b` | 56.38% | 56.25% | 56.25% | 44.50% | 55.75% | 56.62% | 57.12% | — | **56.62%** | **56.88%** | +0.62 | 5/0 | 0.0566 |
| `multirc/track2/qwen25_3b->qwen3_4b` | 35.62% | 35.50% | 35.75% | 21.12% | 35.75% | 44.25% | 49.62% | 56.00% | **43.75%** | **50.88%** | +15.12 | 168/47 | 0.0002 |
| `multirc/track2/qwen3_17b->qwen3_4b` | 42.12% | 41.88% | 42.00% | 40.12% | 40.75% | 43.25% | 45.75% | 56.00% | **43.25%** | **49.62%** | +7.62 | 88/27 | 0.0002 |
| `ptm_track1_fixed` | 19.31% | 19.46% | 19.34% | 17.01% | 19.17% | 19.20% | 19.36% | — | **19.27%** | **19.48%** | +0.14 | 221/138 | 0.3853 |
| `ptm_track2_fixed` | 16.20% | 16.72% | 17.67% | 15.43% | 17.68% | 17.55% | 17.66% | 18.63% | **17.43%** | **17.73%** | +0.06 | 290/106 | 0.7155 |

## Ablation Summary

| Benchmark / Track | `StructVOI-High` | `w/o Polarity` | `w/o ResidCalib` | `StructVOI-Bal` | `w/o GlobalBayes (1-Edit)` | `w/o KV-Amort (Step1)` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `cmb_multi/track1/qwen3_4b->qwen3_4b` | **28.38%** | 28.75% | 28.12% | **28.38%** | 28.25% | 28.38% |
| `cmb_multi/track2/qwen25_3b->qwen3_4b` | **28.25%** | 26.00% | 24.88% | **25.62%** | 25.00% | 25.12% |
| `cmb_multi/track2/qwen3_17b->qwen3_4b` | **22.88%** | 18.00% | 19.38% | **19.38%** | 18.50% | 18.12% |
| `cmb_multi/track3/qwen3_4b->qwen3_4b` | **28.88%** | 29.00% | 28.50% | **28.50%** | 28.38% | 28.50% |
| `multirc/track1/qwen3_4b->qwen3_4b` | **56.88%** | 57.00% | 56.25% | **56.62%** | 56.62% | 56.62% |
| `multirc/track2/qwen25_3b->qwen3_4b` | **50.88%** | 49.88% | 41.50% | **43.75%** | 37.50% | 37.75% |
| `multirc/track2/qwen3_17b->qwen3_4b` | **49.62%** | 49.75% | 45.00% | **43.25%** | 43.38% | 43.38% |
| `ptm_track1_fixed` | **19.48%** | 19.42% | 18.42% | **19.27%** | 19.33% | 19.35% |
| `ptm_track2_fixed` | **17.73%** | 17.67% | 16.90% | **17.43%** | 17.56% | 17.54% |
