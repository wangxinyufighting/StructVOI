# StructVOI Clean-Room Research Repository — **SOTA v4 (`2026-12-26`)**

> **SOTA Release Tag**: `sota-2026-12-26` · **Date**: `2026-12-26`  
> **Paper Mainline**: *Which Atoms Matter? Exact Value-of-Information Control for Structured LLM Verification*  
> **Paper Writing Kit**: [`paper_materials_sota_2026-12-26/`](paper_materials_sota_2026-12-26/README.md) (Full theory & proofs, algorithms, code map, clean-room setup, 26-track sealed results, copy-paste `booktabs` LaTeX tables, verified BibTeX, 300-DPI figures, CSV & SHA-256 manifests)  
> **Thesis Chapter 4 Mapping**: 《面向中医智能体的结构化决策信息价值评估与自适应原子验证方法》

## SOTA v4 Headline Results (`2026-12-26`, 26 Tracks · 7 Benchmarks · 18 Baselines)

- **Exact Equal-Latency (`bs=1`) vs. `AutoMix` (NeurIPS'24) & `RouteLLM` (ICLR'25)**: On `TruthfulQA-MC2 (3B→4B)`, `StructVOI-Bal` achieves **24.90%** vs. `AutoMix-Lat` **17.62%** (**+7.28 pts**) and `RouteLLM-Lat` **19.16%** (**+5.74 pts**) at 94 ms; `StructVOI-High` achieves **34.48%** (**+22.61 pts** over base, $p=0.0002$) vs. `AutoMix-Lat-Hi` **25.29%** (**+9.20 pts**) and `RouteLLM-Lat-Hi` **23.37%** (**+11.11 pts**) at 182 ms—**surpassing 100% `Full-Strong` (`31.80%`, 308 ms) by +2.68 pts while 41% faster**.
- **Breaks Unlimited-Budget 100%-Strong Convex-Hull Ceiling (9/9 Cross-Scale Multi-Select Tracks)**: Surpasses unlimited `AutoMix / RouteLLM / Full-Strong` (`14B / 9B / 4B`) by **+1.12 to +6.00 pts**, including `CMB 4B→GLM-4-9B` (**34.88%** vs. 28.88%, **+6.00**), `MultiRC 4B→Qwen2.5-14B` (**61.12%** vs. 56.12%, **+5.00**), `MultiRC FRESH [800:1600] 4B→Phi-4-14B` (**65.12%** vs. 61.00%, **+4.13**), and `CMB FRESH [800:1600] 4B→Qwen2.5-14B` (**45.38%** vs. 42.00%, **+3.38**).
- **Same-Model & RAG Gains Where Routers Yield 0%**: `CMB T1 (4B→4B)` **31.37%** (**+2.75**), `CMB T3 RAG (4B+bge-m3)` **32.62%** (**+4.00**, $p=0.0012$, #1 of 18 methods), `MultiRC T1 (4B→4B)` **59.50%** (**+3.12**, $p=0.0154$).

## Clean-Room Integrity Guarantees

This repository is constructed **100% from scratch**, physically isolated from any prior experimental directory, cache, split, or prediction archive:

1. **Fresh Raw Ingestion**: Every benchmark (`CMB-Multi`, `MultiRC`, `TruthfulQA-MC2`, `MMLU-Pro`, `PTM-Single`, `PTM-Multi`, `QAMPARI`) is downloaded directly from official public sources and recorded in `manifests/raw_sha256.json` and `manifests/new_benchmarks_manifest.json`.
2. **Pre-Split Near-Duplicate Clustering**: Normalized text + character 3-gram MinHash LSH (`Jaccard >= 0.70`) clusters near-duplicates *before* any split, followed by irreversible cluster-level `GroupSplit` into `calib_train`, `dev`, and `sealed_test`.
3. **Physically Isolated Sealed Test Vault**: Ground-truth labels for `sealed_test` live exclusively in `sealed_vault/` and are inaccessible to inference, calibration, and retrieval modules. Test evaluation is run once after freezing `manifests/protocol_freeze.sha256`.
4. **Matched-Evidence & Multi-Regime Fairness**:
   - **Track I (Same-Model Closed-Book)**: Tests polarity-debiased self-verification and echo-chamber collapse protection.
   - **Track II (Cross-Model Weak-to-Strong Closed-Book)**: Light solver + strong/cross-family atomic verifier selected by exact Structured EVOI.
   - **Track III (Matched-Evidence RAG/KB)**: Identical leakage-audited external evidence $E(x)$ provided to `StructVOI` and *all* baselines.
5. **Full Cost Accounting**: Reports Prefill tokens, Suffix tokens, Decode tokens, LLM forward count, Prefix-Cached GPU wall-clock latency (ms/query), and offline calibration cost.

## Repository Structure

```text
structvoi_cleanroom/
├── docs/
│   └── DESIGN.md                  # Formal theory, proofs (Theorems 1-3), KV-Cache 2-stage EVOI, protocol
├── src/structvoi/
│   ├── core/
│   │   ├── belief.py              # Legal-set joint prior (EM) & Poisson-Binomial length-coupled belief (Set-F1)
│   │   ├── calibration.py         # Bidirectional polarity debiasing & conditional residual likelihood-ratio calibrator
│   │   ├── evoi.py                # Exact closed-form EM Hockey-Stick EVOI, exact 2*K_max Set-F1 EVOI, KV-Cache 2-stage controller
│   │   └── decoder.py             # Exact MAP & exact GFM Set-F1 structured decoders (+ constraint solver)
│   ├── baselines/
│   │   └── methods.py             # SC@K, CISC, CW-Set-MBR, Static GFM, Max-Entropy, Random, Direct-2Head, SEVRA, Cheap-Check, DDRG
│   ├── data/
│   │   ├── fetch.py               # Official raw benchmark downloader with SHA-256 verification
│   │   └── splits.py              # MinHash near-duplicate clustering, GroupSplit, Sealed Vault isolation, KB leakage audit
│   ├── llm/
│   │   └── engine.py              # Frozen LLM multi-trajectory sampler & KV-Cache prefix-sharing atomic probe runner
│   └── eval/
│       └── blind_eval.py          # Read-only sealed evaluator: EM/F1/Jaccard, W->R, R->W, 3-way error decomposition, Bootstrap CI, Holm
├── notebooks/
│   └── run_colab_a100.ipynb       # Self-contained Colab A100 runner with Drive checkpointing & latency benchmarking
├── scripts/
│   └── build_colab_notebook.py    # Deterministic generator for the self-contained Colab notebook
└── tests/
    ├── test_theorems.py           # Exact numerical verification of Theorems 1, 2, 3 against 2^m brute force
    └── test_cleanroom_pipeline.py # End-to-end zero-leakage split, calibration, KV-Cache EVOI, and blind evaluator tests
```

## Quick Verification (Local CPU)

```bash
pip install -e ".[dev]"
pytest -v
```
