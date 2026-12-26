# StructVOI — Paper Writing Material Kit (`SOTA v4 · 2026-12-26`)

> **Release Tag**: `sota-2026-12-26` (Commit snapshot: StructVOI SOTA v4 Clean-Room Suite)  
> **Date**: `2026-12-26`  
> **Scope**: 26 Sealed Clean-Room Experimental Tracks · 7 Public Benchmarks · 18 Baselines (2021–2026 Top Venues) · 6 Internal Ablations · 4 Camera-Ready 300-DPI Figures · Complete Proofs, LaTeX Tables & Verified BibTeX  
> **Target Venues**: ACL / EMNLP / NeurIPS / ICLR / ICML (Main Track) & Doctoral Thesis Chapter 4 (*《面向中医智能体的结构化决策信息价值评估与自适应原子验证方法》*)

---

## 1. 30-Second Executive Summary

**Problem**: Existing test-time LLM verification and model-routing methods (e.g., `AutoMix` NeurIPS'24, `RouteLLM` ICLR'25, `CoVe` ACL'24, `SEVRA` 2026, `Cheap-Check` ICML'26) operate at the **whole-answer** level or probe candidate claims via **uncalibrated heuristics** (marginal entropy / draft-only checking). On structured combinatorial decisions—where the output is a subset $a \subseteq \mathcal{V}(x)$ over $2^m$ candidates—whole-answer routing is strictly capped by the convex hull of weak and strong single-pass solvers, while uncalibrated self-probing triggers harmful Right-to-Wrong ($R \to W$) flips due to solver–verifier correlation.

**Method (`StructVOI`)**: A minimal, principled **3-pillar** decision-theoretic framework for frozen LLMs:
1. **Exact Structured EVOI Theory (Theorems 1–3)**: Proves closed-form Hockey-Stick ($E_\gamma$) divergence EVOI for Closed-Set Exact Match (Theorem 1.2), exact polynomial-time $O(K_{\max})$ collapse over $2^m$ subsets for Open-Set Set-F1 via Poisson-Binomial order invariance (Theorem 1.3), an $O(1)$ zero-EVOI pruning certificate subsuming `Cheap-Check` at $m=1$ (Theorem 2), constructive separation from Max-Entropy (Theorem 3.1), and a non-overlapping Three-Way Error Decomposition predicting the Support-Deficit phase transition (Theorem 3.2).
2. **Orthogonalized Asymmetric Bilateral Residual Calibration**: Cancels constant Yes/No token bias, learns per-polarity SNR weights $(w_{\text{inc}}, w_{\text{exc}} \ge 0)$ with fixed prior offset to eliminate solver–verifier collinearity leakage, and constructs an exact Radon-Nikodym inverse-propensity quadrature ($\mathbb{E}_{P_0}[\hat{\ell}] \equiv 1$) paired with a monotone confidence-coupled multimodal joint prior.
3. **Hardware-Grounded KV-Cache Two-Stage Amortization**: Exploits universal ChatML full-context shared-prefix KV caching (bit-exact token-level LCP alignment) via a Stage-1 amortized batch entry gate and a Stage-2 sunk-prefill sequential stopping loop driven by real GPU wall-clock latency ratios $c_{\text{sf}} = \bar{t}_{\text{suffix}} / t_{\text{prefill}}$.

**Headline Sealed-Test SOTA Results (Zero-Contamination Clean-Room Protocol)**:
- **Dominates `AutoMix` (NeurIPS'24) & `RouteLLM` (ICLR'25) at Exact Equal Latency (`bs=1`)**: On `TruthfulQA-MC2 (3B→4B)`, `StructVOI-Bal` achieves **24.90%** vs. `AutoMix-Lat` **17.62%** (**+7.28 pts**) and `RouteLLM-Lat` **19.16%** (**+5.74 pts**) at 94 ms; `StructVOI-High` achieves **34.48%** (**+22.61 pts** over base, $p=0.0002$) vs. `AutoMix-Lat-Hi` **25.29%** (**+9.20 pts**) and `RouteLLM-Lat-Hi` **23.37%** (**+11.11 pts**) at 182 ms—**surpassing 100% Full-Strong (`31.80%`, 308 ms) by +2.68 pts while running 41% faster**.
- **Breaks the Unlimited-Budget 100%-Strong Convex-Hull Ceiling on 9/9 Cross-Scale Multi-Select Tracks**: Surpasses unlimited `AutoMix / RouteLLM / Full-Strong` (`14B / 9B / 4B`) by **+1.12 to +6.00 pts** (e.g., `CMB 4B→GLM-4-9B`: **34.88%** vs. 28.88% [**+6.00**]; `MultiRC 4B→Qwen2.5-14B`: **61.12%** vs. 56.12% [**+5.00**]; `MultiRC FRESH [800:1600] 4B→Phi-4-14B`: **65.12%** vs. 61.00% [**+4.13**]; `CMB FRESH 4B→Qwen2.5-14B`: **45.38%** vs. 42.00% [**+3.38**]).
- **Works in Same-Model & RAG Settings Where Routers Fail**: Achieves **+2.75 pts** (`CMB T1 4B→4B`), **+4.00 pts** (`CMB T3 RAG 4B+bge-m3`, #1 of 18 methods, $p=0.0012$), and **+3.12 pts** (`MultiRC T1 4B→4B`, $p=0.0154$), where `AutoMix / RouteLLM` yield `0.00%` or degrade up to `-11.88 pts`.
- **Clean Scientific Boundaries Validated**: Beats all atomic baselines on 10-option mutually exclusive `MMLU-Pro` (`3B→4B`: **44.00%** vs. `Max-Ent` 43.50%, `CoVe` 36.50%, `Direct-2H` 35.88%) while transparently characterizing why single-choice ($|Y|=1$) favors 10-way softmax generation over binary atomic probes; empirically verifies Theorem 3.2's Support-Deficit phase transition across `0%` (closed-set) $\to$ `42–54%` (`PTM-Single`, **31.05%** F1 with RAG) $\to$ `70–88%` (`PTM-Multi`, `QAMPARI`).

---

## 2. Folder Directory & Writing Map

| File / Folder | Purpose | Maps to Paper Section |
| :--- | :--- | :--- |
| [01_paper_positioning_and_storyline.md](01_paper_positioning_and_storyline.md) | Title options, EN+CN Abstract, Intro narrative, 4 Contributions, Related Work matrix vs. 15 baselines, Reviewer Rebuttal FAQ | Title, Abstract, Sec 1 (Intro), Sec 2 (Related Work), Sec 6 (Limitations) |
| [02_algorithm_design_and_theorems.md](02_algorithm_design_and_theorems.md) | Complete notation, formal statements & full proofs of Theorems 1–3, Calibration & KV-Cache math, Algorithm 1 & 2 LaTeX pseudocode | Sec 3 (Method & Theory), Appendix A (Proofs) |
| [03_code_architecture_and_reproducibility.md](03_code_architecture_and_reproducibility.md) | Equation-to-code traceability table, systems optimizations (BLAS GFM, LCP KV-Cache, `bs=1` timing), 18/18 pytest ledger, reproduction commands | Sec 4 (Implementation), Appendix B (Reproducibility) |
| [04_experimental_setup_datasets_baselines.md](04_experimental_setup_datasets_baselines.md) | Clean-room anti-contamination protocol, exact SHA-256 hashes & splits for all 7 benchmarks, hardware/models, prompts, hyperparameters, all 18 baselines, statistical tests | Sec 4 (Experimental Setup), Appendix C (Prompts & Splits) |
| [05_experimental_results_and_analysis.md](05_experimental_results_and_analysis.md) | Complete verified numbers across all 26 tracks (95% CIs, $W{\to}R/R{\to}W$, ms, $p$-values), 6 analytical deep-dives, learned asymmetric polarity weights | Sec 5 (Results, Ablations & Analysis), Appendix D (Full 26-Track Tables) |
| [latex_tables.tex](latex_tables.tex) | Copy-paste `booktabs` LaTeX tables (Tables 1–5) | Main Paper & Appendix Tables |
| [references.bib](references.bib) | 22 primary-source verified BibTeX citations (2007–2026) | References (`\bibliography{references}`) |
| [figures/](figures/) | 4 camera-ready 300-DPI PNG figures + [figure_captions.md](figures/figure_captions.md) | Main Paper Figures 1–4 |
| [data_tables/](data_tables/) | `pareto_scaling_table.csv` (757 rows), `sota_v4_26tracks_summary.json`, `CLEANROOM_RESULTS.md`, and all 4 official SHA-256 / split manifests | Supplementary Data & Audit Trail |

---

## 3. Mapping to Doctoral Thesis Chapter 4 (博士学位论文第四章映射)

- **4.1 引言与问题定义**: Draw from `01_paper_positioning_and_storyline.md` (Sec 1–2) & `02_algorithm_design_and_theorems.md` (Sec 1) — framing TCM multi-symptom syndrome differentiation (`CMB-Multi`) and herbal prescription generation (`PTM-Single` / `PTM-Multi`) alongside general NLP combinatorial verification (`MultiRC`, `TruthfulQA-MC2`, `MMLU-Pro`, `QAMPARI`).
- **4.2 结构化精确信息价值（StructVOI）理论**: Directly use Theorems 1–3 and complete proofs from `02_algorithm_design_and_theorems.md`, including exact Branch-and-Bound contraindication decoding (e.g., *十八反/十九畏* pairwise incompatibility edges in `decode_open_set_gfm`).
- **4.3 面向大语言模型的残差校准与两段式 KV-Cache 摊销机制**: Use Pillar 2 & Pillar 3 + Algorithms 1 & 2 from `02_algorithm_design_and_theorems.md`.
- **4.4 零污染实验设计与评测体系**: Use the clean-room protocol, MinHash LSH deduplication, `bge-m3` leakage-audited TCM KB (`36,737` CMB / `50,287` PTM clean entries), and 18 baselines from `04_experimental_setup_datasets_baselines.md`.
- **4.5 实验结果、消融分析与理论边界验证**: Use Tables 1–5 (`05_experimental_results_and_analysis.md` + `latex_tables.tex`) and Figures 1–4 (`figures/`), emphasizing both TCM closed-set/RAG SOTA (`CMB-Multi` up to **45.38%** EM; `PTM` RAG **31.05%** Set-F1 with multi-ref Jaccard audit) and cross-domain English generalization (`TruthfulQA-MC2`, `MultiRC`, `MMLU-Pro`).
