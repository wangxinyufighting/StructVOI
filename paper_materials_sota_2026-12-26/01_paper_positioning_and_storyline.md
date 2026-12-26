# 01. Paper Positioning, Storyline, Related Work & Rebuttal Arsenal

---

## 1. Title Candidates

1. **Primary (ICML / NeurIPS / ICLR / ACL Main)**:  
   ***Which Atoms Matter? Exact Value-of-Information Control for Structured LLM Verification***
2. **Alternative (Systems + Theory Emphasis)**:  
   ***Beyond Model Routing: Exact Value-of-Information Control for KV-Cached Atomic LLM Verification***
3. **Chinese Thesis Chapter 4 Title**:  
   **《面向结构化大模型决策的精确信息价值控制与自适应原子验证方法》**（或结合中医主线：《面向中医智能体的结构化决策信息价值评估与自适应原子验证方法》）

---

## 2. Camera-Ready Abstract Draft

### English Version (Ready for Conference Submission)

> Test-time verification and weak-to-strong routing have emerged as primary levers for improving Large Language Model (LLM) reliability under latency budgets. However, existing controllers—such as `AutoMix`, `RouteLLM`, `SEVRA`, and `Cheap-Check`—make **coarse whole-answer decisions** (accepting a weak draft or regenerating the entire output with a strong model), which are fundamentally bounded by the convex hull of single-pass weak and strong solvers. Conversely, claim-level verification methods (e.g., `CoVe`, `SelfCheckGPT`) verify candidate items heuristically without modeling **structured set utility**, **solver–verifier correlation**, or **Transformer KV-Cache economics**, often triggering harmful Right-to-Wrong ($R \to W$) flips.
>
> We introduce **StructVOI**, a principled, training-free decision-theoretic framework for adaptive atomic verification of frozen LLMs on combinatorial set decisions. StructVOI rests on three clean pillars: (1) **Exact Structured EVOI Theory**, deriving closed-form Hockey-Stick ($E_\gamma$) divergence EVOI for Closed-Set Exact Match, an exact $O(K_{\max})$ polynomial collapse over $2^m$ subsets for Open-Set Set-F1 via Poisson-Binomial order invariance, an $O(1)$ zero-EVOI pruning certificate that subsumes scalar two-threshold policies at $m=1$, and a Three-Way Error Decomposition characterizing the Support-Deficit phase transition; (2) **Orthogonalized Asymmetric Bilateral Residual Calibration**, which cancels constant Yes/No bias, learns per-polarity residual weights with a fixed prior offset to prevent echo-chamber collinearity leakage, and constructs an exact Radon-Nikodym likelihood-ratio quadrature ($\mathbb{E}_{P_0}[\hat{\ell}] \equiv 1$); and (3) **Hardware-Grounded KV-Cache Two-Stage Amortization**, which aligns full-context ChatML prefixes via bit-exact token LCP and amortizes the shared prefill latency across sequential boundary probes.
>
> Evaluated under a strict zero-contamination clean-room protocol across **26 tracks, 7 benchmarks** (`CMB-Multi`, `MultiRC`, `TruthfulQA-MC2`, `MMLU-Pro`, `PTM-Single`, `PTM-Multi`, `QAMPARI`), **6 frozen LLM families/scales** (`1.7B–14B`), and **18 baselines (2021–2026)**, StructVOI outperforms equal-latency `AutoMix` (NeurIPS'24) and `RouteLLM` (ICLR'25) by **+5.74 to +11.11 pts** on `TruthfulQA-MC2` (surpassing 100% `Full-Strong` by **+2.68 pts while 41% faster**), breaks the unlimited-budget 100%-Strong convex-hull ceiling on **9/9 cross-scale multi-select tracks** by **+1.12 to +6.00 pts**, delivers significant same-model and RAG gains (`+2.75` to `+4.00` pts) where routers yield zero or negative gain, and empirically validates our theoretical Support-Deficit phase diagram.

### Chinese Version (中文摘要草稿，适配学位论文第四章)

> 测试时验证（Test-Time Verification）与弱强模型路由（Weak-to-Strong Routing）已成为在有限推理延迟下提升大语言模型（LLM）可靠性的关键手段。然而，现有代表性方法（如 `AutoMix`、`RouteLLM`、`SEVRA`、`Cheap-Check`）均在**整答案粒度**上决策，其性能上限严格受制于弱模型与强模型单次生成的凸包边界；另一方面，细粒度验证方法（如 `CoVe`、`SelfCheckGPT`）依赖启发式选择且忽视结构化集合效用、生成–验证相关性与 Transformer KV-Cache 硬件开销，极易诱发“对改错（$R \to W$）”负增益。
>
> 为此，本文提出 **StructVOI**——一种面向冻结 LLM 组合集合决策的精确信息价值（EVOI）自适应原子验证框架，包含三大核心支柱：（1）**精确结构化 EVOI 理论**：针对闭集精确匹配（EM）推导出基于 Hockey-Stick（$E_\gamma$）散度的闭式 EVOI 公式；针对开集集合 F1 证明泊松二项序不变性，将 $2^m$ 指数动作空间精确坍缩至 $O(K_{\max})$ 多项式复杂度；建立 $O(1)$ 零价值剪枝判据（在 $m=1$ 时精确退化为 ICML'26 `Cheap-Check` 双阈值策略）及三项无重叠误差分解定理；（2）**正交非对称双向残差校准**：消除肯定/否定词面偏置，在固定先验偏置下学习双向残差斜率并构建严格满足 $\mathbb{E}_{P_0}[\hat{\ell}]=1$ 的 Radon-Nikodym 逆倾向求积，从根源阻断同源回音室效应；（3）**硬件感知两段式 KV-Cache 摊销控制**：基于严格词元级最长公共前缀（LCP）实现全上下文 ChatML 共享前缀缓存，以实测 GPU 延迟比 $c_{\text{sf}}=\bar{t}_{\text{suffix}}/t_{\text{prefill}}$ 驱动两段式准入与早停。
>
> 在严格零污染洁净室协议下，我们在 **7 个基准、26 条赛道、6 个模型家族/规模（1.7B–14B）及 18 个 2021–2026 顶会基线**上完成盲测。实验表明：在严格等延迟（`bs=1`）下，StructVOI 在 `TruthfulQA-MC2` 上领先 `AutoMix` 和 `RouteLLM` 达 **+5.74～+11.11 个百分点**，并以少 41% 的延迟反超全量强模型 **+2.68%**；在全部 **9/9 条跨规模多选赛道**上突破强模型 100% 路由凸包上限 **+1.12～+6.00%**；在同模型与 RAG 场景取得最高 **+4.00%** 的显著提升，并完整验证了支撑缺失相变理论边界。

---

## 3. Core Storyline & Paper Narrative Arc (Section 1: Introduction)

1. **Hook — The Combinatorial Verification Bottleneck**:
   Real-world high-stakes LLM tasks—multi-label clinical QA (`CMB-Multi`), multi-answer reading comprehension (`MultiRC`), multi-true factuality (`TruthfulQA-MC2`), herbal prescription synthesis (`PTM`), and multi-entity QA (`QAMPARI`)—require selecting a **structured subset** $a \subseteq \mathcal{V}(x)$ from up to $2^m$ legal combinations rather than a single scalar string.
2. **Two Structural Failures of Current Test-Time Scaling & Verification**:
   - **Failure Mode A (Whole-Answer Routing Convex-Hull Ceiling)**: Model routers (`AutoMix` NeurIPS'24, `RouteLLM` ICLR'25, `FrugalGPT` TMLR'24, `Derailer-Rerailer` ACL'25, `SEVRA` 2026, `Cheap-Check` ICML'26) treat each answer as an indivisible black box. Even with an oracle router and **unlimited latency**, their accuracy is strictly bounded above by $\max(U_{\text{weak}}, U_{\text{strong}})$ on any query where both models err on different atoms—and they provide **zero benefit** in same-model or RAG settings where no stronger generator is available.
   - **Failure Mode B (Heuristic Atomic Probing & Echo-Chamber Harm)**: Claim-level verifiers (`CoVe` ACL'24, `SelfCheckGPT` EMNLP'23, Max-Entropy probing) ignore three realities: (i) *decision-boundary structure* (Theorem 3.1 proves a maximum-entropy atom $p_v=0.5$ can have identically **zero** EVOI while a lower-entropy boundary atom flips the optimal set), (ii) *solver–verifier correlation* (updating a belief with naive independent Bayes double-counts shared pretraining priors and causes catastrophic $R \to W$ flips), and (iii) *KV-Cache asymmetry* (paying full prefill $C_{\text{prefill}}$ for a single probe is wasteful, whereas amortizing $C_{\text{prefill}}$ across $k$ shared-prefix suffix probes unlocks massive accuracy per millisecond).
3. **Our Solution (`StructVOI`)**:
   Instead of throwing away the weak solver's multi-trajectory belief or blindly probing all draft claims, StructVOI performs **exact Bayesian Expected Value of Information (EVOI) control over individual candidate atoms**, combining calibrated weak-solver posteriors with orthogonalized cross-model or evidence-grounded atomic likelihood ratios under a shared KV-Cache prefix. Because each verified atom updates the **joint structured posterior** across $2^m$ subsets, StructVOI acts as a *structured Bayesian synthesizer*—recovering ground-truth subsets that **neither the weak solver nor the strong solver generated in a single pass**!

---

## 4. Four Crisp Contributions (Ready for Sec 1 Bullet List)

1. **Exact Structured EVOI Theory & Complexity Collapse (Theorems 1–3)**: We derive the exact closed-form Hockey-Stick ($E_\gamma$) divergence EVOI for arbitrary constrained Closed-Set Exact Match (Theorem 1.2) and prove Poisson-Binomial order invariance for Open-Set Set-F1, collapsing exponential $2^m$ EVOI integration exactly to $2K_{\max}$ candidate lines computable in $O(K_{\max})$ time (Theorem 1.3). We further establish an $O(1)$ zero-EVOI pruning certificate that subsumes scalar two-threshold verification (`Cheap-Check`, ICML'26) at $m=1$ (Theorem 2), prove constructive separation from Max-Entropy (Theorem 3.1), and derive a Three-Way Error Decomposition characterizing the Support-Deficit phase transition (Theorem 3.2).
2. **Anti-Echo-Chamber Orthogonalized Bilateral Calibration**: We prove constant surface-token bias cancellation via bidirectional polarity probing, introduce fixed-offset orthogonalized asymmetric bilateral residual calibration ($w_{\text{inc}}, w_{\text{exc}} \ge 0$) that eliminates Ridge collinearity leakage under solver–verifier correlation, and construct an exact Radon-Nikodym inverse-propensity quadrature satisfying $\mathbb{E}_{P_0}[\hat{\ell}] = 1$ identically without crushing high-confidence tail likelihood ratios.
3. **Hardware-Grounded KV-Cache Two-Stage Amortization**: We formalize Transformer prefix-caching verification economics ($C(k) = C_{\text{prefill}} + k\,c_{\text{suffix}}$) with bit-exact token-level LCP ChatML full-context alignment and design a two-stage controller (amortized batch entry gate + sunk-prefill sequential stopping loop) grounded in real GPU wall-clock latency ratios.
4. **Zero-Contamination 26-Track Benchmark Suite & Empirical Breakthroughs**: Under a strict SHA-256 + MinHash LSH (`J >= 0.70`) + physically isolated `sealed_vault/` protocol across 7 benchmarks, 6 model families (`1.7B–14B`), and 18 published 2021–2026 baselines (with matched `bs=1` latency calibration), StructVOI outperforms equal-latency `AutoMix` & `RouteLLM` by up to **+11.11 pts**, breaks the unlimited-budget 100%-Strong ceiling on **9/9 cross-scale multi-select tracks** (up to **+6.00 pts**), succeeds in same-model & RAG regimes, and transparently maps both single-choice (`MMLU-Pro`) and severe open-set support-deficit (`QAMPARI`) theoretical boundaries.

---

## 5. Related Work Positioning Matrix (Section 2)

| Paradigm / Method | Venue | Granularity | Structured Set Utility | Correlation Calibrated | KV-Cache Amortized | Breaks 100%-Strong Ceiling? | Same-Model / RAG Gain? |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `SC@K` (Wang et al.) | ICLR 2023 | Whole-Set | Heuristic vote | N/A | N/A | No | Base only |
| `Adaptive-Consistency` (Aggarwal et al.) | EMNLP 2023 | Whole-Set | Dirichlet stop | N/A | N/A | No | Speedup only |
| `CISC` (Taubenfeld et al.) | ACL 2025 Findings | Whole-Set | Conf-weighted | No | N/A | No | Minor |
| `Self-Certainty` (Kang et al.) | NeurIPS 2025 | Whole-Set | Sharp certainty | No | N/A | No | Minor |
| `CW-Set-MBR` (Eikema'21 / Suzgun'23) | EACL'21 / ACL'23 | Whole-Set | Set-F1 MBR | No | N/A | No | Static only |
| `SelfCheckGPT` (Manakul et al.) | EMNLP 2023 | Atomic | Disagreement | No | No | No | Vulnerable to $R{\to}W$ |
| `CoVe` (Dhuliawala et al.) | ACL 2024 Findings | Atomic (Draft) | Draft-only | No | No | No | Misses unselected atoms |
| `FrugalGPT` (Chen et al.) | TMLR 2024 | Whole-Answer | Cascade score | No | No | **No** (Convex hull) | No |
| `AutoMix` (Aggarwal et al.) | NeurIPS 2024 | Whole-Answer | POMDP router | Self-verif only | No | **No** (Convex hull) | No (0% / degrades) |
| `RouteLLM` (Ong et al.) | ICLR 2025 | Whole-Answer | Win-prob router | Preference clf | No | **No** (Convex hull) | No (0% / degrades) |
| `Derailer-Rerailer` (Wan et al.) | ACL 2025 Findings | Whole-Answer | Instability gate | No | No | **No** (Convex hull) | No |
| `Cheap-Check` (Kiyani et al.) | ICML 2026 Spotlight | Whole-Answer | Scalar 2-thresh | Yes ($m=1$) | No | **No** (Convex hull) | No |
| `SEVRA` (Dip et al.) | arXiv 2026 | Whole-Answer | Recov gate | OOF clf | No | Rarely (high CoT ms) | Often degrades EM |
| **StructVOI (Ours)** | **This Work** | **Exact Atomic** | **Exact EM & F1** | **Ortho + R-N** | **2-Stage LCP** | **YES (9/9 Multi-Select)** | **YES (+2.75 to +4.00)** |

---

## 6. Anticipated Reviewer Questions & Pre-Emptive Rebuttal Arsenal

- **Q1: "Why does StructVOI beat `AutoMix` (NeurIPS'24) and `RouteLLM` (ICLR'25) even beyond their 100%-Strong ceiling?"**
  - *Answer*: On combinatorial multi-select tasks ($|\mathcal{A}(x)| = 2^m - m - 1$), single-pass greedy decoding of a 14B strong model commits autoregressively to a single option string without marginalizing uncertainty across individual options. In contrast, StructVOI fuses the weak model's calibrated multi-trajectory joint prior ($K=10$) with **orthogonalized, full-context atomic likelihood ratios** from the strong model, then runs **exact global MAP/GFM Bayes decoding**. This produces a true cross-model Bayesian ensemble over subsets—exceeding the standalone strong model on **9/9** cross-scale multi-select tracks (`+1.12` to `+6.00` pts) while also dominating `AutoMix-LatMatched` and `RouteLLM-LatMatched` by `+5.74` to `+11.11` pts at exact matched `bs=1` GPU latency!
- **Q2: "On `MMLU-Pro` (10-option single-choice), why does `Full-Strong` (47.62%) beat `StructVOI-High` (44.00%)?"**
  - *Answer*: This is an insightful and mathematically transparent **architectural boundary**, not a flaw. On mutually exclusive single-choice ($|Y|=1$), a single autoregressive forward pass of `Full-Strong` computes a joint 10-way softmax over `A..J` simultaneously in 246 ms (`47.62%`), whereas binary per-option atomic probes score each option independently against Yes/No (standalone `argmax(z) = 42.33%`). Even under this disadvantageous probe ceiling, StructVOI still lifts `3B` from `35.62% → 44.00%` (`+8.38`) and `1.7B` from `30.00% → 42.50%` (`+12.50`), beating **every atomic verification baseline** (`CoVe`, `SelfCheckGPT`, `Max-Entropy`, `Direct-2Head-MLP`). Whenever decisions are combinatorial sets ($|Y| \ge 1$, output space $2^m$), StructVOI cleanly beats `Full-Strong` and `AutoMix`.
- **Q3: "Why are gains on `PTM` and `QAMPARI` smaller than on closed-set benchmarks?"**
  - *Answer*: Theorem 3.2 predicts this exact **Support-Deficit Phase Transition** before running a single probe! On `QAMPARI`, closed-book `Support Deficit = 88.34%` (the candidate union of 10 base trajectories covers only `11.66%` oracle F1); on `PTM-Multi`, `Support Deficit = 70.06%`. Pure verification over $\mathcal{V}(x)$ is mathematically upper-bounded by $U_{\mathcal{V}}^*$. Crucially, while naive verifiers (`SEVRA-Always`, `Ext-MaxEntropy`, `CoVe`) suffer significant **negative flips** (`-0.78` to `-2.12` pts) in this regime, StructVOI maintains **strict zero-harm protection** (`+0.07` to `+0.34` pts) AND unlocks massive gains (`19.13% → 31.05%` Set-F1 on `PTM-Single`) once Track III retrieval expands candidate support—directly confirming Theorem 3.2!
- **Q4: "Why use Orthogonalized Offset Residual Calibration instead of joint logistic regression $\eta_1(p, z) - \eta_0(p)$?"**
  - *Answer*: We explicitly ablated unorthogonalized joint logistic calibration (`eta_1 - eta_0`) during development and found it degraded EM by `-0.6%` to `-1.6%` on 7/9 closed-set tracks. The mathematical reason is **partial-subset scale distortion**: when joint regression learns prior coefficient $c_p < a_1$ due to collinearity with $z$, subtracting $\eta_0$ adds a spurious $(c_p - a_1)\operatorname{logit}(p_v)$ dampening term *only* to probed atoms while unprobed atoms keep weight $1.0$, corrupting cross-atom probability comparison in global MAP decoding. Orthogonalizing $z^{\perp} = z - \hat{\mathbb{E}}[z \mid \operatorname{logit}(p_v)]$ and keeping the prior offset fixed guarantees zero collinearity leakage and exact scale invariance between probed and unprobed atoms.
- **Q5: "How much calibration data is required, and does latency accounting fairly compare batched vs. serial serving?"**
  - *Answer*: Calibration fits only 5 closed-prior scalars + 3 residual logistic weights strictly on `calib_train` (as few as `100–118` examples on `PTM-Multi` and `TruthfulQA-MC2`, `400` on larger benchmarks; `< 0.5s` CPU runtime, zero LLM fine-tuning). For latency fairness, on `TruthfulQA-MC2` and `MMLU-Pro`, every baseline (`Full-Strong`, `AutoMix-LatMatched`, `RouteLLM-LatMatched`, `SEVRA`) is calibrated using **identical `batch_size=1` serial GPU latency** (`serial_latency_ms` over 12 stratified prompts) matching `PrefixCachedAtomicVerifier`, eliminating batch-amortization bias.
