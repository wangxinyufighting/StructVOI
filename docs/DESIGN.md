# StructVOI Formal Design & Mathematical Specification

**Title**: *Which Atoms Matter? Exact Value-of-Information Control for Structured LLM Verification*  
**Targets**: ACL / EMNLP Main (Primary) · ICLR / ICML / NeurIPS (Theory-Hardened Track)  
**Thesis Mapping**: Chapter 4 — 《面向中医智能体的结构化决策信息价值评估与自适应原子验证方法》

---

## 1. Problem Formulation: Structured Combinatorial Decisions

Given input $x$, an active candidate universe $\mathcal{V}(x)$ of size $m = |\mathcal{V}(x)|$, a legal action space $\mathcal{A}(x) \subseteq 2^{\mathcal{V}(x)}$ encoding structural constraints (cardinality bounds, pairwise exclusions/incompatibilities), and a bounded set utility $U: \mathcal{A}(x) \times 2^{\mathcal{V}(x)} \to [0, 1]$:

- **Closed-Set Multi-Selection (Exact Match)**: $U_{\text{EM}}(a, Y) = \mathbb{I}(a = Y)$ over legal subsets $\mathcal{A}(x)$ (e.g., $|a| \ge 2$ on `CMB-Multi`, variable-length multi-select on `MultiRC`).
- **Open-Set Combinatorial Selection (Set-F1)**: $U_{\text{F1}}(a, Y) = \frac{2|a \cap Y|}{|a| + |Y|}$ (and multi-reference average $\bar{U}(a, \mathcal{Y}_x)$ with Jaccard anti-union-cheating audit) over $\mathcal{V}(x)$ induced by the union of $K$ base LLM trajectories (and optional matched retrieval candidates in Track III), e.g., `PTM`, `QAMPARI`.

Let $b_t$ denote the current calibrated belief state over $Y$ after $t$ atomic verification queries. The Bayes-optimal structured decision is:
$$a^*(b_t) \in \arg\max_{a \in \mathcal{A}(x)} \mathbb{E}_{Y \sim b_t}[U(a, Y)], \qquad V(b_t) := \max_{a \in \mathcal{A}(x)} \mathbb{E}_{Y \sim b_t}[U(a, Y)].$$

---

## 2. Exact Structured EVOI Theory

Suppose probing atom $v \in \mathcal{V}(x)$ yields a calibrated scalar signal $z_v$ with conditional densities $P_1(z) = P(z_v \mid y_v = 1, b_t)$ and $P_0(z) = P(z_v \mid y_v = 0, b_t)$, likelihood ratio $\ell(z) = P_1(z)/P_0(z)$, under atomic sufficiency $Z_v \perp Y_{-v} \mid (Y_v, b_t)$. Define for each $a \in \mathcal{A}(x)$:
$$\alpha_v(a; b_t) := p_v\,\mathbb{E}_{b_t}[U(a, Y) \mid y_v = 1], \qquad \beta_v(a; b_t) := (1 - p_v)\,\mathbb{E}_{b_t}[U(a, Y) \mid y_v = 0],$$
where $p_v = P_{b_t}(y_v = 1)$ so that $\mathbb{E}_{b_t}[U(a, Y)] = \alpha_v(a; b_t) + \beta_v(a; b_t)$.

### Theorem 1 (Exact Structured EVOI & Polynomial Collapse over $2^m$ Sets)

1. **General Identity**: For any utility $U(a, Y)$, the normalizing constant $P(z_v \mid b_t) = p_v P_1(z_v) + (1-p_v) P_0(z_v)$ cancels identically under expectation:
   $$\operatorname{EVOI}(v \mid b_t) = \int \max_{a \in \mathcal{A}(x)} \big(\alpha_v(a; b_t) P_1(z) + \beta_v(a; b_t) P_0(z)\big)\,dz \;-\; V(b_t).$$

2. **Exact Closed-Form EM EVOI (Hockey-Stick $f$-Divergence)**: For $U_{\text{EM}}(a, Y) = \mathbb{I}(a = Y)$, let $M_v^+ = \max_{a \in \mathcal{A}: v\in a} b_t(a)$ and $M_v^- = \max_{a \in \mathcal{A}: v\notin a} b_t(a)$. With asymmetric $R\to W$ risk aversion $\lambda \ge 0$ (penalizing harmful flips by $1 + \lambda$):
   $$\operatorname{EVOI}_{\text{EM}}^{(\lambda)}(v \mid b_t) = \begin{cases} M_v^- \cdot E_{(1+\lambda) M_v^+/M_v^-}(P_0 \| P_1), & \text{if } M_v^+ \ge M_v^-, \\ M_v^+ \cdot E_{(1+\lambda) M_v^-/M_v^+}(P_1 \| P_0), & \text{if } M_v^- > M_v^+, \end{cases}$$
   where $E_\gamma(P \| Q) := \int (P(z) - \gamma Q(z))_+\,dz$ is the exact Hockey-Stick ($E_\gamma$) divergence.

3. **Exact Polynomial Collapse for Open-Set F1**: Under an independent-marginal Poisson-Binomial belief over $Y \subseteq \mathcal{V}(x)$ ($S = \sum_{u \in \mathcal{V}} Y_u$), for any target cardinality $k \in \{1, \dots, K_{\max}\}$ and any $u_1, u_2 \neq v$, the conditional GFM weight $w_u^{(y_v)}(k) = p_u\,\mathbb{E}\!\left[\frac{2}{k + y_v + 1 + S_{-\{u,v\}}}\right]$ satisfies:
   $$w_{u_1}^{(y_v)}(k) - w_{u_2}^{(y_v)}(k) = 2(p_{u_1} - p_{u_2})\,\mathbb{E}\!\left[\frac{1}{k + y_v + 1 + S_{-\{u_1,u_2,v\}}}\right] > 0 \iff p_{u_1} > p_{u_2}$$
   (the cross term $p_{u_1} p_{u_2}$ cancels identically). Consequently, for *every* cardinality $k$ and *every* verifier score $z_v \in \mathbb{R}$, the optimal subset excluding $v$ is strictly $a_k^{(-v)} = \operatorname{Top-}k(\mathcal{V}\setminus\{v\})$ and the optimal subset including $v$ is strictly $a_k^{(+v)} = \{v\} \cup \operatorname{Top-}(k-1)(\mathcal{V}\setminus\{v\})$. Thus the $2^m$-action maximum inside $\operatorname{EVOI}_{\text{F1}}(v \mid b_t)$ collapses **exactly** to the upper envelope of at most $2 K_{\max}$ lines in $\ell(z)$, computable in $O(K_{\max} \log K_{\max})$ time.

### Theorem 2 (Necessary & Sufficient Gain Criterion, Echo-Chamber Collapse, & Exact Pruning)

1. **Zero-Harm Guarantee**: Under calibrated conditional likelihoods $(P_1, P_0)$, $\operatorname{EVOI}(v \mid b_t) \ge 0$ always by Jensen's inequality. Negative net gain ($R \to W > W \to R$) arises *only* from likelihood-ratio overconfidence / ignored solver-verifier correlation or non-Bayesian rewriting.
2. **Exact Positive-Gain Threshold (Subsuming ICML'26 Spotlight `Cheap-Check`)**: Under risk aversion $\lambda$ and cost $\eta C(v)$, verifying $v$ has strictly positive risk-adjusted net value iff:
   - Structural runner-up mass is non-zero;
   - The verifier's essential likelihood-ratio sharpness strictly crosses the risk-adjusted belief odds ratio ($\operatorname{ess\,inf}\ell(z) < \frac{M_v^-}{(1+\lambda)M_v^+}$ for $v \in a^*$, symmetrically for $v \notin a^*$);
   - The resulting Hockey-Stick divergence exceeds normalized query cost.
   In the scalar degenerate case $m = 1$ with an ideal strong verifier, this recovers the two-threshold policy of Kiyani et al. (ICML 2026).
3. **Zero-EVOI Exact Pruning Certificate**: If calibrated $\ell(z) \in [\ell_{\min}, \ell_{\max}]$, any atom violating the sharpness inequality above has $\operatorname{EVOI}^{(\lambda)}(v \mid b_t) \equiv 0$ identically and is pruned in $O(1)$.

### Theorem 3 (Suboptimality of Marginal Entropy & Three-Way Error Decomposition)

1. **Entropy vs. EVOI Separation**: There exist belief states where an atom $v$ with maximum marginal entropy ($p_v = 0.5$) has $\operatorname{EVOI}(v \mid b) = 0$ identically, while a lower-entropy boundary atom $v'$ ($p_{v'} \neq 0.5$) has strictly positive $\operatorname{EVOI}(v' \mid b) > 0$.
2. **Exact Non-Overlapping Gap Decomposition**:
   $$U_{\max} - U(a_0) = \underbrace{(U_{\max} - U_{\mathcal{V}}^*)}_{\text{Support Deficit}} + \underbrace{(U_{\mathcal{V}}^* - U_{\text{oracle}}^*(T))}_{\text{Budget Deficit}} + \underbrace{(U_{\text{oracle}}^*(T) - U(a_T))}_{\text{Verifier Calibration \& Noise Gap}} + \underbrace{(U(a_T) - U(a_0))}_{\text{Achieved Verification Gain}}.$$

---

## 3. LLM-Specific Mechanisms

1. **Bidirectional Polarity-Debiased Atomic Probe**: For every atom $v$ (both additions and deletions), share the KV-Cache prefix of $(x, E(x,v))$ and query affirmative (`Include?`) minus negative (`Exclude?`) next-token log-odds:
   $$z_v = \tfrac{1}{2}\Big[\log\frac{P_{\text{inc}}(\text{Yes}\mid x,v,E)}{P_{\text{inc}}(\text{No}\mid x,v,E)} - \log\frac{P_{\text{exc}}(\text{Yes}\mid x,v,E)}{P_{\text{exc}}(\text{No}\mid x,v,E)}\Big].$$
   Constant Yes/No surface-token bias cancels identically.
2. **Orthogonalized Offset Residual Likelihood-Ratio Calibration (Anti-Echo-Chamber)**:
   Because a frozen LLM verifier shares pretraining priors with the solver's $K$ trajectories, raw $z_v$ is strongly collinear with base vote marginal $p_v$ (naive joint Ridge regression leaks prior weight onto $w_z$). On `calib_train`, we first fit a calibrated prior offset $\hat{\eta}_{\text{prior}}(p_v) = a_0 + a_1 \operatorname{logit}(p_v)$, orthogonalize $z_v^{\perp} = z_v - \hat{\mathbb{E}}[z_v \mid \operatorname{logit}(p_v)]$, and fit a fixed-offset residual logistic model:
   $$\operatorname{logit}\hat{P}_{\text{post}}(y_v=1 \mid p_v, z_v) = \hat{\eta}_{\text{prior}}(p_v) + b_0 + w_z z_v^{\perp} \implies \log \hat{\ell}(z_v \mid p_v) = b_0 + w_z z_v^{\perp}.$$
   When same-model self-probing carries zero incremental conditional information ($z_v^{\perp}$ is pure noise), $w_z \to 0$ cleanly without collinearity leakage, so $\hat{\ell} \to 1 \implies \operatorname{EVOI} \to 0$ automatically (zero harmful flips).
3. **KV-Cache Two-Stage Amortized Cost Control**:
   Because Transformer prefix caching makes the first probe on problem $x$ pay a large fixed prefill cost $C_{\text{prefill}}(x)$ while subsequent probes share the cached KV prefix at tiny suffix cost $c_{\text{suffix}} \ll C_{\text{prefill}}$:
   - **Stage 1 (Amortized Entry Gate)**: Open prefix cache on $x$ iff there exists a batch size $k \in \{1, \dots, T_{\max}\}$ whose conservative subadditive batch EVOI estimate exceeds total amortized cost:
     $$\max_{1 \le k \le T_{\max}} \Big[\widehat{\operatorname{EVOI}}_{\text{batch}}(v_{(1:k)} \mid b_0) - \eta\big(C_{\text{prefill}}(x) + k\,c_{\text{suffix}}\big)\Big] > 0.$$
   - **Stage 2 (Sunk-Prefill Sequential Loop)**: Once the prefix KV-Cache is resident, stop as soon as $\max_{v \notin S_{t-1}} \operatorname{EVOI}^{(\lambda)}(v \mid b_{t-1}) \le \eta\,c_{\text{suffix}}$.
4. **Unified Test-Time Compute Scaling Comparison**: Compare equal total-token / GPU-latency budgets across (a) increasing base trajectory count $K$, (b) whole-answer selective rewriting (`SEVRA`, `Cheap-Check`), (c) trace-disagreement local repair (`DDRG`), and (d) KV-Cache amortized `StructVOI`.

---

## 4. Three-Track Clean-Room Experimental Protocol

- **Track I (Same-Model Closed-Book)**: Solver = Verifier (`Qwen3-4B`, `Qwen3-8B`, `Llama-3.1-8B`), $E = \varnothing$.
- **Track II (Cross-Model Weak-to-Strong Closed-Book)**: Light solver (`Qwen3-4B` / `Qwen3-8B`) + Strong/Cross-family verifier (`Qwen3-14B` / `Llama-3.1-8B`), $E = \varnothing$.
- **Track III (Matched-Evidence RAG/KB)**: Identical leakage-filtered evidence $E(x)$ passed to `StructVOI` and all baselines.
- **Benchmarks**: `CMB-Multi` (TCM Closed-Set), `MultiRC` (EN Closed-Set), `PTM` (TCM Open-Set, single-ref & multi-ref separate), `QAMPARI` (EN Open-Set).
- **Zero-Contamination Protocol**: Fresh official downloads -> `raw_sha256.json` -> Char-3gram MinHash clustering (`J >= 0.70`) -> Cluster-level `GroupSplit` (`calib_train` / `dev` / `sealed_test`) -> Sealed Vault label isolation -> Single-shot test evaluation after `protocol_freeze.sha256`.
