# 02. Algorithm Design, Formal Theorems & Complete Proofs

> All equations, theorem numbers, and algorithms below correspond 1-to-1 with the verified implementation in `src/structvoi/core/` (`belief.py`, `calibration.py`, `evoi.py`, `decoder.py`) and are numerically verified to $< 10^{-12}$ precision in `tests/test_theorems.py`.

---

## 1. Notation & Structured Decision Formulation

| Symbol | Meaning |
| :--- | :--- |
| $x$ | Input query (question + passage/options + optional retrieved evidence $E(x)$) |
| $\mathcal{V}(x) = \{1, \dots, m\}$ | Active candidate atom universe ($m = |\mathcal{V}(x)|$: options A–E/A–J in closed-set; trajectory union + optional retrieved herbs/entities in open-set) |
| $Y \subseteq \mathcal{V}(x)$ | Latent ground-truth subset, encoded by indicator vector $y \in \{0, 1\}^m$ |
| $\mathcal{A}(x) \subseteq 2^{\mathcal{V}(x)}$ | Legal structured action space (e.g., $|a| \ge 2$ on `CMB-Multi`; $|a| \ge 1$ on `MultiRC`/`TruthfulQA-MC2`; $|a| = 1$ on `MMLU-Pro`; pairwise independent sets on contraindication-constrained prescriptions) |
| $U(a, Y) \in [0, 1]$ | Bounded set utility: Exact Match $U_{\text{EM}}(a, Y) = \mathbb{I}(a = Y)$ or Set-F1 $U_{\text{F1}}(a, Y) = \frac{2|a \cap Y|}{|a| + |Y|}$ |
| $b_t$ | Calibrated belief distribution over $Y$ after $t$ sequential atomic probes |
| $a^*(b_t),\; V(b_t)$ | Bayes-optimal structured action $a^*(b_t) \in \arg\max_{a \in \mathcal{A}(x)} \mathbb{E}_{b_t}[U(a, Y)]$ and value $V(b_t) := \max_{a \in \mathcal{A}(x)} \mathbb{E}_{b_t}[U(a, Y)]$ |
| $z_v,\; s_v^{\text{inc}},\; s_v^{\text{exc}}$ | Verifier atomic probe log-odds (bidirectional, affirmative inclusion, negative exclusion) |
| $P_1(z), P_0(z),\; \ell(z)$ | Calibrated conditional verifier densities $P(z_v \mid y_v=1, b_t)$, $P(z_v \mid y_v=0, b_t)$, and likelihood ratio $\ell(z) = P_1(z)/P_0(z)$ |
| $\lambda \ge 0,\; \eta \ge 0$ | Asymmetric $R \to W$ risk-aversion weight ($\lambda$) and latency-to-utility trade-off multiplier ($\eta$) |
| $C_{\text{prefill}}(x),\; c_{\text{suffix}}$ | Hardware KV-Cache prefill cost (paid once per query $x$) and incremental suffix probe cost ($c_{\text{suffix}} \ll C_{\text{prefill}}$) |

### Bayes-Optimal Structured Decoding
1. **Closed-Set EM (`decode_closed_set_map`)**: Over legal sets $\mathcal{A}(x)$, $\mathbb{E}_{b_t}[U_{\text{EM}}(a, Y)] = b_t(a)$, so $a^*(b_t) = \arg\max_{a \in \mathcal{A}(x)} b_t(a)$ and $V(b_t) = \max_{a \in \mathcal{A}(x)} b_t(a)$.
2. **Open-Set Set-F1 (`decode_open_set_gfm`)**: Under independent calibrated marginals $p_u = P_{b_t}(y_u = 1)$ with $S = \sum_{u=1}^m Y_u$ following a Poisson-Binomial distribution, for any non-empty subset $a$ of cardinality $k = |a|$:
   $$\mathbb{E}_{b_t}[U_{\text{F1}}(a, Y)] = \sum_{u \in a} w_u(k), \qquad w_u(k) := p_u\,\mathbb{E}_{b_t}\!\left[\frac{2}{k + 1 + S_{-u}}\right], \quad S_{-u} = \sum_{j \neq u} Y_j.$$
   For unconstrained sets, $w_u(k)$ is strictly monotone in $p_u$ (proved below in Theorem 1.3), so the optimal size-$k$ subset is strictly $\operatorname{Top-}k(\mathcal{V})$. When pairwise incompatibility edges $E_{\text{incompat}}$ exist (e.g., TCM *十八反/十九畏* herb contraindications), `decode_open_set_gfm` solves the exact cardinality-$k$ Maximum-Weight Independent Set via Branch-and-Bound in sub-millisecond time.

---

## 2. Pillar 1: Exact Structured EVOI Theory & Complete Proofs

Suppose probing atom $v \in \mathcal{V}(x)$ yields signal $z_v$ satisfying **atomic conditional sufficiency** $Z_v \perp Y_{-v} \mid (Y_v, b_t)$, so that observing $z_v$ updates the posterior over any subset $Y$ via exact Bayes' rule:
$$b_t(Y \mid z_v) = \frac{b_t(Y)\big(\mathbb{I}(v \in Y) P_1(z_v) + \mathbb{I}(v \notin Y) P_0(z_v)\big)}{P(z_v \mid b_t)}, \qquad P(z_v \mid b_t) = p_v P_1(z_v) + (1 - p_v) P_0(z_v),$$
where $p_v = P_{b_t}(y_v = 1)$. For each legal action $a \in \mathcal{A}(x)$, define the two non-negative linear coefficients:
$$\alpha_v(a; b_t) := p_v\,\mathbb{E}_{b_t}[U(a, Y) \mid y_v = 1], \qquad \beta_v(a; b_t) := (1 - p_v)\,\mathbb{E}_{b_t}[U(a, Y) \mid y_v = 0],$$
which satisfy $\alpha_v(a; b_t) + \beta_v(a; b_t) = \mathbb{E}_{b_t}[U(a, Y)]$.

---

### Theorem 1 (Exact Structured EVOI & Polynomial Collapse over $2^m$ Sets)

#### Part 1.1 — General Normalizing-Constant Cancellation Identity
For any bounded utility $U: \mathcal{A}(x) \times 2^{\mathcal{V}(x)} \to [0, 1]$:
$$\operatorname{EVOI}(v \mid b_t) := \mathbb{E}_{z_v \sim P(\cdot \mid b_t)}[V(b_t(\cdot \mid z_v))] - V(b_t) = \int \max_{a \in \mathcal{A}(x)} \Big(\alpha_v(a; b_t) P_1(z) + \beta_v(a; b_t) P_0(z)\Big)\,dz \;-\; V(b_t).$$

**Proof**:
Conditioned on $z_v$, the posterior expected utility of action $a$ is:
$$\mathbb{E}_{b_t(\cdot \mid z_v)}[U(a, Y)] = \frac{p_v P_1(z_v)\,\mathbb{E}_{b_t}[U(a, Y)\mid y_v=1] + (1 - p_v) P_0(z_v)\,\mathbb{E}_{b_t}[U(a, Y)\mid y_v=0]}{P(z_v \mid b_t)} = \frac{\alpha_v(a; b_t) P_1(z_v) + \beta_v(a; b_t) P_0(z_v)}{P(z_v \mid b_t)}.$$
Since $P(z_v \mid b_t) > 0$ does not depend on $a$, taking $\max_{a \in \mathcal{A}(x)}$ and integrating against $P(z_v \mid b_t)\,dz_v$ cancels $P(z_v \mid b_t)$ identically:
$$\mathbb{E}_{z_v}[V(b_t(\cdot \mid z_v))] = \int P(z \mid b_t)\,\frac{\max_{a \in \mathcal{A}(x)}\big(\alpha_v(a; b_t) P_1(z) + \beta_v(a; b_t) P_0(z)\big)}{P(z \mid b_t)}\,dz = \int \max_{a \in \mathcal{A}(x)}\big(\alpha_v(a; b_t) P_1(z) + \beta_v(a; b_t) P_0(z)\big)\,dz. \quad \blacksquare$$

---

#### Part 1.2 — Exact Closed-Form EM EVOI via Hockey-Stick ($E_\gamma$) Divergence
For Exact Match $U_{\text{EM}}(a, Y) = \mathbb{I}(a = Y)$, let $M_v^+ := \max_{a \in \mathcal{A}: v \in a} b_t(a)$ and $M_v^- := \max_{a \in \mathcal{A}: v \notin a} b_t(a)$ (with convention $0$ if empty). Under asymmetric $R \to W$ risk aversion $\lambda \ge 0$ (which weights harmful flips where $a_0 = Y$ and $a_{\text{new}} \neq Y$ by $1 + \lambda$), the exact risk-adjusted EM EVOI is:
$$\operatorname{EVOI}_{\text{EM}}^{(\lambda)}(v \mid b_t) = \begin{cases} M_v^- \cdot E_{(1+\lambda) M_v^+ / M_v^-}(P_0 \,\|\, P_1), & \text{if } M_v^+ \ge M_v^- \text{ (i.e., } v \in a^*(b_t)\text{)}, \\[6pt] M_v^+ \cdot E_{(1+\lambda) M_v^- / M_v^+}(P_1 \,\|\, P_0), & \text{if } M_v^- > M_v^+ \text{ (i.e., } v \notin a^*(b_t)\text{)}, \end{cases}$$
where $E_\gamma(P \,\|\, Q) := \int (P(z) - \gamma Q(z))_+\,dz$ is the exact Hockey-Stick ($E_\gamma$) $f$-divergence.

**Proof**:
For $U_{\text{EM}}(a, Y) = \mathbb{I}(a = Y)$, if $v \in a$ then $\alpha_v(a; b_t) = b_t(a)$ and $\beta_v(a; b_t) = 0$; if $v \notin a$ then $\alpha_v(a; b_t) = 0$ and $\beta_v(a; b_t) = b_t(a)$. Therefore, across the entire legal action space $\mathcal{A}(x)$, the maximum splits cleanly into just two competing contenders:
$$\max_{a \in \mathcal{A}(x)} \big(\alpha_v(a) P_1(z) + \beta_v(a) P_0(z)\big) = \max\big(M_v^+ P_1(z),\; M_v^- P_0(z)\big).$$
First consider the risk-neutral case $\lambda = 0$ when $M_v^+ \ge M_v^-$ (so $V(b_t) = M_v^+$ and $v \in a^*(b_t)$). Since $\int P_1(z)\,dz = 1$:
$$\operatorname{EVOI}_{\text{EM}}^{(0)}(v \mid b_t) = \int \max(M_v^+ P_1(z), M_v^- P_0(z))\,dz - M_v^+ \int P_1(z)\,dz = \int \big(M_v^- P_0(z) - M_v^+ P_1(z)\big)_+\,dz = M_v^- \cdot E_{M_v^+/M_v^-}(P_0 \,\|\, P_1).$$
Now incorporate risk aversion $\lambda \ge 0$: flipping from $a^*(b_t) = a_v^+$ to runner-up $a_v^-$ upon observing $z$ yields posterior gain $P(Y = a_v^- \mid z) = M_v^- P_0(z) / P(z \mid b_t)$ (a $W \to R$ fix) and posterior harm $P(Y = a_v^+ \mid z) = M_v^+ P_1(z) / P(z \mid b_t)$ (an $R \to W$ break). Penalizing the harmful branch by $(1 + \lambda)$, the risk-adjusted posterior advantage of switching to $a_v^-$ is:
$$\frac{\big(M_v^- P_0(z) - (1 + \lambda) M_v^+ P_1(z)\big)_+}{P(z \mid b_t)}.$$
Integrating against $P(z \mid b_t)\,dz$ yields $M_v^- \cdot E_{(1+\lambda) M_v^+ / M_v^-}(P_0 \,\|\, P_1)$. The symmetric case $M_v^- > M_v^+$ ($v \notin a^*(b_t)$) swaps $(M_v^+, P_1)$ and $(M_v^-, P_0)$, giving $M_v^+ \cdot E_{(1+\lambda) M_v^- / M_v^+}(P_1 \,\|\, P_0)$. Notice this formula holds identically for **any** constrained legal action space $\mathcal{A}(x)$—including multi-select ($|a| \ge 2$) and mutually exclusive single-choice ($|a| = 1$, non-product `MMLU-Pro`)! $\blacksquare$

*Corollary (Oracle Limit)*: For a noiseless oracle verifier ($P_1 \perp P_0$), $E_\gamma(P_0 \| P_1) = 1$, so $\operatorname{EVOI}_{\text{EM}}^{(0)}(v \mid b_t) = \min(M_v^+, M_v^-)$.

---

#### Part 1.3 — Exact Polynomial Collapse for Open-Set Set-F1 over $2^m$ Subsets
Let $b_t$ be an independent-marginal Poisson-Binomial belief over $Y \subseteq \mathcal{V}(x)$ with marginals $p_1, \dots, p_m \in (0, 1)$, and let $\mathcal{A}(x) = \{a \subseteq \mathcal{V}(x) : K_{\min} \le |a| \le K_{\max}\}$. For any probed atom $v \in \mathcal{V}(x)$, any target cardinality $k \in \{K_{\min}, \dots, K_{\max}\}$, and **every** possible verifier realization $z_v \in \mathbb{R}$:
1. **Strict Conditional Order Invariance**: For any two atoms $u_1, u_2 \in \mathcal{V}(x) \setminus \{v\}$ and either conditioning value $y_v \in \{0, 1\}$, their conditional GFM weights $w_u^{(y_v)}(k) := p_u\,\mathbb{E}\!\left[\frac{2}{k + y_v + 1 + S_{-\{u,v\}}}\right]$ satisfy:
   $$w_{u_1}^{(y_v)}(k) - w_{u_2}^{(y_v)}(k) = 2(p_{u_1} - p_{u_2})\,\mathbb{E}\!\left[\frac{1}{k + y_v + 1 + S_{-\{u_1, u_2, v\}}}\right],$$
   so $w_{u_1}^{(y_v)}(k) > w_{u_2}^{(y_v)}(k) \iff p_{u_1} > p_{u_2}$, **strictly invariant** to both $k$ and $z_v$.
2. **Exact $2^m \to 2K_{\max}$ Collapse**: Consequently, for every realization $z_v \in \mathbb{R}$ and cardinality $k \ge 1$, the optimal action excluding $v$ is strictly $a_k^{(-v)} = \operatorname{Top-}k(\mathcal{V}\setminus\{v\})$ and the optimal action including $v$ is strictly $a_k^{(+v)} = \{v\} \cup \operatorname{Top-}(k-1)(\mathcal{V}\setminus\{v\})$ (sorted descending by $p_u$). Hence the $2^m$-action inner maximization in Theorem 1.1 collapses **with zero approximation error** to at most $2 K_{\max} + 1$ pre-sorted candidate subsets:
   $$\operatorname{EVOI}_{\text{F1}}(v \mid b_t) = \int \max_{a \in \mathcal{C}_v} \Big(\alpha_v(a; b_t) P_1(z) + \beta_v(a; b_t) P_0(z)\Big)\,dz - V(b_t), \qquad |\mathcal{C}_v| \le 2 K_{\max} + 1.$$

**Proof**:
Let $S_{-3} := S_{-\{u_1, u_2, v\}} = \sum_{j \notin \{u_1, u_2, v\}} Y_j$, and define $c := k + y_v + 1 \ge 2$. Conditioning $S_{-\{u_1, v\}} = S_{-3} + Y_{u_2}$ on $Y_{u_2} \in \{0, 1\}$ (independent of $S_{-3}$):
$$w_{u_1}^{(y_v)}(k) = 2 p_{u_1} \left( (1 - p_{u_2})\,\mathbb{E}\!\left[\frac{1}{c + S_{-3}}\right] + p_{u_2}\,\mathbb{E}\!\left[\frac{1}{c + 1 + S_{-3}}\right] \right).$$
Symmetrically, swapping $u_1$ and $u_2$:
$$w_{u_2}^{(y_v)}(k) = 2 p_{u_2} \left( (1 - p_{u_1})\,\mathbb{E}\!\left[\frac{1}{c + S_{-3}}\right] + p_{u_1}\,\mathbb{E}\!\left[\frac{1}{c + 1 + S_{-3}}\right] \right).$$
Subtracting the two expressions, the cross terms $2 p_{u_1} p_{u_2}\,\mathbb{E}\!\left[\frac{1}{c + 1 + S_{-3}} - \frac{1}{c + S_{-3}}\right]$ **cancel identically**:
$$w_{u_1}^{(y_v)}(k) - w_{u_2}^{(y_v)}(k) = 2 (p_{u_1} - p_{u_2})\,\mathbb{E}\!\left[\frac{1}{k + y_v + 1 + S_{-3}}\right].$$
Since $k + y_v + 1 + S_{-3} \ge 2 > 0$ almost surely, the expectation is strictly positive. Now, for any posterior $b_t(\cdot \mid z_v)$, $y_v$ has updated marginal $p_v'(z_v) = \frac{p_v P_1(z_v)}{P(z_v \mid b_t)}$ while all $u \neq v$ retain their exact marginals $p_u$ and mutual independence. Therefore, the posterior expected F1 weight of any $u \neq v$ is the convex combination $w_u(k \mid z_v) = p_v'(z_v) w_u^{(1)}(k) + (1 - p_v'(z_v)) w_u^{(0)}(k)$, which strictly preserves the descending order of $p_u$ for **all** $z_v \in \mathbb{R}$. Maximizing $\sum_{u \in a} w_u(k \mid z_v)$ over $|a|=k$ with $v \notin a$ must select $\operatorname{Top-}k(\mathcal{V}\setminus\{v\})$, and with $v \in a$ must select $\{v\} \cup \operatorname{Top-}(k-1)(\mathcal{V}\setminus\{v\})$. Substituting $\mathcal{C}_v = \{a_k^{(-v)}, a_k^{(+v)}\}_{k=K_{\min}}^{K_{\max}}$ (plus $\varnothing$ if $K_{\min}=0$) into Theorem 1.1 completes the exact collapse! $\blacksquare$

*Complexity*: Using unconditionally stable $O(m)$ Poisson-Binomial leave-one-out removal (`_poisson_binomial_remove_one_batch`, forward recurrence for $p_i \le 0.5$ and backward recurrence for $p_i > 0.5$, machine precision $<10^{-14}$), computing exact conditional weight tensors for all $m$ atoms reduces to two vectorized BLAS GEMMs in $O(m^2 K_{\max})$ total time (~15–25× speedup over naive loops).

---

### Theorem 2 (Zero-Harm Guarantee, Exact Gain Criterion, Echo-Chamber Collapse & $O(1)$ Pruning)

1. **Zero-Harm Guarantee**: Under calibrated conditional likelihoods $(P_1, P_0)$, $\operatorname{EVOI}(v \mid b_t) \ge 0$ always.
   - *Proof*: Let $f(P_1(z), P_0(z)) := \max_{a \in \mathcal{A}} (\alpha_v(a) P_1(z) + \beta_v(a) P_0(z))$, which is convex and positively homogeneous of degree 1. By Jensen's inequality (or pointwise $\max_a \ge$ value at $a^*(b_t)$), $\int \max_a (\alpha_v(a) P_1(z) + \beta_v(a) P_0(z))\,dz \ge \max_a \int (\alpha_v(a) P_1(z) + \beta_v(a) P_0(z))\,dz = \max_a (\alpha_v(a) + \beta_v(a)) = V(b_t)$. Hence $\operatorname{EVOI}(v \mid b_t) \ge 0$. Negative net gain ($R \to W > W \to R$) can arise **only** from miscalibrated / overconfident likelihood ratios (ignored solver–verifier correlation) or non-Bayesian rewriting. $\blacksquare$

2. **Exact Positive-Gain Criterion & Reduction to `Cheap-Check` (ICML 2026 Spotlight)**:
   Under risk aversion $\lambda \ge 0$ and query cost $\eta C(v) > 0$, verifying atom $v$ in Closed-Set EM has strictly positive net value $\operatorname{EVOI}_{\text{EM}}^{(\lambda)}(v \mid b_t) > \eta C(v)$ iff all three conditions hold:
   - *(i) Structural contention*: $\min(M_v^+, M_v^-) > 0$;
   - *(ii) Likelihood-ratio sharpness*:
     $$\operatorname{ess\,inf}_z \ell(z) < \frac{M_v^-}{(1 + \lambda) M_v^+} \quad (\text{if } v \in a^*(b_t)), \qquad \operatorname{ess\,sup}_z \ell(z) > \frac{(1 + \lambda) M_v^-}{M_v^+} \quad (\text{if } v \notin a^*(b_t));$$
   - *(iii) Cost clearance*: the Hockey-Stick divergence exceeds $\eta C(v) / \min(M_v^+, M_v^-)$.
   - *Reduction to `Cheap-Check`*: In the degenerate scalar case $m = 1$ ($\mathcal{A} = \{\varnothing, \{1\}\}$, $b_0(\{1\}) = p$, $b_0(\varnothing) = 1-p$) with a noiseless strong verifier ($\lambda = 0$), Theorem 1.2 gives $\operatorname{EVOI}(1 \mid b_0) = \min(p, 1-p)$. Therefore, verifying iff $\operatorname{EVOI} > \eta c$ yields the exact two-threshold deferral band:
     $$\text{Defer iff } \eta c < p < 1 - \eta c, \qquad \text{Accept if } p \ge 1 - \eta c, \qquad \text{Reject if } p \le \eta c,$$
     recovering Kiyani et al. (ICML 2026 Spotlight) as the $m=1$ scalar special case. $\blacksquare$

3. **$O(1)$ Exact Zero-EVOI Pruning Certificate & Echo-Chamber Collapse**:
   If calibrated $\ell(z) \in [\ell_{\min}, \ell_{\max}]$, any atom violating condition *(ii)* satisfies $(P_0(z) - \gamma P_1(z))_+ \equiv 0$ (or $(P_1(z) - \gamma P_0(z))_+ \equiv 0$) almost everywhere, so $\operatorname{EVOI}_{\text{EM}}^{(\lambda)}(v \mid b_t) \equiv 0$ identically and is pruned in $O(1)$ time. In particular, for an echo-chamber self-verifier where $Z_v \perp Y_v \mid b_t$, $\ell(z) \equiv 1 \implies \ell_{\min} = \ell_{\max} = 1$, pruning **all** atoms to zero EVOI identically. $\blacksquare$

---

### Theorem 3 (Separation from Marginal Entropy & Three-Way Error Decomposition)

#### Part 3.1 — Constructive Separation from Max-Entropy
There exist calibrated joint beliefs $b$ and non-trivial verifiers $(P_1, P_0)$ such that an atom $v_{\max}$ attaining **strict maximum marginal entropy** ($p_{v_{\max}} = 0.50$, $H(p_{v_{\max}}) = \ln 2$) has **identically zero** $\operatorname{EVOI}(v_{\max} \mid b) = 0$, whereas a strictly lower-entropy decision-boundary atom $v'$ ($p_{v'} \neq 0.50$) has $\operatorname{EVOI}(v' \mid b) > 0$.

**Constructive Witness (Verified in `tests/test_theorems.py`)**:
Let $m = 4$ atoms $\{0, 1, 2, 3\}$ with legal sets ($|a| \ge 2$) and joint probabilities:
$$b(\{0,1\}) = 0.32,\;\; b(\{0,2\}) = 0.18,\;\; b(\{0,3\}) = b(\{1,3\}) = b(\{2,3\}) = b(\{0,1,3\}) = b(\{0,2,3\}) = 0.10.$$
- Atom $3$ has marginal $p_3 = 5 \times 0.10 = \mathbf{0.50}$ (strictly maximum entropy), yet $M_3^+ = 0.10$ vs. $M_3^- = 0.32$ (odds ratio $3.20$).
- Atom $1$ has marginal $p_1 = 0.32 + 0.10 + 0.10 = \mathbf{0.52}$ (strictly lower entropy), yet $M_1^+ = 0.32$ vs. $M_1^- = 0.18$ (odds ratio $1.78$).
- For a binary verifier with $\text{TPR}=0.75, \text{FPR}=0.30$ ($\ell \in [0.357, 2.50]$): atom $3$ requires $\ell > 3.20$ to flip $a^*$, so $\operatorname{EVOI}(3 \mid b) = \mathbf{0}$ identically; atom $1$ requires $\ell < 0.18/0.32 = 0.5625$, satisfied by $\ell_{\min} = 0.357$, so $\operatorname{EVOI}(1 \mid b) = 0.18 \cdot (0.70 - \frac{0.32}{0.18} \cdot 0.25) = \mathbf{0.046} > 0$. $\blacksquare$

#### Part 3.2 — Exact Non-Overlapping Three-Way Error Decomposition
Let $U_{\max} = 1$, $a_0$ be the initial base decision, $U_{\mathcal{V}}^* := \max_{a \in \mathcal{A}(x), a \subseteq \mathcal{V}(x)} U(a, Y)$ be the candidate-support oracle utility, $U_{\text{oracle}}^*(T)$ be the $T$-step noiseless-oracle verification utility within $\mathcal{V}(x)$, and $a_T$ be the deployed verifier's final output. Then the total utility gap telescopes **exactly without overlap**:
$$U_{\max} - U(a_0) = \underbrace{\big(U_{\max} - U_{\mathcal{V}}^*\big)}_{\text{Support Deficit}} + \underbrace{\big(U_{\mathcal{V}}^* - U_{\text{oracle}}^*(T)\big)}_{\text{Budget Deficit}} + \underbrace{\big(U_{\text{oracle}}^*(T) - U(a_T)\big)}_{\text{Verifier Calibration \& Noise Gap}} + \underbrace{\big(U(a_T) - U(a_0)\big)}_{\text{Achieved Verification Gain}}.$$
In particular, any atomic verifier operating solely on $\mathcal{V}(x)$ obeys the hard upper bound $U(a_T) - U(a_0) \le U_{\mathcal{V}}^* - U(a_0) = (1 - \text{Support Deficit}) - U(a_0)$, predicting three regimes:
- **Regime I (Complete Support, $\text{Support Deficit} = 0\%$)**: Closed-set benchmarks (`CMB-Multi`, `MultiRC`, `TruthfulQA-MC2`, `MMLU-Pro`) — atomic EVOI unlocks large positive gains.
- **Regime II (Moderate Deficit, $40\%–60\%$)**: Open-set `PTM-Single` — matched retrieval expands $\mathcal{V}(x)$ (`Support Deficit`: $48.4\% \to 42.5\%$) while calibrated EVOI protects against $R \to W$ harm.
- **Regime III (Severe Deficit, $70\%–90\%$)**: Closed-book `PTM-Multi` ($70.1\%$) and `QAMPARI` ($88.3\%$) — support expansion (retrieval / strong-model candidate generation) is necessary before verification can yield large gains.

---

## 3. Pillar 2: Orthogonalized Asymmetric Bilateral Residual Calibration & Confidence-Coupled Prior

### 3.1 Bidirectional Polarity Bias Cancellation & Learned Asymmetric SNR Weights
For each candidate atom $v$, the verifier evaluates two matched suffixes sharing the identical prefilled KV prefix of $(x, \text{all options}, E(x))$:
- Affirmative inclusion log-odds: $s_v^{\text{inc}} = \log P_{\text{inc}}(\text{Yes} \mid x, v, E) - \log P_{\text{inc}}(\text{No} \mid x, v, E)$;
- Negated exclusion log-odds (sign-aligned so larger means include): $s_v^{\text{exc}} = \log P_{\text{exc}}(\text{No} \mid x, v, E) - \log P_{\text{exc}}(\text{Yes} \mid x, v, E)$.

**Proposition (Exact Surface-Bias Cancellation)**: Under symmetric probing $z_v^{\text{sym}} = \frac{1}{2}(s_v^{\text{inc}} + s_v^{\text{exc}})$, any additive Yes/No surface-token bias $\delta$ ($s_v^{\text{inc}} = \theta_v + \delta$, $-s_v^{\text{exc}} = -\theta_v + \delta$) cancels identically: $\frac{1}{2}((\theta_v + \delta) + (\theta_v - \delta)) = \theta_v$.

However, instruction-tuned LLMs frequently exhibit **asymmetric signal-to-noise ratios (SNR)** between affirmative and negated prompts (e.g., on `TruthfulQA-MC2`, negated phrasing degrades SNR to zero while affirmative phrasing is sharp; on `PTM-Single`, exclusion phrasing has 6× higher SNR than inclusion!). Rather than hardcoding 50/50 weights, we calibrate both polarities jointly with non-negativity constraints $w_{\text{inc}}, w_{\text{exc}} \ge 0$.

### 3.2 Two-Stage Orthogonalized Fixed-Offset Residual Calibration (Anti-Echo-Chamber)
On `calib_train` ($\{(p_i, s_i^{\text{inc}}, s_i^{\text{exc}}, y_i)\}_{i=1}^{N_{\text{cal}}}$, zero test access):
1. **Calibrated Prior Offset**: Fit $\hat{\eta}_{\text{prior}}(p) = a_0 + a_1 \operatorname{logit}(p)$ ($a_1 \ge 0$) via L2-regularized logistic regression ($\text{l2\_reg} = 0.01$).
2. **OLS Orthogonalization**: Project both probe polarities orthogonal to the base prior logit:
   $$s_i^{\text{inc},\perp} = s_i^{\text{inc}} - (\hat{g}_0^{\text{inc}} + \hat{g}_1^{\text{inc}} \operatorname{logit}(p_i)), \qquad s_i^{\text{exc},\perp} = s_i^{\text{exc}} - (\hat{g}_0^{\text{exc}} + \hat{g}_1^{\text{exc}} \operatorname{logit}(p_i)).$$
3. **Fixed-Offset Residual Logistic Regression**: Holding $\hat{\eta}_{\text{prior}}(p_i)$ **strictly fixed** as an offset, fit:
   $$\operatorname{logit}\hat{P}_{\text{post}}(y_i = 1 \mid p_i, s_i^{\text{inc}}, s_i^{\text{exc}}) = \hat{\eta}_{\text{prior}}(p_i) + b_0 + w_{\text{inc}}\,s_i^{\text{inc},\perp} + w_{\text{exc}}\,s_i^{\text{exc},\perp}, \quad w_{\text{inc}}, w_{\text{exc}} \ge 0.$$
   The exact calibrated conditional residual log-likelihood ratio is:
   $$\log \hat{\ell}(s_v^{\text{inc}}, s_v^{\text{exc}} \mid p_v) = \operatorname{clip}\!\big(b_0 + w_{\text{inc}}\,s_v^{\text{inc},\perp} + w_{\text{exc}}\,s_v^{\text{exc},\perp},\; -12, +12\big).$$

> **Why Fixed-Offset Orthogonalization Beats Unorthogonalized Joint Logistic Regression**: If one fits $\eta_1(p, z) = c_0 + c_p \operatorname{logit}(p) + w_z z$ jointly and defines $\log\hat{\ell} = \eta_1 - \eta_0$, collinearity forces $c_p < a_1$, injecting a spurious prior-shrinkage term $(c_p - a_1)\operatorname{logit}(p_v)$ *only* into probed atoms while unprobed atoms remain unshrunk at weight $1.0$. In our controlled ablation, unorthogonalized Joint-Bayes dropped EM by `-0.6%` to `-1.6%` on 7/9 closed-set tracks. Fixed-offset orthogonalization preserves exact scale invariance across probed and unprobed atoms AND cleanly collapses $(w_{\text{inc}}, w_{\text{exc}}) \to (0, 0)$ in echo-chamber regimes.

### 3.3 Exact Radon-Nikodym Inverse-Propensity Quadrature
To integrate Theorem 1's EVOI expectation without prior-skew distortion, let $\pi_i = \hat{P}_{\text{prior}}(p_i)$ and $q_i = \sigma(\operatorname{logit}(\pi_i) + \log\hat{\ell}_i)$ on `calib_train`. Partitioning $\{\log\hat{\ell}_i\}$ into 20 tail-preserving quantile bins (`[0, 0.005, 0.015, 0.03, 0.06, 0.10, 0.16, 0.23, 0.31, 0.40, 0.50, 0.60, 0.69, 0.77, 0.84, 0.90, 0.94, 0.97, 0.985, 0.995, 1.0]`), we assign exact Radon-Nikodym bin weights:
$$w_1^{(b)} \propto \sum_{i \in \text{bin } b} \frac{q_i}{\pi_i}, \qquad w_0^{(b)} \propto \sum_{i \in \text{bin } b} \frac{1 - q_i}{1 - \pi_i},$$
normalized so $\sum_b w_1^{(b)} = \sum_b w_0^{(b)} = 1$. Since $\frac{q_i/\pi_i}{(1-q_i)/(1-\pi_i)} = \exp(\log\hat{\ell}_i)$ **identically** for every sample $i$ regardless of prior skew $\pi_i$, the resulting discrete channel satisfies $\mathbb{E}_{P_0}[\hat{\ell}] = \sum_b w_0^{(b)} (w_1^{(b)}/w_0^{(b)}) \equiv 1$ to machine precision ($<10^{-12}$) while preserving extreme tail sharpness!

### 3.4 Confidence-Coupled Multimodal Closed-Set Prior
From $K$ stochastic trajectories $\{S_1, \dots, S_K\}$ with temperature-1 softmax log-probability weights $w_j \propto \exp(\bar{\ell}_j)$, let $f_s = \sum_{j: S_j = s} w_j$ be the weighted set frequency, $\tilde{p}_v = \frac{\sum_{j: v \in S_j} w_j + 0.05}{1.10}$ be the smoothed atom marginal, and $c_x = \sigma\!\big(\operatorname{clip}((\tilde{u}_x - \mu_u)/\sigma_u, -2.5, 2.5)\big) \in (0, 1)$ be the **strictly non-negative** normalized generative confidence where $\tilde{u}_x = -\log(\max(-\frac{1}{K}\sum_j \bar{\ell}_j, 10^{-4}))$. The joint prior over all legal subsets $s \in \mathcal{A}(x)$ is:
$$\log b_0(s) = \gamma_{\text{set}} \log(f_s + 0.02) + \gamma_{\text{conf}} c_x f_s + \gamma_{\text{marg}} \sum_{v \in s} \operatorname{logit}(\tilde{p}_v) - \gamma_{\text{size}} (|s| - \bar{s})^2 + \gamma_{\text{bias}} |s| - \log Z,$$
with the 5 scalars $(\gamma_{\text{set}}, \gamma_{\text{marg}}, \gamma_{\text{size}}, \gamma_{\text{bias}}, \gamma_{\text{conf}})$ fitted strictly on `calib_train` by exact negative log-likelihood ($\gamma_{\text{set}}, \gamma_{\text{marg}}, \gamma_{\text{conf}} \ge 0$). Crucially:
1. Assigning strictly positive mass to every legal set $s \in \mathcal{A}(x)$ allows recovery from common-core trajectory errors;
2. Coupling $\gamma_{\text{conf}} c_x f_s$ with monotone $c_x = \sigma(\cdot) > 0$ breaks entropy degeneracy on unanimous $10/10$ queries while guaranteeing low-confidence queries smoothly flatten toward uniform without ever inverting majority votes.

---

## 4. Pillar 3: Hardware-Grounded KV-Cache Two-Stage Amortization

### 4.1 Bit-Exact LCP Full-Context ChatML Prefix Sharing
For every problem $x$, we render all $2m$ ChatML Instruct prompts (`system` + `user`: question + **all candidate options** + optional evidence + target atom affirmative/negative suffix, **never revealing the weak solver's draft** to prevent sycophancy/anchoring). We compute the **exact token-level Longest Common Prefix (LCP)** across all $2m$ encoded sequences so that $\text{prefix\_ids} \mathbin{\Vert} \text{suffix\_ids} \equiv \operatorname{encode}(\text{prefix} + \text{suffix})$ identically across Qwen2.5, Qwen3, GLM-4, Phi-4, and Llama with zero BPE boundary mismatch.

The shared prefix is prefilled **once** into GPU KV-Cache at wall-clock latency $t_{\text{prefill}}(x)$; each subsequent atom probe evaluates only its short affirmative + negative suffix against the cached prefix at marginal latency $t_{\text{suffix}}(x, v) \ll t_{\text{prefill}}(x)$ and reads just 2 next-token log-probabilities (`Yes/No` or `是/否`). We normalize costs per query using the empirical hardware ratio:
$$C_{\text{prefill}} = 1.0, \qquad c_{\text{suffix}}(x) = \operatorname{clip}\!\left(\frac{\frac{1}{m}\sum_{v=1}^m t_{\text{suffix}}(x, v)}{t_{\text{prefill}}(x)},\; 0.02,\; 2.0\right).$$

### 4.2 Two-Stage Amortized Control Policy
Let $e_{(1)} \ge e_{(2)} \ge \dots \ge e_{(T_{\max})}$ be the descending initial atom EVOIs at belief $b_0$, and $\rho = 0.85$ be a conservative subadditive batch-discount factor:
- **Stage 1 (Amortized Entry Gate)**: Open the prefix KV-Cache for query $x$ iff there exists a planned batch size $k \in \{1, \dots, T_{\max}\}$ whose discounted cumulative EVOI clears total amortized prefill + suffix cost:
  $$\max_{1 \le k \le T_{\max}} \left[ \sum_{j=1}^k \rho^{j-1} e_{(j)} \;-\; \eta\big(C_{\text{prefill}} + k\,c_{\text{suffix}}(x)\big) \right] > 0.$$
  Notice that an easy problem where no batch clears prefill cost exits immediately at **0 ms extra latency**; conversely, a hard problem where 1 atom alone cannot justify prefill *still opens the cache* if a 2–4 atom batch amortizes the fixed prefill cost!
- **Stage 2 (Sunk-Prefill Sequential Loop)**: Once the prefix KV-Cache is resident ($C_{\text{prefill}}$ is sunk), iteratively probe $v_t^* = \arg\max_{v \notin S_{t-1}} \operatorname{EVOI}^{(\lambda)}(v \mid b_{t-1})$, perform the exact Bayesian posterior update $b_t \leftarrow \text{Update}(b_{t-1}, v_t^*, \hat{\ell}_t)$, and halt as soon as $t = T_{\max}$ or $\operatorname{EVOI}^{(\lambda)}(v_t^* \mid b_{t-1}) \le \eta\,c_{\text{suffix}}(x)$. Finally output $a^*(b_T)$.

---

## 5. Publication-Ready Algorithms (LaTeX Pseudocode)

### Algorithm 1: Offline Clean-Room Calibration (`calib_train` Only)

```latex
\begin{algorithm}[t]
\caption{StructVOI Offline Residual Calibration \& Radon--Nikodym Quadrature}
\label{alg:calib}
\KwIn{Calibration split $\mathcal{D}_{\text{cal}} = \{(x_i, \{S_{i,j}\}_{j=1}^K, Y_i)\}$, frozen verifier $V$, L2 penalty $\alpha = 0.01$, bins $B = 20$}
\KwOut{Prior params $\theta_{\text{prior}}$, residual calibrator $\theta_{\text{res}}$, discrete channel $\mathcal{Q} = \{(w_1^{(b)}, w_0^{(b)}, \ell^{(b)})\}_{b=1}^B$}
Fit structured prior parameters $\theta_{\text{prior}}$ on $\mathcal{D}_{\text{cal}}$ by exact NLL over $\mathcal{A}(x_i)$\;
For all $(i, v)$, compute base marginal $p_{i,v}$ from $b_0(x_i)$ and query shared-prefix ChatML probes $(s_{i,v}^{\text{inc}}, s_{i,v}^{\text{exc}})$\;
Fit prior calibration offset $\hat{\eta}_{\text{prior}}(p) = a_0 + a_1 \operatorname{logit}(p)$ ($a_1 \ge 0$) on $\{(p_{i,v}, y_{i,v})\}$\;
Orthogonalize polarities via OLS: $s^{\text{inc},\perp} \leftarrow s^{\text{inc}} - \hat{\mathbb{E}}[s^{\text{inc}} \mid \operatorname{logit}(p)]$, $s^{\text{exc},\perp} \leftarrow s^{\text{exc}} - \hat{\mathbb{E}}[s^{\text{exc}} \mid \operatorname{logit}(p)]$\;
Fit fixed-offset residual logistic regression $(b_0, w_{\text{inc}}, w_{\text{exc}})$ with $w_{\text{inc}}, w_{\text{exc}} \ge 0$:\;
\Indp $\operatorname{logit}\hat{P}_{\text{post}} = \hat{\eta}_{\text{prior}}(p) + b_0 + w_{\text{inc}} s^{\text{inc},\perp} + w_{\text{exc}} s^{\text{exc},\perp}$\;
\Indm Compute $\log\hat{\ell}_{i,v} = \operatorname{clip}(b_0 + w_{\text{inc}} s_{i,v}^{\text{inc},\perp} + w_{\text{exc}} s_{i,v}^{\text{exc},\perp}, -12, 12)$, $\pi_{i,v} = \sigma(\hat{\eta}_{\text{prior}}(p_{i,v}))$, $q_{i,v} = \sigma(\operatorname{logit}(\pi_{i,v}) + \log\hat{\ell}_{i,v})$\;
Partition $\{\log\hat{\ell}_{i,v}\}$ into $B$ tail-preserving quantile bins; compute normalized Radon--Nikodym weights $w_1^{(b)} \propto \sum_{b} q_{i,v}/\pi_{i,v}$, $w_0^{(b)} \propto \sum_{b} (1-q_{i,v})/(1-\pi_{i,v})$, $\ell^{(b)} = w_1^{(b)} / w_0^{(b)}$\;
\Return{$\theta_{\text{prior}}, \theta_{\text{res}}, \mathcal{Q}$}
\end{algorithm}
```

### Algorithm 2: Online KV-Cache Two-Stage Amortized StructVOI Inference

```latex
\begin{algorithm}[t]
\caption{StructVOI Online Two-Stage KV-Cache Amortized Atomic Verification}
\label{alg:online}
\KwIn{Query $x$, candidate universe $\mathcal{V}(x)$, $K$ base trajectories, calibrated channel $\mathcal{Q}$, risk $\lambda$, cost $\eta$, max steps $T_{\max}$, discount $\rho = 0.85$}
\KwOut{Bayes-optimal verified subset $a^* \in \mathcal{A}(x)$}
Build initial calibrated belief $b_0$ from $K$ base trajectories; record initial marginals $p^{(0)} \leftarrow \operatorname{marginals}(b_0)$\;
Compute exact $\operatorname{EVOI}^{(\lambda)}(v \mid b_0)$ for all $v \in \mathcal{V}(x)$ via Theorem 1.2 (EM + Thm 2.3 $O(1)$ pruning) or Theorem 1.3 (vectorized BLAS Set-F1)\;
Sort descending $e_{(1)} \ge \dots \ge e_{(T_{\max})}$; compute Stage-1 net value $J_1 = \max_{1 \le k \le T_{\max}} \big[\sum_{j=1}^k \rho^{j-1} e_{(j)} - \eta (1 + k\,c_{\text{suffix}}(x))\big]$\;
\If{$J_1 \le 0$}{
  \Return{$\operatorname{Decode}(b_0)$ \tcp*{Zero extra verifier latency!}}
}
Compute bit-exact token LCP of all $2m$ ChatML prompts; prefill shared prefix KV-Cache $\mathcal{K}_{\text{prefix}}$ ONCE\;
$S \leftarrow \varnothing$, $b \leftarrow b_0$\;
\For{$t = 1$ \KwTo $T_{\max}$}{
  \If{$t > 1$}{
    Recompute exact $\operatorname{EVOI}^{(\lambda)}(v \mid b)$ for all $v \in \mathcal{V}(x) \setminus S$\;
  }
  $v^* \leftarrow \arg\max_{v \in \mathcal{V}(x) \setminus S} \operatorname{EVOI}^{(\lambda)}(v \mid b)$\;
  \If{$\operatorname{EVOI}^{(\lambda)}(v^* \mid b) \le 0$ \textbf{or} ($t > 1$ \textbf{and} $\operatorname{EVOI}^{(\lambda)}(v^* \mid b) \le \eta\,c_{\text{suffix}}(x)$)}{
    \textbf{break} \tcp*{Sunk-prefill marginal stopping}
  }
  Score affirmative \& negative suffixes for $v^*$ reusing $\mathcal{K}_{\text{prefix}}$ to obtain $(s_{v^*}^{\text{inc}}, s_{v^*}^{\text{exc}})$\;
  Compute calibrated likelihood ratio $\hat{\ell}_{v^*} \leftarrow \exp(\log\hat{\ell}(s_{v^*}^{\text{inc}}, s_{v^*}^{\text{exc}} \mid p_{v^*}^{(0)}))$\;
  Exact Bayes posterior update: $b \leftarrow \operatorname{Update}(b, v^*, \hat{\ell}_{v^*})$; $S \leftarrow S \cup \{v^*\}$\;
}
\Return{$\operatorname{Decode}(b)$ \tcp*{Exact MAP (Closed-Set) or Exact GFM / B\&B (Open-Set)}}
\end{algorithm}
```
