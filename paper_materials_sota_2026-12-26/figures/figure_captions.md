# Camera-Ready Figures & LaTeX Captions (`300 DPI`)

All four PNG figures in this folder are visually verified at 300 DPI (`scripts/generate_paper_figures.py`) and correspond directly to the sealed-test results in `data_tables/sota_v4_26tracks_summary.json`.

---

## Figure 1 — `fig1_pareto_frontier.png` (Main Paper, Section 5.1)
**Recommended LaTeX Caption**:
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig1_pareto_frontier.png}
  \caption{\textbf{End-to-end accuracy--latency Pareto frontier of \textsc{StructVOI} vs.\ test-time scaling (\texttt{SC@1..20}), equal-latency \texttt{AutoMix} (NeurIPS'24), \texttt{RouteLLM} (ICLR'25), \texttt{CoVe} (ACL'24), and 100\% \texttt{Full-Strong} generation.} Top panels show exact matched \texttt{bs=1} wall-clock serving latency on TruthfulQA-MC2 (\texttt{3B$\to$4B}, \texttt{1.7B$\to$4B}): \textsc{StructVOI} strictly dominates the equal-latency \texttt{AutoMix} curve across the entire latency spectrum and surpasses 100\% \texttt{Full-Strong} ($31.80\%$, $308$\,ms) at $34.48\%$ ($182$\,ms, $41\%$ faster). Bottom panels show completely untouched \textsc{FRESH} \texttt{[800:1600]} blind slices on CMB-Multi (\texttt{4B$\to$Qwen2.5-14B}) and MultiRC (\texttt{4B$\to$Phi-4-14B}), where \textsc{StructVOI} breaks the 100\%-Strong ceiling by $+3.38$ and $+4.13$ pts.}
  \label{fig:pareto}
\end{figure*}
```

---

## Figure 2 — `fig2_ablations.png` (Main Paper, Section 5.3)
**Recommended LaTeX Caption**:
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=0.96\textwidth]{figures/fig2_ablations.png}
  \caption{\textbf{Component ablation study across 5 core benchmarks (7 representative tracks).} Removing Pillar~2 (\texttt{w/o Orthogonalized Residual Calibration}, red), global Bayesian decoding (\texttt{1-Edit Ceiling}, blue), or Pillar~3 (\texttt{w/o KV-Cache Multi-Step Amortization}, purple) causes consistent, severe Exact Match degradation ($-3.0$ to $-11.1$ pts) across closed-set tracks and induces negative $R{\to}W$ harm on open-set \texttt{PTM-Multi}.}
  \label{fig:ablations}
\end{figure*}
```

---

## Figure 3 — `fig3_theorem32_phase_diagram.png` (Main Paper, Section 5.4)
**Recommended LaTeX Caption**:
```latex
\begin{figure}[t]
  \centering
  \includegraphics[width=\columnwidth]{figures/fig3_theorem32_phase_diagram.png}
  \caption{\textbf{Empirical phase diagram of Theorem~3.2 across all 7 clean-room benchmarks.} Plotting sealed-test verification gain ($\Delta$Base) against exact Support Deficit ($1 - U_{\mathcal{V}}^*$) reveals three theoretically predicted regimes: (I)~Complete Support ($0\%$ deficit, closed-set), where \textsc{StructVOI} yields $+2.8$ to $+22.6$ pts while \texttt{SEVRA} frequently degrades; (II)~Moderate Deficit ($42\text{--}54\%$, \texttt{PTM-Single}), where \textsc{StructVOI} preserves strict zero-harm protection and pairs with Track~III retrieval; and (III)~Severe Deficit ($70\text{--}88\%$, \texttt{PTM-Multi}, \texttt{QAMPARI}), where support expansion is necessary before pure verification can unlock large gains.}
  \label{fig:thm32_phase}
\end{figure}
```

---

## Figure 4 — `fig4_2024_2026_baselines_headtohead.png` (Main Paper, Section 5.2)
**Recommended LaTeX Caption**:
```latex
\begin{figure*}[t]
  \centering
  \includegraphics[width=\textwidth]{figures/fig4_2024_2026_baselines_headtohead.png}
  \caption{\textbf{Direct head-to-head comparison against 2024--2026 top-venue verification and routing baselines.} \textbf{(A)}~At strictly matched GPU wall-clock latency, \textsc{StructVOI} outperforms \texttt{CoVe} (ACL'24), \texttt{Max-Entropy}, \texttt{AutoMix} (NeurIPS'24), and \texttt{RouteLLM} (ICLR'25) across multi-select \texttt{TruthfulQA-MC2} (by $+5.36$ to $+11.11$ pts) and Track~III \texttt{CMB-Multi RAG} (where routers degrade below base). \textbf{(B)}~Across cross-scale and cross-family multi-select tracks (\texttt{4B$\to$GLM-4-9B/Qwen2.5-14B/Phi-4-14B} and \texttt{3B$\to$4B}), \textsc{StructVOI-HighAcc} breaks the unlimited-budget 100\%-Strong convex-hull upper bound of \texttt{AutoMix}/\texttt{RouteLLM} by $+2.7$ to $+6.0$ pts.}
  \label{fig:headtohead}
\end{figure*}
```
