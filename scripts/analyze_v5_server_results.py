"""Generate comprehensive v4-vs-v5 server evaluation report covering every reviewer-requested audit."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

TRACK_PAIRS = [
    ("tqa_t2_3b_4b", "TruthfulQA-MC2 3B→4B", "tqa_t2_3b_4b.json"),
    ("tqa_t2_17b_4b", "TruthfulQA-MC2 1.7B→4B", "tqa_t2_17b_4b.json"),
    ("tqa_t1_4b", "TruthfulQA-MC2 4B→4B (T1)", "tqa_t1_4b.json"),
    ("cmb_t2_3b_4b_chatml", "CMB-Multi 3B→4B", "cmb_t2_3b_4b_chatml.json"),
    ("cmb_t2_17b_4b_chatml", "CMB-Multi 1.7B→4B", "cmb_t2_17b_4b_chatml.json"),
    ("cmb_t1_4b_chatml", "CMB-Multi 4B→4B (T1)", "cmb_t1_4b_chatml.json"),
    ("cmb_t3_rag_4b_chatml", "CMB-Multi 4B+RAG (T3)", "cmb_t3_rag_4b_chatml.json"),
    ("mrc_t2_3b_4b_chatml", "MultiRC 3B→4B", "mrc_t2_3b_4b_chatml.json"),
    ("mrc_t2_17b_4b_chatml", "MultiRC 1.7B→4B", "mrc_t2_17b_4b_chatml.json"),
    ("mrc_t1_4b_chatml", "MultiRC 4B→4B (T1)", "mrc_t1_4b_chatml.json"),
    ("mmlu_pro_t2_3b_4b", "MMLU-Pro 3B→4B", "mmlu_pro_t2_3b_4b.json"),
    ("mmlu_pro_t2_17b_4b", "MMLU-Pro 1.7B→4B", "mmlu_pro_t2_17b_4b.json"),
    ("mmlu_pro_t1_4b", "MMLU-Pro 4B→4B (T1)", "mmlu_pro_t1_4b.json"),
    ("ptm_t1_4b_v5", "PTM-Single 4B→4B (T1)", "ptm_t1_4b_v4.json"),
    ("ptm_t2_3b_4b_v5", "PTM-Single 3B→4B (T2)", "ptm_t2_3b_4b_v4.json"),
]


def _load(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _pct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100:.2f}%"


def _dpct(x: float | None) -> str:
    if x is None:
        return "—"
    return f"{x * 100:+.2f}"


def main() -> None:
    v4_dir = ROOT / "runs" / "v4_gpu_results"
    v5_dir = ROOT / "runs" / "v5_server_results" / "v5_primary"
    nc_dir = ROOT / "runs" / "v5_server_results" / "v5_abl_no_nc"
    s1_dir = ROOT / "runs" / "v5_server_results" / "v5_abl_1step"

    lines: list[str] = []
    lines.append("# StructVOI v5 Sealed-Test Server Re-Evaluation Report (15 Cached GPU Tracks)")
    lines.append("")
    lines.append("All metrics below are computed blindly against the physically isolated `sealed_vault/` on the GPU server's cached `samples.jsonl` / `probes.jsonl` / `strong_full.jsonl` / `sevra_active.jsonl` artifacts.")
    lines.append("")

    # Table 1: v4 vs v5 Head-to-Head + Full Fair Ablations (incl. Diag-MaxEnt-w-VOIGate & MaxEnt-Atom-HighB!)
    lines.append("## 1. v4 vs. v5 Head-to-Head & v5 Algorithmic Ablations (Including Same-Gate Max-Entropy Controls)")
    lines.append("")
    lines.append("| Track | `Cal-Base` | `v4-Bal` | `v5-1Step` (`Bal`) | **`v5-Bal`** | `Diag-ME+VOIGate` | `v4-High` | **`v5-High`** | `MaxEnt-HighB` | `wo-RiskDec` | **`v5 W→R/R→W`** |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")

    for tag, label, v4_name in TRACK_PAIRS:
        d4 = _load(v4_dir / v4_name)
        d5 = _load(v5_dir / f"{tag}.json")
        ds1 = _load(s1_dir / f"{tag}.json")
        if not d5:
            continue
        r5 = d5["sealed_test_results"]
        r4 = d4["sealed_test_results"] if d4 else {}
        base = r5["Calibrated-Base"]["score"]
        v4_bal = r4["StructVOI-Balanced"]["score"] if "StructVOI-Balanced" in r4 else None
        v4_hi = r4["StructVOI-HighAcc"]["score"] if "StructVOI-HighAcc" in r4 else None
        v5_bal = r5["StructVOI-Balanced"]["score"]
        v5_hi = r5["StructVOI-HighAcc"]["score"]
        s1_bal = ds1["sealed_test_results"]["StructVOI-Balanced"]["score"] if ds1 else None
        diag_me = r5["Diag-MaxEnt-w-VOIGate"]["score"] if "Diag-MaxEnt-w-VOIGate" in r5 else None
        me_hib = r5["Max-Entropy-Atom-HighB"]["score"] if "Max-Entropy-Atom-HighB" in r5 else None
        nr_hi = r5["Abl-wo-RiskAwareDecode-HighAcc"]["score"] if "Abl-wo-RiskAwareDecode-HighAcc" in r5 else None
        fl5 = f"{r5['StructVOI-HighAcc']['w_to_r']}/{r5['StructVOI-HighAcc']['r_to_w']}"
        lines.append(
            f"| **{label}** | {_pct(base)} | {_pct(v4_bal)} | {_pct(s1_bal)} | **{_pct(v5_bal)}** | {_pct(diag_me)} "
            f"| {_pct(v4_hi)} | **{_pct(v5_hi)}** | {_pct(me_hib)} | {_pct(nr_hi)} | **{fl5}** |"
        )
    lines.append("")

    # Table 2: Two-Draft Oracle, Both-Drafts-Wrong Recovery, Paired vs Full-Strong, Best Router, & Strong-CISC@K
    lines.append("## 2. True Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired Comparisons vs. `Full-Strong` / `Best-Router` / `Strong-CISC@K`")
    lines.append("")
    lines.append("| Cross-Scale Track | `Cal-Base` | `Full-Strong` | `Strong-CISC@3/10` | `Best-Router` | **2-Draft Oracle** | **`v5-High`** | **Beyond-Both-Drafts** | `Δ vs Strong` [95% CI] ($p$) | `Δ vs Best-Router` ($p$) |")
    lines.append("| :--- | ---: | ---: | :---: | :---: | ---: | ---: | :---: | :---: | :---: |")

    for tag, label, _ in TRACK_PAIRS:
        d5 = _load(v5_dir / f"{tag}.json")
        if not d5 or not d5.get("two_draft_oracle_and_strong_paired"):
            continue
        r5 = d5["sealed_test_results"]
        td_wrap = d5["two_draft_oracle_and_strong_paired"]
        td = td_wrap["StructVOI-HighAcc"]
        br_name = td_wrap["best_router_name"]
        br_score = r5[br_name]["score"]
        sc3 = r5["Strong-CISC@3"]["score"] if "Strong-CISC@3" in r5 else None
        sc10 = r5["Strong-CISC@10"]["score"] if "Strong-CISC@10" in r5 else None
        ci = td["ci_95_vs_strong"]
        sc_str = f"{_pct(sc3)} / {_pct(sc10)}"
        br_short = br_name.replace("-LatMatched-HighB", "-HiLat")
        if d5["benchmark"] == "ptm_single":
            bw_str = f"† {td['method_exceeds_max_draft_count']}/{d5['n_sealed_test']} ({td['method_exceeds_max_draft_rate']*100:.1f}%)"
        else:
            bw_str = f"{td['both_drafts_wrong_fixed_count']}/{td['both_drafts_wrong_count']} ({td['both_drafts_wrong_recovery_rate']*100:.1f}%)"
        lines.append(
            f"| **{label}** | {_pct(td['weak_mean'])} | {_pct(td['strong_mean'])} | {sc_str} "
            f"| `{br_short}` {_pct(br_score)} | **{_pct(td['two_draft_oracle_mean'])}** | **{_pct(td['method_mean'])}** "
            f"| {bw_str} "
            f"| {_dpct(td['delta_vs_strong'])} [{ci[0]*100:+.2f}, {ci[1]*100:+.2f}] (`p={td['p_vs_strong']:.4f}`) "
            f"| {_dpct(td['delta_vs_best_router'])} (`p={td['p_vs_best_router']:.4f}`) |"
        )
    lines.append("")
    lines.append("> **Beyond-Both-Drafts Column Note:** For closed-set EM tracks, the denominator is strictly the subset where both weak and strong drafts fail (`max(EM_weak, EM_strong) = 0`) and the numerator counts exact EM=1 recoveries. For open-set `PTM-Single` (`†`), Set-F1 is continuous so the denominator is all `N=800` queries and the numerator counts queries where `F1(StructVOI) > max(F1_weak, F1_strong)` (`method_exceeds_max_draft`).")
    lines.append("")

    # Table 3: Realized Latency Accounting & Same-Sequence Cached vs Uncached KV-Cache Speedup
    lines.append("## 3. Complete Realized Latency Accounting & Exact Same-Sequence Cached vs. Uncached KV-Cache Ablation")
    lines.append("")
    lines.append("| Track | `Base 10-Draft` (ms) | `CPU Ctrl` (ms) | `v5-Bal Verifier` (ms) | `Uncached Same-Seq` (ms) | **Cache Speedup** | `v5-Bal E2E` (ms) | `v5-High E2E` (ms) | `AutoMix-Lat E2E` (ms) | `Full-Strong E2E` (ms) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for tag, label, _ in TRACK_PAIRS:
        d5 = _load(v5_dir / f"{tag}.json")
        if not d5:
            continue
        r5 = d5["sealed_test_results"]
        bal = r5["StructVOI-Balanced"]
        hi = r5["StructVOI-HighAcc"]
        unc = r5["Abl-Uncached-SameProbes-Bal"]
        am = r5["AutoMix-LatMatched"]
        st = r5.get("Full-Strong-Solver")
        spd = f"{unc['mean_latency_ms'] / bal['mean_latency_ms']:.2f}×" if bal["mean_latency_ms"] > 0.01 else "—"
        st_e2e = f"{st['mean_e2e_latency_ms']:.1f}" if st else "—"
        lines.append(
            f"| **{label}** | {bal['mean_base_draft_ms']:.1f} | {bal['mean_cpu_controller_ms']:.2f} "
            f"| {bal['mean_latency_ms']:.1f} | {unc['mean_latency_ms']:.1f} | **{spd}** "
            f"| {bal['mean_e2e_latency_ms']:.1f} | {hi['mean_e2e_latency_ms']:.1f} "
            f"| {am['mean_e2e_latency_ms']:.1f} | {st_e2e} |"
        )
    lines.append("")
    lines.append("> **Latency Accounting Note:** `E2E = Base 10-Draft + CPU Controller + Verifier/Escalation GPU` (`Full-Strong` skips base drafting, so `Base=0`). `TruthfulQA-MC2` and `MMLU-Pro` log single-query `serial_latency_ms` for `Full-Strong` (`307.8 ms`, `245.7 ms`), whereas earlier cached `CMB-Multi`, `MultiRC`, and `PTM-Single` logs recorded batch-amortized per-query `avg_latency_ms` for drafting/`Full-Strong` (`4.9–8.5 ms`) alongside single-query probe latencies (`prefill_ms`, `suffix_ms`). `Uncached Same-Seq` evaluates the **exact same probe sequence** without KV-cache prefix reuse using the analytical prefill bound (`2 * prefill_ms + suffix_ms` per bidirectional atom where GPU `uncached_ms` was not logged), yielding **2.56×–7.39×** estimated KV-cache speedup (direct GPU `probe_atoms_uncached_same_sequence` measurement is implemented in `engine.py` for fresh GPU timing).")
    lines.append("")

    # Table 4: Channel Calibration Audit & Adaptive Multi-Step (Step 1 / Step 2 / Step 3+) Audit
    lines.append("## 4. Held-Out Channel Calibration (Including Prior vs. Post ECE & Prior-Stratified $\\widehat{\\mathbb{E}}_{P_0}[\\hat\\ell]$) & Adaptive Steps")
    lines.append("")
    lines.append("| Track | `β_p` | `Prior→Post NLL` | `Prior→Post ECE` | `E_P0[LR] (L/M/H)` | `DEV Seq-Gate` | `Step-1` NLL (ECE) | `Step-2` NLL (ECE) | `Step-3+` NLL (ECE) |")
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for tag, label, _ in TRACK_PAIRS:
        d5 = _load(v5_dir / f"{tag}.json")
        if not d5:
            continue
        ca = d5["channel_calibration_audit"]
        sa = d5["adaptive_step_calibration_audit"]["buckets"]
        sg = d5["calibration_diagnostics"].get("seq_dev_gate") or {}
        bp = d5["calibration_diagnostics"].get("cal_prior_slope_beta", 1.0)
        strata = ca.get("prior_strata") or []
        lmh = "/".join(f"{s['empirical_E_P0_lr']:.2f}" for s in strata[:3]) if strata else f"{ca['empirical_E_P0_lr']:.2f}"
        if sg.get("activated"):
            sg_str = f"**ON** (`{sg.get('dev_nll_gain',0):+.4f}`)"
        elif sg.get("dev_n_steps", 0) > 0:
            sg_str = f"OFF (`{sg.get('dev_nll_gain',0):+.4f}`)"
        else:
            sg_str = f"OFF (`{sg.get('reason', 'base')}`)"

        def _sstat(k: str) -> str:
            b = sa.get(k, {})
            if not b or b.get("n", 0) == 0:
                return "—"
            return f"{b['tempered_post_nll']:.3f} ({b['tempered_post_ece']:.3f}, n={b['n']})"

        lines.append(
            f"| **{label}** | {bp:.2f} | {ca['prior_nll']:.3f}→{ca['post_nll']:.3f} | {ca['prior_ece']:.3f}→{ca['post_ece']:.3f} "
            f"| `{lmh}` | {sg_str} | {_sstat('step_1')} | {_sstat('step_2')} | {_sstat('step_3_plus')} |"
        )
    lines.append("")

    # Table 5: Three-Way Error Decomposition (True T-Step Budget Oracle) + Harmful Flips & Abstention
    lines.append("## 5. True Three-Way Error Decomposition (Exact $T$-Step Budget Oracle), Harmful-Flip Breakdown, & Abstention")
    lines.append("")
    lines.append("| Track | `Supp Def.` | `Budget Def.` | `Verif Gap` | `Achieved Δ` | `Harm Flips` (`+Inc/-Exc/Mix`) | `Abstention Utility` (100% / 80% / 50% cov) |")
    lines.append("| :--- | ---: | ---: | ---: | ---: | :---: | :---: |")

    for tag, label, _ in TRACK_PAIRS:
        d5 = _load(v5_dir / f"{tag}.json")
        if not d5:
            continue
        ed = d5["error_decomposition"]
        hf = d5["harmful_flip_breakdown_highacc"]
        ab = {round(x["target_coverage"], 1): x["realized_utility_accepted"] for x in d5["selective_abstention_curve_highacc"]}
        ab_str = f"{ab.get(1.0, 0)*100:.1f}% / {ab.get(0.8, 0)*100:.1f}% / {ab.get(0.5, 0)*100:.1f}%"
        lines.append(
            f"| **{label}** | {ed['support_deficit']*100:.2f}% | {ed['budget_deficit']*100:.2f}% "
            f"| {ed['verifier_calibration_noise_gap']*100:.2f}% | {ed['achieved_gain']*100:+.2f} "
            f"| {hf['n_harmful_flips']} (`{hf['false_inclusion_only']}/{hf['false_exclusion_only']}/{hf['mixed_inclusion_and_exclusion']}`) "
            f"| {ab_str} |"
        )
    lines.append("")

    # Table 6: Real-Data Within-Task Support-Coverage Sweep on PTM-Single
    sw = _load(ROOT / "runs" / "v5_server_results" / "ptm_real_support_sweep.json")
    if sw:
        lines.append("## 6. Controlled Within-Task Support-Coverage Sweep on REAL `PTM-Single T2 (3B→4B)` Sealed Test")
        lines.append("")
        lines.append("Holds task (`PTM-Single`), solver (`Qwen2.5-3B`), verifier (`Qwen3-4B`), utility (`Set-F1`), and budget (`T=8`) strictly fixed while varying candidate gold support retention in `{25%, 50%, 75%, 100%}`:")
        lines.append("")
        lines.append("| Retained Gold Support | $N$ | `u_base` | `u_support_oracle` | `u_budget_oracle (T=8)` | `u_structvoi` | `Supp Def.` | `Budget Def.` | `Verif Gap` | **`Achieved Gain`** |")
        lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for row in sw["sweep"]:
            lines.append(
                f"| {row['retained_gold_support_frac']*100:.0f}% | {row['n']} | {row['u_base']*100:.2f}% "
                f"| {row['u_support_oracle']*100:.2f}% | {row['u_budget_oracle_T8']*100:.2f}% "
                f"| **{row['u_structvoi']*100:.2f}%** | {row['support_deficit']*100:.2f}% "
                f"| {row['budget_deficit']*100:.2f}% | {row['verifier_gap']*100:.2f}% | **{row['achieved_gain']*100:+.2f}** |"
            )
        lines.append("")

    # Table 7: Complete 2x2 Decoupled Upgrade A Factorial Ablation (beta_p>=1 vs 3-strata)
    beta_dir = ROOT / "runs" / "v5_server_results" / "v5_abl_beta_only"
    strat_dir = ROOT / "runs" / "v5_server_results" / "v5_abl_strata_only"
    lines.append("## 7. Complete 2×2 Decoupled Upgrade-A Ablation: `β_p ≥ 1` vs. `3-Strata EVOI`")
    lines.append("")
    lines.append("Decouples the two components of Upgrade A across all 15 tracks: `no_nc` (`β_p=1, 1-stratum`), `β_p-only` (`β_p≥1, 1-stratum`), `3-strata-only` (`β_p=1, 3-strata`), and `v5.1 full` (`β_p≥1, 3-strata`, all with sequential tempering `OFF`).")
    lines.append("")
    lines.append("| Track | `β_p` | `no_nc` (Bal/Hi) | `β_p-only` (Bal/Hi) | `3-strata-only` (Bal/Hi) | **`v5.1 full` (Bal/Hi)** | `ΔHi` (`β` / `str` / `full`) | `ECE` (`no_nc→β_p`) | `R→W` (`00/10/01/11`) |")
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    c_vals = {k: {"bal": [], "hi": [], "ece": [], "rw": []} for k in ("no_nc", "beta", "strat", "full")}
    for tag, label, _ in TRACK_PAIRS:
        d5 = _load(v5_dir / f"{tag}.json")
        dnc = _load(nc_dir / f"{tag}.json")
        db = _load(beta_dir / f"{tag}.json")
        ds = _load(strat_dir / f"{tag}.json")
        if not (d5 and dnc and db and ds):
            continue
        bp = d5["calibration_diagnostics"].get("cal_prior_slope_beta", 1.0)
        for key, dd in [("no_nc", dnc), ("beta", db), ("strat", ds), ("full", d5)]:
            rr = dd["sealed_test_results"]
            c_vals[key]["bal"].append(rr["StructVOI-Balanced"]["score"])
            c_vals[key]["hi"].append(rr["StructVOI-HighAcc"]["score"])
            c_vals[key]["ece"].append(dd["channel_calibration_audit"]["post_ece"])
            c_vals[key]["rw"].append(rr["StructVOI-HighAcc"]["r_to_w"])
        r0, rb, rs, rf = (x["sealed_test_results"] for x in (dnc, db, ds, d5))
        d_b = (rb["StructVOI-HighAcc"]["score"] - r0["StructVOI-HighAcc"]["score"]) * 100
        d_s = (rs["StructVOI-HighAcc"]["score"] - r0["StructVOI-HighAcc"]["score"]) * 100
        d_f = (rf["StructVOI-HighAcc"]["score"] - r0["StructVOI-HighAcc"]["score"]) * 100
        lines.append(
            f"| **{label}** | {bp:.2f} "
            f"| {r0['StructVOI-Balanced']['score']*100:.2f}/{r0['StructVOI-HighAcc']['score']*100:.2f} "
            f"| {rb['StructVOI-Balanced']['score']*100:.2f}/{rb['StructVOI-HighAcc']['score']*100:.2f} "
            f"| {rs['StructVOI-Balanced']['score']*100:.2f}/{rs['StructVOI-HighAcc']['score']*100:.2f} "
            f"| **{rf['StructVOI-Balanced']['score']*100:.2f}/{rf['StructVOI-HighAcc']['score']*100:.2f}** "
            f"| `{d_b:+.2f}/{d_s:+.2f}/{d_f:+.2f}` "
            f"| {dnc['channel_calibration_audit']['post_ece']:.3f}→{db['channel_calibration_audit']['post_ece']:.3f} "
            f"| `{r0['StructVOI-HighAcc']['r_to_w']}/{rb['StructVOI-HighAcc']['r_to_w']}/{rs['StructVOI-HighAcc']['r_to_w']}/{rf['StructVOI-HighAcc']['r_to_w']}` |"
        )
    if c_vals["full"]["hi"]:
        m = lambda k, fld: sum(c_vals[k][fld]) / len(c_vals[k][fld])
        s = lambda k, fld: sum(c_vals[k][fld])
        lines.append(
            f"| **15-Track Mean / Total** | — "
            f"| {m('no_nc','bal')*100:.2f}/{m('no_nc','hi')*100:.2f} "
            f"| {m('beta','bal')*100:.2f}/{m('beta','hi')*100:.2f} "
            f"| {m('strat','bal')*100:.2f}/{m('strat','hi')*100:.2f} "
            f"| **{m('full','bal')*100:.2f}/{m('full','hi')*100:.2f}** "
            f"| `{(m('beta','hi')-m('no_nc','hi'))*100:+.2f}/{(m('strat','hi')-m('no_nc','hi'))*100:+.2f}/{(m('full','hi')-m('no_nc','hi'))*100:+.2f}` "
            f"| {m('no_nc','ece'):.4f}→{m('beta','ece'):.4f} "
            f"| `{s('no_nc','rw')}/{s('beta','rw')}/{s('strat','rw')}/{s('full','rw')}` |"
        )
    lines.append("")

    # Table 8 & 9: Paired Statistical Audits + DEV Partial-Verification Diagnostic
    audit_data = _load(ROOT / "runs" / "v5_server_results" / "v5_debt_paired_audits.json")
    if audit_data and "tracks" in audit_data:
        tr_map = audit_data["tracks"]
        lines.append("## 8. Paired Cluster-Bootstrap Audits: Per-Query Risk-Matched Controls, Global Budget Controls, & 2-Draft Oracle")
        lines.append("")
        lines.append("All paired deltas report 5,000-resample cluster-bootstrap 95% CIs and cluster sign-flip permutation $p$-values (`Diag-ME(Risk)` matches BOTH per-query atom count $k_i$ AND the anchored risk-aware decoder $\\lambda$).")
        lines.append("")
        lines.append("| Track | `Bal − Diag-ME(Risk)` ($p$) | `Hi − Diag-ME(Risk)` ($p$) | `Hi − Diag-Rand(Risk)` ($p$) | `Bal − ME-LatMatched` ($p$) | `2step−1step DiD` ($p$) | `Hi − 2-Draft Oracle` [95% CI] ($p$) |")
        lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: |")
        for tag, label, _ in TRACK_PAIRS:
            at = tr_map.get(tag)
            if not at:
                continue
            pt = at["paired_tests"]
            def _fmt(k: str) -> str:
                if k not in pt:
                    return "—"
                r = pt[k]
                return f"{r['delta']*100:+.2f} (`{r['p_value']:.4f}`)"
            ora_s = "—"
            if "hi_vs_two_draft_oracle" in pt:
                r = pt["hi_vs_two_draft_oracle"]
                ora_s = f"{r['delta']*100:+.2f} [{r['ci_95'][0]*100:+.1f}, {r['ci_95'][1]*100:+.1f}] (`{r['p_value']:.4f}`)"
            lines.append(
                f"| **{label}** | {_fmt('bal_vs_diag_me_risk')} | {_fmt('hi_vs_diag_me_risk')} "
                f"| {_fmt('hi_vs_diag_rand_risk')} | {_fmt('bal_vs_me_lat')} "
                f"| {_fmt('step2_vs_step1_did')} | {ora_s} |"
            )
        lines.append("")

        lines.append("## 9. DEV-Only Partial-Verification (`0 < k_i < m`) & Atom-Set Overlap Diagnostic (`HighAcc`)")
        lines.append("")
        lines.append("Strictly computed on `DEV` (zero access to `sealed_vault/`). Explains why closed-set EM-EVOI coincides with risk-matched Max-Entropy (`91%–100%` Jaccard overlap on partial queries, or `62%–98%` full-pool `k=m` probing), whereas open-set Set-F1 EVOI (`m ≈ 22`, `0%` full-pool probing) selects genuinely different boundary atoms (`51%–52%` Jaccard overlap) and beats risk-matched Max-Entropy (`+0.8` to `+1.1 pt` on DEV partial queries; `+0.56 pt, p=0.0002` on PTM T1 sealed test).")
        lines.append("")
        lines.append("| Track | Mean $m$ | `k=0` / `0<k<m` / `k=m` | `Jacc(EVOI,ME)` | `Same-Set%` | `Base` | `VOI` | `ME(Risk)` | `Rand` | `Same-k Oracle` |")
        lines.append("| :--- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for tag, label, _ in TRACK_PAIRS:
            at = tr_map.get(tag)
            if not at:
                continue
            pd = at["dev_diagnostics"]["partial_diag_HighAcc"]
            def _optp(v: float | None) -> str:
                return f"{v*100:.1f}%" if v is not None else "—"
            lines.append(
                f"| **{label}** | {pd['mean_m']:.1f} "
                f"| `{pd['frac_k0']*100:.0f}% / {pd['frac_k_partial']*100:.0f}% / {pd['frac_k_full']*100:.0f}%` "
                f"| {_optp(pd['evoi_vs_maxent_jaccard_on_partial'])} | {_optp(pd['evoi_vs_maxent_exact_same_set_rate'])} "
                f"| {_optp(pd['partial_base_score'])} | **{_optp(pd['partial_voi_score'])}** "
                f"| {_optp(pd['partial_me_risk_score'])} | {_optp(pd['partial_rand_risk_score'])} "
                f"| {_optp(pd['partial_same_k_subset_oracle'])} |"
            )
        lines.append("")

    out_md = ROOT / "docs" / "V5_SERVER_EVAL_REPORT.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"[OK] Wrote {out_md} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
