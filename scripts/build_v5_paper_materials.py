"""Build the complete GitHub-ready `paper_materials_v5_rebuttal_2026-12-26/` paper revision kit.

Packages:
  - Clean flat CSV tables for all 15 cached GPU server tracks (all methods, v4-vs-v5 ablations,
    two-draft oracle & Full-Strong/Best-Router paired CIs, full E2E latency & same-sequence cache
    speedup, channel & adaptive step-1/2/3+ calibration audit, three-way decomposition + harmful
    flips + abstention, and real PTM-Single within-task support sweep).
  - Camera-ready LaTeX tables (`latex_tables_v5.tex`) generated programmatically from JSON.
  - Lossless raw JSON summaries (`data_tables/json/`) + gzipped per-example traces (`data_tables/cases_gz/`).
  - Protocol freeze manifest (`data_tables/manifests/protocol_freeze.json`).
  - Markdown reports & reviewer-to-revision mapping guide (`README.md`).
"""

from __future__ import annotations

import csv
import gzip
import json
import shutil
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "paper_materials_v5_rebuttal_2026-12-26"

TRACK_PAIRS: list[tuple[str, str, str]] = [
    ("tqa_t2_3b_4b", "TruthfulQA-MC2 3B->4B", "tqa_t2_3b_4b.json"),
    ("tqa_t2_17b_4b", "TruthfulQA-MC2 1.7B->4B", "tqa_t2_17b_4b.json"),
    ("tqa_t1_4b", "TruthfulQA-MC2 4B->4B (T1)", "tqa_t1_4b.json"),
    ("cmb_t2_3b_4b_chatml", "CMB-Multi 3B->4B", "cmb_t2_3b_4b_chatml.json"),
    ("cmb_t2_17b_4b_chatml", "CMB-Multi 1.7B->4B", "cmb_t2_17b_4b_chatml.json"),
    ("cmb_t1_4b_chatml", "CMB-Multi 4B->4B (T1)", "cmb_t1_4b_chatml.json"),
    ("cmb_t3_rag_4b_chatml", "CMB-Multi 4B+RAG (T3)", "cmb_t3_rag_4b_chatml.json"),
    ("mrc_t2_3b_4b_chatml", "MultiRC 3B->4B", "mrc_t2_3b_4b_chatml.json"),
    ("mrc_t2_17b_4b_chatml", "MultiRC 1.7B->4B", "mrc_t2_17b_4b_chatml.json"),
    ("mrc_t1_4b_chatml", "MultiRC 4B->4B (T1)", "mrc_t1_4b_chatml.json"),
    ("mmlu_pro_t2_3b_4b", "MMLU-Pro 3B->4B", "mmlu_pro_t2_3b_4b.json"),
    ("mmlu_pro_t2_17b_4b", "MMLU-Pro 1.7B->4B", "mmlu_pro_t2_17b_4b.json"),
    ("mmlu_pro_t1_4b", "MMLU-Pro 4B->4B (T1)", "mmlu_pro_t1_4b.json"),
    ("ptm_t1_4b_v5", "PTM-Single 4B->4B (T1)", "ptm_t1_4b_v4.json"),
    ("ptm_t2_3b_4b_v5", "PTM-Single 3B->4B (T2)", "ptm_t2_3b_4b_v4.json"),
]


def _load(p: Path) -> dict[str, Any] | None:
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _tex_esc(s: str) -> str:
    return s.replace("_", r"\_").replace("->", r"$\to$").replace("%", r"\%")


def _p(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "--"
    return f"{x * 100:.{digits}f}"


def _dp(x: float | None, digits: int = 2) -> str:
    if x is None:
        return "--"
    return f"{x * 100:+.{digits}f}"


def main() -> None:
    v4_dir = ROOT / "runs" / "v4_gpu_results"
    v5_root = ROOT / "runs" / "v5_server_results"
    v5_dir = v5_root / "v5_primary"
    nc_dir = v5_root / "v5_abl_no_nc"
    s1_dir = v5_root / "v5_abl_1step"
    cases_dir = v5_root / "v5_cases"
    syn_file = ROOT / "runs" / "v5_rebuttal_benchmarks" / "v5_validation_report.json"

    if OUT_DIR.exists():
        shutil.rmtree(OUT_DIR)
    data_dir = OUT_DIR / "data_tables"
    json_dir = data_dir / "json"
    cases_gz_dir = data_dir / "cases_gz"
    man_dir = data_dir / "manifests"
    for d in (OUT_DIR, data_dir, json_dir / "v5_primary", json_dir / "v5_abl_1step", json_dir / "v5_abl_no_nc", cases_gz_dir, man_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Copy Markdown docs & manifest
    for doc_name in ("V5_SERVER_EVAL_REPORT.md", "V5_REBUTTAL_UPGRADES.md"):
        src = ROOT / "docs" / doc_name
        if src.exists():
            shutil.copy2(src, OUT_DIR / doc_name)
    shutil.copy2(ROOT / "manifests" / "protocol_freeze.json", man_dir / "protocol_freeze.json")

    # 2. Copy lossless JSON summaries + gzip per-example traces
    for src_sub, dst_sub in [(v5_dir, "v5_primary"), (s1_dir, "v5_abl_1step"), (nc_dir, "v5_abl_no_nc")]:
        if src_sub.exists():
            for p in sorted(src_sub.glob("*.json")):
                shutil.copy2(p, json_dir / dst_sub / p.name)
    sw_src = v5_root / "ptm_real_support_sweep.json"
    if sw_src.exists():
        shutil.copy2(sw_src, json_dir / "ptm_real_support_sweep.json")
    if syn_file.exists():
        shutil.copy2(syn_file, json_dir / "v5_synthetic_stress_benchmarks.json")

    if cases_dir.exists():
        for p in sorted(cases_dir.glob("*.jsonl")):
            out_gz = cases_gz_dir / f"{p.name}.gz"
            with p.open("rb") as fin, gzip.open(out_gz, "wb", compresslevel=9) as fout:
                shutil.copyfileobj(fin, fout)

    # 3. Build flat CSV tables
    all_method_rows: list[dict[str, Any]] = []
    cmp_rows: list[dict[str, Any]] = []
    oracle_rows: list[dict[str, Any]] = []
    lat_rows: list[dict[str, Any]] = []
    cal_rows: list[dict[str, Any]] = []
    dec_rows: list[dict[str, Any]] = []

    for tag, label, v4_name in TRACK_PAIRS:
        d4 = _load(v4_dir / v4_name)
        d5 = _load(v5_dir / f"{tag}.json")
        ds1 = _load(s1_dir / f"{tag}.json")
        if not d5:
            continue
        r5 = d5["sealed_test_results"]
        r4 = d4["sealed_test_results"] if d4 else {}

        # All methods flat CSV
        for mname, m in r5.items():
            all_method_rows.append({
                "track_tag": tag,
                "track_label": label,
                "benchmark": d5["benchmark"],
                "n_sealed_test": d5["n_sealed_test"],
                "method": mname,
                "score": m["score"],
                "delta_vs_cal_base": m["delta_vs_cal_base"],
                "delta_vs_sc10": m["delta_vs_sc10"],
                "ci95_low": m["ci_95"][0],
                "ci95_high": m["ci_95"][1],
                "p_raw": m["p_raw"],
                "p_holm": m["p_holm"],
                "w_to_r": m["w_to_r"],
                "r_to_w": m["r_to_w"],
                "net_flips": m["net_flips"],
                "trigger_rate": m["trigger_rate"],
                "mean_atoms": m["mean_atoms"],
                "mean_prefill_tok": m["mean_prefill_tok"],
                "mean_suffix_tok": m["mean_suffix_tok"],
                "mean_decode_tok": m["mean_decode_tok"],
                "mean_verifier_ms": m["mean_latency_ms"],
                "mean_base_draft_ms": m["mean_base_draft_ms"],
                "mean_cpu_ctrl_ms": m["mean_cpu_controller_ms"],
                "mean_e2e_ms": m["mean_e2e_latency_ms"],
            })

        # v4 vs v5 + full fair ablations CSV (explicitly includes Diag-MaxEnt-w-VOIGate & MaxEnt-Atom-HighB!)
        s1_r = ds1["sealed_test_results"] if ds1 else {}
        cmp_rows.append({
            "track_tag": tag,
            "track_label": label,
            "cal_base": r5["Calibrated-Base"]["score"],
            "v4_bal": r4.get("StructVOI-Balanced", {}).get("score", ""),
            "v5_1step_bal": s1_r.get("StructVOI-Balanced", {}).get("score", ""),
            "v5_bal": r5["StructVOI-Balanced"]["score"],
            "diag_maxent_w_voigate": r5.get("Diag-MaxEnt-w-VOIGate", {}).get("score", ""),
            "v4_high": r4.get("StructVOI-HighAcc", {}).get("score", ""),
            "v5_1step_high": s1_r.get("StructVOI-HighAcc", {}).get("score", ""),
            "v5_high": r5["StructVOI-HighAcc"]["score"],
            "maxent_atom_highb": r5.get("Max-Entropy-Atom-HighB", {}).get("score", ""),
            "v5_wo_risk_decode_high": r5["Abl-wo-RiskAwareDecode-HighAcc"]["score"],
            "v4_high_w_to_r": r4.get("StructVOI-HighAcc", {}).get("w_to_r", ""),
            "v4_high_r_to_w": r4.get("StructVOI-HighAcc", {}).get("r_to_w", ""),
            "v5_high_w_to_r": r5["StructVOI-HighAcc"]["w_to_r"],
            "v5_high_r_to_w": r5["StructVOI-HighAcc"]["r_to_w"],
        })

        # Two-draft oracle + Full-Strong / Best-Router / Strong-CISC@K CSV
        td_wrap = d5.get("two_draft_oracle_and_strong_paired")
        if td_wrap:
            td = td_wrap["StructVOI-HighAcc"]
            br_name = td_wrap["best_router_name"]
            oracle_rows.append({
                "track_tag": tag,
                "track_label": label,
                "cal_base": td["weak_mean"],
                "full_strong": td["strong_mean"],
                "strong_sc3": r5.get("Strong-SC@3", {}).get("score", ""),
                "strong_cisc3": r5.get("Strong-CISC@3", {}).get("score", ""),
                "strong_sc10": r5.get("Strong-SC@10", {}).get("score", ""),
                "strong_cisc10": r5.get("Strong-CISC@10", {}).get("score", ""),
                "best_router_name": br_name,
                "best_router_score": r5[br_name]["score"],
                "two_draft_oracle": td["two_draft_oracle_mean"],
                "v5_high": td["method_mean"],
                "both_wrong_fixed": td["both_drafts_wrong_fixed_count"],
                "both_wrong_total": td["both_drafts_wrong_count"],
                "both_wrong_recovery_rate": td["both_drafts_wrong_recovery_rate"],
                "delta_vs_strong": td["delta_vs_strong"],
                "ci95_vs_strong_low": td["ci_95_vs_strong"][0],
                "ci95_vs_strong_high": td["ci_95_vs_strong"][1],
                "p_vs_strong": td["p_vs_strong"],
                "w_to_r_vs_strong": td["w_to_r_vs_strong"],
                "r_to_w_vs_strong": td["r_to_w_vs_strong"],
                "delta_vs_best_router": td["delta_vs_best_router"],
                "p_vs_best_router": td["p_vs_best_router"],
            })

        # Latency & same-seq cache CSV
        bal = r5["StructVOI-Balanced"]
        hi = r5["StructVOI-HighAcc"]
        unc_b = r5["Abl-Uncached-SameProbes-Bal"]
        unc_h = r5["Abl-Uncached-SameProbes-High"]
        am = r5["AutoMix-LatMatched"]
        rl = r5["RouteLLM-LatMatched"]
        st = r5.get("Full-Strong-Solver")
        lat_rows.append({
            "track_tag": tag,
            "track_label": label,
            "base_10draft_ms": bal["mean_base_draft_ms"],
            "v5_bal_cpu_ms": bal["mean_cpu_controller_ms"],
            "v5_bal_verifier_ms": bal["mean_latency_ms"],
            "v5_bal_uncached_same_seq_ms": unc_b["mean_latency_ms"],
            "v5_bal_cache_speedup": round(unc_b["mean_latency_ms"] / bal["mean_latency_ms"], 3) if bal["mean_latency_ms"] > 0 else "",
            "v5_bal_e2e_ms": bal["mean_e2e_latency_ms"],
            "v5_high_verifier_ms": hi["mean_latency_ms"],
            "v5_high_uncached_same_seq_ms": unc_h["mean_latency_ms"],
            "v5_high_cache_speedup": round(unc_h["mean_latency_ms"] / hi["mean_latency_ms"], 3) if hi["mean_latency_ms"] > 0 else "",
            "v5_high_e2e_ms": hi["mean_e2e_latency_ms"],
            "automix_lat_e2e_ms": am["mean_e2e_latency_ms"],
            "routellm_lat_e2e_ms": rl["mean_e2e_latency_ms"],
            "full_strong_e2e_ms": st["mean_e2e_latency_ms"] if st else "",
        })

        # Calibration & adaptive step-1/2/3+ audit CSV (full prior vs post ECE + L/M/H strata!)
        ca = d5["channel_calibration_audit"]
        sa = d5["adaptive_step_calibration_audit"]["buckets"]
        sg = d5["calibration_diagnostics"].get("seq_dev_gate") or {}
        strata = ca.get("prior_strata") or []
        cal_rows.append({
            "track_tag": tag,
            "track_label": label,
            "n_atoms_eval": ca["n"],
            "prior_slope_beta": d5["calibration_diagnostics"].get("cal_prior_slope_beta", 1.0),
            "prior_nll": round(ca["prior_nll"], 5),
            "post_nll": round(ca["post_nll"], 5),
            "prior_ece": round(ca["prior_ece"], 5),
            "post_ece": round(ca["post_ece"], 5),
            "lr_auc": round(ca["lr_auc"], 5),
            "emp_E_P0_lr": round(ca["empirical_E_P0_lr"], 5),
            "emp_E_P0_low": round(strata[0]["empirical_E_P0_lr"], 4) if len(strata) >= 1 else "",
            "emp_E_P0_mid": round(strata[1]["empirical_E_P0_lr"], 4) if len(strata) >= 2 else "",
            "emp_E_P0_high": round(strata[2]["empirical_E_P0_lr"], 4) if len(strata) >= 3 else "",
            "quadrature_bin_max_rel_err": ca["quadrature_bin_max_rel_discrepancy"],
            "dev_seq_gate_activated": sg.get("activated", False),
            "dev_seq_gate_n_steps": sg.get("dev_n_steps", 0),
            "dev_seq_gate_nll_gain": sg.get("dev_nll_gain", ""),
            "dev_seq_gate_score_diff": sg.get("dev_score_diff", ""),
            "step1_n": sa.get("step_1", {}).get("n", 0),
            "step1_post_nll": round(sa.get("step_1", {}).get("tempered_post_nll", 0.0), 5),
            "step1_post_ece": round(sa.get("step_1", {}).get("tempered_post_ece", 0.0), 5),
            "step2_n": sa.get("step_2", {}).get("n", 0),
            "step2_post_nll": round(sa.get("step_2", {}).get("tempered_post_nll", 0.0), 5),
            "step2_post_ece": round(sa.get("step_2", {}).get("tempered_post_ece", 0.0), 5),
            "step3p_n": sa.get("step_3_plus", {}).get("n", 0),
            "step3p_post_nll": round(sa.get("step_3_plus", {}).get("tempered_post_nll", 0.0), 5),
            "step3p_post_ece": round(sa.get("step_3_plus", {}).get("tempered_post_ece", 0.0), 5),
        })

        # Decomposition, harmful flips & abstention CSV
        ed = d5["error_decomposition"]
        hf = d5["harmful_flip_breakdown_highacc"]
        ab = {round(x["target_coverage"], 1): x["realized_utility_accepted"] for x in d5["selective_abstention_curve_highacc"]}
        dec_rows.append({
            "track_tag": tag,
            "track_label": label,
            "u_base": ed["u_base"],
            "u_support_oracle": ed["u_support_oracle"],
            "u_budget_oracle": ed["u_budget_oracle"],
            "u_final_bal": ed["u_final_structvoi"],
            "support_deficit": ed["support_deficit"],
            "budget_deficit": ed["budget_deficit"],
            "verifier_gap": ed["verifier_calibration_noise_gap"],
            "achieved_gain_bal": ed["achieved_gain"],
            "harmful_flips_high": hf["n_harmful_flips"],
            "harmful_flip_rate_high": hf["harmful_flip_rate"],
            "harm_false_inc_only": hf["false_inclusion_only"],
            "harm_false_exc_only": hf["false_exclusion_only"],
            "harm_mixed": hf["mixed_inclusion_and_exclusion"],
            "abstention_u_100": round(ab.get(1.0, 0.0), 5),
            "abstention_u_80": round(ab.get(0.8, 0.0), 5),
            "abstention_u_50": round(ab.get(0.5, 0.0), 5),
        })

    _write_csv(data_dir / "v5_all_methods_15tracks.csv", list(all_method_rows[0].keys()), all_method_rows)
    _write_csv(data_dir / "v5_vs_v4_and_ablations.csv", list(cmp_rows[0].keys()), cmp_rows)
    _write_csv(data_dir / "v5_two_draft_oracle_and_strong_paired.csv", list(oracle_rows[0].keys()), oracle_rows)
    _write_csv(data_dir / "v5_latency_and_same_seq_cache.csv", list(lat_rows[0].keys()), lat_rows)
    _write_csv(data_dir / "v5_calibration_and_adaptive_steps.csv", list(cal_rows[0].keys()), cal_rows)
    _write_csv(data_dir / "v5_decomposition_harmful_abstention.csv", list(dec_rows[0].keys()), dec_rows)

    sw = _load(sw_src)
    if sw:
        _write_csv(data_dir / "ptm_real_within_task_support_sweep.csv", list(sw["sweep"][0].keys()), sw["sweep"])

    # 4. Programmatically generate camera-ready LaTeX tables (`latex_tables_v5.tex`)
    tex: list[str] = [
        "% Auto-generated StructVOI v5 rebuttal & revision LaTeX tables",
        "% Source: runs/v5_server_results/ (sealed_vault blind evaluation) & v5_synthetic_stress_benchmarks.json",
        "% Requires: \\usepackage{booktabs,multirow}",
        "",
        "% ==========================================================================",
        "% Table V5-1: v4 vs. v5 Head-to-Head & Same-Gate Max-Entropy / Lookahead Ablations",
        "% ==========================================================================",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{StructVOI v4 vs.\ v5 evaluation across 15 cached GPU server tracks (EM for closed-set, Set-F1 for PTM-Single), explicitly reporting same-gate \texttt{Diag-ME+VOIGate} (matched Stage-1 gate and atom count) and \texttt{MaxEnt-HiB} alongside \texttt{1Step-Bal} and \texttt{wo-RiskDec}.}",
        r"\label{tab:v5_head_to_head}",
        r"\begin{tabular}{lrrrrrrrrrc}",
        r"\toprule",
        r"Track & Base & v4-Bal & 1Step-Bal & \textbf{v5-Bal} & Diag-ME & v4-Hi & \textbf{v5-Hi} & MaxEnt-HiB & wo-RiskDec & \textbf{v5 W/R} \\",
        r"\midrule",
    ]
    for r in cmp_rows:
        v4b = _p(r["v4_bal"]) if r["v4_bal"] != "" else "--"
        s1b = _p(r["v5_1step_bal"]) if r["v5_1step_bal"] != "" else "--"
        dme = _p(r["diag_maxent_w_voigate"]) if r["diag_maxent_w_voigate"] != "" else "--"
        v4h = _p(r["v4_high"]) if r["v4_high"] != "" else "--"
        mhb = _p(r["maxent_atom_highb"]) if r["maxent_atom_highb"] != "" else "--"
        wr5 = f"{r['v5_high_w_to_r']}/{r['v5_high_r_to_w']}"
        tex.append(
            f"{_tex_esc(r['track_label'])} & {_p(r['cal_base'])} & {v4b} & {s1b} & \\textbf{{{_p(r['v5_bal'])}}} & {dme} "
            f"& {v4h} & \\textbf{{{_p(r['v5_high'])}}} & {mhb} & {_p(r['v5_wo_risk_decode_high'])} & \\textbf{{{wr5}}} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        "% ==========================================================================",
        "% Table V5-2: Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired CIs",
        "% ==========================================================================",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{True input-dependent two-draft oracle ($\max(U_{\text{weak}}, U_{\text{strong}})$), recovery when both weak and strong drafts fail, and cluster-bootstrap 95\% paired CIs against \texttt{Full-Strong}, \texttt{Strong-CISC@10}, and the strongest evaluated router.}",
        r"\label{tab:v5_two_draft_oracle}",
        r"\begin{tabular}{lrrrrrrcl}",
        r"\toprule",
        r"Cross-Scale Track & Base & Strong & Str-CISC@10 & Best-Router & 2-Draft Ora & \textbf{v5-Hi} & Both-Wrong Fixed & $\Delta$ vs Strong [95\% CI] ($p$) \\",
        r"\midrule",
    ]
    for r in oracle_rows:
        sc10 = _p(r["strong_cisc10"]) if r["strong_cisc10"] != "" else "--"
        bwf = f"{r['both_wrong_fixed']}/{r['both_wrong_total']} ({r['both_wrong_recovery_rate']*100:.1f}\\%)"
        ci_s = f"{_dp(r['delta_vs_strong'])} [{_dp(r['ci95_vs_strong_low'])}, {_dp(r['ci95_vs_strong_high'])}] ($p={r['p_vs_strong']:.4f}$)"
        tex.append(
            f"{_tex_esc(r['track_label'])} & {_p(r['cal_base'])} & {_p(r['full_strong'])} & {sc10} "
            f"& {_p(r['best_router_score'])} & {_p(r['two_draft_oracle'])} & \\textbf{{{_p(r['v5_high'])}}} "
            f"& {bwf} & {ci_s} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        "% ==========================================================================",
        "% Table V5-3: Realized E2E Latency & Same-Sequence KV-Cache Speedup",
        "% ==========================================================================",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Realized latency breakdown (ms/query) and same-sequence cached vs.\ uncached KV-cache ablation (holding the queried atom sequence identical; analytical prefill bound $2\cdot\text{pf}+\text{sf}$ where GPU \texttt{uncached\_ms} was not logged). \texttt{E2E = Base 10-Draft + CPU Ctrl + Verifier GPU}.}",
        r"\label{tab:v5_latency_cache}",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Track & Base10 & CPU & v5-Bal Ver & Uncached & \textbf{Speedup} & v5-Bal E2E & v5-Hi E2E & AutoMix-Lat & Strong E2E \\",
        r"\midrule",
    ]
    for r in lat_rows:
        st_e2e = f"{r['full_strong_e2e_ms']:.1f}" if r["full_strong_e2e_ms"] != "" else "--"
        spd = f"\\textbf{{{r['v5_bal_cache_speedup']:.2f}$\\times$}}" if r["v5_bal_cache_speedup"] != "" else "--"
        tex.append(
            f"{_tex_esc(r['track_label'])} & {r['base_10draft_ms']:.1f} & {r['v5_bal_cpu_ms']:.2f} "
            f"& {r['v5_bal_verifier_ms']:.1f} & {r['v5_bal_uncached_same_seq_ms']:.1f} & {spd} "
            f"& {r['v5_bal_e2e_ms']:.1f} & {r['v5_high_e2e_ms']:.1f} & {r['automix_lat_e2e_ms']:.1f} & {st_e2e} \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        "% ==========================================================================",
        "% Table V5-4: Held-Out Channel & Adaptive Multi-Step Calibration Audit",
        "% ==========================================================================",
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        r"\caption{Held-out verifier channel calibration (including Prior vs.\ Post ECE and prior-stratified $\widehat{\mathbb{E}}_{P_0}[\hat{\ell}]$ across Low/Mid/High tertiles) and adaptive multi-step (Steps 1, 2, 3+) audit.}",
        r"\label{tab:v5_calibration_audit}",
        r"\begin{tabular}{lrrrrrrr}",
        r"\toprule",
        r"Track & $\beta_p$ & Prior$\to$Post NLL & Prior$\to$Post ECE & $\widehat{\mathbb{E}}_{P_0}[\hat{\ell}]$ (L/M/H) & Step-1 NLL (ECE) & Step-2 NLL (ECE) & Step-3+ NLL (ECE) \\",
        r"\midrule",
    ]
    for r in cal_rows:
        lmh = f"{r['emp_E_P0_low']:.2f}/{r['emp_E_P0_mid']:.2f}/{r['emp_E_P0_high']:.2f}" if r["emp_E_P0_low"] != "" else f"{r['emp_E_P0_lr']:.2f}"
        tex.append(
            f"{_tex_esc(r['track_label'])} & {r['prior_slope_beta']:.2f} & {r['prior_nll']:.3f}$\\to${r['post_nll']:.3f} "
            f"& {r['prior_ece']:.3f}$\\to${r['post_ece']:.3f} & {lmh} "
            f"& {r['step1_post_nll']:.3f} ({r['step1_post_ece']:.3f}) "
            f"& {r['step2_post_nll']:.3f} ({r['step2_post_ece']:.3f}) "
            f"& {r['step3p_post_nll']:.3f} ({r['step3p_post_ece']:.3f}) \\\\"
        )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
        "% ==========================================================================",
        "% Table V5-5: Controlled Within-Task Support Sweep on Real PTM-Single T2",
        "% ==========================================================================",
        r"\begin{table}[t]",
        r"\centering",
        r"\small",
        r"\caption{Controlled within-task candidate support sweep on real \texttt{PTM-Single T2} (Qwen2.5-3B $\to$ Qwen3-4B, Set-F1, $T=8$, $N=800$).}",
        r"\label{tab:v5_ptm_support_sweep}",
        r"\begin{tabular}{rrrrrrr}",
        r"\toprule",
        r"Retained Gold & $u_{\text{base}}$ & $u_{\text{sup}}$ & $u_{\text{bud}(8)}$ & \textbf{$u_{\text{VOI}}$} & Bud.\ Def. & \textbf{Gain} \\",
        r"\midrule",
    ]
    if sw:
        for row in sw["sweep"]:
            tex.append(
                f"{row['retained_gold_support_frac']*100:.0f}\\% & {_p(row['u_base'])} & {_p(row['u_support_oracle'])} "
                f"& {_p(row['u_budget_oracle_T8'])} & \\textbf{{{_p(row['u_structvoi'])}}} "
                f"& {_p(row['budget_deficit'])} & \\textbf{{{_dp(row['achieved_gain'])}}} \\\\"
            )
    tex += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]

    syn = _load(syn_file)
    if syn:
        b3 = syn["benchmark_3_small_state_multistep_dp_vs_heuristic"]
        b2 = syn["benchmark_2_correlated_multistep_sequential_tempering"]
        tex += [
            "",
            "% ==========================================================================",
            "% Table V5-6: Small-State Exact Finite-Horizon DP vs Exact-2Step vs Eq. (9)",
            "% ==========================================================================",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\caption{Small-state multi-step planning benchmark ($N=500$, horizon $T=3$, $\eta=0.2$, base EM $=54.40\%$) comparing Eq.~(9) discounted 1-step heuristic, exact 2-step lookahead, and exact finite-horizon DP.}",
            r"\label{tab:v5_multistep_dp}",
            r"\begin{tabular}{lrrrrr}",
            r"\toprule",
            r"Policy & EM (\%) & Mean Cost & Net Utility & Mean Atoms & CPU (ms) \\",
            r"\midrule",
        ]
        pols = b3.get("policies", {})
        for pk, plbl in [
            ("discounted_1step_rho085", r"Eq.~(9) 1-Step ($\rho=0.85$)"),
            ("exact_2step_lookahead", r"\textbf{Exact 2-Step Lookahead}"),
            ("exact_finite_horizon_dp", r"Exact Finite-Horizon DP ($T=3$)"),
        ]:
            pr = pols.get(pk, {})
            if pr:
                tex.append(
                    f"{plbl} & {_p(pr['em'])} & {pr['mean_cost']:.4f} & {pr['net_utility_em_minus_eta_cost']:.4f} "
                    f"& {pr['mean_atoms']:.2f} & {pr['mean_cpu_ms']:.3f} \\\\"
                )
        tex += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
            "",
            "% ==========================================================================",
            "% Table V5-7: Correlated Multi-Step Probes (rho=0.65) Sequential Debiasing",
            "% ==========================================================================",
            r"\begin{table}[t]",
            r"\centering",
            r"\small",
            r"\caption{Correlated-probe stress test (intra-query error correlation $\rho=0.65$, $N=1000$, base EM $=25.90\%$). Sequential cross-probe debiasing reduces Step-3+ NLL from $0.331$ to $0.267$ and raises EM from $60.60\%$ to $63.80\%$.}",
            r"\label{tab:v5_correlated_seq}",
            r"\begin{tabular}{lrrrr}",
            r"\toprule",
            r"Adaptive Step Bucket & $n$ & Untempered NLL & \textbf{Seq-Debiased NLL} & Unt.\ $\to$ Seq.\ ECE \\",
            r"\midrule",
        ]
        sa2 = b2.get("adaptive_step_audit", {})
        for bk, blbl in [("step_1", "Step 1"), ("step_2", "Step 2"), ("step_3_plus", "Step 3+"), ("all_steps", "All Steps")]:
            br = sa2.get(bk, {})
            if br:
                tex.append(
                    f"{blbl} & {br['n']} & {br['untempered_post_nll']:.3f} & \\textbf{{{br['tempered_post_nll']:.3f}}} "
                    f"& {br['untempered_post_ece']:.3f} $\\to$ {br['tempered_post_ece']:.3f} \\\\"
                )
        tex += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]

    (OUT_DIR / "latex_tables_v5.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")

    # 5. Write comprehensive paper-revision README mapping every reviewer critique to data & wording fixes
    readme = """# StructVOI v5 Paper Revision & Rebuttal Kit (2026-12-26)

This directory contains all verified v5 experimental results, camera-ready LaTeX tables, flat CSV datasets, lossless JSON summaries, and gzipped per-example traces from the 15 cached GPU server tracks (`sealed_vault/` blind evaluation) plus controlled synthetic stress tests, ready for direct paper revision.

## Directory Contents

| File / Folder | Description |
| :--- | :--- |
| `V5_SERVER_EVAL_REPORT.md` | Complete 6-table human-readable v4-vs-v5 evaluation & reviewer audit report |
| `V5_REBUTTAL_UPGRADES.md` | Technical summary of all v5 algorithmic upgrades & mathematical guarantees |
| `latex_tables_v5.tex` | Programmatically generated LaTeX tables (`Tables V5-1` through `V5-7`) ready to paste into the manuscript/appendix |
| `data_tables/v5_all_methods_15tracks.csv` | Every evaluated baseline & StructVOI variant across all 15 tracks (scores, CIs, Holm p-values, flips, tokens, verifier & E2E latencies) |
| `data_tables/v5_vs_v4_and_ablations.csv` | Head-to-head v4 vs. v5, `1Step` vs. `Exact-2Step`, and `wo-RiskAwareDecode` ablations |
| `data_tables/v5_two_draft_oracle_and_strong_paired.csv` | True input-dependent 2-draft oracle, both-drafts-wrong synthesis recovery, `Strong-SC@3/10`, `Strong-CISC@3/10`, and paired CIs vs. `Full-Strong` & `Best-Router` |
| `data_tables/v5_latency_and_same_seq_cache.csv` | Decomposed E2E latency (`Base 10-Draft + CPU Ctrl + Verifier GPU`) & same-sequence cached vs. uncached analytical KV-cache bound (`2.56×–7.39×`) |
| `data_tables/v5_calibration_and_adaptive_steps.csv` | Held-out channel calibration (`β_p`, `Prior→Post NLL`, `Prior→Post ECE`, `E_P0[LR]` across Low/Mid/High strata) and adaptive `Step 1 / 2 / 3+` audit |
| `data_tables/v5_decomposition_harmful_abstention.csv` | True $T$-step budget-oracle 3-way error decomposition, harmful-flip breakdown (`+Inc/-Exc/Mix`), & selective abstention curve (`100%/80%/50%`) |
| `data_tables/ptm_real_within_task_support_sweep.csv` | Controlled within-task support-coverage sweep on real `PTM-Single T2 (3B->4B)` (`25%/50%/75%/100%` retained gold support) |
| `data_tables/json/` | Full lossless JSON summaries (`v5_primary/`, `v5_abl_1step/`, `v5_abl_no_nc/`, `ptm_real_support_sweep.json`, `v5_synthetic_stress_benchmarks.json`) |
| `data_tables/cases_gz/` | Gzipped per-example predictions & decomposed latencies for all 15 sealed-test tracks (addresses Reviewer Q3 directly) |
| `data_tables/manifests/protocol_freeze.json` | Updated SHA-256 protocol freeze manifest (`72b75af7fbb694df...`, 21 source files) |

---

## Reviewer Critique -> Paper Revision Checklist

Use this mapping directly when revising the paper:

1. **Risk-Adjusted Objective vs. Deployed Decoder (`Algorithm 1` & `Theorem 1`)**
   - **Code & Math Fixed:** `decode_closed_set_risk_adjusted`, `decode_open_set_gfm_risk_adjusted`, and multi-step `a_0`-anchored `exact_em_evoi` / `exact_f1_evoi` now align the EVOI objective and deployed decoder identically for all $\\lambda \\ge 0$ (verified against $2^m$ brute force to $<10^{-11}$).
   - **Paper Edit:** Update Algorithm 1's return step to output the penalty-aware Bayes action $a^*_\\lambda(b_T; a_0)$ and include the `wo-RiskAwareDecode` column from `Table V5-1` (e.g., `PTM-Single T1` harmful flips drop `188 -> 162`).
   - **Open-Set Constrained Set-F1:** Explicitly distinguish cardinality-only exact $O(K_{\\max})$ action-family reduction from incompatibility-constrained Branch-and-Bound (`exact_constrained_f1_evoi`, no polynomial worst-case claim).

2. **Verifier Channel Calibration, Logistic Non-Collapsibility Fix (`β_p ≥ 1`), & Adaptive Multi-Step Calibration (Reviewer Q1)**
   - **Code & Math Fixed:** `use_exact_prior_offset=True` removes double-offset bias; `fit_noncollapsible_prior_slope=True` (`β_p ≥ 1.0`, preserving exact echo-chamber collapse when $w_z < 10^{-3}$) eliminates the Jensen's-inequality low/high-prior `E_P0[LR]` distortion (fixing `MultiRC 1.7B` from `1.39/0.96/0.41` to `1.06/1.03/0.93` and cutting `MultiRC` ECE by `60%–65%` to `0.016–0.017`, strictly below `prior_ece`); `n_prior_strata=3` models heteroscedastic verifier SNR across prior regimes.
   - **Real-Data Finding (`Table V5-4`):** Across 15 tracks, `post_ece <= prior_ece` holds on `10/15` tracks (all MultiRC, all MMLU-Pro, both PTM-Single, TQA 1.7B & T1), Steps 2 & 3+ stay well-calibrated (`MultiRC` Step-3+ `ECE = 0.015–0.017`, `PTM-Single` Step-3+ `ECE = 0.007–0.008`), and our zero-leakage `DEV` sequential gate confirms extra per-step tempering is unnecessary on real Qwen3-4B probes (while `Table V5-7` shows `SequentialProbeCalibrator` cuts Step-3+ NLL from `0.331` to `0.267` under correlated synthetic noise, $\\rho=0.65$).

3. **Transparent Attribution: Stage-1 Prefill-Amortized Gating vs. Stage-2 Atom Selection & Multi-Step Planning**
   - **Honest Framing (`Table V5-1` & `Table V5-6`):** Explicitly expose `Diag-ME+VOIGate` (same Stage-1 gate & atom count) and `MaxEnt-HiB` right inside Table V5-1:
     - On `HighAcc` with matched atom counts, v5.1 beats or ties `MaxEnt-HiB` on **14/15 tracks** (13 wins, 1 tie, 1 loss; mean `+0.47 pt`, including `TQA 3B +1.15`, `MMLU 1.7B +0.88`, `PTM T1 +0.81`, `MultiRC 3B +0.74`).
     - On `Balanced`, `exact_2step` adds `+1.6` to `+6.9 pts` over Eq. (9) `1Step`; vs `Diag-ME+VOIGate`, v5.1 wins clearly on open-set `PTM-Single` (`+0.76` on T1, `+0.16` on T2) and `MultiRC` (`+0.50`) while converging on small-$m$ unconstrained `CMB`/`MMLU-Pro` (`+0.08 pt` mean across all 15 tracks). Credit the big latency-matched win over global `Max-Entropy-LatMatched` transparently to **Stage-1 Prefill-Amortized Query Gating + Non-Collapsible Calibration**, and credit **Stage-2 EVOI** where the decision boundary departs from $p=0.5$ or costs/constraints are heterogeneous (`OpenSetBelief.f_beta`, `atom_suffix_costs`, `exact_constrained_f1_evoi`).

4. **Router-Ceiling Claim -> Two-Draft Oracle, Beyond-Both-Drafts Synthesis, & Paired CIs vs. `Full-Strong` (Reviewer Q3)**
   - **Paper Edit (CRITICAL):** Remove any claim that $\\max(\\text{Weak}, \\text{Strong})$ is a ceiling for input-dependent routers. Instead report `Table V5-2`:
     - True input-dependent 2-draft oracle $\\mathbb{E}[\\max(U_{\\text{weak}}, U_{\\text{strong}})]$;
     - Fraction of examples where **both** weak and strong drafts fail yet StructVOI synthesizes the exact correct set (`MultiRC 3B->4B`: **62/300 = 20.7%**, `CMB 3B->4B`: **69/475 = 14.5%**, `TruthfulQA 3B->4B`: **24/170 = 14.1%** — reaching `36.02%`, exceeding even the 2-draft oracle `34.87%`!);
     - Paired cluster-bootstrap 95% CIs & $p$-values directly against `Full-Strong` (`CMB 3B->4B`: `+5.12 [+1.37, +9.10], p=0.0096`; `MultiRC 1.7B->4B`: `+1.75`; `TQA 3B->4B`: `+4.21`) and `Best-Router` (`CMB 3B->4B`: `+3.50, p=0.0478`), plus `Strong-SC@3/10` and `Strong-CISC@3/10` — and explicitly disclose that on single-select `MMLU-Pro` (`-4.25` / `-5.62`) and open-set `PTM-Single` (`-0.91`), `Full-Strong` remains stronger.
   - **Iterative Evaluation Disclosure:** Disclose clearly that these 15 cached tracks were evaluated iteratively across v1–v5.1 while maintaining `calib_train`/`dev` model selection (`protocol_freeze.json` now records full UTC timestamps and version history).

5. **Realized E2E Latency & Same-Sequence KV-Cache Ablation**
   - **Paper Edit:** Report `Table V5-3` transparently: every exported case in `cases_gz/` now includes `base_draft_ms`, `cpu_ctrl_ms`, `verifier_ms`, and `e2e_ms` reconciling to `<= 0.001 ms`. Explicitly distinguish single-query `serial_latency_ms` (`TruthfulQA`, `MMLU-Pro`) from batch-amortized `avg_latency_ms` (`CMB`, `MultiRC`, `PTM`) and label `Uncached Same-Seq` (`2.56×–7.39×`) explicitly as the analytical prefill bound (`2*pf+sf`) pending a dedicated idle-GPU run of `probe_atoms_uncached_same_sequence`.

6. **Scoping Claims ("Exact", "Zero Harm", "Zero Contamination") & Open-Set Support Sweep (Reviewer Q4)**
   - **Paper Edit:**
     - Scope *"exact"* to one-step/two-step Bayes EVOI under the stated conditional channel model;
     - Replace *"zero harm"* with *"nonnegative expected Bayes utility under a calibrated channel, paired with empirical harmful-flip reduction & error-type breakdown (`Table 5`)"*;
     - Replace *"zero contamination"* with *"zero split/retrieval leakage under cluster-level deduplication and KB auditing (pretraining exposure outside scope)"*;
     - Replace the cross-task phase-transition claim with `Table V5-5` (controlled within-task `PTM-Single T2` support sweep fixing task, solver, verifier, Set-F1, and $T=8$), showing exact support deficit (`88.9% -> 53.8%`), budget deficit (`0.0% -> 2.2%`), and verifier noise gap (`6.8% -> 26.2%`).
     - Narrow Table 5 *"ranks first"* to *"ranks first among the evaluated baselines"* and explicitly discuss `Full-Strong 18.63%` vs `StructVOI 17.95%` (`p=0.1848`) on `PTM-Single T2`.
     - Cite and properly contrast Waegeman et al. (exact GFM without independence), factorized GFM, multi-label utility confidence, atomic calibration studies, and SEVRA's verify-and-repair adaptation.
"""
    (OUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"[OK] Built complete v5 paper revision kit at {OUT_DIR}")


if __name__ == "__main__":
    main()
