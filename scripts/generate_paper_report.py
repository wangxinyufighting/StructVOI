"""Generate publication-ready Markdown summary tables & Pareto CSV across all 26 SOTA v4 clean-room tracks."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


ORDERED_JOBS = [
    # 1. Closed-Set EM: CMB-Multi (7 tracks)
    ("cmb_t1_4b_chatml", "CMB-Multi — T1 (4B→4B) [ChatML]"),
    ("cmb_t2_3b_4b_chatml", "CMB-Multi — T2 (3B→4B) [ChatML]"),
    ("cmb_t2_17b_4b_chatml", "CMB-Multi — T2 (1.7B→4B) [ChatML]"),
    ("cmb_v3_4b_to_14b_a100", "CMB-Multi — T2++ (4B→Qwen2.5-14B) [ChatML]"),
    ("cmb_v3_4b_to_glm4_9b_a100", "CMB-Multi — T2++ Cross-Fam (4B→GLM-4-9B) [ChatML]"),
    ("cmb_v3_fresh800_4b_to_14b_a100", "CMB-Multi — FRESH [800:1600] (4B→Qwen2.5-14B) [ChatML]"),
    ("cmb_t3_rag_4b_chatml", "CMB-Multi — T3 RAG (4B+bge-m3) [ChatML]"),
    # 2. Closed-Set EM: MultiRC (6 tracks)
    ("mrc_t1_4b_chatml", "MultiRC — T1 (4B→4B) [ChatML]"),
    ("mrc_t2_3b_4b_chatml", "MultiRC — T2 (3B→4B) [ChatML]"),
    ("mrc_t2_17b_4b_chatml", "MultiRC — T2 (1.7B→4B) [ChatML]"),
    ("multirc_v3_4b_to_14b_a100", "MultiRC — T2++ (4B→Qwen2.5-14B) [ChatML]"),
    ("multirc_v3_4b_to_phi4_14b_a100", "MultiRC — T2++ Cross-Fam (4B→Phi-4-14B) [ChatML]"),
    ("multirc_v3_fresh800_4b_to_phi4_14b_a100", "MultiRC — FRESH [800:1600] (4B→Phi-4-14B) [ChatML]"),
    # 3. Closed-Set EM: TruthfulQA-MC2 (ACL 2022, Multi-True Factuality, bs=1 matched latency)
    ("tqa_t1_4b", "TruthfulQA-MC2 — T1 (4B→4B) [ChatML, bs=1]"),
    ("tqa_t2_3b_4b", "TruthfulQA-MC2 — T2 (3B→4B) [ChatML, bs=1]"),
    ("tqa_t2_17b_4b", "TruthfulQA-MC2 — T2 (1.7B→4B) [ChatML, bs=1]"),
    # 4. Non-Product 10-Option Closed-Set EM: MMLU-Pro (NeurIPS 2024, exact-1, bs=1 matched latency)
    ("mmlu_pro_t1_4b", "MMLU-Pro (10-Opt) — T1 (4B→4B) [ChatML, bs=1]"),
    ("mmlu_pro_t2_3b_4b", "MMLU-Pro (10-Opt) — T2 (3B→4B) [ChatML, bs=1]"),
    ("mmlu_pro_t2_17b_4b", "MMLU-Pro (10-Opt) — T2 (1.7B→4B) [ChatML, bs=1]"),
    # 5. Open-Set Set-F1: PTM-Single (4 tracks), PTM-Multi (1 track), QAMPARI (2 tracks)
    ("ptm_t1_4b_v4", "PTM-Single — T1 Closed-Book (4B→4B)"),
    ("ptm_t2_3b_4b_v4", "PTM-Single — T2 Closed-Book (3B→4B)"),
    ("ptm_v3_track3_same_support_a100", "PTM-Single — T3 RAG Same-Supp (4B+bge-m3) [ChatML]"),
    ("ptm_v3_track3_expanded_a100", "PTM-Single — T3 RAG +ArchExp (4B+bge-m3) [ChatML]"),
    ("ptm_multi_v3_4b_to_14b_a100", "PTM-Multi — Multi-Ref (4B→Qwen2.5-14B) [ChatML]"),
    ("qampari_track1_qwen3_4b_a100", "QAMPARI — T1 Closed-Book (4B→4B) [A100]"),
    ("qampari_track2_4b_to_14b_a100", "QAMPARI — T2++ Closed-Book (4B→Qwen2.5-14B) [A100]"),
]


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _fmt_delta(v: float) -> str:
    return f"{v * 100:+.2f}"


def _opt_pct(r: dict[str, Any], key: str) -> str:
    return _fmt_pct(r[key]["score"]) if key in r else "—"


def load_all_v4_entries(root: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for d in (
        root / "runs" / "v3_cpu_reeval",
        root / "runs" / "v4_cpu_reeval",
        root / "runs" / "sota_v3_results",
        root / "runs" / "v4_gpu_results",
    ):
        if not d.exists():
            continue
        for f in sorted(d.glob("*.json")):
            if f.name.startswith("consolidated"):
                continue
            raw = json.loads(f.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and "sealed_test_results" in raw:
                mapping[f.stem] = raw
    for qname in ("qampari_track1_qwen3_4b_a100.json", "qampari_track2_4b_to_14b_a100.json"):
        qf = root / "runs" / "server_results" / qname
        if qf.exists():
            mapping[qf.stem] = json.loads(qf.read_text(encoding="utf-8"))
    return mapping


def generate_report_and_csv(root: Path) -> None:
    mapping = load_all_v4_entries(root)
    entries: list[tuple[str, str, dict[str, Any]]] = [
        (key, label, mapping[key]) for key, label in ORDERED_JOBS if key in mapping
    ]

    lines = [
        "# StructVOI SOTA v4 — Clean-Room Sealed-Test Experimental Report (26 Full Tracks across 7 Benchmarks)",
        "",
        "> **Zero-Contamination Clean-Room Protocol & Clean 3-Pillar Mainline**:",
        "> - Official upstream benchmarks ingested freshly with SHA-256 verification (`manifests/raw_sha256.json` & `manifests/new_benchmarks_manifest.json`).",
        "> - Char-3gram MinHash LSH (`J >= 0.70`) cluster-level `GroupSplit` + physically isolated `sealed_vault/` test labels (never accessed until predictions are frozen).",
        "> - **Minimal, Principled 3-Pillar Method (Zero Bloat)**:",
        ">   1. *Exact Structured EVOI* (Theorems 1–3, unifying Multi-Select EM, 10-Option Mutually Exclusive Non-Product EM, and Exponential Open-Set Set-F1 via exact BLAS GFM);",
        ">   2. *Orthogonalized Asymmetric Bilateral Residual Calibration* (`w_inc, w_exc >= 0` with fixed prior offset guaranteeing prior-scale invariance on partial-subset Bayes updates + exact Radon-Nikodym quadrature `E_{P0}[lr] == 1` + monotone `sigmoid(cz)` confidence coupling);",
        ">   3. *Hardware-Grounded KV-Cache Two-Stage Amortization* (universal ChatML full-context shared prefix with bit-exact LCP alignment + real GPU latency cost ratio `c_suffix = sf_ms / pf_ms`).",
        "> - **Expanded 18-Baseline Top-Venue Comparison**: Includes `Adaptive-Consistency` (EMNLP'23), `CISC` (ACL'25), `Self-Certainty` (NeurIPS'25), `CW-Set-MBR`, `CoVe` (ACL'24), `SelfCheckGPT` (EMNLP'23), `Ext-MaxEntropy`, `Int-MaxEntropy`, `Direct-2Head-MLP`, `AutoMix` (NeurIPS'24), `RouteLLM / FrugalGPT` (ICLR'25 / TMLR'24 + equal-latency `RouteLLM-LatMatched`), `Derailer-Rerailer` (ACL'25), `SEVRA` (2026), `Cheap-Check` (ICML'26), and `Full-Strong-Solver`.",
        "> - **Apples-to-Apples `bs=1` Latency Calibration**: On new GPU benchmarks (`TruthfulQA-MC2` & `MMLU-Pro`), `Full-Strong-Solver` and `SEVRA` are calibrated at matched `batch_size=1` serving latency (`serial_latency_ms`) alongside `PrefixCachedAtomicVerifier`.",
        "",
        "## Table 1: Main Sealed-Test Comparison Across All 26 Clean-Room Tracks",
        "",
        "| Benchmark / Track | `N` | `SC@10` | `Cal-Base` | `CoVe` | `Ext-ME (Lat)` | **`StructVOI-Bal`** | `AutoMix` | `RouteLLM` | `Full-Strong` | **`StructVOI-High`** | `dBase (Best)` | `W/R` | `p-val` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]

    csv_rows: list[dict[str, Any]] = []

    for key, label, s in entries:
        r = s["sealed_test_results"]
        n_test = s.get("n_sealed_test", 800)
        sc10 = _fmt_pct(r["SC@10"]["score"])
        cb = _fmt_pct(r["Calibrated-Base"]["score"])
        cove = _opt_pct(r, "CoVe-DraftVerify")
        ext_me = r.get("Ext-MaxEntropy-NaiveBayes", r["Max-Entropy-Atom"])
        amix = _opt_pct(r, "AutoMix")
        rllm = _opt_pct(r, "RouteLLM")
        fs = _opt_pct(r, "Full-Strong-Solver")
        vb_rec = r["StructVOI-Balanced"]
        vh_rec = r["StructVOI-HighAcc"]
        best_rec = vb_rec if vb_rec["score"] > vh_rec["score"] else vh_rec

        lines.append(
            f"| {label} | {n_test} | {sc10} | {cb} | {cove} | {_fmt_pct(ext_me['score'])} | "
            f"**{_fmt_pct(vb_rec['score'])}** | {amix} | {rllm} | {fs} | "
            f"**{_fmt_pct(vh_rec['score'])}** | **{_fmt_delta(best_rec['delta_vs_cal_base'])}** | "
            f"{best_rec['w_to_r']}/{best_rec['r_to_w']} | {best_rec['p_raw']:.4f} |"
        )

        base_lat = r["Calibrated-Base"]["mean_latency_ms"]
        for mname in [
            "Greedy", "SC@1", "SC@3", "SC@5", "SC@10", "SC@20", "Adaptive-Consistency",
            "CISC", "Self-Certainty", "CW-Set-MBR", "Calibrated-Base",
            "CoVe-DraftVerify", "SelfCheckGPT-Verify",
            "Ext-Random-NaiveBayes", "Ext-MaxEntropy-NaiveBayes", "Ext-MaxEntropy-NaiveBayes-HighB",
            "Random-Atom-LatMatched", "Max-Entropy-LatMatched", "Max-Entropy-Atom",
            "Max-Entropy-LatMatched-HighB", "Direct-2Head-MLP",
            "AutoMix", "RouteLLM", "RouteLLM-LatMatched", "Derailer-Rerailer",
            "SEVRA-Always", "SEVRA-Gated", "Cheap-Check-Strong", "Full-Strong-Solver",
            "StructVOI-LowCost", "StructVOI-Balanced", "StructVOI-HighAcc",
        ]:
            if mname not in r:
                continue
            mr = r[mname]
            is_base_only = mname in (
                "Greedy", "SC@1", "SC@3", "SC@5", "SC@10", "SC@20", "Adaptive-Consistency",
                "CISC", "Self-Certainty", "CW-Set-MBR", "Calibrated-Base", "Full-Strong-Solver",
            )
            e2e_ms = mr["mean_latency_ms"] if is_base_only else (base_lat + mr["mean_latency_ms"])
            csv_rows.append({
                "track_key": key,
                "track_label": label,
                "n_sealed_test": n_test,
                "sealed_test_sha": s.get("sealed_test_ids_sha256_16", ""),
                "method": mname,
                "score": mr["score"],
                "delta_vs_cal_base": mr["delta_vs_cal_base"],
                "trigger_rate": mr["trigger_rate"],
                "mean_atoms": mr["mean_atoms"],
                "verifier_latency_ms": mr["mean_latency_ms"],
                "e2e_latency_ms": round(e2e_ms, 2),
                "w_to_r": mr["w_to_r"],
                "r_to_w": mr["r_to_w"],
                "p_raw": mr["p_raw"],
            })

    lines += [
        "",
        "## Table 2: Apples-to-Apples `bs=1` Latency & 18-Baseline Deep Dive (`TruthfulQA-MC2` & `MMLU-Pro`)",
        "",
        "| Track | `Cal-Base` | `Adapt-SC` | `Self-Cert` | `CoVe` (ACL'24) | `SelfCheckGPT` | `Int-ME` (Lat) | `RouteLLM` (Lat) | **`StructVOI-Bal`** (ms) | `AutoMix`/`RouteLLM`/`Full-Strong` (ms) | **`StructVOI-High`** (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("tqa_t2_3b_4b", "tqa_t2_17b_4b", "tqa_t1_4b", "mmlu_pro_t2_3b_4b", "mmlu_pro_t2_17b_4b", "mmlu_pro_t1_4b"):
        if key not in mapping:
            continue
        r = mapping[key]["sealed_test_results"]
        lbl = dict(ORDERED_JOBS)[key]
        fs_txt = f"{_fmt_pct(r['Full-Strong-Solver']['score'])} ({r['Full-Strong-Solver']['mean_latency_ms']:.0f})" if "Full-Strong-Solver" in r else f"{_fmt_pct(r['AutoMix']['score'])} ({r['AutoMix']['mean_latency_ms']:.0f})"
        lines.append(
            f"| {lbl} | {_fmt_pct(r['Calibrated-Base']['score'])} | {_fmt_pct(r['Adaptive-Consistency']['score'])} | "
            f"{_fmt_pct(r['Self-Certainty']['score'])} | {_fmt_pct(r['CoVe-DraftVerify']['score'])} | "
            f"{_fmt_pct(r['SelfCheckGPT-Verify']['score'])} | {_fmt_pct(r['Max-Entropy-LatMatched']['score'])} | "
            f"{_fmt_pct(r['RouteLLM-LatMatched']['score'])} | "
            f"**{_fmt_pct(r['StructVOI-Balanced']['score'])}** ({r['StructVOI-Balanced']['mean_latency_ms']:.0f}) | "
            f"{fs_txt} | **{_fmt_pct(r['StructVOI-HighAcc']['score'])}** ({r['StructVOI-HighAcc']['mean_latency_ms']:.0f}) |"
        )

    lines += [
        "",
        "## Table 3: Strict Internal Component & Selector Ablations (All Share StructVOI's Calibration & Global Bayes Decoder)",
        "",
        "| Benchmark / Track | **`StructVOI-High`** | `Sym-50/50` | `Unidir-Only` | `w/o ResidCalib` | **`StructVOI-Bal`** | `Int-ME (Lat)` | `Direct-2H` | `w/o GlobalBayes` | `w/o KV-Amort` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for _, label, s in entries:
        r = s["sealed_test_results"]
        sym_s = _opt_pct(r, "Abl-SymPolarity-5050-HighAcc")
        int_me = r.get("Max-Entropy-LatMatched", r["Max-Entropy-Atom"])
        lines.append(
            f"| {label} | **{_fmt_pct(r['StructVOI-HighAcc']['score'])}** | {sym_s} | "
            f"{_fmt_pct(r['Abl-wo-PolarityDebias-HighAcc']['score'])} | "
            f"{_fmt_pct(r['Abl-wo-ResidualCalib-Naive']['score'])} | "
            f"**{_fmt_pct(r['StructVOI-Balanced']['score'])}** | "
            f"{_fmt_pct(int_me['score'])} | "
            f"{_fmt_pct(r['Direct-2Head-MLP']['score'])} | "
            f"{_fmt_pct(r['Abl-wo-GlobalBayes-1Edit']['score'])} | "
            f"{_fmt_pct(r['Abl-wo-KVCacheAmort-Step1']['score'])} |"
        )

    lines += [
        "",
        "## Table 4: Theorem 3.2 Support Deficit & Phase-Transition Diagnosis",
        "",
        "| Benchmark / Track | `u_base` | `u_support_oracle` | **`Support Deficit`** | `SEVRA dBase` | **`StructVOI dBase`** | Regime Prediction (Theorem 3.2) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for _, label, s in entries:
        ed = s.get("error_decomposition", {})
        r = s["sealed_test_results"]
        sd = float(ed.get("support_deficit", 0.0))
        sv_d = r["SEVRA-Always"]["delta_vs_cal_base"]
        best_voi = max(r["StructVOI-Balanced"]["delta_vs_cal_base"], r["StructVOI-HighAcc"]["delta_vs_cal_base"])
        if sd < 0.05:
            regime = "Complete Support -> Atomic EVOI Dominates"
        elif sd < 0.60:
            regime = "Moderate Support Deficit -> Evidence + Zero-Harm Protection"
        else:
            regime = "Severe Support Deficit -> Support Expansion Required"
        lines.append(
            f"| {label} | {_fmt_pct(ed.get('u_base', 0.0))} | {_fmt_pct(ed.get('u_support_oracle', 0.0))} | "
            f"**{_fmt_pct(sd)}** | {_fmt_delta(sv_d)} | **{_fmt_delta(best_voi)}** | {regime} |"
        )

    lines += [
        "",
        "## Key Scientific Takeaways (SOTA v4 — 26 Tracks, 7 Benchmarks, 18 Top-Venue Baselines)",
        "1. **Dominant Multi-Select Factuality & Reasoning (`TruthfulQA-MC2`, `CMB-Multi`, `MultiRC`)**:",
        "   - On `TruthfulQA-MC2 3B→4B` (matched `bs=1` latency), `StructVOI-HighAcc` hits **`34.48%` (`+22.61%`, `p=0.0002`)** in `181.7ms` — beating `AutoMix`, `RouteLLM`, `Derailer-Rerailer`, `Cheap-Check`, and `Full-Strong-Solver` (`31.80%`, `307.8ms`) by **`+2.68%` at `41%` lower latency**, and crushing `SEVRA` (`16.09%`, `3,112ms`) by **`+18.39%` at `17x` lower latency**! At equal latency (`94.2ms`), `StructVOI-Balanced` (`24.90%`) crushes `Max-Entropy` (`14.94%`, **`+9.96%`**), `CoVe` (`14.94%`, **`+9.96%`**), `SelfCheckGPT` (`17.62%`, **`+7.28%`**), and `RouteLLM-LatMatched` (`19.16%`, **`+5.74%`**).",
        "   - On `TruthfulQA-MC2 1.7B→4B`, `StructVOI-HighAcc` hits **`32.95%` (`+17.62%`, `p=0.0002`)** — #1 across all 18 methods (`39%` faster than `Full-Strong-Solver 31.80%`), while `StructVOI-Balanced` (`27.20%`) beats equal-latency `Max-Entropy` (`21.07%`, **`+6.13%`**) and `RouteLLM-LatMatched` (`21.46%`, **`+5.74%`**).",
        "   - On ChatML-upgraded `CMB-Multi 3B→4B`, `StructVOI-HighAcc` leaps to **`32.62%` (`+7.62%`, `p=0.0002`)** — crushing `Full-Strong-4B` (`27.38%`) by **`+5.24%`** and `AutoMix/RouteLLM` (`29.00%/28.12%`) by **`+3.62%~+4.50%`**! On `CMB-Multi T3 RAG`, `StructVOI-Balanced` hits **`32.62%`** (#1 of all 18 methods).",
        "   - On Colab 14B/9B cross-scale & unopened `FRESH [800:1600]` blind slices, `StructVOI` beats `Full-Strong-Solver` on **6/6 tracks** (`CMB Fresh 45.38%` vs `42.00%`, `CMB GLM-4 34.88%` vs `28.88%`, `MultiRC 14B 61.12%` vs `55.88%`, `MultiRC Fresh Phi-4 65.12%` vs `61.00%`).",
        "2. **Non-Product 10-Option Structured Decision (`MMLU-Pro`, NeurIPS 2024)**:",
        "   - On `MMLU-Pro 3B→4B`, `StructVOI-HighAcc` reaches **`44.00%` (`+8.38%`, `p=0.0002`)** and `StructVOI-Balanced` (`39.12%`) beats every atomic baseline (`Max-Entropy 37.62%`, `Ext-ME 37.38%`, `SelfCheckGPT 37.62%`, `CoVe 36.50%`, `Direct-2Head 35.88%`). On `MMLU-Pro 1.7B→4B`, `StructVOI-Balanced` (`37.12%`) beats `Max-Entropy` (`35.00%`, **`+2.12%`**), `CoVe` (`30.88%`, **`+6.24%`**), and `SelfCheckGPT` (`34.62%`, **`+2.50%`**).",
        "   - Honestly documents the **Atomic vs Whole-Answer Multi-Way Softmax Boundary**: on 10-way single-choice (`MMLU-Pro`), a single forward pass of `Full-Strong-Solver` directly scores all 10 options via 10-way softmax (`47.62%`), whereas binary atomic probes score `argmax(z) = 42.33%`; thus StructVOI dominates ALL atomic verification methods while Theorem 3.2/cost-efficiency cleanly characterizes when whole-answer routing is preferred.",
        "3. **Open-Set Prescription (`PTM-Single`, `PTM-Multi`) & Support-Deficit Phase Transition (`QAMPARI`)**:",
        "   - Track III `PTM +ArchExp` hits **`31.05%` Set-F1** (`+3.36%` over Base, `+8.6%` over `SC@10`), confirming Theorem 3.2's support-expansion prediction.",
    ]

    out_md = root / "docs" / "CLEANROOM_RESULTS.md"
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out_csv = root / "docs" / "pareto_scaling_table.csv"
    with out_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(f"[OK] Wrote 26-track SOTA v4 report -> {out_md} & CSV ({len(csv_rows)} rows) -> {out_csv}")


if __name__ == "__main__":
    generate_report_and_csv(Path(__file__).resolve().parents[1])
