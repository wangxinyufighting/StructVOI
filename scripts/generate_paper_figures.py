"""Generate publication-quality 300-DPI figures for StructVOI from the 18 sealed clean-room JSON reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_all(results_dir: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for f in sorted(results_dir.glob("*.json")):
        raw = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                mapping[item["job"]] = item["summary"]
        elif isinstance(raw, dict) and "sealed_test_results" in raw:
            mapping[f.stem] = raw
    return mapping


def plot_pareto_scaling(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    panels = [
        ("cmb_track2_4b_to_14b_a100", "CMB-Multi (Qwen3-4B -> Qwen2.5-14B)"),
        ("cmb_multi/track2/qwen25_3b->qwen3_4b", "CMB-Multi (Qwen2.5-3B -> Qwen3-4B)"),
        ("multirc/track2/qwen25_3b->qwen3_4b", "MultiRC (Qwen2.5-3B -> Qwen3-4B)"),
        ("multirc_track2_4b_to_phi4_14b_a100", "MultiRC Cross-Fam (Qwen3-4B -> Phi-4-14B)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.2), dpi=300)
    plt.rcParams.update({"font.size": 10})

    for ax, (key, title) in zip(axes.flat, panels):
        r = mapping[key]["sealed_test_results"]
        base_lat = r["Calibrated-Base"]["mean_latency_ms"]

        # Test-Time Scaling SC@K curve
        sc_ks = ["SC@1", "SC@3", "SC@5", "SC@10", "SC@20"]
        sc_x = [r[k]["mean_latency_ms"] for k in sc_ks]
        sc_y = [r[k]["score"] * 100.0 for k in sc_ks]
        ax.plot(sc_x, sc_y, "o--", color="#64748b", lw=1.8, ms=6, label="Test-Time Scaling (SC@1..20)")
        ax.annotate("SC@20", (sc_x[-1], sc_y[-1]), xytext=(4, -10), textcoords="offset points", fontsize=8, color="#475569")

        # StructVOI Pareto Curve (Cal-Base -> LowCost -> Balanced -> HighAcc)
        voi_names = ["Calibrated-Base", "StructVOI-LowCost", "StructVOI-Balanced", "StructVOI-HighAcc"]
        voi_x = [base_lat + (0.0 if n == "Calibrated-Base" else r[n]["mean_latency_ms"]) for n in voi_names]
        voi_y = [r[n]["score"] * 100.0 for n in voi_names]
        ax.plot(voi_x, voi_y, "D-", color="#dc2626", lw=2.5, ms=7.5, zorder=5, label="StructVOI (Ours)")
        for lbl, vx, vy, dy in zip(["Base", "Low", "Bal", "High"], voi_x, voi_y, [-11, -3, 5, 11]):
            off_y = dy if (voi_x[-1] - voi_x[0]) < 15.0 else 4
            ax.annotate(lbl, (vx, vy), xytext=(6, off_y), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#991b1b")

        # Baselines (end-to-end latency = base_lat + extra_lat)
        pts = [
            ("Max-Entropy-Atom", "^", "#2563eb", "Max-Entropy"),
            ("Direct-2Head-MLP", "s", "#7c3aed", "Direct-2Head"),
            ("SEVRA-Gated", "v", "#d97706", "SEVRA-Gated"),
            ("SEVRA-Always", "X", "#92400e", "SEVRA-Always"),
        ]
        for nm, mk, col, lab in pts:
            if nm in r:
                px = base_lat + r[nm]["mean_latency_ms"]
                py = r[nm]["score"] * 100.0
                ax.scatter([px], [py], marker=mk, s=75, color=col, zorder=4, label=lab)

        if "Full-Strong-Solver" in r:
            fs_y = r["Full-Strong-Solver"]["score"] * 100.0
            ax.axhline(fs_y, ls=":", color="#059669", lw=1.6, label=f"Full-Strong ({fs_y:.1f}%)")

        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("End-to-End Latency per Query (ms)")
        ax.set_ylabel("Exact Match (%)")
        ax.grid(True, alpha=0.25, linestyle="--")
        ax.legend(fontsize=7.8, loc="best", frameon=True, framealpha=0.9)

    fig.suptitle("StructVOI Pareto Frontier vs. Test-Time Compute Scaling & Whole-Answer Baselines", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = fig_dir / "fig1_pareto_frontier.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_ablations(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    tracks = [
        ("cmb_track2_4b_to_14b_a100", "CMB\n4B->14B"),
        ("cmb_multi/track2/qwen25_3b->qwen3_4b", "CMB\n3B->4B"),
        ("cmb_multi/track2/qwen3_17b->qwen3_4b", "CMB\n1.7B->4B"),
        ("multirc/track2/qwen25_3b->qwen3_4b", "MultiRC\n3B->4B"),
        ("multirc/track2/qwen3_17b->qwen3_4b", "MultiRC\n1.7B->4B"),
        ("ptm_track1_fixed", "PTM-S\n4B->4B"),
        ("ptm_multi_4b_to_14b_a100", "PTM-M\n4B->14B"),
    ]
    x = np.arange(len(tracks))
    width = 0.20

    d_pol, d_res, d_1e, d_kv = [], [], [], []
    for key, _ in tracks:
        r = mapping[key]["sealed_test_results"]
        hi = r["StructVOI-HighAcc"]["score"] * 100.0
        bal = r["StructVOI-Balanced"]["score"] * 100.0
        d_pol.append(r["Abl-wo-PolarityDebias-HighAcc"]["score"] * 100.0 - hi)
        d_res.append(r["Abl-wo-ResidualCalib-Naive"]["score"] * 100.0 - hi)
        d_1e.append(r["Abl-wo-GlobalBayes-1Edit"]["score"] * 100.0 - bal)
        d_kv.append(r["Abl-wo-KVCacheAmort-Step1"]["score"] * 100.0 - bal)

    fig, ax = plt.subplots(figsize=(11.5, 4.8), dpi=300)
    ax.bar(x - 1.5 * width, d_res, width, label="w/o Residual Calib (Naive Bayes)", color="#dc2626")
    ax.bar(x - 0.5 * width, d_pol, width, label="w/o Bidirectional Polarity", color="#f59e0b")
    ax.bar(x + 0.5 * width, d_1e, width, label="w/o Global Bayes (1-Edit)", color="#2563eb")
    ax.bar(x + 1.5 * width, d_kv, width, label="w/o KV-Cache Multi-Step Amort.", color="#7c3aed")
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tracks], fontsize=9.5)
    ax.set_ylabel("Performance Drop vs. Full StructVOI (pts)")
    ax.set_title("Ablation Study: Impact of Removing Each StructVOI Mechanism (Negative = Degradation)", fontweight="bold")
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=2, fontsize=9, loc="lower right")
    fig.tight_layout()
    out = fig_dir / "fig2_ablations.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_theorem32_phase(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    items = [
        ("cmb_track2_4b_to_14b_a100", "CMB 4B->14B"),
        ("cmb_multi/track2/qwen25_3b->qwen3_4b", "CMB 3B->4B"),
        ("cmb_track2_4b_to_glm4_9b_a100", "CMB 4B->GLM4-9B"),
        ("multirc/track2/qwen25_3b->qwen3_4b", "MultiRC 3B->4B"),
        ("multirc_track2_4b_to_14b_a100", "MultiRC 4B->14B"),
        ("multirc_track2_4b_to_phi4_14b_a100", "MultiRC 4B->Phi4-14B"),
        ("ptm_track3_expanded_a100", "PTM T3+Exp"),
        ("ptm_track1_fixed", "PTM T1"),
        ("ptm_multi_4b_to_14b_a100", "PTM-Multi 4B->14B"),
        ("qampari_track2_4b_to_14b_a100", "QAMPARI 4B->14B"),
    ]
    sds, voi_d, sev_d, labs = [], [], [], []
    for k, lab in items:
        s = mapping[k]
        r = s["sealed_test_results"]
        sds.append(s["error_decomposition"]["support_deficit"] * 100.0)
        voi_d.append(max(r["StructVOI-Balanced"]["delta_vs_cal_base"], r["StructVOI-HighAcc"]["delta_vs_cal_base"]) * 100.0)
        sev_d.append(r["SEVRA-Always"]["delta_vs_cal_base"] * 100.0)
        labs.append(lab)

    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=300)
    ax.axvspan(-2, 10, color="#dcfce7", alpha=0.45, label="Regime I: Complete Support (Atomic EVOI Optimal)")
    ax.axvspan(10, 65, color="#fef9c3", alpha=0.45, label="Regime II: Moderate Deficit (Evidence + Zero-Harm)")
    ax.axvspan(65, 95, color="#fee2e2", alpha=0.45, label="Regime III: Severe Deficit (Support Expansion Needed)")
    ax.axhline(0.0, color="#334155", lw=1.0, ls="--")

    ax.scatter(sds, voi_d, s=110, marker="D", color="#dc2626", zorder=5, label="StructVOI Gain (dBase %)")
    ax.scatter(sds, sev_d, s=100, marker="X", color="#1d4ed8", zorder=4, label="SEVRA-Always Delta (dBase %)")

    offsets = [
        (7, 3),    # CMB 4B->14B
        (7, -3),   # CMB 3B->4B
        (7, 10),   # CMB 4B->GLM4-9B
        (7, 2),    # MultiRC 3B->4B
        (7, -1),   # MultiRC 4B->14B
        (7, -12),  # MultiRC 4B->Phi4-14B
        (-34, 10), # PTM T3+Exp
        (6, 10),   # PTM T1
        (-42, 10), # PTM-Multi 4B->14B
        (-66, -15),# QAMPARI 4B->14B
    ]
    for x0, y0, lb, off in zip(sds, voi_d, labs, offsets):
        ax.annotate(
            lb, (x0, y0), xytext=off, textcoords="offset points",
            fontsize=8, color="#7f1d1d", fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#fca5a5", "lw": 0.7} if abs(off[1]) >= 10 else None,
        )

    ax.set_xlim(-3, 95)
    ax.set_xlabel("Theorem 3.2 Support Deficit = 1 - u_support_oracle (%)")
    ax.set_ylabel("Sealed-Test Gain over Calibrated-Base (pts)")
    ax.set_title("Empirical Phase Diagram of Theorem 3.2 Across All Benchmarks & Scales", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower center", ncol=2, framealpha=0.92)
    fig.tight_layout()
    out = fig_dir / "fig3_theorem32_phase_diagram.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    res_dir = root / "runs" / "server_results"
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mapping = load_all(res_dir)
    f1 = plot_pareto_scaling(mapping, fig_dir)
    f2 = plot_ablations(mapping, fig_dir)
    f3 = plot_theorem32_phase(mapping, fig_dir)
    print(f"[OK] Generated 3 publication figures:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
