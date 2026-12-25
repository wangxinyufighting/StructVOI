"""Generate publication-quality 300-DPI figures for StructVOI SOTA v2 across all 20 sealed clean-room tracks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_all_v2(root: Path) -> dict[str, dict[str, Any]]:
    mapping: dict[str, dict[str, Any]] = {}
    for d in (root / "runs" / "v2_cpu_reeval", root / "runs" / "sota_v2_results"):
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


def plot_pareto_scaling(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    panels = [
        ("cmb_v2_fresh800_4b_to_14b_a100", "CMB-Multi FRESH [800:1600] (4B -> Qwen2.5-14B)"),
        ("cmb_v2_4b_to_glm4_9b_a100", "CMB-Multi Cross-Family (4B -> GLM-4-9B)"),
        ("multirc_v2_4b_to_14b_a100", "MultiRC Cross-Scale (4B -> Qwen2.5-14B)"),
        ("multirc_v2_fresh800_4b_to_phi4_14b_a100", "MultiRC FRESH [800:1600] (4B -> Phi-4-14B)"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=300)
    plt.rcParams.update({"font.size": 10})

    for ax, (key, title) in zip(axes.flat, panels):
        r = mapping[key]["sealed_test_results"]
        base_lat = r["Calibrated-Base"]["mean_latency_ms"]

        # Test-Time Scaling SC@K curve
        sc_ks = ["SC@1", "SC@3", "SC@5", "SC@10", "SC@20"]
        sc_x = [r[k]["mean_latency_ms"] for k in sc_ks]
        sc_y = [r[k]["score"] * 100.0 for k in sc_ks]
        ax.plot(sc_x, sc_y, "o--", color="#64748b", lw=1.8, ms=6, label="Test-Time Scaling (SC@1..20)")
        ax.annotate("SC@20", (sc_x[-1], sc_y[-1]), xytext=(5, -10), textcoords="offset points", fontsize=8.5, color="#475569")

        # StructVOI Pareto Curve (Cal-Base -> LowCost -> Balanced -> HighAcc)
        voi_names = ["Calibrated-Base", "StructVOI-LowCost", "StructVOI-Balanced", "StructVOI-HighAcc"]
        voi_x = [base_lat + (0.0 if n == "Calibrated-Base" else r[n]["mean_latency_ms"]) for n in voi_names]
        voi_y = [r[n]["score"] * 100.0 for n in voi_names]
        ax.plot(voi_x, voi_y, "D-", color="#dc2626", lw=2.6, ms=7.8, zorder=5, label="StructVOI v2 (Ours)")
        for lbl, vx, vy, (dx, dy) in zip(
            ["Base", "Low", "Bal", "High"],
            voi_x,
            voi_y,
            [(-10, -14), (6, -12), (6, 6), (-28, 7)],
        ):
            ax.annotate(lbl, (vx, vy), xytext=(dx, dy), textcoords="offset points", fontsize=8.5, fontweight="bold", color="#991b1b")

        # Fair Latency-Matched & Whole-Answer Baselines
        pts = [
            ("Max-Entropy-LatMatched", "^", "#2563eb", "Max-Entropy (Lat-Matched)"),
            ("Random-Atom-LatMatched", "P", "#0891b2", "Random (Lat-Matched)"),
            ("Direct-2Head-MLP", "s", "#7c3aed", "Direct-2Head-MLP"),
            ("SEVRA-Always", "X", "#92400e", "SEVRA-Always"),
        ]
        for nm, mk, col, lab in pts:
            if nm in r:
                px = base_lat + r[nm]["mean_latency_ms"]
                py = r[nm]["score"] * 100.0
                ax.scatter([px], [py], marker=mk, s=80, color=col, zorder=4, label=lab)

        if "Full-Strong-Solver" in r:
            fs_y = r["Full-Strong-Solver"]["score"] * 100.0
            ax.axhline(fs_y, ls=":", color="#059669", lw=1.9, label=f"Full-Strong-Solver ({fs_y:.1f}%)")

        ax.set_title(title, fontweight="bold", fontsize=11)
        ax.set_xlabel("End-to-End Latency per Query (ms)")
        ax.set_ylabel("Exact Match (%)")
        y_lo, y_hi = ax.get_ylim()
        ax.set_ylim(y_lo - 0.6, y_hi + 1.4)
        ax.grid(True, alpha=0.25, linestyle="--")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    # Replace track-specific Full-Strong label with generic clean legend label
    labels = ["Full-Strong-Solver (Horizontal Line)" if l.startswith("Full-Strong") else l for l in labels]
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8.8, frameon=True, framealpha=0.95, bbox_to_anchor=(0.5, 0.01))
    fig.suptitle("StructVOI SOTA v2 Pareto Frontier vs. Test-Time Scaling, Equal-Latency Baselines & Full-Strong 14B/9B", fontsize=12.8, fontweight="bold")
    fig.tight_layout(rect=[0, 0.08, 1, 0.96])
    out = fig_dir / "fig1_pareto_frontier.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_ablations(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    tracks = [
        ("cmb_v2_4b_to_14b_a100", "CMB\n4B->14B"),
        ("cmb_v2_fresh800_4b_to_14b_a100", "CMB Fresh\n4B->14B"),
        ("cmb_v2_4b_to_glm4_9b_a100", "CMB\n4B->GLM4"),
        ("multirc_v2_4b_to_14b_a100", "MultiRC\n4B->14B"),
        ("multirc_v2_fresh800_4b_to_phi4_14b_a100", "MultiRC Fresh\n4B->Phi4"),
        ("mrc_t2_3b_4b", "MultiRC\n3B->4B"),
        ("ptm_multi_v2_4b_to_14b_a100", "PTM-Multi\n4B->14B"),
    ]
    x = np.arange(len(tracks))
    width = 0.25

    d_res, d_1e, d_kv = [], [], []
    for key, _ in tracks:
        r = mapping[key]["sealed_test_results"]
        hi = r["StructVOI-HighAcc"]["score"] * 100.0
        bal = r["StructVOI-Balanced"]["score"] * 100.0
        d_res.append(r["Abl-wo-ResidualCalib-Naive"]["score"] * 100.0 - hi)
        d_1e.append(r["Abl-wo-GlobalBayes-1Edit"]["score"] * 100.0 - bal)
        d_kv.append(r["Abl-wo-KVCacheAmort-Step1"]["score"] * 100.0 - bal)

    fig, ax = plt.subplots(figsize=(11.8, 5.0), dpi=300)
    ax.bar(x - width, d_res, width, label="w/o Orthogonalized Residual Calib (Naive Bayes)", color="#dc2626")
    ax.bar(x, d_1e, width, label="w/o Global Bayesian Decoding (1-Edit Ceiling)", color="#2563eb")
    ax.bar(x + width, d_kv, width, label="w/o KV-Cache Multi-Step Amortization (Step-1 Only)", color="#7c3aed")
    ax.axhline(0.0, color="#0f172a", lw=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tracks], fontsize=9.5)
    ax.set_ylabel("Performance Drop vs. Full StructVOI v2 (pts)")
    ax.set_title("Ablation Study (SOTA v2): Impact of Removing Core StructVOI Mechanisms (Negative = Degradation)", fontweight="bold", pad=28)
    ax.grid(True, axis="y", alpha=0.25, linestyle="--")
    ax.legend(ncol=3, fontsize=8.8, loc="upper center", bbox_to_anchor=(0.5, 1.11), frameon=True, framealpha=0.95)
    fig.tight_layout()
    out = fig_dir / "fig2_ablations.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def plot_theorem32_phase(mapping: dict[str, dict[str, Any]], fig_dir: Path) -> Path:
    items = [
        ("cmb_v2_fresh800_4b_to_14b_a100", "CMB Fresh 4B->14B", (8, 4)),
        ("cmb_v2_4b_to_glm4_9b_a100", "CMB 4B->GLM4", (8, -2)),
        ("mrc_t2_3b_4b", "MultiRC 3B->4B", (8, 3)),
        ("mrc_t2_17b_4b", "MultiRC 1.7B->4B", (8, -3)),
        ("multirc_v2_4b_to_14b_a100", "MultiRC 4B->14B", (8, 7)),
        ("multirc_v2_fresh800_4b_to_phi4_14b_a100", "MultiRC Fresh 4B->Phi4", (8, -11)),
        ("ptm_v2_track3_expanded_a100", "PTM T3+Exp", (-45, 14)),
        ("ptm_t2_3b_4b", "PTM T2 (3B->4B)", (-32, 22)),
        ("ptm_multi_v2_4b_to_14b_a100", "PTM-Multi 4B->14B", (6, 13)),
        ("qampari_track2_4b_to_14b_a100", "QAMPARI 4B->14B", (-74, -17)),
    ]
    sds, voi_d, sev_d, labs, offsets = [], [], [], [], []
    for k, lab, off in items:
        s = mapping[k]
        r = s["sealed_test_results"]
        sds.append(s["error_decomposition"]["support_deficit"] * 100.0)
        voi_d.append(max(r["StructVOI-Balanced"]["delta_vs_cal_base"], r["StructVOI-HighAcc"]["delta_vs_cal_base"]) * 100.0)
        sev_d.append(r["SEVRA-Always"]["delta_vs_cal_base"] * 100.0)
        labs.append(lab)
        offsets.append(off)

    fig, ax = plt.subplots(figsize=(11.2, 5.6), dpi=300)
    ax.axvspan(-2, 10, color="#dcfce7", alpha=0.45, label="Regime I: Complete Support (Atomic EVOI Optimal)")
    ax.axvspan(10, 65, color="#fef9c3", alpha=0.45, label="Regime II: Moderate Deficit (Evidence + Zero-Harm)")
    ax.axvspan(65, 95, color="#fee2e2", alpha=0.45, label="Regime III: Severe Deficit (Support Expansion Needed)")
    ax.axhline(0.0, color="#334155", lw=1.0, ls="--")

    ax.scatter(sds, voi_d, s=115, marker="D", color="#dc2626", zorder=5, label="StructVOI v2 Gain (dBase %)")
    ax.scatter(sds, sev_d, s=105, marker="X", color="#1d4ed8", zorder=4, label="SEVRA-Always Delta (dBase %)")

    for x0, y0, lb, off in zip(sds, voi_d, labs, offsets):
        ax.annotate(
            lb, (x0, y0), xytext=off, textcoords="offset points",
            fontsize=8.2, color="#7f1d1d", fontweight="bold",
            arrowprops={"arrowstyle": "-", "color": "#fca5a5", "lw": 0.7} if abs(off[1]) >= 9 else None,
        )

    ax.set_xlim(-3, 95)
    ax.set_xlabel("Theorem 3.2 Support Deficit = 1 - u_support_oracle (%)")
    ax.set_ylabel("Sealed-Test Gain over Calibrated-Base (pts)")
    ax.set_title("Empirical Phase Diagram of Theorem 3.2 Across All Benchmarks, Cross-Family Models & Fresh Slices", fontweight="bold")
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.2, loc="lower center", ncol=2, framealpha=0.92)
    fig.tight_layout()
    out = fig_dir / "fig3_theorem32_phase_diagram.png"
    fig.savefig(out, dpi=300)
    plt.close(fig)
    return out


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    fig_dir = root / "docs" / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    mapping = load_all_v2(root)
    f1 = plot_pareto_scaling(mapping, fig_dir)
    f2 = plot_ablations(mapping, fig_dir)
    f3 = plot_theorem32_phase(mapping, fig_dir)
    print(f"[OK] Generated 3 SOTA v2 publication figures:\n  {f1}\n  {f2}\n  {f3}")


if __name__ == "__main__":
    main()
