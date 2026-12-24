"""Generate publication-ready Markdown summary tables across all completed clean-room benchmarks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _fmt_pct(v: float) -> str:
    return f"{v * 100:.2f}%"


def _fmt_delta(v: float) -> str:
    return f"{v * 100:+.2f}"


def generate_report(results_dir: Path, out_md: Path) -> None:
    files = sorted(results_dir.glob("*.json"))
    entries: list[tuple[str, dict[str, Any]]] = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            for item in raw:
                entries.append((item["job"], item["summary"]))
        elif isinstance(raw, dict) and "sealed_test_results" in raw:
            entries.append((f.stem, raw))

    lines = [
        "# StructVOI Clean-Room Sealed-Test Experimental Report",
        "",
        "> **Zero-Contamination Protocol**: Fresh SHA-256 official benchmarks, MinHash LSH (`J >= 0.70`) cluster-level `GroupSplit`, physically isolated `sealed_vault/` labels, zero test-set tuning, GPU 5 pinned by exact UUID (`GPU-4875de95-9eaf-8f9f-75cc-20dbd3ad7714`).",
        "",
        "## Overview Table (All Completed Benchmarks & Tracks)",
        "",
        "| Benchmark / Track | Base (`SC@10`) | `SC@20` | `Cal-Base` | `SEVRA-All` | `SEVRA-Gate` | `Max-Ent` | `Direct-2H` | `Full-Strong` | **`StructVOI-Bal`** | **`StructVOI-High`** | `dBase (High)` | `W/R (High)` | `p-val` |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: |",
    ]

    for job, s in entries:
        r = s["sealed_test_results"]
        sc10 = _fmt_pct(r["SC@10"]["score"])
        sc20 = _fmt_pct(r["SC@20"]["score"])
        cb = _fmt_pct(r["Calibrated-Base"]["score"])
        sv_a = _fmt_pct(r["SEVRA-Always"]["score"])
        sv_g = _fmt_pct(r["SEVRA-Gated"]["score"])
        me = _fmt_pct(r["Max-Entropy-Atom"]["score"])
        d2h = _fmt_pct(r["Direct-2Head-MLP"]["score"])
        fs = _fmt_pct(r["Full-Strong-Solver"]["score"]) if "Full-Strong-Solver" in r else "—"
        vb = _fmt_pct(r["StructVOI-Balanced"]["score"])
        vh_rec = r["StructVOI-HighAcc"]
        vh = _fmt_pct(vh_rec["score"])
        db = _fmt_delta(vh_rec["delta_vs_cal_base"])
        wr = f"{vh_rec['w_to_r']}/{vh_rec['r_to_w']}"
        pv = f"{vh_rec['p_raw']:.4f}"
        lines.append(
            f"| `{job}` | {sc10} | {sc20} | {cb} | {sv_a} | {sv_g} | {me} | {d2h} | {fs} | **{vb}** | **{vh}** | {db} | {wr} | {pv} |"
        )

    lines += ["", "## Ablation Summary", "", "| Benchmark / Track | `StructVOI-High` | `w/o Polarity` | `w/o ResidCalib` | `StructVOI-Bal` | `w/o GlobalBayes (1-Edit)` | `w/o KV-Amort (Step1)` |", "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for job, s in entries:
        r = s["sealed_test_results"]
        lines.append(
            f"| `{job}` | **{_fmt_pct(r['StructVOI-HighAcc']['score'])}** | "
            f"{_fmt_pct(r['Abl-wo-PolarityDebias-HighAcc']['score'])} | "
            f"{_fmt_pct(r['Abl-wo-ResidualCalib-Naive']['score'])} | "
            f"**{_fmt_pct(r['StructVOI-Balanced']['score'])}** | "
            f"{_fmt_pct(r['Abl-wo-GlobalBayes-1Edit']['score'])} | "
            f"{_fmt_pct(r['Abl-wo-KVCacheAmort-Step1']['score'])} |"
        )

    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Wrote consolidated paper report -> {out_md}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    generate_report(root / "runs" / "server_results", root / "docs" / "CLEANROOM_RESULTS.md")
