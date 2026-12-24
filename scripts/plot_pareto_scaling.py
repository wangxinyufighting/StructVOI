"""Generate publication-ready Pareto & Test-Time Scaling summary data (CSV + JSON) from sealed reports."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any


def export_pareto_csv(results_dir: Path, out_csv: Path) -> None:
    files = sorted(results_dir.glob("*.json"))
    rows: list[dict[str, Any]] = []
    for f in files:
        raw = json.loads(f.read_text(encoding="utf-8"))
        entries = raw if isinstance(raw, list) else [{"job": f.stem, "summary": raw}]
        for item in entries:
            job = item["job"]
            s = item["summary"]
            r = s["sealed_test_results"]
            base_pf = r["Calibrated-Base"]["mean_prefill_tok"]
            base_dec = r["Calibrated-Base"]["mean_decode_tok"]
            base_lat = r["Calibrated-Base"]["mean_latency_ms"]
            for nm, m in r.items():
                is_layer1 = nm in ("Greedy", "SC@1", "SC@3", "SC@5", "SC@10", "SC@20", "CISC", "CW-Set-MBR", "Calibrated-Base")
                is_strong_only = nm == "Full-Strong-Solver"
                if is_layer1 or is_strong_only:
                    tot_tok = m["mean_prefill_tok"] + m["mean_suffix_tok"] + m["mean_decode_tok"]
                    tot_lat = m["mean_latency_ms"]
                else:
                    # Total end-to-end cost = base K=10 sampling + verification overhead
                    tot_tok = base_pf + base_dec + m["mean_prefill_tok"] + m["mean_suffix_tok"] + m["mean_decode_tok"]
                    tot_lat = base_lat + m["mean_latency_ms"]
                rows.append(
                    {
                        "job": job,
                        "method": nm,
                        "score_pct": round(m["score"] * 100.0, 3),
                        "delta_base_pct": round(m["delta_vs_cal_base"] * 100.0, 3),
                        "w_to_r": m["w_to_r"],
                        "r_to_w": m["r_to_w"],
                        "trigger_rate_pct": round(m["trigger_rate"] * 100.0, 2),
                        "mean_atoms": m["mean_atoms"],
                        "extra_prefill_tok": m["mean_prefill_tok"],
                        "extra_suffix_tok": m["mean_suffix_tok"],
                        "extra_decode_tok": m["mean_decode_tok"],
                        "total_e2e_tokens": round(tot_tok, 1),
                        "extra_latency_ms": m["mean_latency_ms"],
                        "total_e2e_latency_ms": round(tot_lat, 2),
                        "p_raw": m["p_raw"],
                        "p_holm": m.get("p_holm", 1.0),
                    }
                )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    if rows:
        with out_csv.open("w", encoding="utf-8", newline="") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    print(f"[OK] Exported {len(rows)} Pareto rows -> {out_csv}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    export_pareto_csv(root / "runs" / "server_results", root / "docs" / "pareto_scaling_table.csv")
