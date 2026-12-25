"""Compare v1 vs SOTA v2 CPU re-evaluation results across all 9 cached server tracks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "runs" / "server_results"
V2_DIR = ROOT / "runs" / "v2_cpu_reeval"


def load_v1_map() -> dict[str, dict]:
    out: dict[str, dict] = {}
    cmb = json.loads((V1_DIR / "consolidated_cmb_all.json").read_text(encoding="utf-8"))
    for row in cmb:
        tag = row["job"]
        if "track1" in tag:
            out["cmb_t1_4b"] = row["summary"]
        elif "qwen25_3b" in tag:
            out["cmb_t2_3b_4b"] = row["summary"]
        elif "qwen3_17b" in tag:
            out["cmb_t2_17b_4b"] = row["summary"]
        elif "track3" in tag:
            out["cmb_t3_rag_4b"] = row["summary"]

    mrc = json.loads((V1_DIR / "consolidated_multirc_all.json").read_text(encoding="utf-8"))
    for row in mrc:
        tag = row["job"]
        if "track1" in tag:
            out["mrc_t1_4b"] = row["summary"]
        elif "qwen25_3b" in tag:
            out["mrc_t2_3b_4b"] = row["summary"]
        elif "qwen3_17b" in tag:
            out["mrc_t2_17b_4b"] = row["summary"]

    out["ptm_t1_4b"] = json.loads((V1_DIR / "ptm_track1_fixed.json").read_text(encoding="utf-8"))
    out["ptm_t2_3b_4b"] = json.loads((V1_DIR / "ptm_track2_fixed.json").read_text(encoding="utf-8"))
    return out


def main() -> None:
    v1_map = load_v1_map()
    order = [
        ("cmb_t1_4b", "CMB T1 (4B->4B)"),
        ("cmb_t2_3b_4b", "CMB T2 (3B->4B)"),
        ("cmb_t2_17b_4b", "CMB T2 (1.7B->4B)"),
        ("cmb_t3_rag_4b", "CMB T3 RAG (4B)"),
        ("mrc_t1_4b", "MultiRC T1 (4B->4B)"),
        ("mrc_t2_3b_4b", "MultiRC T2 (3B->4B)"),
        ("mrc_t2_17b_4b", "MultiRC T2 (1.7B->4B)"),
        ("ptm_t1_4b", "PTM-S T1 (4B->4B)"),
        ("ptm_t2_3b_4b", "PTM-S T2 (3B->4B)"),
    ]
    print(
        f"{'Track':22s} | {'Base':>6s} | {'SEVRA':>6s} | {'FullSt':>6s} | "
        f"{'ME-Lat':>6s} | {'VOI-Bal':>7s} | {'D2H':>6s} | {'ME-Hi':>6s} | "
        f"{'v1 Hi':>6s} | {'v2 Hi':>6s} | {'v2-v1':>6s} | {'p-val':>6s}"
    )
    print("-" * 124)
    for key, label in order:
        p2 = V2_DIR / f"{key}.json"
        if not p2.exists():
            print(f"{label:22s} | MISSING")
            continue
        r1 = v1_map[key]["sealed_test_results"]
        r2 = json.loads(p2.read_text(encoding="utf-8"))["sealed_test_results"]
        fs = f"{r2['Full-Strong-Solver']['score']*100:5.2f}%" if "Full-Strong-Solver" in r2 else "   —  "
        v1_hi = r1["StructVOI-HighAcc"]["score"] * 100
        v2_hi = r2["StructVOI-HighAcc"]["score"] * 100
        print(
            f"{label:22s} | {r2['Calibrated-Base']['score']*100:5.2f}% | "
            f"{r2['SEVRA-Always']['score']*100:5.2f}% | {fs} | "
            f"{r2['Max-Entropy-LatMatched']['score']*100:5.2f}% | "
            f"{r2['StructVOI-Balanced']['score']*100:6.2f}% | "
            f"{r2['Direct-2Head-MLP']['score']*100:5.2f}% | "
            f"{r2['Max-Entropy-LatMatched-HighB']['score']*100:5.2f}% | "
            f"{v1_hi:5.2f}% | {v2_hi:5.2f}% | {v2_hi - v1_hi:+5.2f} | "
            f"{r2['StructVOI-HighAcc']['p_raw']:.4f}"
        )


if __name__ == "__main__":
    main()
