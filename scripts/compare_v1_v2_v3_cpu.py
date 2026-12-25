"""Compare v1 -> v2 -> v3 progression across all 9 cached server tracks (zero GPU re-run!)."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "runs" / "server_results"
V2_DIR = ROOT / "runs" / "v2_cpu_reeval"
V3_DIR = ROOT / "runs" / "v3_cpu_reeval"


def load_v1_map() -> dict[str, dict]:
    out: dict[str, dict] = {}
    for fn, prefix in [("consolidated_cmb_all.json", "cmb"), ("consolidated_multirc_all.json", "mrc")]:
        for row in json.loads((V1_DIR / fn).read_text(encoding="utf-8")):
            tag = row["job"]
            if "track1" in tag:
                out[f"{prefix}_t1_4b"] = row["summary"]
            elif "qwen25_3b" in tag:
                out[f"{prefix}_t2_3b_4b"] = row["summary"]
            elif "qwen3_17b" in tag:
                out[f"{prefix}_t2_17b_4b"] = row["summary"]
            elif "track3" in tag:
                out[f"{prefix}_t3_rag_4b"] = row["summary"]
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
    hdr = (
        f"{'Track':20s} | {'Base':>6s} | {'SEVRA':>6s} | {'FullSt':>6s} | "
        f"{'ExtME':>6s} | {'IntME':>6s} | {'VOI-Bal':>7s} | {'D2H':>6s} | "
        f"{'ExtME-H':>7s} | {'IntME-H':>7s} | {'v1':>6s} | {'v2':>6s} | {'v3 Best':>7s} | {'v3-v1':>6s} | {'p-val':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key, label in order:
        p3 = V3_DIR / f"{key}.json"
        if not p3.exists():
            print(f"{label:20s} | MISSING")
            continue
        r1 = v1_map[key]["sealed_test_results"]
        r2 = json.loads((V2_DIR / f"{key}.json").read_text(encoding="utf-8"))["sealed_test_results"]
        r3 = json.loads(p3.read_text(encoding="utf-8"))["sealed_test_results"]
        fs = f"{r3['Full-Strong-Solver']['score']*100:5.2f}%" if "Full-Strong-Solver" in r3 else "   —  "
        v1_b = max(r1["StructVOI-Balanced"]["score"], r1["StructVOI-HighAcc"]["score"]) * 100
        v2_b = max(r2["StructVOI-Balanced"]["score"], r2["StructVOI-HighAcc"]["score"]) * 100
        b_rec = r3["StructVOI-Balanced"] if r3["StructVOI-Balanced"]["score"] > r3["StructVOI-HighAcc"]["score"] else r3["StructVOI-HighAcc"]
        v3_b = b_rec["score"] * 100
        print(
            f"{label:20s} | {r3['Calibrated-Base']['score']*100:5.2f}% | "
            f"{r3['SEVRA-Always']['score']*100:5.2f}% | {fs} | "
            f"{r3['Ext-MaxEntropy-NaiveBayes']['score']*100:5.2f}% | "
            f"{r3['Max-Entropy-LatMatched']['score']*100:5.2f}% | "
            f"{r3['StructVOI-Balanced']['score']*100:6.2f}% | "
            f"{r3['Direct-2Head-MLP']['score']*100:5.2f}% | "
            f"{r3['Ext-MaxEntropy-NaiveBayes-HighB']['score']*100:6.2f}% | "
            f"{r3['Max-Entropy-LatMatched-HighB']['score']*100:6.2f}% | "
            f"{v1_b:5.2f}% | {v2_b:5.2f}% | {v3_b:6.2f}% | {v3_b - v1_b:+5.2f} | {b_rec['p_raw']:.4f}"
        )


if __name__ == "__main__":
    main()
