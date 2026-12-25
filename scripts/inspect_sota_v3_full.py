"""Inspect all 9 SOTA v3 GPU sealed reports vs v2 & v1 across every external & internal baseline."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "runs" / "server_results"
V2_DIR = ROOT / "runs" / "sota_v2_results"
V3_DIR = ROOT / "runs" / "sota_v3_results"

V1_MAP = {
    "cmb_v3_4b_to_14b_a100": "cmb_track2_4b_to_14b_a100.json",
    "cmb_v3_4b_to_glm4_9b_a100": "cmb_track2_4b_to_glm4_9b_a100.json",
    "multirc_v3_4b_to_14b_a100": "multirc_track2_4b_to_14b_a100.json",
    "multirc_v3_4b_to_phi4_14b_a100": "multirc_track2_4b_to_phi4_14b_a100.json",
    "ptm_v3_track3_same_support_a100": "ptm_track3_same_support_a100.json",
    "ptm_v3_track3_expanded_a100": "ptm_track3_expanded_a100.json",
    "ptm_multi_v3_4b_to_14b_a100": "ptm_multi_4b_to_14b_a100.json",
}

V2_MAP = {
    "cmb_v3_4b_to_14b_a100": "cmb_v2_4b_to_14b_a100.json",
    "cmb_v3_4b_to_glm4_9b_a100": "cmb_v2_4b_to_glm4_9b_a100.json",
    "cmb_v3_fresh800_4b_to_14b_a100": "cmb_v2_fresh800_4b_to_14b_a100.json",
    "multirc_v3_4b_to_14b_a100": "multirc_v2_4b_to_14b_a100.json",
    "multirc_v3_4b_to_phi4_14b_a100": "multirc_v2_4b_to_phi4_14b_a100.json",
    "multirc_v3_fresh800_4b_to_phi4_14b_a100": "multirc_v2_fresh800_4b_to_phi4_14b_a100.json",
    "ptm_v3_track3_same_support_a100": "ptm_v2_track3_same_support_a100.json",
    "ptm_v3_track3_expanded_a100": "ptm_v2_track3_expanded_a100.json",
    "ptm_multi_v3_4b_to_14b_a100": "ptm_multi_v2_4b_to_14b_a100.json",
}


def main() -> None:
    hdr = (
        f"{'Track':42s} | {'Base':>6s} | {'SEVRA':>6s} | {'FullSt':>6s} | "
        f"{'ExtME':>6s} | {'IntME':>6s} | {'VOI-Bal':>7s} | {'D2H':>6s} | "
        f"{'ExtME-H':>7s} | {'IntME-H':>7s} | {'v1':>6s} | {'v2':>6s} | {'v3 Hi':>6s} | {'p-val':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for jf in sorted(V3_DIR.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        r = d["sealed_test_results"]
        fs = f"{r['Full-Strong-Solver']['score']*100:5.2f}%" if "Full-Strong-Solver" in r else "   —  "
        v1_fn = V1_MAP.get(jf.stem)
        v1_s = f"{max(json.loads((V1_DIR/v1_fn).read_text(encoding='utf-8'))['sealed_test_results'][k]['score'] for k in ('StructVOI-Balanced','StructVOI-HighAcc'))*100:5.2f}%" if v1_fn else "FRESH!"
        v2_fn = V2_MAP.get(jf.stem)
        v2_s = f"{max(json.loads((V2_DIR/v2_fn).read_text(encoding='utf-8'))['sealed_test_results'][k]['score'] for k in ('StructVOI-Balanced','StructVOI-HighAcc'))*100:5.2f}%" if v2_fn else "  —   "
        hi = r["StructVOI-HighAcc"]
        print(
            f"{jf.stem:42s} | {r['Calibrated-Base']['score']*100:5.2f}% | "
            f"{r['SEVRA-Always']['score']*100:5.2f}% | {fs} | "
            f"{r['Ext-MaxEntropy-NaiveBayes']['score']*100:5.2f}% | "
            f"{r['Max-Entropy-LatMatched']['score']*100:5.2f}% | "
            f"{r['StructVOI-Balanced']['score']*100:6.2f}% | "
            f"{r['Direct-2Head-MLP']['score']*100:5.2f}% | "
            f"{r['Ext-MaxEntropy-NaiveBayes-HighB']['score']*100:6.2f}% | "
            f"{r['Max-Entropy-LatMatched-HighB']['score']*100:6.2f}% | "
            f"{v1_s:>6s} | {v2_s:>6s} | {hi['score']*100:5.2f}% | {hi['p_raw']:.4f}"
        )

    print("\n=== DIAGNOSTICS & ABLATIONS (SOTA v3) ===")
    for jf in sorted(V3_DIR.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        c = d["calibration_diagnostics"]
        r = d["sealed_test_results"]
        hi = r["StructVOI-HighAcc"]
        bal = r["StructVOI-Balanced"]
        dme = r["Diag-MaxEnt-w-VOIGate"]
        sym = r["Abl-SymPolarity-5050-HighAcc"]
        uni = r["Abl-wo-PolarityDebias-HighAcc"]
        nv = r["Abl-wo-ResidualCalib-Naive"]
        kv1 = r["Abl-wo-KVCacheAmort-Step1"]
        extra = f" | BestF1={hi['best_ref_f1']*100:.2f}% Jacc={hi['mean_ref_jaccard']*100:.2f}% sz={hi['mean_pred_size']:.2f}" if "best_ref_f1" in hi else ""
        print(
            f"\n[{jf.stem}] aw={c.get('cal_asym_weights')} | gammas={[round(x,3) for x in c['closed_prior_gammas']]} | dev_hi={c.get('highacc_dev_selected')}"
        )
        print(
            f"  Bal={bal['score']*100:5.2f}% (trig={bal['trigger_rate']*100:4.1f}% at={bal['mean_atoms']:.2f} lat={bal['mean_latency_ms']:.1f}ms W/R={bal['w_to_r']}/{bal['r_to_w']} p={bal['p_raw']:.4f}) "
            f"| DiagME={dme['score']*100:5.2f}% (W/R={dme['w_to_r']}/{dme['r_to_w']})"
        )
        print(
            f"  Hi ={hi['score']*100:5.2f}% (trig={hi['trigger_rate']*100:4.1f}% at={hi['mean_atoms']:.2f} lat={hi['mean_latency_ms']:.1f}ms W/R={hi['w_to_r']}/{hi['r_to_w']} p={hi['p_raw']:.4f}){extra}"
        )
        print(
            f"  Ablations: Sym5050={sym['score']*100:5.2f}% | Unidir={uni['score']*100:5.2f}% | NaiveBayes={nv['score']*100:5.2f}% | Step1={kv1['score']*100:5.2f}%"
        )


if __name__ == "__main__":
    main()
