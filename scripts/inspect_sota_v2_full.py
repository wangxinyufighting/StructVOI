"""Full forensic & SOTA v2 vs v1 comparison across all 9 new GPU tracks + 9 CPU v2 tracks."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
V1_DIR = ROOT / "runs" / "server_results"
V2_GPU_DIR = ROOT / "runs" / "sota_v2_results"
V2_CPU_DIR = ROOT / "runs" / "v2_cpu_reeval"

V1_GPU_MATCH = {
    "cmb_v2_4b_to_14b_a100": "cmb_track2_4b_to_14b_a100.json",
    "cmb_v2_4b_to_glm4_9b_a100": "cmb_track2_4b_to_glm4_9b_a100.json",
    "multirc_v2_4b_to_14b_a100": "multirc_track2_4b_to_14b_a100.json",
    "multirc_v2_4b_to_phi4_14b_a100": "multirc_track2_4b_to_phi4_14b_a100.json",
    "ptm_v2_track3_same_support_a100": "ptm_track3_same_support_a100.json",
    "ptm_v2_track3_expanded_a100": "ptm_track3_expanded_a100.json",
    "ptm_multi_v2_4b_to_14b_a100": "ptm_multi_4b_to_14b_a100.json",
}

METHODS_DETAIL = [
    "Greedy",
    "SC@10",
    "SC@20",
    "Calibrated-Base",
    "Random-Atom-LatMatched",
    "Max-Entropy-LatMatched",
    "Max-Entropy-Atom",
    "Disagreement-Only",
    "Diag-MaxEnt-w-VOIGate",
    "StructVOI-LowCost",
    "StructVOI-Balanced",
    "Direct-2Head-MLP",
    "Max-Entropy-LatMatched-HighB",
    "Max-Entropy-Atom-HighB",
    "SEVRA-Always",
    "SEVRA-Gated",
    "Cheap-Check-Strong",
    "Full-Strong-Solver",
    "StructVOI-HighAcc",
    "Abl-wo-PolarityDebias-HighAcc",
    "Abl-wo-ResidualCalib-Naive",
    "Abl-wo-GlobalBayes-1Edit",
    "Abl-wo-KVCacheAmort-Step1",
]


def main() -> None:
    print("=" * 128)
    print("PART 1: SUMMARY TABLE — ALL 9 SOTA v2 GPU SEALED REPORTS (ChatML Full-Context + Radon-Nikodym + Real Latency Ratio)")
    print("=" * 128)
    hdr = (
        f"{'Track':42s} | {'ID-SHA':>8s} | {'Base':>6s} | {'SEVRA':>6s} | {'FullSt':>6s} | "
        f"{'ME-Lat':>6s} | {'VOI-Bal':>7s} | {'D2H':>6s} | {'ME-Hi':>6s} | "
        f"{'v1 Hi':>6s} | {'v2 Hi':>6s} | {'v2-v1':>6s} | {'p-val':>6s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for jf in sorted(V2_GPU_DIR.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        r = d["sealed_test_results"]
        sha = str(d.get("sealed_test_ids_sha256_16", ""))[:8]
        fs = f"{r['Full-Strong-Solver']['score']*100:5.2f}%" if "Full-Strong-Solver" in r else "   —  "
        v2_hi = r["StructVOI-HighAcc"]["score"] * 100
        v1_fn = V1_GPU_MATCH.get(jf.stem)
        if v1_fn and (V1_DIR / v1_fn).exists():
            r1 = json.loads((V1_DIR / v1_fn).read_text(encoding="utf-8"))["sealed_test_results"]
            v1_hi = r1["StructVOI-HighAcc"]["score"] * 100
            v1_s = f"{v1_hi:5.2f}%"
            dv = f"{v2_hi - v1_hi:+5.2f}"
        else:
            v1_s = "FRESH!"
            dv = "  NEW "
        print(
            f"{jf.stem:42s} | {sha:>8s} | {r['Calibrated-Base']['score']*100:5.2f}% | "
            f"{r['SEVRA-Always']['score']*100:5.2f}% | {fs} | "
            f"{r['Max-Entropy-LatMatched']['score']*100:5.2f}% | "
            f"{r['StructVOI-Balanced']['score']*100:6.2f}% | "
            f"{r['Direct-2Head-MLP']['score']*100:5.2f}% | "
            f"{r['Max-Entropy-LatMatched-HighB']['score']*100:5.2f}% | "
            f"{v1_s:>6s} | {v2_hi:5.2f}% | {dv:>6s} | {r['StructVOI-HighAcc']['p_raw']:.4f}"
        )

    print("\n" + "=" * 128)
    print("PART 2: FULL PER-TRACK DIAGNOSTICS, LATENCY, W->R/R->W FLIPS, & ABLATIONS")
    print("=" * 128)
    for jf in sorted(V2_GPU_DIR.glob("*.json")):
        d = json.loads(jf.read_text(encoding="utf-8"))
        r = d["sealed_test_results"]
        cal = d["calibration_diagnostics"]
        dec = d["error_decomposition"]
        print(
            f"\n>>> {jf.stem} | N={d['n_sealed_test']} | id_sha={d.get('sealed_test_ids_sha256_16')} "
            f"| wz(bi/uni)={cal['cal_bidir_wz']}/{cal['cal_unidir_wz']} | LR={cal['bidir_lr_range']} "
            f"| support_oracle={dec['u_support_oracle']*100:.2f}%"
        )
        if cal.get("open_retr_prior_w"):
            print(f"    open_retr_prior_w = {cal['open_retr_prior_w']}")
        for nm in METHODS_DETAIL:
            if nm not in r:
                continue
            x = r[nm]
            extra = ""
            if "best_ref_f1" in x:
                extra = f" | BestF1={x['best_ref_f1']*100:5.2f}% Jacc={x['mean_ref_jaccard']*100:5.2f}% sz={x['mean_pred_size']:.2f}"
            print(
                f"  {nm:30s} | {x['score']*100:6.2f}% ({x['delta_vs_cal_base']*100:+6.2f}) | "
                f"trig={x['trigger_rate']*100:5.1f}% atoms={x['mean_atoms']:4.2f} | "
                f"pf/sf={x['mean_prefill_tok']:5.1f}/{x['mean_suffix_tok']:5.1f} | "
                f"lat={x['mean_latency_ms']:6.1f}ms | W/R={x['w_to_r']:3d}/{x['r_to_w']:<3d} | p={x['p_raw']:.4f}{extra}"
            )


if __name__ == "__main__":
    main()
