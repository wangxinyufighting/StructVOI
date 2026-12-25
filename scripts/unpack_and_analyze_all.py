"""Unpack Colab A100 sealed-test zip into runs/server_results and print full diagnostics."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

KEY_METHODS = [
    "Greedy", "SC@1", "SC@5", "SC@10", "SC@20", "CISC", "CW-Set-MBR", "Calibrated-Base",
    "Random-Atom", "Max-Entropy-Atom", "Disagreement-Only", "Direct-2Head-MLP",
    "SEVRA-Always", "SEVRA-Gated", "Cheap-Check-Active", "Cheap-Check-Strong", "Full-Strong-Solver",
    "StructVOI-LowCost", "StructVOI-Balanced", "StructVOI-HighAcc",
    "Abl-wo-PolarityDebias-HighAcc", "Abl-wo-ResidualCalib-Naive",
    "Abl-wo-GlobalBayes-1Edit", "Abl-wo-KVCacheAmort-Step1",
]


def main() -> None:
    zpath = Path(r"C:\Users\yyzy\Downloads\structvoi_a100_all_results.zip")
    dest = Path(__file__).resolve().parents[1] / "runs" / "server_results"
    dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zpath, "r") as zf:
        names = sorted(zf.namelist())
        print(f"ZIP CONTENTS ({len(names)} files): {names}")
        for nm in names:
            data = zf.read(nm)
            out = dest / Path(nm).name
            out.write_bytes(data)
            d = json.loads(data.decode("utf-8"))
            r = d["sealed_test_results"]
            print(
                f"\n==================== {out.name} "
                f"(bench={d.get('benchmark')}, N_test={d.get('n_sealed_test')}) ===================="
            )
            print("  Calib :", d.get("calibration_diagnostics"))
            print("  Decomp:", d.get("error_decomposition"))
            for mname in KEY_METHODS:
                if mname not in r:
                    continue
                row = r[mname]
                extra = ""
                if "best_ref_f1" in row:
                    extra = (
                        f" | bestF1={row['best_ref_f1']*100:.2f}% "
                        f"jac={row['mean_ref_jaccard']*100:.2f}% "
                        f"sz={row['mean_pred_size']:.2f}"
                    )
                print(
                    f"  {mname:30s} | {row['score']*100:6.2f}% | dBase={row['delta_vs_cal_base']*100:+6.2f} "
                    f"| W/R={row['w_to_r']:3d}/{row['r_to_w']:<3d} | trig={row['trigger_rate']*100:5.1f}% "
                    f"at={row['mean_atoms']:4.2f} | tok={row['mean_prefill_tok']:.0f}/{row['mean_suffix_tok']:.0f}/{row['mean_decode_tok']:.0f} "
                    f"| lat={row['mean_latency_ms']:6.1f}ms | p={row['p_raw']:.4f}{extra}"
                )


if __name__ == "__main__":
    main()
