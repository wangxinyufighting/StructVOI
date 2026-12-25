import json
from pathlib import Path

d = Path(__file__).resolve().parents[1] / "runs" / "v2_cpu_reeval"
names = [
    "Calibrated-Base", "Random-Atom-LatMatched", "Max-Entropy-LatMatched",
    "Random-Atom", "Max-Entropy-Atom", "Diag-MaxEnt-w-VOIGate",
    "StructVOI-Balanced", "Direct-2Head-MLP",
    "Max-Entropy-LatMatched-HighB", "Max-Entropy-Atom-HighB",
    "SEVRA-Always", "Full-Strong-Solver", "StructVOI-HighAcc",
]
for p in sorted(d.glob("*.json")):
    if p.name.startswith("consolidated"):
        continue
    data = json.loads(p.read_text(encoding="utf-8"))
    r = data["sealed_test_results"]
    print(f"\n=== {p.stem} | LR={data['calibration_diagnostics']['bidir_lr_range']} ===")
    for nm in names:
        if nm not in r:
            continue
        x = r[nm]
        print(
            f"  {nm:24s} | {x['score']*100:6.2f}% | trig={x['trigger_rate']*100:5.1f}% "
            f"| atoms={x['mean_atoms']:4.2f} | pf={x['mean_prefill_tok']:5.1f} sf={x['mean_suffix_tok']:5.1f} "
            f"| lat={x['mean_latency_ms']:5.1f}ms | W/R={x['w_to_r']:3d}/{x['r_to_w']:<3d} | p={x['p_raw']:.4f}"
        )
