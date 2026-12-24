import json, sys
from pathlib import Path

for p in sys.argv[1:]:
    data = json.loads(Path(p).read_text(encoding="utf-8"))
    if isinstance(data, dict):
        data = [{"job": p, "summary": data}]
    for entry in data:
        print("\n" + "=" * 95)
        print("JOB:", entry["job"])
        s = entry["summary"]
        print("CAL:", s["calibration_diagnostics"])
        print("DEC:", s["error_decomposition"])
        for nm, r in s["sealed_test_results"].items():
            print(
                f"  {nm:30s} | {r['score']*100:6.2f}% | dB={r['delta_vs_cal_base']*100:+6.2f} "
                f"| W/R={r['w_to_r']:3d}/{r['r_to_w']:3d} | trig={r['trigger_rate']*100:5.1f}% "
                f"at={r['mean_atoms']:4.2f} | tok={r['mean_prefill_tok']:.0f}/{r['mean_suffix_tok']:.0f}/{r['mean_decode_tok']:.0f} "
                f"| lat={r['mean_latency_ms']:5.1f}ms | p={r['p_raw']:.4f}"
            )
