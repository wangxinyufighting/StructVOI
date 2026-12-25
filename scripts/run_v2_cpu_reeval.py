"""Pure CPU re-evaluation of all 9 cached server tracks after Radon-Nikodym LR & Fair-Global baseline fixes."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable

JOBS = [
    ("cmb_t1_4b", "cmb_multi", "runs/cmb_multi/qwen3_4b_base/samples.jsonl", "runs/cmb_multi/track1_qwen3_4b_to_qwen3_4b/probes.jsonl", "runs/cmb_multi/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, 8),
    ("cmb_t2_3b_4b", "cmb_multi", "runs/cmb_multi/qwen25_3b_base/samples.jsonl", "runs/cmb_multi/track2_qwen25_3b_to_qwen3_4b/probes.jsonl", "runs/cmb_multi/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", "runs/cmb_multi/qwen3_4b_strong_full/strong_full.jsonl", 8),
    ("cmb_t2_17b_4b", "cmb_multi", "runs/cmb_multi/qwen3_17b_base/samples.jsonl", "runs/cmb_multi/track2_qwen3_17b_to_qwen3_4b/probes.jsonl", "runs/cmb_multi/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl", "runs/cmb_multi/qwen3_4b_strong_full/strong_full.jsonl", 8),
    ("cmb_t3_rag_4b", "cmb_multi", "runs/cmb_multi/qwen3_4b_base/samples.jsonl", "runs/cmb_multi/track3_qwen3_4b_to_qwen3_4b/probes.jsonl", "runs/cmb_multi/track3_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, 8),
    ("mrc_t1_4b", "multirc", "runs/multirc/qwen3_4b_base/samples.jsonl", "runs/multirc/track1_qwen3_4b_to_qwen3_4b/probes.jsonl", "runs/multirc/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, 8),
    ("mrc_t2_3b_4b", "multirc", "runs/multirc/qwen25_3b_base/samples.jsonl", "runs/multirc/track2_qwen25_3b_to_qwen3_4b/probes.jsonl", "runs/multirc/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", "runs/multirc/qwen3_4b_strong_full/strong_full.jsonl", 8),
    ("mrc_t2_17b_4b", "multirc", "runs/multirc/qwen3_17b_base/samples.jsonl", "runs/multirc/track2_qwen3_17b_to_qwen3_4b/probes.jsonl", "runs/multirc/track2_qwen3_17b_to_qwen3_4b/sevra_active.jsonl", "runs/multirc/qwen3_4b_strong_full/strong_full.jsonl", 8),
    ("ptm_t1_4b", "ptm_single", "runs/ptm_single/qwen3_4b_base/samples.jsonl", "runs/ptm_single/track1_qwen3_4b_to_qwen3_4b/probes.jsonl", "runs/ptm_single/track1_qwen3_4b_to_qwen3_4b/sevra_active.jsonl", None, 8),
    ("ptm_t2_3b_4b", "ptm_single", "runs/ptm_single/qwen25_3b_base/samples.jsonl", "runs/ptm_single/track2_qwen25_3b_to_qwen3_4b/probes.jsonl", "runs/ptm_single/track2_qwen25_3b_to_qwen3_4b/sevra_active.jsonl", "runs/ptm_single/qwen3_4b_strong_full/strong_full.jsonl", 8),
]


def main() -> None:
    out_dir = ROOT / "runs" / "v2_cpu_reeval"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for tag, bench, samp, prob, sev, strg, msteps in JOBS:
        t0 = time.perf_counter()
        out_json = out_dir / f"{tag}.json"
        cmd = [
            PY, str(ROOT / "scripts" / "gpu5_evaluate.py"),
            "--benchmark", bench,
            "--samples-jsonl", str(ROOT / samp),
            "--probes-jsonl", str(ROOT / prob),
            "--sevra-jsonl", str(ROOT / sev),
            "--out-json", str(out_json),
            "--k-base", "10",
            "--max-steps", str(msteps),
        ]
        if strg:
            cmd += ["--strong-jsonl", str(ROOT / strg)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            print(f"[FAIL] {tag}:\n{res.stderr}", flush=True)
            continue
        d = json.loads(out_json.read_text(encoding="utf-8"))
        r = d["sealed_test_results"]
        cal = d["calibration_diagnostics"]
        print(
            f"[{tag:14s}] ({time.perf_counter()-t0:4.1f}s) LR={cal['bidir_lr_range']} | "
            f"Base={r['Calibrated-Base']['score']*100:5.2f}% | "
            f"Rand(Lat)={r['Random-Atom-LatMatched']['score']*100:5.2f}% | "
            f"ME(Lat)={r['Max-Entropy-LatMatched']['score']*100:5.2f}% | "
            f"ME(At)={r['Max-Entropy-Atom']['score']*100:5.2f}% | "
            f"VOI-Bal={r['StructVOI-Balanced']['score']*100:5.2f}% ({r['StructVOI-Balanced']['mean_latency_ms']:.1f}ms) | "
            f"D2H={r['Direct-2Head-MLP']['score']*100:5.2f}% | "
            f"ME-Hi(Lat)={r['Max-Entropy-LatMatched-HighB']['score']*100:5.2f}% | "
            f"VOI-Hi={r['StructVOI-HighAcc']['score']*100:5.2f}% "
            f"(dBase={r['StructVOI-HighAcc']['delta_vs_cal_base']*100:+5.2f}, "
            f"trig={r['StructVOI-HighAcc']['trigger_rate']*100:4.1f}%, p={r['StructVOI-HighAcc']['p_raw']:.4f})",
            flush=True,
        )
        rows.append({"job": tag, "summary": d})
    (out_dir / "consolidated_v2_cpu.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[DONE] All 9 CPU re-evaluations finished.", flush=True)


if __name__ == "__main__":
    main()
