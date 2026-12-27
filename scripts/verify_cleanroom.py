"""Clean-room integrity verifier: checks SHA-256 freeze, zero test label leakage, and reports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def verify_cleanroom(root: Path) -> None:
    freeze_path = root / "manifests" / "protocol_freeze.json"
    if freeze_path.exists():
        frozen = json.loads(freeze_path.read_text(encoding="utf-8"))
        h = hashlib.sha256()
        files = sorted((root / "src").rglob("*.py"))
        for f in files:
            h.update(f.relative_to(root).as_posix().encode("utf-8"))
            h.update(f.read_bytes())
        current = h.hexdigest()
        assert current == frozen["protocol_freeze_sha256"], (
            f"Source drift detected! frozen={frozen['protocol_freeze_sha256']} current={current}"
        )
        print(f"[OK] Protocol freeze verified: {current[:16]}... ({len(files)} source files)")
        if frozen.get("eval_script_sha256"):
            eval_path = root / frozen.get("eval_script_path", "scripts/gpu5_evaluate.py")
            eval_cur = hashlib.sha256(eval_path.read_bytes()).hexdigest()
            assert eval_cur == frozen["eval_script_sha256"], (
                f"Eval script drift detected! frozen={frozen['eval_script_sha256']} current={eval_cur}"
            )
            print(f"[OK] Eval harness freeze verified: {eval_cur[:16]}... ({eval_path.relative_to(root).as_posix()})")

    proc_dir = root / "data" / "processed"
    if proc_dir.exists():
        for inp_file in proc_dir.rglob("sealed_test_inputs.jsonl"):
            for line_no, line in enumerate(inp_file.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                assert "label" not in row, f"LEAK DETECTED in {inp_file}:{line_no}!"
            print(f"[OK] Zero label leakage in {inp_file}")

    syn_report = root / "runs" / "synthetic" / "synthetic_validation_report.json"
    if syn_report.exists():
        rep = json.loads(syn_report.read_text(encoding="utf-8"))
        print("[OK] Synthetic 3-Track Validation Summary:")
        for tname, stats in rep["tracks"].items():
            print(
                f"  - {tname}: wz={stats['learned_wz']:.4f} | "
                f"Base={stats['base_mean_f1']:.4f} -> StructVOI={stats['structvoi_mean_f1']:.4f} "
                f"(delta={stats['delta_vs_base']:+.4f}, p={stats['p_value']:.4f}, "
                f"W->R={stats['w_to_r']}, R->W={stats['r_to_w']}, "
                f"trig={stats['trigger_rate']:.1%}, avg_atoms={stats['mean_atoms_queried']:.2f}) | "
                f"MaxEnt={stats['max_entropy_mean_f1']:.4f} | Rand={stats['random_mean_f1']:.4f}"
            )


if __name__ == "__main__":
    verify_cleanroom(Path(__file__).resolve().parents[1])
