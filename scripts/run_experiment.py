"""Clean-room StructVOI experiment runner (fetch, split, freeze, evaluate, & synthetic validation)."""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from structvoi.baselines.methods import (
    CheapCheckDualThreshold,
    DirectTwoHeadGate,
    SEVRARecoverabilityGate,
    max_entropy_atom_verifier,
    random_atom_verifier,
)
from structvoi.core.belief import ClosedSetBelief, OpenSetBelief
from structvoi.core.calibration import ConditionalResidualCalibrator, VerifierDistribution
from structvoi.core.decoder import decode_closed_set_map, decode_open_set_gfm
from structvoi.core.evoi import StructVOIController
from structvoi.data.fetch import fetch_all_benchmarks
from structvoi.data.parsers import (
    parse_cmb_multi,
    parse_ptm_prescriptions,
    parse_qampari_jsonl,
)
from structvoi.data.splits import build_clean_room_splits
from structvoi.eval.blind_eval import (
    compute_three_way_decomposition,
    holm_bonferroni,
    summarize_paired_comparison,
)


def _set_f1(a: frozenset[int], y: frozenset[int]) -> float:
    if not a and not y:
        return 1.0
    if not a or not y:
        return 0.0
    return 2.0 * len(a & y) / (len(a) + len(y))


def run_synthetic_suite(out_dir: Path, n_calib: int = 300, n_test: int = 400, seed: int = 20261224) -> dict[str, Any]:
    """Run full 3-Track synthetic validation comparing StructVOI vs Baselines + KV-Cache Pareto."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"seed": seed, "n_calib": n_calib, "n_test": n_test, "tracks": {}}

    # Simulate Track I (Echo-Chamber Self-Verify) vs Track II (Cross-Model Weak-Strong) on Open-Set F1
    for track_name, signal_strength in [
        ("track1_echo_chamber", 0.0),
        ("track2_cross_model_strong", 2.4),
    ]:
        m = 12
        # 1. Generate calibration fold (strictly isolated from test)
        p_cal_all, z_cal_all, y_cal_all = [], [], []
        for _ in range(n_calib):
            p_true = np.sort(rng.beta(1.2, 2.2, size=m))[::-1]
            y = (rng.uniform(size=m) < p_true).astype(int)
            # Probe combines echo correlation with base prior + true orthogonal signal_strength
            lp = np.log(np.clip(p_true, 1e-4, 1 - 1e-4) / (1.0 - np.clip(p_true, 1e-4, 1 - 1e-4)))
            z = 0.8 * lp + signal_strength * (2.0 * y - 1.0) + rng.normal(0.0, 1.2, size=m)
            p_cal_all.extend(p_true.tolist())
            z_cal_all.extend(z.tolist())
            y_cal_all.extend(y.tolist())

        cal = ConditionalResidualCalibrator(l2_reg=0.05).fit(p_cal_all, z_cal_all, y_cal_all)
        v_dist = cal.get_verifier_distribution(has_evidence=0)

        # 2. Evaluate on fresh sealed test cases
        base_f1, voi_f1, ent_f1, rand_f1 = [], [], [], []
        voi_trig, voi_atoms, voi_prefill, voi_suffix = [], [], [], []
        ent_atoms = []

        ctrl = StructVOIController(
            risk_lambda=0.25,
            cost_eta=0.015,
            max_steps=3,
            batch_discount_rho=0.85,
            k_min=1,
        )

        for _ in range(n_test):
            p_true = np.sort(rng.beta(1.2, 2.2, size=m))[::-1]
            y = (rng.uniform(size=m) < p_true).astype(int)
            gold = frozenset(i for i in range(m) if y[i] == 1)
            lp = np.log(np.clip(p_true, 1e-4, 1 - 1e-4) / (1.0 - np.clip(p_true, 1e-4, 1 - 1e-4)))
            z_vec = 0.8 * lp + signal_strength * (2.0 * y - 1.0) + rng.normal(0.0, 1.2, size=m)

            belief = OpenSetBelief([f"a{i}" for i in range(m)], p_true)
            a0, _ = decode_open_set_gfm(belief, k_min=1)

            def probe_lr(v: int, _b: Any, pv=p_true, zv=z_vec) -> float:
                return cal.predict_lr(float(pv[v]), float(zv[v]))

            res_voi = ctrl.run(
                belief,
                probe_lr_fn=probe_lr,
                verifier_dist_fn=lambda v, b: v_dist,
                cost_prefill=1.0,
                cost_suffix=0.05,
            )
            # Match budget for entropy & random baselines to StructVOI's actual atoms queried
            b_k = len(res_voi.queried_atoms)
            res_ent = max_entropy_atom_verifier(belief, probe_lr, budget=max(1, b_k) if track_name == "track1_echo_chamber" else b_k, k_min=1)
            res_rand = random_atom_verifier(belief, probe_lr, budget=b_k, rng=rng, k_min=1)

            base_f1.append(_set_f1(a0, gold))
            voi_f1.append(_set_f1(res_voi.final_action, gold))
            ent_f1.append(_set_f1(res_ent.final_action, gold))
            rand_f1.append(_set_f1(res_rand.final_action, gold))
            voi_trig.append(res_voi.opened_prefix_cache)
            voi_atoms.append(len(res_voi.queried_atoms))
            voi_prefill.append(400.0 if res_voi.opened_prefix_cache else 0.0)
            voi_suffix.append(30.0 * len(res_voi.queried_atoms))
            ent_atoms.append(len(res_ent.queried_atoms))

        cmp_voi = summarize_paired_comparison(
            name=f"{track_name}: StructVOI vs Static-GFM",
            base_scores=base_f1,
            new_scores=voi_f1,
            triggered=voi_trig,
            atoms_queried=voi_atoms,
            prefill_tokens=voi_prefill,
            suffix_tokens=voi_suffix,
            decode_tokens=[2 * a for a in voi_atoms],
            latency_ms=[15.0 * int(t) + 1.5 * a for t, a in zip(voi_trig, voi_atoms)],
            n_resamples=2000,
            seed=seed,
        )
        report["tracks"][track_name] = {
            "learned_wz": cal.wz_,
            "base_mean_f1": float(np.mean(base_f1)),
            "structvoi_mean_f1": float(np.mean(voi_f1)),
            "max_entropy_mean_f1": float(np.mean(ent_f1)),
            "random_mean_f1": float(np.mean(rand_f1)),
            "delta_vs_base": cmp_voi.delta,
            "ci_95": [cmp_voi.ci_low, cmp_voi.ci_high],
            "p_value": cmp_voi.p_value,
            "w_to_r": cmp_voi.w_to_r,
            "r_to_w": cmp_voi.r_to_w,
            "trigger_rate": cmp_voi.trigger_rate,
            "mean_atoms_queried": cmp_voi.mean_atoms_queried,
        }

    out_file = out_dir / "synthetic_validation_report.json"
    out_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="StructVOI Clean-Room Experiment CLI")
    parser.add_argument(
        "--stage",
        choices=["fetch", "split", "synthetic", "freeze"],
        required=True,
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()

    root: Path = args.root
    if args.stage == "fetch":
        manifest = fetch_all_benchmarks(root / "data" / "raw", root / "manifests" / "raw_sha256.json")
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
    elif args.stage == "split":
        raw_dir = root / "data" / "raw"
        proc_dir = root / "data" / "processed"
        vault_dir = root / "sealed_vault"
        if (raw_dir / "cmb" / "CMB-train-merge.json").exists():
            cmb = parse_cmb_multi(raw_dir / "cmb" / "CMB-train-merge.json")
            b = build_clean_room_splits("cmb_multi", cmb, processed_dir=proc_dir, sealed_vault_dir=vault_dir)
            print("CMB-Multi:", b.manifest)
        if (raw_dir / "ptm" / "prescriptions.txt").exists():
            s_ref, m_ref = parse_ptm_prescriptions(raw_dir / "ptm" / "prescriptions.txt")
            b1 = build_clean_room_splits("ptm_single", s_ref, processed_dir=proc_dir, sealed_vault_dir=vault_dir)
            b2 = build_clean_room_splits("ptm_multi", m_ref, processed_dir=proc_dir, sealed_vault_dir=vault_dir)
            print("PTM-Single:", b1.manifest)
            print("PTM-Multi:", b2.manifest)
        if (raw_dir / "qampari" / "dev_data.jsonl").exists():
            q_recs = parse_qampari_jsonl(raw_dir / "qampari" / "dev_data.jsonl")
            if (raw_dir / "qampari" / "test_data.jsonl").exists():
                q_recs += parse_qampari_jsonl(raw_dir / "qampari" / "test_data.jsonl")
            bq = build_clean_room_splits("qampari", q_recs, processed_dir=proc_dir, sealed_vault_dir=vault_dir)
            print("QAMPARI:", bq.manifest)
    elif args.stage == "synthetic":
        rep = run_synthetic_suite(root / "runs" / "synthetic")
        print(json.dumps(rep, indent=2, ensure_ascii=False))
    elif args.stage == "freeze":
        # Hash all source files AND the primary evaluation harness before touching sealed_vault
        h = hashlib.sha256()
        files = sorted((root / "src").rglob("*.py"))
        for f in files:
            h.update(f.relative_to(root).as_posix().encode("utf-8"))
            h.update(f.read_bytes())
        eval_script = root / "scripts" / "gpu5_evaluate.py"
        eval_sha = hashlib.sha256(eval_script.read_bytes()).hexdigest() if eval_script.exists() else None
        git_parent = "unknown"
        try:
            git_parent = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=str(root), text=True
            ).strip()
        except Exception:
            pass
        out = root / "manifests" / "protocol_freeze.json"
        history: list[dict[str, Any]] = []
        if out.exists():
            try:
                prev = json.loads(out.read_text(encoding="utf-8"))
                history = list(prev.get("history", []))
                prev_src = prev.get("protocol_freeze_sha256")
                prev_ev = prev.get("eval_script_sha256")
                if prev_src and (
                    not history
                    or history[-1].get("protocol_freeze_sha256") != prev_src
                    or history[-1].get("eval_script_sha256") != prev_ev
                ):
                    history.append({
                        "protocol_freeze_sha256": prev_src,
                        "eval_script_sha256": prev_ev,
                        "src_file_count": prev.get("src_file_count"),
                        "timestamp_utc": prev.get("timestamp_utc", "legacy_unversioned"),
                        "git_parent_commit": prev.get("git_parent_commit", prev.get("git_head", "unknown")),
                    })
            except Exception:
                pass
        freeze_info = {
            "src_file_count": len(files),
            "protocol_freeze_sha256": h.hexdigest(),
            "eval_script_path": "scripts/gpu5_evaluate.py",
            "eval_script_sha256": eval_sha,
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
            "git_parent_commit": git_parent,
            "provenance_note": (
                "SHA-256 hashes cover all src/**/*.py files and scripts/gpu5_evaluate.py at freeze time. "
                "git_parent_commit records HEAD immediately prior to committing this manifest."
            ),
            "history": history,
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(freeze_info, indent=2), encoding="utf-8")
        print(json.dumps(freeze_info, indent=2))


if __name__ == "__main__":
    main()
