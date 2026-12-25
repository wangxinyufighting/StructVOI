"""Build a 1-click Colab pure-CPU instant re-evaluation notebook (~90s, ZERO GPU re-run!)
for refreshing all 9 Colab SOTA v2 tracks with the v3 mathematical upgrades when /content/structvoi_cleanroom_v2/runs/ is still present."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path


def make_code_cell(src: str) -> dict:
    ast.parse(src)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": src.splitlines(keepends=True),
    }


def make_md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    patch_files = [
        root / "src" / "structvoi" / "core" / "belief.py",
        root / "src" / "structvoi" / "core" / "calibration.py",
        root / "src" / "structvoi" / "core" / "evoi.py",
        root / "scripts" / "gpu5_evaluate.py",
        root / "tests" / "test_theorems.py",
    ]
    payload = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in patch_files}
    raw_xz = lzma.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"), preset=9)
    sha = hashlib.sha256(raw_xz).hexdigest()
    b64 = base64.b64encode(raw_xz).decode("ascii")
    b64_lines = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))

    cell_src = (
        "# 1-Click Pure-CPU Instant v3 Re-Evaluation (~90s, ZERO GPU re-run!)\n"
        "# Run this directly inside your existing Colab runtime where /content/structvoi_cleanroom_v2/runs/ already exists!\n"
        "import base64, hashlib, json, lzma, os, shutil, subprocess, sys, time, zipfile\n"
        "from pathlib import Path\n\n"
        "ROOT = Path('/content/structvoi_cleanroom_v2')\n"
        "assert (ROOT / 'runs').exists(), 'Previous /content/structvoi_cleanroom_v2/runs not found (Colab runtime was reset); use the full notebook instead.'\n\n"
        f"_EXPECTED_SHA = '{sha}'\n"
        f"_PATCH_B64 = '''\\\n{b64_lines}\n'''.replace('\\n', '')\n"
        "raw = base64.b64decode(_PATCH_B64)\n"
        "assert hashlib.sha256(raw).hexdigest() == _EXPECTED_SHA\n"
        "payload = json.loads(lzma.decompress(raw).decode('utf-8'))\n"
        "for rel, content in payload.items():\n"
        "    p = ROOT / rel\n"
        "    p.write_text(content, encoding='utf-8')\n"
        "os.chdir(ROOT)\n"
        "print(f'[PATCHED] {len(payload)} v3 core files (sha={_EXPECTED_SHA[:16]}...)', flush=True)\n\n"
        "OUT_DIR = Path('/content/structvoi_sota_v3_results')\n"
        "OUT_DIR.mkdir(parents=True, exist_ok=True)\n"
        "PY = sys.executable\n"
        "env = dict(os.environ)\n"
        "env['PYTHONPATH'] = str(ROOT / 'src')\n\n"
        "JOBS = [\n"
        "    ('cmb_v3_4b_to_14b_a100.json', 'cmb_multi', 'runs/cmb_multi/v2_base_qwen3_4b/samples.jsonl', 'runs/cmb_multi/v2_4b_to_qwen25_14b/probes.jsonl', 'runs/cmb_multi/v2_4b_to_qwen25_14b/sevra_active.jsonl', 'runs/cmb_multi/v2_4b_to_qwen25_14b/strong_full.jsonl', None),\n"
        "    ('cmb_v3_4b_to_glm4_9b_a100.json', 'cmb_multi', 'runs/cmb_multi/v2_base_qwen3_4b/samples.jsonl', 'runs/cmb_multi/v2_4b_to_glm4_9b/probes.jsonl', 'runs/cmb_multi/v2_4b_to_glm4_9b/sevra_active.jsonl', 'runs/cmb_multi/v2_4b_to_glm4_9b/strong_full.jsonl', None),\n"
        "    ('cmb_v3_fresh800_4b_to_14b_a100.json', 'cmb_multi', 'runs/cmb_multi/v2_fresh800/samples.jsonl', 'runs/cmb_multi/v2_fresh800/probes.jsonl', 'runs/cmb_multi/v2_fresh800/sevra_active.jsonl', 'runs/cmb_multi/v2_fresh800/strong_full.jsonl', None),\n"
        "    ('multirc_v3_4b_to_14b_a100.json', 'multirc', 'runs/multirc/v2_base_qwen3_4b/samples.jsonl', 'runs/multirc/v2_4b_to_qwen25_14b/probes.jsonl', 'runs/multirc/v2_4b_to_qwen25_14b/sevra_active.jsonl', 'runs/multirc/v2_4b_to_qwen25_14b/strong_full.jsonl', None),\n"
        "    ('multirc_v3_4b_to_phi4_14b_a100.json', 'multirc', 'runs/multirc/v2_base_qwen3_4b/samples.jsonl', 'runs/multirc/v2_4b_to_phi4_14b/probes.jsonl', 'runs/multirc/v2_4b_to_phi4_14b/sevra_active.jsonl', 'runs/multirc/v2_4b_to_phi4_14b/strong_full.jsonl', None),\n"
        "    ('multirc_v3_fresh800_4b_to_phi4_14b_a100.json', 'multirc', 'runs/multirc/v2_fresh800/samples.jsonl', 'runs/multirc/v2_fresh800/probes.jsonl', 'runs/multirc/v2_fresh800/sevra_active.jsonl', 'runs/multirc/v2_fresh800/strong_full.jsonl', None),\n"
        "    ('ptm_v3_track3_same_support_a100.json', 'ptm_single', 'runs/ptm_single/v2_track3_qwen3_4b_rag/samples.jsonl', 'runs/ptm_single/v2_track3_qwen3_4b_rag/probes_same_support.jsonl', 'runs/ptm_single/v2_track3_qwen3_4b_rag/sevra_active.jsonl', None, 'runs/ptm_single/track3_matched_evidence.json'),\n"
        "    ('ptm_v3_track3_expanded_a100.json', 'ptm_single', 'runs/ptm_single/v2_track3_qwen3_4b_rag/samples.jsonl', 'runs/ptm_single/v2_track3_qwen3_4b_rag/probes_expanded_support.jsonl', 'runs/ptm_single/v2_track3_qwen3_4b_rag/sevra_active.jsonl', None, 'runs/ptm_single/track3_matched_evidence.json'),\n"
        "    ('ptm_multi_v3_4b_to_14b_a100.json', 'ptm_multi', 'runs/ptm_multi/v2_4b_to_qwen25_14b/samples.jsonl', 'runs/ptm_multi/v2_4b_to_qwen25_14b/probes.jsonl', 'runs/ptm_multi/v2_4b_to_qwen25_14b/sevra_active.jsonl', None, None),\n"
        "]\n\n"
        "done = []\n"
        "for save_name, bench, samp, prob, sev, strg, ev in JOBS:\n"
        "    if not Path(samp).exists() or not Path(prob).exists():\n"
        "        print(f'[SKIP MISSING] {save_name}', flush=True); continue\n"
        "    t0 = time.perf_counter()\n"
        "    out_p = OUT_DIR / save_name\n"
        "    cmd = [PY, 'scripts/gpu5_evaluate.py', '--benchmark', bench, '--samples-jsonl', samp, '--probes-jsonl', prob, '--sevra-jsonl', sev, '--out-json', str(out_p), '--k-base', '10', '--max-steps', '8']\n"
        "    if strg and Path(strg).exists(): cmd += ['--strong-jsonl', strg]\n"
        "    if ev and Path(ev).exists(): cmd += ['--evidence-json', ev]\n"
        "    res = subprocess.run(cmd, capture_output=True, text=True, env=env)\n"
        "    assert res.returncode == 0, f'Failed {save_name}: {res.stderr}'\n"
        "    d = json.loads(out_p.read_text(encoding='utf-8'))\n"
        "    r = d['sealed_test_results']\n"
        "    hi, bal = r['StructVOI-HighAcc'], r['StructVOI-Balanced']\n"
        "    fs = f\"{r['Full-Strong-Solver']['score']*100:5.2f}%\" if 'Full-Strong-Solver' in r else '   —  '\n"
        "    print(f\"[{save_name:44s}] ({time.perf_counter()-t0:4.1f}s) Base={r['Calibrated-Base']['score']*100:5.2f}% | ExtME={r['Ext-MaxEntropy-NaiveBayes']['score']*100:5.2f}% | IntME={r['Max-Entropy-LatMatched']['score']*100:5.2f}% | VOI-Bal={bal['score']*100:5.2f}% | D2H={r['Direct-2Head-MLP']['score']*100:5.2f}% | FullStr={fs} | VOI-Hi={hi['score']*100:5.2f}% (W/R={hi['w_to_r']}/{hi['r_to_w']}, p={hi['p_raw']:.4f})\", flush=True)\n"
        "    done.append(out_p)\n\n"
        "zip_path = Path('/content/structvoi_a100_sota_v3_results.zip')\n"
        "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:\n"
        "    for p in done: zf.write(p, arcname=p.name)\n"
        "print(f'\\n[ZIP READY] {zip_path} ({len(done)} reports, {zip_path.stat().st_size:,} bytes)')\n"
        "try:\n"
        "    from google.colab import files\n"
        "    files.download(str(zip_path))\n"
        "except Exception as e:\n"
        "    print('Download manually:', e)\n"
    )

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
        },
        "cells": [
            make_md_cell("# StructVOI v3 — 90-Second Pure-CPU Instant Re-Evaluation (Zero GPU Re-Run)"),
            make_code_cell(cell_src),
        ],
    }
    out_nb = root / "dist" / "StructVOI_Colab_Instant_v3_CPU_Reeval.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    # Also save as standalone pasteable .py snippet for pasting into a new cell right inside the open Colab tab!
    out_py = root / "dist" / "colab_instant_v3_reeval_cell.py"
    out_py.write_text(cell_src, encoding="utf-8")
    print(f"[OK] Built instant v3 Colab CPU re-eval: {out_nb} & {out_py} (sha={sha[:16]}...)")


if __name__ == "__main__":
    main()
