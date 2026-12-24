"""Generate self-contained Google Colab A100 notebook (notebooks/run_colab_a100.ipynb)."""

from __future__ import annotations

import json
from pathlib import Path


def _md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.splitlines()],
    }


def _code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in code.splitlines()],
    }


def build_notebook(out_path: Path) -> None:
    cells = [
        _md_cell(
            "# StructVOI Clean-Room Experiment Runner (Google Colab A100)\n"
            "\n"
            "**Paper**: *Which Atoms Matter? Exact Value-of-Information Control for Structured LLM Verification*\n"
            "\n"
            "This notebook executes the **100% from-scratch, zero-contamination** experimental suite across:\n"
            "- **Track I**: Same-Model Closed-Book Self-Verification (`Qwen3-4B` / `Qwen3-8B` / `Llama-3.1-8B`)\n"
            "- **Track II**: Cross-Model Weak-to-Strong Atomic Verification (`Qwen3-4B` solver + `Qwen3-14B` / `Llama-3.1-8B` verifier)\n"
            "- **Track III**: Matched-Evidence RAG/KB Verification (identical leakage-filtered evidence for all methods)\n"
            "- **Test-Time Compute Scaling**: Equal-token / equal-latency comparison against increasing trajectory count $K \\in \\{1, 3, 5, 10, 20\\}$, `SEVRA`, `Cheap-Check`, `DDRG`, `Max-Entropy`, and `Direct-2Head-MLP`.\n"
        ),
        _code_cell(
            "# 1. Hardware & Clean-Room Environment Verification\n"
            "import os, sys, subprocess, json, hashlib, platform\n"
            "import torch\n"
            "assert torch.cuda.is_available(), 'Please switch Colab Runtime to A100 GPU!'\n"
            "gpu_name = torch.cuda.get_device_name(0)\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n"
            "print(f'GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | PyTorch {torch.__version__}')\n"
        ),
        _code_cell(
            "# 2. Mount Google Drive for Checkpointing & Install Dependencies\n"
            "from google.colab import drive\n"
            "drive.mount('/content/drive')\n"
            "WORK_ROOT = '/content/drive/MyDrive/structvoi_cleanroom_run'\n"
            "os.makedirs(WORK_ROOT, exist_ok=True)\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '--upgrade',\n"
            "    'transformers>=4.49', 'accelerate>=1.0', 'datasets>=2.20', 'scikit-learn', 'scipy', 'pytest'])\n"
        ),
        _code_cell(
            "# 3. Upload / Sync Clean-Room Repository & Verify Exact Theorems via pytest\n"
            "# Option A: If you uploaded structvoi_cleanroom.zip to Drive, unzip into /content/structvoi_cleanroom\n"
            "REPO_DIR = '/content/structvoi_cleanroom'\n"
            "ZIP_PATH = os.path.join(WORK_ROOT, 'structvoi_cleanroom.zip')\n"
            "if os.path.exists(ZIP_PATH) and not os.path.exists(REPO_DIR):\n"
            "    subprocess.check_call(['unzip', '-q', ZIP_PATH, '-d', '/content'])\n"
            "assert os.path.exists(REPO_DIR), f'Place structvoi_cleanroom.zip at {ZIP_PATH} or clone repo to {REPO_DIR}'\n"
            "subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', '-e', REPO_DIR])\n"
            "subprocess.check_call([sys.executable, '-m', 'pytest', '-q', os.path.join(REPO_DIR, 'tests')])\n"
            "print('All clean-room theorem & anti-leakage unit tests PASSED.')\n"
        ),
        _code_cell(
            "# 4. Fresh Official Dataset Fetch + SHA-256 Audit + MinHash GroupSplit + Sealed Vault Isolation\n"
            "from pathlib import Path\n"
            "from structvoi.data.fetch import fetch_all_benchmarks\n"
            "from structvoi.data.parsers import parse_cmb_multi, parse_ptm_prescriptions, parse_qampari_jsonl\n"
            "from structvoi.data.splits import build_clean_room_splits\n"
            "\n"
            "RAW_DIR = Path(WORK_ROOT) / 'data' / 'raw'\n"
            "PROC_DIR = Path(WORK_ROOT) / 'data' / 'processed'\n"
            "VAULT_DIR = Path(WORK_ROOT) / 'sealed_vault'\n"
            "MANIFEST_DIR = Path(WORK_ROOT) / 'manifests'\n"
            "MANIFEST_DIR.mkdir(parents=True, exist_ok=True)\n"
            "\n"
            "raw_manifest = fetch_all_benchmarks(RAW_DIR, MANIFEST_DIR / 'raw_sha256.json')\n"
            "print('Fetched & hashed official raw benchmarks:', list(raw_manifest.keys()))\n"
            "\n"
            "cmb_recs = parse_cmb_multi(RAW_DIR / 'cmb' / 'CMB-train-merge.json')\n"
            "ptm_single, ptm_multi = parse_ptm_prescriptions(RAW_DIR / 'ptm' / 'prescriptions.txt')\n"
            "qampari_recs = parse_qampari_jsonl(RAW_DIR / 'qampari' / 'dev_data.jsonl') + parse_qampari_jsonl(RAW_DIR / 'qampari' / 'test_data.jsonl')\n"
            "print(f'Parsed clean records: CMB-Multi={len(cmb_recs)}, PTM-Single={len(ptm_single)}, PTM-Multi={len(ptm_multi)}, QAMPARI={len(qampari_recs)}')\n"
            "\n"
            "for name, recs in [('cmb_multi', cmb_recs), ('ptm_single', ptm_single[:4000]), ('qampari', qampari_recs)]:\n"
            "    bundle = build_clean_room_splits(\n"
            "        benchmark=name, records=recs, ratios=(0.25, 0.25, 0.50),\n"
            "        jaccard_threshold=0.70, seed=20261224,\n"
            "        processed_dir=PROC_DIR, sealed_vault_dir=VAULT_DIR,\n"
            "    )\n"
            "    print(name, bundle.manifest['counts'], 'clusters=', bundle.manifest['num_clusters'])\n"
        ),
        _code_cell(
            "# 5. Load Frozen Solver & Verifier Backbones (BF16) and Benchmark True KV-Cache Prefix Latency\n"
            "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
            "from structvoi.llm.engine import PrefixCachedAtomicVerifier\n"
            "\n"
            "SOLVER_MODEL_ID = 'Qwen/Qwen3-4B-Instruct-2507'   # Switch to Qwen3-8B / Llama-3.1-8B for multi-backbone matrix\n"
            "VERIFIER_MODEL_ID = 'Qwen/Qwen3-14B'              # Track I: set equal to SOLVER_MODEL_ID; Track II: stronger/cross-family\n"
            "\n"
            "tok = AutoTokenizer.from_pretrained(SOLVER_MODEL_ID)\n"
            "model = AutoModelForCausalLM.from_pretrained(SOLVER_MODEL_ID, torch_dtype=torch.bfloat16, device_map='auto').eval()\n"
            "verifier = PrefixCachedAtomicVerifier(model, tok, device='cuda')\n"
            "\n"
            "# Smoke test measuring exact prefill vs amortized suffix KV-Cache latency\n"
            "smoke_out = verifier.probe_atoms_with_shared_prefix(\n"
            "    task_type='closed_zh',\n"
            "    question='患者恶寒发热，头项强痛，无汗而喘，脉浮紧。下列药物中常用于本证主方的有？',\n"
            "    atoms=['麻黄', '桂枝', '杏仁', '甘草', '石膏'],\n"
            ")\n"
            "for r in smoke_out:\n"
            "    print(f'{r.atom}: z={r.z_score:+.3f} | prefill_tok={r.prefill_tokens} ({r.prefill_ms:.1f}ms) | suffix_tok={r.suffix_tokens} ({r.suffix_ms:.1f}ms)')\n"
        ),
        _md_cell(
            "## 6. Full Experiment Runner & Protocol Freeze\n"
            "Run `python scripts/run_experiment.py --track {1,2,3} --benchmark {cmb_multi,multirc,ptm_single,qampari} --stage {sample,probe_calib,freeze,eval_sealed}`.\n"
            "Sealed test labels in `sealed_vault/` are NEVER opened until `manifests/protocol_freeze.sha256` is recorded."
        ),
    ]

    nb = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(nb, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    out = root / "notebooks" / "run_colab_a100.ipynb"
    build_notebook(out)
    print(f"Wrote {out}")
