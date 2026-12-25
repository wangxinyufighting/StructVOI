"""Build a 1-click, self-contained, Drive-backed Colab A100-40GB notebook for all remaining StructVOI tracks."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import lzma
from pathlib import Path


def make_code_cell(src: str) -> dict:
    # Validate syntax strictly so zero syntax bugs ever reach Colab!
    ast.parse(src)
    lines = src.splitlines(keepends=True)
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


def make_md_cell(src: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": src.splitlines(keepends=True),
    }


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    keep = [p for p in sorted((root / "src").rglob("*.py")) if "__pycache__" not in p.parts] + [
        root / "tests" / "test_theorems.py",
        root / "scripts" / "server_fetch_and_split.py",
        root / "scripts" / "gpu5_sample_and_active.py",
        root / "scripts" / "gpu5_probe.py",
        root / "scripts" / "gpu5_retrieve.py",
        root / "scripts" / "gpu5_evaluate.py",
        root / "pyproject.toml",
    ]
    payload = {p.relative_to(root).as_posix(): p.read_text(encoding="utf-8") for p in keep}
    raw_xz = lzma.compress(json.dumps(payload, ensure_ascii=False).encode("utf-8"), preset=9)
    sha = hashlib.sha256(raw_xz).hexdigest()
    b64 = base64.b64encode(raw_xz).decode("ascii")
    # Split cleanly into 100-char wrapped lines for clean .ipynb JSON
    b64_lines = "\n".join(b64[i : i + 100] for i in range(0, len(b64), 100))

    cells = [
        make_md_cell(
            "# StructVOI Clean-Room — Remaining A100-40GB Experiments\n\n"
            "一键按顺序跑完剩余的 **7 组高价值顶会实验**（全部基于零污染 SHA-256 Clean-Room 协议，`N_sealed_test = 800`）：\n"
            "1. **Track A (`PTM-Single` Track III)**: `bge-m3` 50,287 条去泄漏临床医案检索 + `Qwen3-4B` 同证据对比（**同支撑** vs **医案支撑扩展**）\n"
            "2. **Track B (`CMB-Multi` Track II++)**: 14B 跨尺度 (`Qwen3-4B → Qwen2.5-14B-Instruct`) + **真跨家族** (`Qwen3-4B → zai-org/GLM-4-9B-0414`)\n"
            "3. **Track C (`MultiRC` Track II++)**: 14B 跨尺度 (`Qwen3-4B → Qwen2.5-14B-Instruct`) + **真跨家族 14B** (`Qwen3-4B → microsoft/phi-4`)\n"
            "4. **Track D (`PTM-Multi` 多参考压测)**: `100/100/800` 多处方参考 (`Qwen3-4B → Qwen2.5-14B-Instruct`，含 Mean-F1 / Best-F1 / Jaccard 防并集作弊审计)\n\n"
            "> **特性**：每跑完 1 组立即自动保存 JSON 到 Google Drive（防止断连丢结果），支持断点续跑（已存在的 JSON 自动跳过），最后自动打包下载 `structvoi_a100_all_results.zip`。"
        ),
        make_code_cell(
            "# Cell 0: Check A100 GPU, enable expandable_segments, & mount Google Drive for crash-safe persistence\n"
            "import os, shutil, subprocess, torch\n"
            "from pathlib import Path\n\n"
            "os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
            "assert torch.cuda.is_available(), 'No GPU detected! Switch Runtime -> Change runtime type -> A100 GPU.'\n"
            "gpu_name = torch.cuda.get_device_name(0)\n"
            "vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9\n"
            "disk_free_gb = shutil.disk_usage('/content').free / 1e9\n"
            "print(f'GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | Disk Free: {disk_free_gb:.1f} GB')\n"
            "assert vram_gb >= 38.0, f'Need A100-40GB for 14B BF16 verifiers, got {gpu_name} ({vram_gb:.1f} GB)'\n\n"
            "SAVE_DIR = Path('/content/structvoi_a100_results')\n"
            "try:\n"
            "    from google.colab import drive\n"
            "    drive.mount('/content/drive', force_remount=False)\n"
            "    SAVE_DIR = Path('/content/drive/MyDrive/structvoi_a100_results')\n"
            "    print(f'[OK] Google Drive mounted -> results auto-saved to {SAVE_DIR}')\n"
            "except Exception as e:\n"
            "    print(f'[INFO] Drive not mounted ({e}); saving locally to {SAVE_DIR}')\n"
            "SAVE_DIR.mkdir(parents=True, exist_ok=True)\n"
        ),
        make_code_cell(
            f"# Cell 1: Deploy SHA-256 verified Clean-Room StructVOI code ({len(keep)} files) + Theorem tests + Identical Splits (~55s)\n"
            "import base64, hashlib, json, lzma, os, shutil, subprocess, sys, time\n"
            "from pathlib import Path\n\n"
            f"_EXPECTED_SHA = '{sha}'\n"
            f"_CODE_B64 = '''\\\n{b64_lines}\n'''.replace('\\n', '')\n\n"
            "raw = base64.b64decode(_CODE_B64)\n"
            "actual_sha = hashlib.sha256(raw).hexdigest()\n"
            "assert actual_sha == _EXPECTED_SHA, f'SHA mismatch: {actual_sha}'\n"
            "payload = json.loads(lzma.decompress(raw).decode('utf-8'))\n"
            "ROOT = Path('/content/structvoi_cleanroom')\n"
            "for rel, content in payload.items():\n"
            "    p = ROOT / rel\n"
            "    p.parent.mkdir(parents=True, exist_ok=True)\n"
            "    p.write_text(content, encoding='utf-8')\n"
            "(ROOT / 'tests' / '__init__.py').touch()\n"
            "os.chdir(ROOT)\n"
            "print(f'[DEPLOYED] {len(payload)} clean-room files -> {ROOT} (sha256={actual_sha[:16]}...)')\n\n"
            "def run_cmd(args):\n"
            "    t0 = time.perf_counter()\n"
            "    env = dict(os.environ)\n"
            "    env['PYTORCH_CUDA_ALLOC_CONF'] = 'expandable_segments:True'\n"
            "    print(f'\\n>>> RUN ({time.strftime(\"%H:%M:%S\")}): ' + ' '.join(args), flush=True)\n"
            "    p = subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, env=env)\n"
            "    for line in p.stdout:\n"
            "        print(line, end='', flush=True)\n"
            "    rc = p.wait()\n"
            "    print(f'<<< DONE in {time.perf_counter()-t0:.1f}s (rc={rc})', flush=True)\n"
            "    assert rc == 0, f'Command failed (rc={rc}): {args}'\n\n"
            "def persist_report(src_json: str, save_name: str):\n"
            "    dst = SAVE_DIR / save_name\n"
            "    shutil.copy2(src_json, dst)\n"
            "    print(f'[SAVED] {src_json} -> {dst}', flush=True)\n\n"
            "PY = sys.executable\n"
            "if not (ROOT / 'manifests' / 'cleanroom_splits_summary.json').exists():\n"
            "    run_cmd([PY, 'scripts/server_fetch_and_split.py'])\n"
            "else:\n"
            "    print('[SKIP] Clean-room splits already verified and present.')\n"
        ),
        make_code_cell(
            "# Cell 2: Track A — PTM-Single Track III (bge-m3 50,287 clean formulas + Same-Support vs Archive Support Expansion)\n"
            "M4B = 'Qwen/Qwen3-4B-Instruct-2507'\n"
            "EV_JSON = 'runs/ptm_single/track3_matched_evidence.json'\n"
            "TAG = 'track3_qwen3_4b_rag'\n"
            "OUT_SAME = f'runs/ptm_single/{TAG}/sealed_eval_track3_same_support.json'\n"
            "OUT_EXP  = f'runs/ptm_single/{TAG}/sealed_eval_track3_expanded.json'\n\n"
            "if not (SAVE_DIR / 'ptm_track3_expanded_a100.json').exists():\n"
            "    if not Path(EV_JSON).exists():\n"
            "        run_cmd([PY, 'scripts/gpu5_retrieve.py', '--benchmark', 'ptm_single', '--bge-path', 'BAAI/bge-m3', '--top-k', '3'])\n"
            "    if not Path(f'runs/ptm_single/{TAG}/samples.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'sample', '--benchmark', 'ptm_single',\n"
            "            '--model-path', M4B, '--run-tag', TAG, '--evidence-json', EV_JSON,\n"
            "            '--n-samples', '20', '--max-tokens', '96', '--n-calib', '400', '--n-dev', '300', '--n-test', '800',\n"
            "            '--backend', 'hf', '--greedy-batch-size', '48', '--sample-prompt-batch', '16', '--sample-k-chunk', '20',\n"
            "        ])\n"
            "    if not Path(f'runs/ptm_single/{TAG}/sevra_active.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'active_sevra', '--benchmark', 'ptm_single',\n"
            "            '--model-path', M4B, '--run-tag', TAG, '--base-samples-jsonl', f'runs/ptm_single/{TAG}/samples.jsonl',\n"
            "            '--evidence-json', EV_JSON, '--n-calib', '400', '--n-dev', '300', '--n-test', '800',\n"
            "            '--backend', 'hf', '--greedy-batch-size', '32',\n"
            "        ])\n"
            "    if not Path(OUT_SAME).exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_probe.py', '--benchmark', 'ptm_single', '--verifier-model-path', M4B,\n"
            "            '--base-samples-jsonl', f'runs/ptm_single/{TAG}/samples.jsonl', '--evidence-json', EV_JSON,\n"
            "            '--out-jsonl', f'runs/ptm_single/{TAG}/probes_same_support.jsonl',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--max-open-atoms', '20', '--suffix-batch-size', '24',\n"
            "        ])\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_evaluate.py', '--benchmark', 'ptm_single',\n"
            "            '--samples-jsonl', f'runs/ptm_single/{TAG}/samples.jsonl',\n"
            "            '--probes-jsonl', f'runs/ptm_single/{TAG}/probes_same_support.jsonl',\n"
            "            '--sevra-jsonl', f'runs/ptm_single/{TAG}/sevra_active.jsonl',\n"
            "            '--out-json', OUT_SAME, '--k-base', '10', '--max-steps', '4',\n"
            "        ])\n"
            "    persist_report(OUT_SAME, 'ptm_track3_same_support_a100.json')\n\n"
            "    if not Path(OUT_EXP).exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_probe.py', '--benchmark', 'ptm_single', '--verifier-model-path', M4B,\n"
            "            '--base-samples-jsonl', f'runs/ptm_single/{TAG}/samples.jsonl', '--evidence-json', EV_JSON,\n"
            "            '--include-retrieved-atoms', '--out-jsonl', f'runs/ptm_single/{TAG}/probes_expanded_support.jsonl',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--max-open-atoms', '20', '--suffix-batch-size', '24',\n"
            "        ])\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_evaluate.py', '--benchmark', 'ptm_single',\n"
            "            '--samples-jsonl', f'runs/ptm_single/{TAG}/samples.jsonl',\n"
            "            '--probes-jsonl', f'runs/ptm_single/{TAG}/probes_expanded_support.jsonl',\n"
            "            '--sevra-jsonl', f'runs/ptm_single/{TAG}/sevra_active.jsonl',\n"
            "            '--out-json', OUT_EXP, '--k-base', '10', '--max-steps', '4',\n"
            "        ])\n"
            "    persist_report(OUT_EXP, 'ptm_track3_expanded_a100.json')\n"
            "else:\n"
            "    print('[SKIP] PTM-Single Track III already saved in SAVE_DIR.')\n"
        ),
        make_code_cell(
            "# Cell 3: Track B — CMB-Multi Track II++ (Cross-Scale 14B Qwen2.5-14B + True Cross-Family GLM-4-9B-0414)\n"
            "M4B  = 'Qwen/Qwen3-4B-Instruct-2507'\n"
            "M14B = 'Qwen/Qwen2.5-14B-Instruct'\n"
            "MGLM = 'zai-org/GLM-4-9B-0414'\n"
            "BASE_CMB = 'runs/cmb_multi/colab_base_qwen3_4b/samples.jsonl'\n\n"
            "if not Path(BASE_CMB).exists():\n"
            "    run_cmd([\n"
            "        PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'sample', '--benchmark', 'cmb_multi',\n"
            "        '--model-path', M4B, '--run-tag', 'colab_base_qwen3_4b',\n"
            "        '--n-samples', '20', '--max-tokens', '64', '--n-calib', '400', '--n-dev', '300', '--n-test', '800',\n"
            "        '--backend', 'hf', '--greedy-batch-size', '64', '--sample-prompt-batch', '24', '--sample-k-chunk', '20',\n"
            "    ])\n\n"
            "for tag, vmodel, gbs, sbs, save_name in [\n"
            "    ('track2_qwen3_4b_to_qwen25_14b', M14B, '24', '16', 'cmb_track2_4b_to_14b_a100.json'),\n"
            "    ('track2_qwen3_4b_to_glm4_9b',    MGLM, '32', '24', 'cmb_track2_4b_to_glm4_9b_a100.json'),\n"
            "]:\n"
            "    if (SAVE_DIR / save_name).exists():\n"
            "        print(f'[SKIP] {save_name} already exists.'); continue\n"
            "    out_json = f'runs/cmb_multi/{tag}/sealed_eval_report.json'\n"
            "    if not Path(f'runs/cmb_multi/{tag}/strong_full.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'strong_full', '--benchmark', 'cmb_multi',\n"
            "            '--model-path', vmodel, '--run-tag', tag, '--max-tokens', '64',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--backend', 'hf', '--greedy-batch-size', gbs,\n"
            "        ])\n"
            "    if not Path(f'runs/cmb_multi/{tag}/sevra_active.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'active_sevra', '--benchmark', 'cmb_multi',\n"
            "            '--model-path', vmodel, '--run-tag', tag, '--base-samples-jsonl', BASE_CMB,\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--backend', 'hf', '--greedy-batch-size', '16',\n"
            "        ])\n"
            "    if not Path(f'runs/cmb_multi/{tag}/probes.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_probe.py', '--benchmark', 'cmb_multi', '--verifier-model-path', vmodel,\n"
            "            '--base-samples-jsonl', BASE_CMB, '--out-jsonl', f'runs/cmb_multi/{tag}/probes.jsonl',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--suffix-batch-size', sbs,\n"
            "        ])\n"
            "    run_cmd([\n"
            "        PY, 'scripts/gpu5_evaluate.py', '--benchmark', 'cmb_multi',\n"
            "        '--samples-jsonl', BASE_CMB, '--probes-jsonl', f'runs/cmb_multi/{tag}/probes.jsonl',\n"
            "        '--sevra-jsonl', f'runs/cmb_multi/{tag}/sevra_active.jsonl',\n"
            "        '--strong-jsonl', f'runs/cmb_multi/{tag}/strong_full.jsonl',\n"
            "        '--out-json', out_json, '--k-base', '10', '--max-steps', '3',\n"
            "    ])\n"
            "    persist_report(out_json, save_name)\n"
        ),
        make_code_cell(
            "# Cell 4: Track C — MultiRC Track II++ (Cross-Scale 14B Qwen2.5-14B + True Cross-Family 14B microsoft/phi-4)\n"
            "M4B  = 'Qwen/Qwen3-4B-Instruct-2507'\n"
            "M14B = 'Qwen/Qwen2.5-14B-Instruct'\n"
            "MPHI = 'microsoft/phi-4'\n"
            "BASE_MRC = 'runs/multirc/colab_base_qwen3_4b/samples.jsonl'\n\n"
            "if not Path(BASE_MRC).exists():\n"
            "    run_cmd([\n"
            "        PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'sample', '--benchmark', 'multirc',\n"
            "        '--model-path', M4B, '--run-tag', 'colab_base_qwen3_4b',\n"
            "        '--n-samples', '20', '--max-tokens', '64', '--n-calib', '400', '--n-dev', '300', '--n-test', '800',\n"
            "        '--backend', 'hf', '--greedy-batch-size', '48', '--sample-prompt-batch', '16', '--sample-k-chunk', '20',\n"
            "    ])\n\n"
            "for tag, vmodel, save_name in [\n"
            "    ('track2_qwen3_4b_to_qwen25_14b', M14B, 'multirc_track2_4b_to_14b_a100.json'),\n"
            "    ('track2_qwen3_4b_to_phi4_14b',   MPHI, 'multirc_track2_4b_to_phi4_14b_a100.json'),\n"
            "]:\n"
            "    if (SAVE_DIR / save_name).exists():\n"
            "        print(f'[SKIP] {save_name} already exists.'); continue\n"
            "    out_json = f'runs/multirc/{tag}/sealed_eval_report.json'\n"
            "    if not Path(f'runs/multirc/{tag}/strong_full.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'strong_full', '--benchmark', 'multirc',\n"
            "            '--model-path', vmodel, '--run-tag', tag, '--max-tokens', '64',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--backend', 'hf', '--greedy-batch-size', '16',\n"
            "        ])\n"
            "    if not Path(f'runs/multirc/{tag}/sevra_active.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'active_sevra', '--benchmark', 'multirc',\n"
            "            '--model-path', vmodel, '--run-tag', tag, '--base-samples-jsonl', BASE_MRC,\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--backend', 'hf', '--greedy-batch-size', '12',\n"
            "        ])\n"
            "    if not Path(f'runs/multirc/{tag}/probes.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_probe.py', '--benchmark', 'multirc', '--verifier-model-path', vmodel,\n"
            "            '--base-samples-jsonl', BASE_MRC, '--out-jsonl', f'runs/multirc/{tag}/probes.jsonl',\n"
            "            '--n-calib', '400', '--n-dev', '300', '--n-test', '800', '--suffix-batch-size', '8',\n"
            "        ])\n"
            "    run_cmd([\n"
            "        PY, 'scripts/gpu5_evaluate.py', '--benchmark', 'multirc',\n"
            "        '--samples-jsonl', BASE_MRC, '--probes-jsonl', f'runs/multirc/{tag}/probes.jsonl',\n"
            "        '--sevra-jsonl', f'runs/multirc/{tag}/sevra_active.jsonl',\n"
            "        '--strong-jsonl', f'runs/multirc/{tag}/strong_full.jsonl',\n"
            "        '--out-json', out_json, '--k-base', '10', '--max-steps', '3',\n"
            "    ])\n"
            "    persist_report(out_json, save_name)\n"
        ),
        make_code_cell(
            "# Cell 5: Track D — PTM-Multi Multi-Reference Stress Test (100/100/800, Qwen3-4B -> Qwen2.5-14B-Instruct)\n"
            "TAG_PM = 'track2_qwen3_4b_to_qwen25_14b'\n"
            "BASE_PM = f'runs/ptm_multi/{TAG_PM}/samples.jsonl'\n"
            "OUT_PM = f'runs/ptm_multi/{TAG_PM}/sealed_eval_report.json'\n\n"
            "if not (SAVE_DIR / 'ptm_multi_4b_to_14b_a100.json').exists():\n"
            "    if not Path(BASE_PM).exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'sample', '--benchmark', 'ptm_multi',\n"
            "            '--model-path', 'Qwen/Qwen3-4B-Instruct-2507', '--run-tag', TAG_PM,\n"
            "            '--n-samples', '20', '--max-tokens', '96', '--n-calib', '100', '--n-dev', '100', '--n-test', '800',\n"
            "            '--backend', 'hf', '--greedy-batch-size', '64', '--sample-prompt-batch', '20', '--sample-k-chunk', '20',\n"
            "        ])\n"
            "    if not Path(f'runs/ptm_multi/{TAG_PM}/sevra_active.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_sample_and_active.py', '--mode', 'active_sevra', '--benchmark', 'ptm_multi',\n"
            "            '--model-path', 'Qwen/Qwen2.5-14B-Instruct', '--run-tag', TAG_PM, '--base-samples-jsonl', BASE_PM,\n"
            "            '--n-calib', '100', '--n-dev', '100', '--n-test', '800', '--backend', 'hf', '--greedy-batch-size', '16',\n"
            "        ])\n"
            "    if not Path(f'runs/ptm_multi/{TAG_PM}/probes.jsonl').exists():\n"
            "        run_cmd([\n"
            "            PY, 'scripts/gpu5_probe.py', '--benchmark', 'ptm_multi', '--verifier-model-path', 'Qwen/Qwen2.5-14B-Instruct',\n"
            "            '--base-samples-jsonl', BASE_PM, '--out-jsonl', f'runs/ptm_multi/{TAG_PM}/probes.jsonl',\n"
            "            '--n-calib', '100', '--n-dev', '100', '--n-test', '800', '--max-open-atoms', '20', '--suffix-batch-size', '16',\n"
            "        ])\n"
            "    run_cmd([\n"
            "        PY, 'scripts/gpu5_evaluate.py', '--benchmark', 'ptm_multi',\n"
            "        '--samples-jsonl', BASE_PM, '--probes-jsonl', f'runs/ptm_multi/{TAG_PM}/probes.jsonl',\n"
            "        '--sevra-jsonl', f'runs/ptm_multi/{TAG_PM}/sevra_active.jsonl',\n"
            "        '--out-json', OUT_PM, '--k-base', '10', '--max-steps', '4',\n"
            "    ])\n"
            "    persist_report(OUT_PM, 'ptm_multi_4b_to_14b_a100.json')\n"
            "else:\n"
            "    print('[SKIP] PTM-Multi already saved in SAVE_DIR.')\n"
        ),
        make_code_cell(
            "# Cell 6: Print Consolidated Summary Table + Zip & Download all sealed JSON results\n"
            "import json, zipfile\n"
            "from pathlib import Path\n\n"
            "jsons = sorted(SAVE_DIR.glob('*_a100.json'))\n"
            "print(f'=== COMPLETED A100 SEALED REPORTS ({len(jsons)}) ===\\n')\n"
            "print(f'{\"Report\":40s} | {\"CalBase\":>7s} | {\"SEVRA\":>7s} | {\"FullStr\":>7s} | {\"VOI-Bal\":>7s} | {\"VOI-Hi\":>7s} | {\"dBase\":>6s} | {\"W/R\":>7s} | {\"p-val\":>6s}')\n"
            "print('-' * 112)\n"
            "for jf in jsons:\n"
            "    d = json.loads(jf.read_text(encoding='utf-8'))\n"
            "    r = d['sealed_test_results']\n"
            "    fs = f\"{r['Full-Strong-Solver']['score']*100:6.2f}%\" if 'Full-Strong-Solver' in r else '    —  '\n"
            "    hi = r['StructVOI-HighAcc']\n"
            "    print(\n"
            "        f\"{jf.stem:40s} | {r['Calibrated-Base']['score']*100:6.2f}% | \"\n"
            "        f\"{r['SEVRA-Always']['score']*100:6.2f}% | {fs} | \"\n"
            "        f\"{r['StructVOI-Balanced']['score']*100:6.2f}% | {hi['score']*100:6.2f}% | \"\n"
            "        f\"{hi['delta_vs_cal_base']*100:+5.2f} | {hi['w_to_r']:3d}/{hi['r_to_w']:<3d} | {hi['p_raw']:.4f}\"\n"
            "    )\n\n"
            "zip_path = Path('/content/structvoi_a100_all_results.zip')\n"
            "with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:\n"
            "    for jf in jsons:\n"
            "        zf.write(jf, arcname=jf.name)\n"
            "print(f'\\n[ZIP READY] {zip_path} ({zip_path.stat().st_size:,} bytes) | Also saved in {SAVE_DIR}')\n"
            "try:\n"
            "    from google.colab import files\n"
            "    files.download(str(zip_path))\n"
            "except Exception as e:\n"
            "    print('Download manually from Drive or /content:', e)\n"
        ),
    ]

    nb = {
        "nbformat": 4,
        "nbformat_minor": 5,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.13"},
            "accelerator": "GPU",
            "colab": {"gpuType": "A100", "provenance": []},
        },
        "cells": cells,
    }
    out_nb = root / "dist" / "StructVOI_Colab_A100_Remaining.ipynb"
    out_nb.parent.mkdir(parents=True, exist_ok=True)
    out_nb.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Built validated 1-click Colab A100 notebook: {out_nb} ({out_nb.stat().st_size:,} bytes, sha={sha[:16]}...)")


if __name__ == "__main__":
    main()
