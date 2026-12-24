"""10-second GPU 5 smoke test: verifies Batched KV-Cache == Unbatched Reference & measures speedup."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from structvoi.llm.engine import PrefixCachedAtomicVerifier


def main() -> None:
    print("CUDA_VISIBLE_DEVICES =", os.environ.get("CUDA_VISIBLE_DEVICES"), flush=True)
    assert torch.cuda.is_available()
    print("Device:", torch.cuda.get_device_name(0), "Free/Total GB:", [round(x / 1e9, 2) for x in torch.cuda.mem_get_info(0)], flush=True)

    mpath = "/mnt/local2/wxy/models/Qwen3-4B-Instruct-2507"
    tok = AutoTokenizer.from_pretrained(mpath)
    model = AutoModelForCausalLM.from_pretrained(mpath, torch_dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    v = PrefixCachedAtomicVerifier(model, tok, device="cuda")

    q = "患者恶寒发热，头项强痛，无汗而喘，脉浮紧。下列药物常用于主方的有？"
    atoms = ["麻黄", "桂枝", "杏仁", "甘草", "石膏"]

    t0 = time.perf_counter()
    outs_batch = v.probe_atoms_with_shared_prefix("closed_zh", q, atoms, suffix_batch_size=16)
    ms_batch = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    outs_seq = v.probe_atoms_with_shared_prefix("closed_zh", q, atoms, suffix_batch_size=1)
    ms_seq = (time.perf_counter() - t1) * 1000.0

    max_diff = 0.0
    for ob, osq in zip(outs_batch, outs_seq):
        diff = abs(ob.z_score - osq.z_score)
        max_diff = max(max_diff, diff)
        print(
            f"  {ob.atom}: batch={ob.z_score:+.3f} seq={osq.z_score:+.3f} diff={diff:.4f} "
            f"| pf={ob.prefill_tokens}t ({ob.prefill_ms:.1f}ms) | sf={ob.suffix_tokens}t ({ob.suffix_ms:.1f}ms)",
            flush=True,
        )
    print(f"[SPEEDUP] batched={ms_batch:.1f}ms vs seq={ms_seq:.1f}ms ({ms_seq/ms_batch:.2f}x faster) | max_diff={max_diff:.5f}", flush=True)
    assert max_diff < 0.15, f"Batched KV-Cache mismatch! max_diff={max_diff}"
    print("[SMOKE OK]", flush=True)


if __name__ == "__main__":
    main()
