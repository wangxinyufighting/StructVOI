"""Run true KV-Cache prefix-sharing Bidirectional Polarity Atomic Probing on GPU 5 (HF BF16)."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from structvoi.llm.engine import PrefixCachedAtomicVerifier


TASK_TYPE_MAP = {
    "cmb_multi": "closed_zh",
    "multirc": "closed_en",
    "ptm_single": "open_zh",
    "ptm_multi": "open_zh",
    "qampari": "open_en",
}


def load_split_records(
    benchmark: str, n_calib: int, n_dev: int, n_test: int, test_offset: int = 0
) -> list[dict[str, Any]]:
    pdir = ROOT / "data" / "processed" / benchmark
    limits = [
        ("calib_train", pdir / "calib_train.jsonl", 0, n_calib),
        ("dev", pdir / "dev.jsonl", 0, n_dev),
        ("sealed_test", pdir / "sealed_test_inputs.jsonl", test_offset, n_test),
    ]
    all_recs: list[dict[str, Any]] = []
    for sp, path, off, lim in limits:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if off > 0:
            rows = rows[off:]
        if lim > 0:
            rows = rows[:lim]
        for r in rows:
            r = dict(r)
            r["_split"] = sp
            all_recs.append(r)
    return all_recs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["cmb_multi", "multirc", "ptm_single", "ptm_multi", "qampari"], required=True)
    parser.add_argument("--verifier-model-path", required=True)
    parser.add_argument("--base-samples-jsonl", type=Path, required=True)
    parser.add_argument("--out-jsonl", type=Path, required=True)
    parser.add_argument("--n-calib", type=int, default=400)
    parser.add_argument("--n-dev", type=int, default=300)
    parser.add_argument("--n-test", type=int, default=800)
    parser.add_argument("--test-offset", type=int, default=0)
    parser.add_argument("--max-open-atoms", type=int, default=25)
    parser.add_argument("--suffix-batch-size", type=int, default=16)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-chat-template", action="store_true")
    parser.add_argument("--evidence-json", type=Path, default=None)
    parser.add_argument("--include-retrieved-atoms", action="store_true")
    args = parser.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    recs = load_split_records(args.benchmark, args.n_calib, args.n_dev, args.n_test, test_offset=args.test_offset)
    sample_map = {
        row["id"]: row
        for row in (
            json.loads(line)
            for line in args.base_samples_jsonl.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    }

    ev_data: dict[str, dict[str, Any]] = {}
    if args.evidence_json and args.evidence_json.exists():
        ev_data = json.loads(args.evidence_json.read_text(encoding="utf-8"))

    print(
        f"[PROBE] bench={args.benchmark} verifier={args.verifier_model_path} N={len(recs)} "
        f"evidence={bool(ev_data)} expand={args.include_retrieved_atoms}",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(args.verifier_model_path, trust_remote_code=args.trust_remote_code)
    try:
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.verifier_model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=args.trust_remote_code,
            )
            .cuda()
            .eval()
        )
    except TypeError:
        model = (
            AutoModelForCausalLM.from_pretrained(
                args.verifier_model_path,
                torch_dtype=torch.bfloat16,
                attn_implementation="sdpa",
                trust_remote_code=args.trust_remote_code,
            )
            .cuda()
            .eval()
        )
    verifier = PrefixCachedAtomicVerifier(model, tok, device="cuda")

    task_type = TASK_TYPE_MAP[args.benchmark]
    is_closed = args.benchmark in ("cmb_multi", "multirc")
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    with args.out_jsonl.open("w", encoding="utf-8") as f:
        for idx, rec in enumerate(recs):
            qid = rec["id"]
            ev_entry = ev_data.get(qid, {})
            ev_text = ev_entry.get("evidence_text") if ev_entry else None

            all_opts_txt: str | None = None
            a_labels: list[str] | None = None
            if is_closed:
                atom_keys = list(rec["option_keys"])
                atom_texts = [rec["options"][k] for k in atom_keys]
                all_opts_txt = "\n".join(f"{k}. {rec['options'][k]}" for k in atom_keys)
                a_labels = list(atom_keys)
            else:
                srow = sample_map.get(qid, {})
                cnt: Counter[str] = Counter()
                for tr in srow.get("trajectories", []):
                    for item in tr.get("parsed", []):
                        cnt[item] += 1
                for item in srow.get("greedy", {}).get("parsed", []):
                    cnt[item] += 0
                atom_keys = [a for a, _ in cnt.most_common(args.max_open_atoms)]
                if args.include_retrieved_atoms and ev_entry:
                    for rh in ev_entry.get("retrieved_herbs", []):
                        if rh not in cnt and len(atom_keys) < args.max_open_atoms + 8:
                            atom_keys.append(rh)
                atom_texts = list(atom_keys)

            probe_outs = verifier.probe_atoms_with_shared_prefix(
                task_type=task_type,
                question=rec["question"],
                atoms=atom_texts,
                evidence=ev_text,
                suffix_batch_size=args.suffix_batch_size,
                all_options_text=all_opts_txt,
                atom_labels=a_labels,
                use_chat_template=(not args.no_chat_template),
            )

            atom_records = []
            for akey, po in zip(atom_keys, probe_outs):
                atom_records.append(
                    {
                        "atom_key": akey,
                        "z_bidir": po.z_score,
                        "z_unidir": po.log_p_inc_yes - po.log_p_inc_no,
                        "lp_inc_yes": po.log_p_inc_yes,
                        "lp_inc_no": po.log_p_inc_no,
                        "lp_exc_yes": po.log_p_exc_yes,
                        "lp_exc_no": po.log_p_exc_no,
                        "prefill_tokens": po.prefill_tokens,
                        "suffix_tokens": po.suffix_tokens,
                        "decode_tokens": po.decode_tokens,
                        "prefill_ms": po.prefill_ms,
                        "suffix_ms": po.suffix_ms,
                    }
                )

            f.write(
                json.dumps(
                    {
                        "id": qid,
                        "split": rec["_split"],
                        "atoms": atom_records,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            if (idx + 1) % 200 == 0 or (idx + 1) == len(recs):
                elapsed = time.perf_counter() - t_start
                print(f"  probed {idx + 1}/{len(recs)} ({elapsed:.1f}s)", flush=True)

    del model
    torch.cuda.empty_cache()
    print(f"[OK] Wrote atomic probes -> {args.out_jsonl}", flush=True)


if __name__ == "__main__":
    main()
