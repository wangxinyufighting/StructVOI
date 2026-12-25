"""Track III clean-room matched-evidence retrieval using local bge-m3 on GPU 5.

Indexes ONLY `track3_clean_kb.jsonl` (already filtered for Jaccard < 0.50 against dev/test)
and exports identical top-k retrieved evidence E(x) for StructVOI and ALL baselines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode_texts_bge(model_path: str, texts: list[str], batch_size: int = 64) -> np.ndarray:
    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path)
    try:
        model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16).cuda().eval()
    except TypeError:
        model = AutoModel.from_pretrained(model_path, torch_dtype=torch.bfloat16).cuda().eval()

    embs = []
    with torch.inference_mode():
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            enc = tok(batch, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
            out = model(**enc)
            cls_vec = F.normalize(out.last_hidden_state[:, 0].float(), p=2, dim=-1)
            embs.append(cls_vec.cpu().numpy())
    del model
    torch.cuda.empty_cache()
    return np.vstack(embs) if embs else np.zeros((0, 1024), dtype=np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["cmb_multi", "ptm_single"], required=True)
    parser.add_argument("--bge-path", default="BAAI/bge-m3")
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--max-eval", type=int, default=0, help="0 = all records")
    args = parser.parse_args()

    pdir = ROOT / "data" / "processed" / args.benchmark
    kb_rows = load_jsonl(pdir / "track3_clean_kb.jsonl")
    splits = {
        "calib_train": load_jsonl(pdir / "calib_train.jsonl"),
        "dev": load_jsonl(pdir / "dev.jsonl"),
        "sealed_test": load_jsonl(pdir / "sealed_test_inputs.jsonl"),
    }
    if args.max_eval > 0:
        for k in splits:
            splits[k] = splits[k][: args.max_eval]

    all_queries = []
    for sp, rows in splits.items():
        for r in rows:
            all_queries.append((sp, r["id"], r["question"]))

    print(f"[RETRIEVE] {args.benchmark}: KB={len(kb_rows)}, Queries={len(all_queries)}", flush=True)
    kb_emb = encode_texts_bge(args.bge_path, [r["text"] for r in kb_rows])
    q_emb = encode_texts_bge(args.bge_path, [q[2] for q in all_queries])

    # Cosine similarity matrix in batches
    out_map: dict[str, dict[str, Any]] = {}
    bs = 256
    for i in range(0, len(all_queries), bs):
        sims = q_emb[i : i + bs] @ kb_emb.T
        top_idx = np.argpartition(-sims, kth=min(args.top_k, sims.shape[1] - 1), axis=1)[:, : args.top_k]
        for row_i, (_, qid, _) in enumerate(all_queries[i : i + bs]):
            idxs = top_idx[row_i]
            idxs = idxs[np.argsort(-sims[row_i, idxs])]
            ev_lines = []
            top_herbs: dict[str, float] = {}
            sims_list = []
            for rank, kb_i in enumerate(idxs, 1):
                entry = kb_rows[int(kb_i)]
                sim_val = float(sims[row_i, int(kb_i)])
                sims_list.append(round(sim_val, 4))
                if args.benchmark == "cmb_multi":
                    ev_lines.append(f"[例{rank}] 题干：{entry['text']} -> 正确答案：{entry['answer_text']}")
                else:
                    herbs_str = "、".join(entry["herbs"])
                    ev_lines.append(f"[参考方{rank}] 主治：{entry['text']} -> 常用药味：{herbs_str}")
                    for h in entry["herbs"]:
                        top_herbs[h] = top_herbs.get(h, 0.0) + max(0.0, sim_val)
            ranked_herbs = [h for h, _ in sorted(top_herbs.items(), key=lambda kv: -kv[1])[:12]]
            out_map[qid] = {
                "evidence_text": "\n".join(ev_lines),
                "top_sims": sims_list,
                "retrieved_herbs": ranked_herbs,
                "herb_sim_scores": {h: round(float(sc), 4) for h, sc in top_herbs.items()},
            }

    out_path = ROOT / "runs" / args.benchmark / "track3_matched_evidence.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out_map, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[OK] Saved matched evidence for {len(out_map)} queries -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
