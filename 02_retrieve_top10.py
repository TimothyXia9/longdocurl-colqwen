"""
用 ColQwen2 对 LongDocURL 每条问题做 flat top-10 页面检索（ColBERT-style MaxSim），
输出格式对齐 MMLongBench 的 flat10_pages.json（见 gen_flat_manifest.py / coarse2fine.py）。

用法（AutoDL，需先跑完 01_precompute_embeddings.py）:
    python 02_retrieve_top10.py \
        --qa-json ./data/longdocurl_test.json \
        --cache-dir ./cache/embeddings \
        --top-k 10 \
        --output ./results/longdocurl_flat10_pages.json
"""

import argparse
import json
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from src.dataset import load_qa_samples
from src.embed import load_doc_embeddings, encode_query, retrieve_top_k, unload_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-json", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="./cache/embeddings")
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--output", type=str, default="./results/longdocurl_flat10_pages.json")
    args = parser.parse_args()

    samples = load_qa_samples(args.qa_json)
    cache_dir = Path(args.cache_dir)
    print(f"QA: {len(samples)} 条")

    manifest = []
    n_missing_emb = 0
    for s in tqdm(samples, desc="Questions"):
        embs = load_doc_embeddings(s.doc_id, cache_dir)
        if embs is None:
            n_missing_emb += 1
            final_pages = []
        else:
            q_emb = encode_query(s.question, device=args.device)
            final_pages = sorted(retrieve_top_k(q_emb, embs, k=args.top_k))

        manifest.append(
            {
                "idx": s.idx,
                "doc_id": s.doc_id,
                "question": s.question,
                "answer": s.answer,
                "answer_format": s.answer_format,
                "answerable": True,
                "doc_type": s.task_tag,
                "question_type": s.question_type,
                "evidence_pages_0idx": s.evidence_pages_0idx,
                "sub_queries": [s.question],
                "aggregation": "lookup",
                "final_pages_0idx": final_pages,
                "n_final": len(final_pages),
            }
        )

    unload_model()

    if n_missing_emb:
        print(f"警告: {n_missing_emb} 条问题缺少文档 embedding（跳过检索，final_pages_0idx=[]）。"
              f" 请先跑 01_precompute_embeddings.py")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    # Recall@k / Full-hit 统计
    scored = [m for m in manifest if m["evidence_pages_0idx"]]
    if scored:
        recalls, fulls = [], []
        for m in scored:
            ev = set(m["evidence_pages_0idx"])
            fp = set(m["final_pages_0idx"])
            recalls.append(len(ev & fp) / len(ev))
            fulls.append(1 if ev <= fp else 0)
        print(
            f"Recall@{args.top_k}: {sum(recalls)/len(recalls):.3f}  "
            f"Full-hit: {sum(fulls)/len(fulls):.3f}  (n={len(scored)})"
        )

    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
