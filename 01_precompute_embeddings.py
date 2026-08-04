"""
预计算 LongDocURL 文档页面的 ColQwen2 embedding。

用法（AutoDL）:
    python 01_precompute_embeddings.py \
        --qa-json ./data/longdocurl_test.json \
        --images-dir ./data/page_images \
        --cache-dir ./cache/embeddings

--n-docs 0 (默认) 处理 QA 涉及的全部文档；调试时可设成 2 做 smoke test。
断点续跑: 已缓存 <cache_dir>/<doc_id>.pt 的文档会自动跳过。
"""

import argparse
import sys
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))
from src.dataset import load_qa_samples, iter_doc_pages
from src.embed import precompute_doc_embeddings, unload_model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--qa-json", type=str, required=True)
    parser.add_argument("--images-dir", type=str, required=True)
    parser.add_argument("--cache-dir", type=str, default="./cache/embeddings")
    parser.add_argument("--n-docs", type=int, default=0, help="仅处理前 N 个文档，0=全部")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    samples = load_qa_samples(args.qa_json)
    doc_ids = sorted(set(s.doc_id for s in samples))
    print(f"QA: {len(samples)} 条，涉及 {len(doc_ids)} 个文档")

    cache_dir = Path(args.cache_dir)
    pending = [d for d in doc_ids if not (cache_dir / f"{d}.pt").exists()]
    print(f"已缓存: {len(doc_ids) - len(pending)} / {len(doc_ids)}")

    if args.n_docs > 0:
        pending = pending[: args.n_docs]
        print(f"限制处理: {len(pending)} 个文档")

    if not pending:
        print("无待处理文档，Done.")
        return

    n_skipped = 0
    for doc_id in tqdm(pending, desc="Documents"):
        pages = list(iter_doc_pages(args.images_dir, doc_id))
        if not pages:
            print(f"  跳过 {doc_id}: 未找到页面图片 ({args.images_dir}/{doc_id}/page_*.jpg)")
            n_skipped += 1
            continue
        images = [img for _, img in pages]
        precompute_doc_embeddings(
            doc_id=doc_id,
            images=images,
            cache_dir=cache_dir,
            device=args.device,
        )

    unload_model()
    print(f"\n完成。{len(pending) - n_skipped} 个文档 embedding 已保存到 {cache_dir}")
    if n_skipped:
        print(f"跳过 {n_skipped} 个文档（缺少页面图片）")


if __name__ == "__main__":
    main()
