"""
ColQwen2 页面 embedding 预计算与 MaxSim 检索。

- 预计算: 对每个文档所有页面生成 patch embeddings，缓存到 <cache_dir>/<doc_id>.pt
  缓存格式: {page_idx: Tensor[n_patches, dim]}  (bfloat16, CPU)
  与 query-enhance / coarse2fine.py 使用的缓存格式保持一致，可直接复用。

- 查询: 给定 query，对候选页面计算 MaxSim 分数，返回 top-k
"""

from __future__ import annotations
from pathlib import Path

import torch
from PIL import Image

_model = None
_processor = None

MODEL_ID = "vidore/colqwen2-v1.0"
BATCH_SIZE = 4


def _load_model(device: str = "cuda"):
    global _model, _processor
    if _model is not None:
        return _model, _processor

    from colpali_engine.models import ColQwen2, ColQwen2Processor

    print(f"Loading ColQwen2 from {MODEL_ID} ...")
    _processor = ColQwen2Processor.from_pretrained(MODEL_ID)
    _model = ColQwen2.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map=device,
    ).eval()
    return _model, _processor


def unload_model():
    global _model, _processor
    if _model is not None:
        del _model, _processor
        _model = _processor = None
        torch.cuda.empty_cache()


# ── 预计算 embedding ─────────────────────────────────────────────────────────

def precompute_doc_embeddings(
    doc_id: str,
    images: list[Image.Image],
    cache_dir: str | Path,
    device: str = "cuda",
    force: bool = False,
) -> dict[int, torch.Tensor]:
    """对单个文档的所有页面计算 patch embeddings 并缓存。假定 images[i] 对应 page_idx=i。"""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{doc_id}.pt"

    if cache_file.exists() and not force:
        return torch.load(cache_file, map_location="cpu", weights_only=True)

    model, processor = _load_model(device)
    embeddings: dict[int, torch.Tensor] = {}

    for start in range(0, len(images), BATCH_SIZE):
        batch_imgs = images[start : start + BATCH_SIZE]
        batch_input = processor.process_images(batch_imgs).to(device)

        with torch.no_grad():
            batch_emb = model(**batch_input)  # [B, n_patches, dim]

        for i, emb in enumerate(batch_emb):
            embeddings[start + i] = emb.cpu().to(torch.bfloat16)

        del batch_input, batch_emb
        torch.cuda.empty_cache()

    torch.save(embeddings, cache_file)
    return embeddings


def load_doc_embeddings(doc_id: str, cache_dir: str | Path) -> dict[int, torch.Tensor] | None:
    cache_file = Path(cache_dir) / f"{doc_id}.pt"
    if not cache_file.exists():
        return None
    return torch.load(cache_file, map_location="cpu", weights_only=True)


# ── Query embedding ──────────────────────────────────────────────────────────

def encode_query(query_text: str, device: str = "cuda") -> torch.Tensor:
    model, processor = _load_model(device)
    batch_input = processor.process_queries([query_text]).to(device)
    with torch.no_grad():
        emb = model(**batch_input)[0]  # [n_tokens, dim]
    return emb.cpu().to(torch.bfloat16)


# ── MaxSim 检索 ──────────────────────────────────────────────────────────────

def maxsim_score(query_emb: torch.Tensor, page_emb: torch.Tensor) -> float:
    """ColQwen2 style MaxSim: sum of row-wise max similarities."""
    q = query_emb.float()
    p = page_emb.float()
    sim = q @ p.T
    return sim.max(dim=1).values.sum().item()


def retrieve_top_k(
    query_emb: torch.Tensor,
    page_embeddings: dict[int, torch.Tensor],
    k: int = 10,
) -> list[int]:
    """在给定的 page_embeddings 中检索 top-k 页面，返回按分数降序的 page_idx 列表。"""
    scores = {
        page_idx: maxsim_score(query_emb, emb)
        for page_idx, emb in page_embeddings.items()
    }
    return sorted(scores, key=scores.__getitem__, reverse=True)[:k]
