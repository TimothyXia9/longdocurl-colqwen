"""
LongDocURL 数据加载与页面图片读取。

QA 标注 JSON 格式（longdocurl_test.json / longdocurl_train.json）:
    [{"question_id", "doc_no", "total_pages", "question", "answer",
      "answer_format", "task_tag", "question_type", "evidence_pages", ...}, ...]
evidence_pages 是 1-indexed 页码，本模块转换为 0-indexed。

页面图片目录结构: <images_dir>/<doc_no>/page_{0-indexed}.jpg
"""

from __future__ import annotations
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

from PIL import Image


@dataclass
class QASample:
    idx: int
    question_id: str
    doc_id: str
    question: str
    answer: object
    answer_format: str
    task_tag: str
    question_type: str
    evidence_pages_0idx: list[int]
    total_pages: int


def load_qa_samples(json_path: str | Path) -> list[QASample]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    samples = []
    for i, row in enumerate(data):
        evidence_0idx = [p - 1 for p in row.get("evidence_pages", [])]
        samples.append(
            QASample(
                idx=i,
                question_id=row["question_id"],
                doc_id=row["doc_no"],
                question=row["question"],
                answer=row["answer"],
                answer_format=row.get("answer_format", ""),
                task_tag=row.get("task_tag", ""),
                question_type=row.get("question_type", ""),
                evidence_pages_0idx=evidence_0idx,
                total_pages=row.get("total_pages", 0),
            )
        )
    return samples


def doc_page_dir(images_dir: str | Path, doc_id: str) -> Path:
    return Path(images_dir) / doc_id


def iter_doc_pages(images_dir: str | Path, doc_id: str) -> Iterator[tuple[int, Image.Image]]:
    """按 page_idx (0-indexed) 升序迭代一个文档的所有页面图片。"""
    d = doc_page_dir(images_dir, doc_id)
    if not d.exists():
        return
    pages = []
    for f in d.glob("page_*.jpg"):
        try:
            idx = int(f.stem.split("_")[1])
        except (IndexError, ValueError):
            continue
        pages.append(idx)
    for idx in sorted(pages):
        yield idx, Image.open(d / f"page_{idx}.jpg").convert("RGB")
