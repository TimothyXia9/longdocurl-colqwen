# longdocurl-colqwen

用 ColQwen2 (`vidore/colqwen2-v1.0`) 对 LongDocURL 做 flat top-10 页面检索，
输出格式对齐 MMLongBench 的 `flat10_pages.json`（见 [gen_flat_manifest.py](../gen_flat_manifest.py) / [coarse2fine.py](../coarse2fine.py)），
同时缓存每个文档的 ColQwen2 page embedding。

不做 coarse-to-fine 分组粗筛，直接对文档全部页面做 MaxSim 精排取 top-k。

## 数据准备

需要两样东西，AutoDL 上放到 `data/` 下：

1. QA 标注: `data/longdocurl_test.json`（或 `longdocurl_train.json`），每条形如:
   ```json
   {"question_id": "...", "doc_no": "4016916", "total_pages": 90,
    "question": "...", "answer": "...", "answer_format": "List",
    "task_tag": "Understanding", "question_type": "extract",
    "evidence_pages": [21]}
   ```
   `evidence_pages` 是 1-indexed，脚本内部会转成 0-indexed。

2. 页面图片: `data/page_images/<doc_no>/page_{0-indexed}.jpg`，每个文档的页数与
   `total_pages` 一致（例如 90 页文档对应 `page_0.jpg` ... `page_89.jpg`）。

   本地已有的 `longdocurl_data.tar.gz` / `qwen-vl-planner/data/page_images` 就是这个结构，
   直接打包上传解压到 `data/page_images` 即可，覆盖 test/train 用到的全部 396 个文档。

## 运行

```bash
pip install -r requirements.txt

# 1. 预计算全部涉及文档的 ColQwen2 page embedding（断点续跑，已缓存的会跳过）
python 01_precompute_embeddings.py \
    --qa-json ./data/longdocurl_test.json \
    --images-dir ./data/page_images \
    --cache-dir ./cache/embeddings

# 2. 对每条问题做 flat top-10 MaxSim 检索
python 02_retrieve_top10.py \
    --qa-json ./data/longdocurl_test.json \
    --cache-dir ./cache/embeddings \
    --top-k 10 \
    --output ./results/longdocurl_flat10_pages.json
```

`--n-docs N`（第一步）可以先跑几个文档做 smoke test；确认无误后设为 0（默认）跑全量。

## 输出

- `cache/embeddings/<doc_no>.pt` — 每个文档的 page embedding，
  格式 `dict[page_idx(int) -> Tensor(n_patches, dim)]`（bfloat16, CPU），
  与 `coarse2fine.py` 的 `--emb_dir` 格式兼容，可直接复用做后续实验。
- `results/longdocurl_flat10_pages.json` — 与 `flat10_pages.json` 同构的检索结果:
  `idx / doc_id / question / answer / answer_format / answerable / doc_type /
  evidence_pages_0idx / sub_queries / aggregation / final_pages_0idx / n_final`。
  （`doc_type` 用 LongDocURL 的 `task_tag` 填充，另外多附带一个 `question_type` 字段）

跑完第二步会打印 Recall@10 / Full-hit 统计。
