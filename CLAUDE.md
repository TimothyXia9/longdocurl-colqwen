# longdocurl-colqwen

## 目的

在 LongDocURL 数据集上用 ColQwen2 (`vidore/colqwen2-v1.0`) 做页面级检索，产出与
上级目录 [../flat10_pages.json](../flat10_pages.json)（MMLongBench 上 ColQwen2 flat top-10
检索结果）同构的结果文件，并把过程中算出的 ColQwen2 page embedding 缓存下来供后续实验复用。

对照的姊妹脚本是上级目录的 [../coarse2fine.py](../coarse2fine.py) 和
[../gen_flat_manifest.py](../gen_flat_manifest.py) —— 那两个是 MMLongBench 上
"分组粗筛 + 组内精排" 的两阶段实验（coarse-to-fine）。本仓库**只做其中的 flat 检索部分**
（`coarse2fine.py` 里的 `flat_retrieve`），不实现分组/粗筛逻辑。

## 整体流程

```
longdocurl_test.json (QA 标注)          page_images/<doc_no>/page_N.jpg (页面图)
            \                                        /
             \                                      /
        01_precompute_embeddings.py  ──▶  cache/embeddings/<doc_no>.pt
                                                      │
        02_retrieve_top10.py  (逐问题 MaxSim top-10)  ┘
                                                      │
                                                      ▼
                            results/longdocurl_flat10_pages.json
```

- **01_precompute_embeddings.py**：对 QA 标注里出现的每个 `doc_no`，读取该文档全部页面图，
  过 ColQwen2 得到 patch-level embedding，缓存成 `{page_idx: Tensor[n_patches, dim]}`
  (bfloat16, CPU) 存到 `cache/embeddings/<doc_no>.pt`。已存在的文档自动跳过（断点续跑）。
- **02_retrieve_top10.py**：对每条问题编码 query，在该问题所属文档的全部页面 embedding 上
  做 ColBERT-style MaxSim 打分，取 top-10 页（不分组、不做粗筛），按页码排序写入
  `final_pages_0idx`，同时保留 `evidence_pages_0idx` 供算 Recall@10 / Full-hit。

## 数据假设（重要，出问题先查这里）

- QA JSON 字段：`doc_no`（文档 id）、`question`、`answer`、`answer_format`、`task_tag`、
  `question_type`、`evidence_pages`（**1-indexed**，代码里统一转成 0-indexed）、
  `total_pages`。示例见 `../qwen-vl-planner/data/longdocurl_test.json` /
  `longdocurl_train.json`（62 docs/271 问 与 257 docs/1044 问，均是官方 396 篇文档的子集）。
- 页面图片：`<images_dir>/<doc_no>/page_{0-indexed}.jpg`，页数须与 `total_pages` 一致
  （已核实 `../qwen-vl-planner/data/page_images` 下 396 个文档满足这一条件，可直接复用）。
- `answerable` 字段：LongDocURL 本身没有"不可回答"的对抗性问题（这是 MMLongBench 特有的），
  所以输出里统一写 `true`，纯粹是为了保持 schema 一致。
- `doc_type` 字段：LongDocURL 没有对应概念，用 `task_tag`（Understanding/Reasoning）顶替，
  另外多输出一个 `question_type` 字段（extract 等）方便按题型切子集。

## 输出 schema（对齐 flat10_pages.json）

```json
{
  "idx": 0,
  "doc_id": "4016916",
  "question": "...",
  "answer": "...",
  "answer_format": "List",
  "answerable": true,
  "doc_type": "Understanding",
  "question_type": "extract",
  "evidence_pages_0idx": [20],
  "sub_queries": ["..."],
  "aggregation": "lookup",
  "final_pages_0idx": [3, 7, 12, ...],
  "n_final": 10
}
```

## 约定

- 这是一个独立仓库（自己的 `git init`），预期在 AutoDL 等带 GPU 的环境里跑，本地 Windows
  机器没有装 `colpali-engine`/GPU，不要在这台机器上尝试真正执行两个脚本。
- `data/`、`cache/`、`results/` 都在 `.gitignore` 里（体积大 + 是运行产物），不要把这些目录
  的内容加入 git。
- embedding 缓存格式与 `../coarse2fine.py --emb_dir` 完全兼容，如果后续想在 LongDocURL 上
  也跑 coarse-to-fine 实验，可以直接把 `cache/embeddings` 指过去复用，不用重新算。
