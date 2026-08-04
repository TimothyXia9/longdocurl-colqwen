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
- 页面图片：`<images_dir>/<doc_no>/page_{0-indexed}.jpg`。**⚠️ 2026-08-04 更正**：早前
  这里写的"已核实 396 个文档页数与 total_pages 一致"是错的——实测 `../qwen-vl-planner/data/
  page_images` 下有 **195/396 个文档的渲染页面图不连续/不完整**（比如某文档 `total_pages=104`
  实际只渲染出了 54 张、页码分散在 0~103 之间，中间大段缺失），根源在上游 PDF→图片渲染管线，
  不是本仓库的问题，但**必须假设页面图片可能有空洞，不能假设 `0..total_pages-1` 全部存在**。
  详见下面"2026-08-04 bug 复盘"。
  **注意页码文件名不保证不带前导零**（比如 `page_003.jpg` vs `page_3.jpg`），
  `src/dataset.py` 的 `iter_doc_pages` 必须直接打开 glob 匹配到的文件本身，
  不能用解析出的整数页码重新拼文件名去 open —— 之前踩过这个坑（train 集图片碰巧不带
  前导零掩盖了问题，test 集图片带前导零直接炸 `FileNotFoundError`）。
- `longdocurl_test.json` / `longdocurl_train.json` 只是官方 396 篇文档的两个子集
  （62 docs/271 问、257 docs/1044 问，互不重叠，并集 319 篇）。**完整官方数据集**是
  `../qwen-vl-planner/data/LongDocURL.jsonl`（JSONL 格式，396 docs / 2325 问，字段是
  test/train json 的超集，多了 `detailed_evidences` / `evidence_sources` / `images` /
  `pdf_path` / `subTask` / `start_end_idx`，`load_qa_samples` 不受影响）。若要跑全量，
  需要先转成标准 JSON 数组（`json.load` 不认 JSONL）。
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

## 运行记录（2026-08-04，AutoDL RTX 5090，`autodl-5090` in ssh config）

- 全量 396 文档 / 2325 问已跑完（用的是上面提到的 `LongDocURL.jsonl` 转出的
  `longdocurl_full.json`，不是 test/train 子集）。
  **Recall@10: 0.631　Full-hit: 0.541**（n=2323，2 条问题没有 `evidence_pages` 标注被跳过）。
  结果文件、embedding 缓存已下载回本地 `results/` `cache/`。
- 环境坑（AutoDL 容器 base conda 环境自带 `torch 2.8.0+cu128` / `transformers 5.14.1`，
  没有 conda，只有系统 python，用 `python -m venv --system-site-packages venv` 复用
  torch 避免重新下载）：
  - **必须严格按 `requirements.txt` 锁 `transformers==5.0.0` + `peft==0.18.0`**，
    不能用系统自带的新版 transformers。用新版会导致 LoRA adapter（`vidore/colqwen2-v1.0`
    是 `vidore/colqwen2-base` 上的 LoRA）key 命名对不上而**静默加载失败**——
    `from_pretrained` 不报错，但 LOAD REPORT 里 LoRA 权重全是 MISSING/UNEXPECTED，
    等于跑的是没微调过的 base 模型，输出会全错但不会报错，一定要检查这个 report 是否
    干净（0 MISSING / 0 UNEXPECTED）再跑全量。
  - 容器内 `huggingface.co` 不可达，需要 `export HF_ENDPOINT=https://hf-mirror.com`。
  - 全程在 `tmux` session（`longdocurl`）里跑，避免 SSH 断线杀掉任务。

## 2026-08-04 bug 复盘：page_idx 编码错位（影响 195/396 文档、953/2325 问）

**现象**：把 `results/longdocurl_flat10_full.json`（旧版，含 bug）传到另一台装了
MMLongBench 风格评测代码（`mmlongbench-qwen3` 仓库，`run_lvlm.py`）的 AutoDL H800 上跑
Qwen3-VL-8B 评测时，按 `final_pages_0idx` 去实际页面图目录取图，发现 25%+ 的问题对应的
页码文件根本不存在（`FileNotFoundError`）。

**根因**：`01_precompute_embeddings.py` 里 `iter_doc_pages()` 会正确地从文件名解析出
每张图的真实 0-indexed 页码（比如 `page_4.jpg` → 4），但旧代码接着写了
`images = [img for _, img in pages]`——**把真实页码丢掉了**，只留图片列表本身；
`src/embed.py::precompute_doc_embeddings` 又假设"`images[i]` 对应 `page_idx=i`"
（列表下标当页码）。只要一个文档的渲染页面图不是从 0 开始连续的（上面提到的 195 个
文档），embedding 缓存里的 key 就变成了"按 glob 到的顺序重新编的 0..n-1"，和真实页码
对不上，`02_retrieve_top10.py` 算出来的 `final_pages_0idx` 也就全是错位的假页码——
不是"检索选错了页"，是"检索选的页码在实际文件系统里根本指代另一张图/不存在"。

**影响范围**：用
`{fn: int(m.group(1)) for fn in os.listdir(doc_dir)} 是否等于 set(range(len(pages)))`
判定"是否受影响"，396 个文档里 **195 个**（1372 个"干净"，953 个受影响，覆盖 2325 问里的
41%）。旧的 `Recall@10: 0.631 / Full-hit: 0.541` 里，这 41% 的问题统计的是错位后的假命中，
不可信，需要重新计算。

**修复**：
- `src/embed.py::precompute_doc_embeddings` 签名从 `images: list[Image]` 改成
  `pages: list[tuple[page_idx, Image]]`，用 `pages` 里真实的 `page_idx` 当 embedding
  缓存的 key（不再用 batch 内位置重新编号）。
- `01_precompute_embeddings.py` 相应地直接把 `iter_doc_pages()` 的返回值（真实 idx +
  image 的 tuple 列表）整体传给 `precompute_doc_embeddings`，不再中途丢弃 idx。
- 受影响的 195 个文档的 `cache/embeddings/<doc_no>.pt` 需要删掉重算（`02_retrieve_top10.py`
  之后重跑一遍全量问题即可，query 编码很快，没必要只挑受影响的问题单独跑）。
- **修复不能让缺失的页面图片重新出现**——上游渲染缺页是真实存在的（比如某文档 104 页
  只渲染出 54 张），修复后 195 个文档的检索候选池仍然只有实际存在的那些页，这是数据本身
  的限制，不是这次修复要解决的问题。

**恢复策略**：本地机器分裂成两条并行赛道跑（分别在两台 AutoDL 上）：
- **Track A**（H800，评测机）：先用旧检索结果里"文档整体没受影响"的 1372 个干净问题
  （排除 195 个受影响文档涉及的全部问题，不是只排除报错的那几条）跑 Qwen3-VL-8B 评测，
  不用等 bug 修完。结果写到 `mmlongbench-qwen3/results/res_qwen3vl8b_longdocurl_clean.json`。
- **Track B**（RTX 5090，检索机）：部署修复后的代码，删掉 195 个受影响文档的 embedding
  缓存，重算 embedding（21 分钟），重跑 `02_retrieve_top10.py` 出干净版
  `final_pages_0idx`（全量 2325 问重算，2 分钟）。

**修复后的检索指标**（`results/longdocurl_flat10_full_fixed.json`，n=2323）：
**Recall@10: 0.817（原 0.631）　Full-hit: 0.710（原 0.541）**——差距非常大，说明这个
编码错位 bug 之前把 41% 的问题的检索结果实质上变成了噪声，严重拉低了整体指标。

- 从修复后的全量结果里抽出之前受影响的 953 条问题
  （`longdocurl_flat10_fixed953.json`），传到 H800，在同一个 tmux session
  （`longdocurl_eval`）里开了个新 window `queue`，用
  `while pgrep -f run_lvlm_longdocurl.py...clean.json; do sleep 15; done` 卡住，
  等 Track A 的 1372 条跑完自动接着跑这 953 条（避免两个评测任务抢同一张 H800 的显存/
  算力），结果写到 `res_qwen3vl8b_longdocurl_fixed953.json`。
- 两批跑完之后按 `idx` 字段（0~2324，来自原始 `longdocurl_flat10_full.json`）合并成一份
  完整的 2325 条结果，再统一接评分。

## Qwen3-VL 评测环境（AutoDL H800，`autodl-qwen-gen2` in ssh config，另一台机器）

- 这台机器装的是别的项目的 MMLongBench 风格评测代码，在
  `/root/autodl-tmp/mmlongbench-qwen3/`（`run_lvlm.py` / `run_lvlm_md.py` 是原有脚本，
  都不能直接喂 LongDocURL 的检索结果——`run_lvlm.py` 的 `--stage1_pages` 分支假设文档是
  PDF（`fitz.open`），`run_lvlm_md.py` 走的是 markdown 全文对照实验，都不匹配 LongDocURL
  "本来就是预渲染页面图、按 `final_pages_0idx` 取图"的场景）。
  新增了 `run_lvlm_longdocurl.py`（不修改原有两个脚本），直接 glob
  `<images_root>/<doc_id>/page_*.jpg`（不假设连续、不假设无前导零，做法与本仓库
  `src/dataset.py::iter_doc_pages` 一致）按 `final_pages_0idx` 取图，调用
  `models/qwen3vl.py::get_response_concat`（这个函数本来就是吃图片路径 list，不用改）。
  评分/答案抽取沿用原脚本的做法——先留空（`score=0.0`、`pred="Failed to extract"`），
  后续单独接。
- 模型 cache：`/root/autodl-fs/model_cache/model_cache/Qwen3-VL-{4B,8B}-Instruct`
  （已经跑通过，参见该仓库已有的 `results/res_qwen3vl8b_md.json`）。
- LongDocURL 的页面图分散在 `autodl-fs` 上三个 tar 包里，需要合并解压成一个目录树
  （`/root/autodl-tmp/longdocurl_images/<doc_id>/page_*.jpg`）才能喂给
  `run_lvlm_longdocurl.py`：
  - `longdocurl_data.tar.gz`（257 docs，train 子集，顶层有 `page_images/` 前缀）
  - `page_images_test.tar.gz`（62 docs，test 子集，顶层是 `page_images-test/` 前缀）
  - `page_images_missing77.tar.gz`（77 docs，补前两个 tar 没覆盖到的文档，**没有**顶层
    包装目录，直接是 `<doc_id>/page_N.jpg`）
  三者合计 257+62+77=396，正好覆盖全部文档，用 `tar -xzf ... --strip-components=1
  --wildcards 'page_images*/*'` 分别解到同一个目录里合并（missing77 那个不用
  `--strip-components`）。
- 跑之前务必先跑一遍页面覆盖率校验（对每条样本的 `final_pages_0idx` 检查目标页文件是否
  真实存在），不要直接跑全量再被中途的 `FileNotFoundError` 打断——这正是发现上面那个
  page_idx 编码错位 bug 的方式。

## 远程操作用的工具（本地 Windows 机器没有 GPU，靠 SSH 到 AutoDL 跑）

- AutoDL 的账号是**密码登录**（连接信息在 `ssh.config.txt`，形如
  `ssh -p <port> root@connect.<region>.seetacloud.com` + 一行密码），本地 `~/.ssh/config`
  里虽然有对应 Host 别名，但没有配对的私钥能免密登录这些 AutoDL 容器 —— 直接
  `ssh -p ... root@...` 会卡在 "Permission denied (publickey,password)"。
- 本地 Windows 环境（Git Bash）**没有 `sshpass`、没有 `plink`**，没法在非交互式 Bash
  工具调用里喂密码给原生 `ssh`/`scp`。解决办法是用 Python 的 **`paramiko`** 库
  （`pip install paramiko`，一次性装好后一直可用）自己写小脚本：
  - 执行远程命令：`SSHClient.connect(host, port, username, password=..., look_for_keys=False, allow_agent=False)`
    + `exec_command(cmd, timeout=...)`，读 `stdout`/`stderr`/退出码。
  - 传大文件：`open_sftp()` 之后 `sftp.put(local, remote, callback=...)` /
    `sftp.get(remote, local, callback=...)`，callback 里按百分比打印进度（5.9GB 的
    tar.gz 上传/下载都是这么干的，纯 exec_command 不适合传大文件）。
  - 本次会话里写的这几个脚本（一次性，仅供参考复用写法，不在仓库里）：
    `ssh_run.py`（跑一条远程命令并打印结果）、`upload_*.py` / `download_*.py`
    （sftp 传文件带进度）——都在这台机器的 scratchpad 临时目录下，换一个会话要用的话
    重新照着这个模式写就行，不用去找这几个文件。
- **长任务必须放进远程的 `tmux` session**（比如 `tmux new-session -d -s longdocurl`），
  再用 `tmux send-keys -t longdocurl '<cmd>' Enter` 把命令发进去跑，之后用
  `tmux capture-pane -t longdocurl -p` 看输出 —— 单纯 `exec_command` 起的进程，
  SSH channel 一断（或者 Bash 工具超时）任务就没了，`nohup`/`disown` 不如 tmux 稳妥好确认。
- 中文输出偶尔会导致 Windows 侧 `print()` 因为 GBK 编码抛 `UnicodeEncodeError`
  （远程 tqdm/print 里有中文或特殊 unicode 字符），本地跑 `ssh_run.py` 之类脚本时加
  `PYTHONIOENCODING=utf-8` 环境变量前缀能避免。
- 不要用 SSH 配置里的代理（这些 AutoDL host 走代理反而容易连不上/更慢），
  本地环境变量里如果设了 `http_proxy`/`https_proxy`/`ALL_PROXY` 记得在跑 ssh 相关命令前
  `unset` 掉。
