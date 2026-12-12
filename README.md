# rag_HYMY

本项目把多份 JSON 语录资料处理成一个本地可检索知识库，并生成可直接复制到 Claude/GPT/Gemini 网页版的提问包。

默认查询不依赖外部服务。中文全文索引和本地向量联合检索，保留原问题、回答和跨批次唯一出处。检索只读；生成提问包才会写入 `clipboard.md`。

## 精度 Max：Mac 和 Windows

支持 Apple Silicon Mac（原生 arm64 Python）及 Windows x64。旧版 `quotes_index.json` 使用 Git LFS，Max 不依赖此文件。新机器可用 `git -c filter.lfs.smudge= -c filter.lfs.process= -c filter.lfs.required=false clone https://github.com/hwy11/rag_HYMY.git` 跳过旧索引下载。需要旧版对比时再执行 `git lfs pull`。

在包含语料的项目根目录安装好 [uv](https://docs.astral.sh/uv/getting-started/installation/) 后，两边使用同一个启动命令：

```bash
uv run --no-project --python 3.12 scripts/start_max.py
```

打开 [精度 Max 工作台](http://127.0.0.1:8766/) 或 [查看与快速版的对比](http://127.0.0.1:8766/#report)。已配置 Python 3 的电脑也可用 `python scripts/start_max.py`。初次运行会新建独立的 `.venv-max-系统-架构` 环境，安装依赖，再下载并校验缺少的模型（约 1.2 GB，不含 PyTorch）；后续查询无需联网。已有混合索引直接复用，没有则从 `data/processed/quotes_tagged.jsonl` 建库。重启后浏览器内可切回快速模式。

- Mac：Apple Silicon 优先用 MPS。Windows x64：先更新 NVIDIA 驱动，uv 按本机驱动选择适配的 PyTorch，运行时优先用 CUDA。均不可用时自动使用 CPU。加速的是 **Qwen3 精排**，前面的 FTS5 和 ONNX 召回仍在 CPU 上执行。
- 需要明确验证显卡时在启动命令后加 `--device cuda` 或 `--device mps`，对应设备不可用就会报错。更换驱动或需要重装依赖时加 `--install`。Windows 上可通过 `UV_TORCH_BACKEND` 指定匹配驱动的 wheel，例如 PowerShell 的 `$env:UV_TORCH_BACKEND='cu128'`，再加 `--install --device cuda`。不要仅凭显卡品牌选择版本。
- 启动日志与实际结果会显示运行设备。CUDA 根据可用显存调整每批条数，显存不足时减半重试，单条仍放不下才报错。可设置 `HYMY_MAX_BATCH_SIZE` 控制批大小；该值不改变候选总数。`HYMY_DEVICE=auto|cuda|mps|cpu` 也适用于 CLI。
- 迁移时保留代码、`data/processed/`、`prompts/` 和 `persona/`。要离线复用，可在停止写入后迁移 `data/index/quotes_index.sqlite3` 和 `models/`，不用迁移 `.venv*`。这些模型与 SQLite 索引不纳入 Git；首次装运行依赖仍需联网或准备好本机安装包缓存。更新语料后务必重新建库。

已有虚拟环境可直接 `python -m pip install -e ".[max]"`（Windows 需确保安装的是适配的 CUDA 版 PyTorch）。已有语义索引时用 `python -m hymy_rag prepare-max` 下载精排模型；从头建库用 `python -m hymy_rag build-index --backend max`。命令行查询：

```bash
python -m hymy_rag ask "第一份工作怎么选？" --backend max --context "刚毕业，希望保留深造机会"
python -m hymy_rag serve --max --port 8766
```

## 快速开始

已有 `data/processed/quotes_tagged.jsonl` 时，**不用重新导入示例数据**。在仓库根目录运行：

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[semantic,dev]"
python -m hymy_rag build-index --semantic
python -m hymy_rag serve
```

打开 [工作台](http://127.0.0.1:8765/) 或 [检索评测](http://127.0.0.1:8765/#report)。首次 `--semantic` 从 Hugging Face 下载约 24 MB 的 INT8 模型与分词器到 `models/bge-small-zh-v1.5/`，校验 SHA-256；查询、重排与生成提问包均在本地进行。纯离线安装可用 `pip install -e .`、`python -m hymy_rag build-index --no-semantic`，要求 Python 自带 SQLite FTS5。若使用自己的 Python，建议 3.11 以上并确认所选可选依赖有对应平台的 wheel。

## 从空库开始

下列示例面向新库。`ingest` 和 `import-tagged` 是全量替换，已有语料时不要用示例覆盖。

```bash
python3 -m hymy_rag init
python3 -m hymy_rag ingest data/raw/example.json
python3 -m hymy_rag make-tag-batches
python3 -m hymy_rag import-tagged data/tagged/example_tagged.json
python3 -m hymy_rag build-index
python3 -m hymy_rag prepare-persona
python3 -m hymy_rag ask "我该怎么选择工作？"
```

最终输出会写入 `clipboard.md`，直接复制到网页大模型即可。

## 检索后端

当前支持四种检索 backend，`--backend` 可覆盖 `HYMY_RETRIEVAL_BACKEND`：

- `max`：与 `local` 共用混合索引，扩大候选池并对最多 64 条常规候选做 Qwen3 联合精排，补充背景时最多再加入 24 条。没有语义索引或缺少模型时不会悄悄降级为快速版。

- `local`（默认）：SQLite FTS5 字段加权 BM25。建库时若模型已经安装则联合 BGE-small-zh-v1.5 INT8 检索；`--semantic` 显式下载并启用，`--no-semantic` 强制关闭。索引位于 `data/index/quotes_index.sqlite3`。查询不联网，模型版本不符或缺失时明确提示重建。
- `sparse`：旧版本地 JSON TF-IDF 检索，保留原 `data/index/quotes_index.json` 作对照。
- `vector`：可选 `BGE-M3 dense+sparse + Qdrant + reranker-v2-m3` 混合检索。重建时写 `data/index/quotes_index.vector.json` 与 `data/qdrant_db/`，不覆盖前两个索引。模型与 local 不共用。

导入标签后请为要使用的后端重新建库。重建 `local` 在同一文件系统完成临时索引后原子替换。`status` 和 `serve` 使用环境变量选择的后端。`local` 直接查旧 JSON 前需先运行一次 `build-index`。

首次安装向量检索依赖：

```bash
pip install -e ".[rag]"
python3 -m hymy_rag build-index --backend vector
```

如果要强制使用旧版稀疏检索做对比：

```bash
python3 -m hymy_rag build-index --backend sparse
python3 -m hymy_rag ask "我该怎么选择工作？" --backend sparse
```

如果要使用新版向量检索：

```bash
python3 -m hymy_rag build-index --backend vector
python3 -m hymy_rag ask "我该怎么选择工作？" --backend vector
```

Mac 上当前也可以直接运行 `vector` backend。程序会自动按 `cuda > mps > cpu` 选择设备；如果是 Apple Silicon，默认会优先使用 `mps`，并把默认编码 batch 调低到更稳的 `8`，避免一上来就把显存打满。需要更激进或更保守时，可以手动设置 `HYMY_ENCODE_BATCH_SIZE`。

见 [设计决策与资料](DECISIONS.md) 和 [评测说明](data/eval/README.md)。

## 目录

```text
data/raw/              放你的原始 JSON 文件
data/processed/        清洗后的中间文件
data/tagging_batches/  给 AI 批量打标的输入和提示词
data/tagged/           放 AI 返回的打标 JSON
data/index/            本地检索索引
data/distill/          自动整理好的领域蒸馏语料
prompts/               打标和复制粘贴包模板
persona/               最终的人设 Markdown，网页提问时自动拼进去
clipboard.md           每次提问生成的复制粘贴包
```

## 输入格式

支持你给的这种列表 JSON：

```json
[
  {
    "id": 1,
    "time": "2025-11-30 16:49",
    "content": "用户问题",
    "answer": "回答内容"
  }
]
```

普通问答中 `answer` 为空的记录会默认跳过；需要保留时可用 `--keep-empty-answer`。采集格式中无回答的原帖可按 `original_post` 入库。`source_id` 可能跨批次重复；引用或评测请用 `id`。同 ID 不同内容的记录会追加 `~` 和确定性摘要，重复导出不再重复计入。

`ingest` 和 `import-tagged` 都支持直接传目录，会自动递归读取里面的全部 `.json` 文件。

## 推荐工作流

先把所有原始资料扔进 `data/raw/`，然后跑：

```bash
python3 -m hymy_rag status
python3 -m hymy_rag ingest data/raw
python3 -m hymy_rag make-tag-batches
```

把 `data/tagging_batches/` 里的批次发给模型打标，返回结果放进 `data/tagged/`，再跑：

```bash
python3 -m hymy_rag import-tagged data/tagged
python3 -m hymy_rag build-index
python3 -m hymy_rag prepare-persona
python3 -m hymy_rag status
```

这时你会得到两类关键产物。

`data/distill/*.md` 是按领域整理好的原话档案，既可以按领域回看原话，也可以拿去做人工蒸馏。

`data/distill/_master.md` 是跨领域总语料，用来手动蒸馏唯一一份元思维 system prompt。

`prompts/distill_domain_prompt.md` 和 `prompts/distill_master_prompt.md` 是你手动蒸馏时参考的提示词，不会自动替你生成 persona。

## 追加新语料（增量更新）

前三步适用于所有后端。第四步仅适用于 `vector`；快速版可执行 `python -m hymy_rag build-index --backend local`，Max 可以重新运行启动命令，启动时自动按语料指纹判断是否重建。旧索引没有指纹时也会重建。

**第一步：清洗并合并进已有语料**

把新文件放进 `data/raw/`，用 `--append` 合并进 `data/processed/quotes_clean.jsonl`（按语录 `id` 去重，同 id 以新数据为准）：

```bash
python3 -m hymy_rag ingest data/raw/新批次.json --append
```

**第二步：只给新语录生成打标批次**

`--skip-existing` 会跳过已经打标过的 id：

```bash
python3 -m hymy_rag make-tag-batches --skip-existing
```

把 `data/tagging_batches/` 里新生成的批次发给模型打标，结果放进 `data/tagged/`。

**第三步：合并打标结果**

用 `--merge` 把新打标结果并入 `data/processed/quotes_tagged.jsonl`：

```bash
python3 -m hymy_rag import-tagged data/tagged/新批次_tagged.json --merge
```

**第四步：增量写入向量库**

只编码尚未入库的新语录，往 Qdrant 里追加，不删除旧向量：

```bash
python3 -m hymy_rag build-index --backend vector --incremental
```

（可选）如果也想更新按领域整理的 Markdown 档案：

```bash
python3 -m hymy_rag prepare-persona
```

**什么时候还要全量 `build-index`？**

下面这些情况不要用 `--incremental`，直接全量重建：

- 换了 embedding / reranker 模型
- 同一 ID 的内容、标签或原问题有修改，或语录被删除
- 改过检索建库策略（例如 trigger 权重、索引字段）
- 怀疑索引和语料不一致，想从头对齐一遍

```bash
python3 -m hymy_rag build-index --backend vector
```

**注意：** 增量依赖稳定的语录 `id`（默认是 `文件名-原始id`）。同 id 重复导入会覆盖旧记录，不会无限堆重复项。第一次启用增量前，如果索引是很早以前建的，建议先全量 `build-index` 一次，再开始用 `--incremental`。

## 两条路径

路径 A（RAG）：`data/distill/*.md` 是按领域整理的原话档案，提问时可以按领域过滤检索相关原话。

路径 B（Persona）：`persona/meta_thinking.md` 是唯一 system prompt，必须是你手动蒸馏出的跨领域元思维，不要拆成“投资_dna / 决策_dna”这种分领域 persona。

## 如何手动蒸馏 meta_thinking.md

先看 `data/distill/_master.md`，它是所有“思维方式 / 方法论 / 价值观”语录的总档案。

再把 `data/distill/_master.md` 和 `prompts/distill_master_prompt.md` 一起丢给你要用的大模型，手动产出一份跨领域元思维 Markdown。

最终把这份文件保存到 `persona/meta_thinking.md`。`ask` 默认只加载这一份；如果文件不存在，命令会直接提示你先手动蒸馏。

## ask 的增强用法

```bash
python3 -m hymy_rag ask "我该怎么选择工作？" --domains 职业,教育,决策 --context "当前时间：2026年4月；我的现实约束：服务期6年，家庭经济紧张。"
```

这样生成的 `clipboard.md` 会自动把你的当下处境拼进去，符合文档里“你负责时效，大模型负责推理”的工作方式。

如果你用了自定义 persona 文件，也可以显式指定：

```bash
python3 -m hymy_rag ask "我现在该不该继续加仓？" --domains 投资,搞钱,决策 --persona meta_thinking.md --context "当前时间：2026年4月；我已经满仓，回撤12%。"
```

## 验证

```bash
python3 -m unittest discover -s tests
python3 scripts/run_retrieval_eval.py --backend local --eval-file data/eval/retrieval_eval_proxy.json --summary
```

## 如何启动 Web UI

先确保已经至少跑过 `build-index`，否则页面虽然能打开，但无法真正生成提问包。

启动命令：

```bash
python3 -m hymy_rag serve
```

默认地址是 `http://127.0.0.1:8765`。

左侧领域支持多选，筛选栏可限定日期、类型、时效与条数；右上角设置人设文件和估算 token 预算。`POST /api/search` 只读，`POST /api/generate` 生成 Markdown 并更新 `clipboard.md` 和本机最近 20 次生成记录。请求体支持 `backend: "max"` 或 `backend: "local"`。快速版只把背景放入提问包，Max 同时将背景用于补充召回和精排。预算按约 2 个字符/token 估算，不等同于目标模型的 tokenizer。

前端资源和 Lucide 图标随包分发，无需启动 Node 服务。维护图标时使用 `lucide@1.91.0`，运行 `node scripts/lucide-icons.mjs` 重新生成本地 sprite 和授权文件。独立 `hymy/` 采集器仍使用其原有入口，查询工作台不需要提供采集凭据。

Max 对超过 240 字的背景优先选取限制条件、数字和与问题相关的片段，生成提问包仍使用完整背景。模型下载可显式设置 HTTPS 的 `HF_ENDPOINT`，不会跳过文件摘要校验。工作台仅供本机使用，未提供多人鉴权，请不要直接暴露到公网；本地历史 `data/web_history.json` 不再纳入 Git。
