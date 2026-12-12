# 检索评测

`retrieval_eval_seed.json` 是原有的 30 道场景题。未标注时只做诊断，不计入质量指标。

`retrieval_eval_proxy.json` 是 **AI 代理标注的已知出处查找题**，不是人工金标准。构题时按首个领域从 `quotes_tagged.jsonl` 的中短记录和长问题记录中分别等距抽样，再选取能明确定位的场景，用不同的自然表达改写。共 48 题、15 个领域、49 条目标记录，构题及确定目标时未使用任何检索结果。每题都在全库中检索，默认不提供领域。语料中存在大量同主题或近似表述的干扰记录；其他同样有用但未标注的回答不会得分。因此这些数字反映已知出处找回能力，不代表开放式问答准确率、建议正确性或所有真实提问的分布。

此题集对应 10,694 条语料（`quotes_tagged.jsonl` 的 SHA-256：`e838cc486bca45710646ea21dc987e190dce470f530c9dbd0871180f642a5e58`）。这些记录只有 5,571 个不同的 `source_id`，因此新题以 `ideal_ids` 对照跨批次唯一的 `id`。旧题仍支持 `ideal_source_ids`，但在多批次数据上可能误判；两者同时非空时优先使用 `ideal_ids`。

从项目根目录在同一台机器上运行，确保两个索引都基于同一批语料。对照的 `local` 是 `python -m hymy_rag build-index --semantic` 构建的混合索引。用独立进程依次测量，不要并行竞争资源：

```bash
python3 scripts/run_retrieval_eval.py --eval-file data/eval/retrieval_eval_proxy.json --backend sparse --top-k 8 --summary --json-out /tmp/hymy-sparse.json
python3 scripts/run_retrieval_eval.py --eval-file data/eval/retrieval_eval_proxy.json --backend local --top-k 8 --summary --json-out /tmp/hymy-local.json
python3 scripts/run_retrieval_eval.py --eval-file data/eval/retrieval_eval_proxy.json --backend max --top-k 8 --summary --json-out /tmp/hymy-max.json
```

`--use-domains` 会使用题目给出的领域预筛，需单独报告。去掉 `--summary` 可查看逐题结果。导出的 JSON 含提问、命中文本片段和来源，请按本地语料同等保护。

网页评测页展示固定快照，不会在打开时自动跑分。确认语料和试题后，使用 `python scripts/export_comparison.py /tmp/hymy-sparse.json /tmp/hymy-local.json --max /tmp/hymy-max.json --quote-count 10694` 更新；只保留题目、统计和排名，不保留检索到的原文。Windows 下将 `/tmp/` 替换为本机的临时目录，使用独立环境的 `Scripts/python.exe`。其他语料请传实际条数。旧的 `sparse` 对照是原 JSON 全量重读检索，不是 BGE-M3。

- `hit@1`、`hit@K`：前 1 条、前 K 条至少命中一个标注目标的题目比例。
- `recall@K`：逐题计算前 K 条中找回的不同目标数占该题目标数的比例，再取平均值。
- `mrr@K`：首个命中名次的倒数均值，前 K 条未命中按 0 计。以上指标都仅统计有标注的题。
- `latency_ms`：首查为进程内首次 `search_index` 调用耗时，含函数内部的惰性加载，不含进程启动、模块导入、离线建索引、计分和报告输出。P50 是含首查在内的所有题耗时中位数，P95 是耗时升序第 `ceil(0.95 × 题数)` 项。操作系统文件缓存未清空。比较耗时请用相同口径，多次独立运行确认波动。
