# 检索质量优化记录

日期：2026-06-26

这轮优化的判断是：先不要换模型，也不要重做整套 RAG。当前最该修的是召回和精排之间的信息断层。博主语料经常是“原问题很具体，回答很跳”，所以如果精排只看回答正文，就会把一些真实相关的语录压下去。

本轮做了四件事。

第一，把默认粗召回池从 30 提到 100。理由是 reranker 只能重排已经进候选池的内容，候选池太小会让相关语录还没进精排就被砍掉。

第二，修复向量后端里 `RERANKER_MODEL` 的拼写问题。这个问题会导致 vector backend 初始化失败，属于必须先处理的工程 bug。

第三，把 reranker 的输入从只看 `content` 改成看 `trigger/source_question + content`。这样精排模型能同时看到“当时用户问了什么”和“博主怎么回答”，更适合这类答非所问但场景强相关的语料。

第四，增强诊断输出。现在 ask 的召回结果会显示 `field`、`dense_score`、`sparse_score`、`recall_score` 和 `rerank_score`。以后看到坏结果时，可以判断问题出在 dense 召回、sparse 召回、字段命中，还是 reranker 排序。

另外新增了一个评测种子集 `data/eval/retrieval_eval_seed.json`，先放 30 个高频真实问题场景。当前还没有人工标注 ideal source id，所以它暂时用于诊断展示。后面你只要给每个问题补 3 到 5 个理想召回 source_id，就可以用 `scripts/run_retrieval_eval.py` 算 recall 和 MRR。

后续建议很明确：先用这 30 个问题跑一轮，看哪些 query 仍然不准；再补人工理想召回；最后再决定要不要做领域路由、MMR 多样性去重、Markdown 父子块检索。
