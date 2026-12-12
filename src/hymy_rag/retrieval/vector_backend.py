from __future__ import annotations

import hashlib
import math
import os
import time
from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, Any
from uuid import uuid4

if TYPE_CHECKING:
    from FlagEmbedding import BGEM3FlagModel, FlagReranker
    from qdrant_client import QdrantClient, models

from .. import config
from ..config import (
    COLLECTION_NAME,
    DENSE_WEIGHT,
    EMBEDDING_MODEL,
    FINAL_TOP_K,
    HF_CACHE_DIR,
    HF_ENDPOINT,
    LOCAL_MODEL_ROOT,
    ORIGINAL_POST_BOOST,
    RECALL_TOP_K,
    RERANKER_MODEL,
    SPARSE_WEIGHT,
    TRIGGER_CONTENT_FIELD_WEIGHT,
    TRIGGER_FIELD_WEIGHT,
    VECTOR_DB_PATH,
)


@dataclass(slots=True)
class SearchFilters:
    """
    搜索过滤条件（用于 RAG 检索时的精确筛选）
    用户在执行查询时，可以指定这些硬性条件，剔除不符合要求的语料。
    """
    domains: list[str] = field(default_factory=list)          # 领域过滤：例如 ["职场", "情感"]，只在这些领域内搜索
    quote_types: list[str] = field(default_factory=list)      # 类型过滤：例如 ["方法论", "价值观"]
    date_from: str | None = None                              # 时间过滤：只搜索这个日期之后产生的内容 (YYYY-MM-DD)
    time_sensitivities: list[str] = field(default_factory=list) # 时效性过滤：例如 ["长期有效", "热点解读"]
    preferred_time_sensitivity: str | None = None


@dataclass(slots=True)
class VectorBuildReport:
    """
    向量库构建报告（在 build-index 命令执行完毕后返回的统计信息）
    记录了本次建库消耗了多少时间、占用了多少显存和硬盘等。
    """
    quote_count: int            # 原始语录（条目）数量
    point_count: int            # 实际拆分后存入向量数据库的点位（Points）数量，因为带有问题的语料可能会被拆分成多条
    encode_seconds: float       # 模型计算向量（纯数学矩阵运算）所花费的秒数
    total_seconds: float        # 建库总耗时（包含数据准备、算向量、存入数据库）
    points_per_second: float    # 编码速度（每秒能算多少个向量点位），反映硬件性能
    disk_usage_bytes: int       # Qdrant 数据库在硬盘上占用的字节数
    peak_vram_bytes: int        # 建库时显卡（GPU/NPU）显存占用的峰值（字节数）
    device: str                 # 实际使用的计算设备（如 "cuda", "mps", "cpu"）
    collection_name: str        # Qdrant 数据库中的集合（表）名称


class VectorBackend:
    """
    向量数据库核心引擎类（RAG 的心脏）
    负责：
    1. 调用 BGE-M3 模型将文本转换为稠密向量（Dense）和稀疏向量（Sparse）。
    2. 调用 Qdrant 本地数据库存储和检索这些高维坐标。
    3. 调用 FlagReranker 模型对粗排结果进行二次精确打分（重排）。
    """
    def __init__(
        self,
        db_path: Path = VECTOR_DB_PATH,
        embedding_model: str = EMBEDDING_MODEL,
        reranker_model: str = RERANKER_MODEL,
        device: str | None = None,
        batch_size: int | None = None,
        recall_top_k: int = RECALL_TOP_K,
        final_top_k: int = FINAL_TOP_K,
        dense_weight: float = DENSE_WEIGHT,
        sparse_weight: float = SPARSE_WEIGHT,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        self.db_path = db_path
        self.embedding_model_name = embedding_model
        self.reranker_model_name = reranker_model
        self.device = device or config.DEVICE
        self.batch_size = config.ENCODE_BATCH_SIZE if batch_size is None else batch_size
        if min(self.batch_size, recall_top_k, final_top_k) < 1:
            raise ValueError("Batch size and retrieval limits must be positive")
        weights = dense_weight, sparse_weight
        if not any(weights) or any(not math.isfinite(weight) or weight < 0 for weight in weights):
            raise ValueError("Retrieval weights must be finite, nonnegative and not both zero")
        self.recall_top_k = recall_top_k
        self.final_top_k = final_top_k
        self.dense_weight = dense_weight
        self.sparse_weight = sparse_weight
        self.collection_name = collection_name
        self.hf_cache_dir = HF_CACHE_DIR
        self._client: QdrantClient | None = None
        self._embedder: BGEM3FlagModel | None = None
        self._reranker: FlagReranker | None = None
        self._lock = Lock()
        self._results: OrderedDict[tuple[Any, ...], list[dict[str, Any]]] = OrderedDict()
        self._query_embedding = lru_cache(maxsize=32)(self._encode_query)

    def rebuild_index(self, rows: list[dict[str, Any]]) -> VectorBuildReport:
        with self._lock:
            return self._write_index(rows, append=False)

    def append_index(self, rows: list[dict[str, Any]]) -> VectorBuildReport:
        """增量写入：只编码并 upsert 新语录，不删除已有 Qdrant collection。"""
        with self._lock:
            return self._write_index(rows, append=True)

    def _write_index(self, rows: list[dict[str, Any]], *, append: bool) -> VectorBuildReport:
        started = time.perf_counter()

        # [核心步骤 1] 拼装数据：将传入的文本语料（如正文、触发问题等）整理成待处理的格式
        points_to_encode = self._prepare_points(rows)
        quote_count = sum(point["payload"]["field"] != "trigger_content" for point in points_to_encode)
        point_count = len(points_to_encode)
        if append and not point_count:
            return VectorBuildReport(
                quote_count=0, point_count=0, encode_seconds=0.0, total_seconds=0.0,
                points_per_second=0.0, disk_usage_bytes=_directory_size(self.db_path),
                peak_vram_bytes=0, device=self.device, collection_name=self.collection_name,
            )
        if not point_count:
            raise ValueError("没有可用于建库的非空语录，保留原索引")

        from qdrant_client import models
        from tqdm import tqdm

        client = self._client_or_create()
        in_place = append and client.collection_exists(self.collection_name)
        target = self.collection_name if in_place else f"{self.collection_name}__build_{uuid4().hex}"
        if self.device == "cuda":
            import torch

            torch.cuda.reset_peak_memory_stats()

        print(f"[vector] backend=device={self.device} quotes={quote_count} points={point_count}")
        encode_seconds = 0.0
        points_to_encode.sort(key=lambda point: len(point["text"]))
        chunk_size = min(16 * self.batch_size, 256)
        try:
            batches = range(0, point_count, chunk_size)
            for start in tqdm(batches, desc="Encoding + upserting BGE-M3", unit="batch"):
                encode_started = time.perf_counter()
                batch = self._encode_points(points_to_encode[start : start + chunk_size])
                encode_seconds += time.perf_counter() - encode_started
                if start == 0 and not in_place:
                    client.create_collection(
                        collection_name=target,
                        vectors_config={
                            "dense": models.VectorParams(
                                size=len(batch[0].vector["dense"]), distance=models.Distance.COSINE
                            )
                        },
                        sparse_vectors_config={"sparse": models.SparseVectorParams()},
                    )
                client.upsert(collection_name=target, points=batch, wait=True)
            if not in_place:
                if client.count(collection_name=target, exact=True).count != point_count:
                    raise RuntimeError("向量写入数量不完整，保留原索引")
                self._publish_collection(client, target)
        except BaseException:
            if not in_place and client.collection_exists(target) and not client.get_collection_aliases(target).aliases:
                client.delete_collection(target)
            raise
        finally:
            self._results.clear()
            self._query_embedding.cache_clear()

        total_seconds = time.perf_counter() - started
        disk_usage_bytes = _directory_size(self.db_path)
        peak_vram_bytes = torch.cuda.max_memory_allocated() if self.device == "cuda" else 0
        points_per_second = point_count / encode_seconds if encode_seconds else 0.0
        print(
            "[vector] build summary "
            f"collection={self.collection_name} points={point_count} "
            f"encode={encode_seconds:.2f}s total={total_seconds:.2f}s "
            f"speed={points_per_second:.2f} points/s peak_accel_mem={_format_bytes(peak_vram_bytes)} "
            f"disk={_format_bytes(disk_usage_bytes)}"
        )
        return VectorBuildReport(
            quote_count=quote_count,
            point_count=point_count,
            encode_seconds=encode_seconds,
            total_seconds=total_seconds,
            points_per_second=points_per_second,
            disk_usage_bytes=disk_usage_bytes,
            peak_vram_bytes=peak_vram_bytes,
            device=self.device,
            collection_name=self.collection_name,
        )

    def _publish_collection(self, client: QdrantClient, staging: str) -> None:
        """先完整写入再切换别名；旧版同名实体集合通过临时别名过渡。"""
        from qdrant_client import models

        aliases = {item.alias_name: item.collection_name for item in client.get_aliases().aliases}
        previous = aliases.get(self.collection_name)
        legacy = previous is None and client.collection_exists(self.collection_name)
        alias = f"{self.collection_name}__migrating" if legacy else self.collection_name
        if legacy and (client.collection_exists(alias) or self.collection_name in aliases.values()):
            raise RuntimeError("旧向量集合已有其他别名或迁移未完成，保留原索引")
        operations = []
        if previous:
            operations.append(models.DeleteAliasOperation(delete_alias=models.DeleteAlias(alias_name=alias)))
        operations.append(models.CreateAliasOperation(
            create_alias=models.CreateAlias(collection_name=staging, alias_name=alias)
        ))
        if not client.update_collection_aliases(change_aliases_operations=operations):
            raise RuntimeError("向量索引别名切换失败")
        if legacy:
            client.delete_collection(self.collection_name)
            renamed = client.update_collection_aliases(change_aliases_operations=[
                models.RenameAliasOperation(rename_alias=models.RenameAlias(
                    old_alias_name=alias, new_alias_name=self.collection_name
                ))
            ])
            if not renamed:
                raise RuntimeError(f"向量索引保留在临时别名 {alias}")
        elif previous and previous.startswith(f"{self.collection_name}__build_"):
            if not client.get_collection_aliases(previous).aliases:
                client.delete_collection(previous)

    def search(
        self,
        query: str,
        top_k: int = FINAL_TOP_K,
        filters: SearchFilters | None = None,
    ) -> list[dict[str, Any]]:
        """先按硬条件召回，按语录融合去重，再对候选问题和回答联合精排。"""
        query = query.strip()
        if not query or top_k <= 0:
            return []
        filters = filters or SearchFilters()
        limit = max(self.recall_top_k, top_k)
        key = (
            query, limit, frozenset(filters.domains), frozenset(filters.quote_types),
            filters.date_from, frozenset(filters.time_sensitivities), filters.preferred_time_sensitivity,
        )
        with self._lock:
            if key not in self._results:
                self._results[key] = self._search(query, filters, limit)
                if len(self._results) > 16:
                    self._results.popitem(last=False)
            self._results.move_to_end(key)
            return deepcopy(self._results[key][:top_k])

    def _search(self, query: str, filters: SearchFilters, limit: int) -> list[dict[str, Any]]:
        query_filter = _query_filter(filters)
        client = self._client_or_create()
        collection = self.collection_name
        if not client.collection_exists(collection):
            collection = f"{self.collection_name}__migrating"
            if not client.collection_exists(collection):
                raise FileNotFoundError("向量索引不存在，请先运行 build-index --backend vector")
        dense_query, sparse_query = self._query_embedding(query)

        def retrieve(channel: str, vector: list[float] | models.SparseVector) -> list[models.ScoredPoint]:
            return client.query_points(
                collection_name=collection,
                query=vector,
                using=channel,
                query_filter=query_filter,
                limit=limit * 2,
                with_payload=True,
            ).points

        dense_hits = retrieve("dense", dense_query) if self.dense_weight else []
        sparse_hits = retrieve("sparse", sparse_query) if self.sparse_weight and sparse_query.indices else []
        candidates = self._fuse_hits(dense_hits, sparse_hits)[:limit]
        if filters.preferred_time_sensitivity:
            candidates.sort(key=lambda row: row.get("time_sensitivity", "unknown") != filters.preferred_time_sensitivity)
        return self._rerank(query, candidates)

    def _prepare_points(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        [准备入库数据]
        将业务上的每条语料（Row）转换为向量数据库能理解的“点位”（Point）。
        策略：
        如果一条语料既有正文（content），又有原问题（source_question），
        我们会把它拆分成两个单独的点位进行嵌入。这样能极大提升匹配率，
        因为别人提问时，他的句子结构可能和原问题相似，也可能和正文相似。
        """
        prepared: list[dict[str, Any]] = []
        for row in rows:
            trigger, content = _quote_trigger_and_content(row)
            if not content:
                continue
            quote_id = str(row.get("id") or row.get("source_id") or "").strip()
            if not quote_id:
                raise ValueError("向量索引需要稳定的语录 id")

            # 把原始属性（日期、标签等）作为附属信息（Payload）塞进去，方便日后做条件筛选
            payload = dict(row)
            payload["quote_id"] = quote_id
            payload["trigger"] = trigger
            payload["source_question"] = str(row.get("source_question") or trigger)
            if trigger:
                # 问答：只索引「原问题」和「原问题+回答」，不再单独索引博主回答。
                trigger_key = f"{quote_id}::trigger"
                prepared.append(
                    {
                        "id": _point_id_from_key(trigger_key),
                        "text": trigger,
                        "payload": {**payload, "field": "trigger", "point_key": trigger_key},
                    }
                )
                trigger_content_key = f"{quote_id}::trigger_content"
                prepared.append(
                    {
                        "id": _point_id_from_key(trigger_content_key),
                        "text": f"{trigger} [SEP] {content}",
                        "payload": {
                            **payload,
                            "field": "trigger_content",
                            "point_key": trigger_content_key,
                        },
                    }
                )
                continue
            # 原创帖：只有正文，检索时额外加权。
            content_key = f"{quote_id}::content"
            prepared.append(
                {
                    "id": _point_id_from_key(content_key),
                    "text": content,
                    "payload": {
                        **payload,
                        "field": "content",
                        "is_original_post": True,
                        "point_key": content_key,
                    },
                }
            )
        return prepared

    def _encode_points(self, batch: list[dict[str, Any]]) -> list[models.PointStruct]:
        """
        合并多个小批次交给 FlagEmbedding，减少每次 encode 的预试算。
        推理时并行的条数仍由 batch_size 限制。
        """
        from qdrant_client import models

        result = self._embedder_or_create().encode(
            [item["text"] for item in batch],
            batch_size=self.batch_size,
            return_dense=True,
            return_sparse=True,
        )
        return [
            models.PointStruct(
                id=item["id"],
                payload=item["payload"],
                vector={"dense": dense.tolist(), "sparse": _lexical_weights_to_sparse_vector(sparse)},
            )
            for item, dense, sparse in zip(batch, result["dense_vecs"], result["lexical_weights"], strict=True)
        ]

    def _encode_query(self, query: str) -> tuple[list[float], models.SparseVector]:
        """
        [查询预处理]
        当用户提问时，也用相同的 BGE-M3 模型把用户的提问变成向量。
        """
        embedder = self._embedder_or_create()
        result = embedder.encode(
            [query],
            batch_size=1,
            return_dense=True,
            return_sparse=True,
        )
        dense_query = result["dense_vecs"][0].tolist()
        sparse_query = _lexical_weights_to_sparse_vector(result["lexical_weights"][0])
        return dense_query, sparse_query

    def _fuse_hits(
        self,
        dense_hits: list[models.ScoredPoint],
        sparse_hits: list[models.ScoredPoint],
    ) -> list[dict[str, Any]]:
        """
        双路按 Qdrant 加权 RRF（k=2）融合，问答再按原问题和完整问答的权重汇总。
        旧版正文索引仍按每路去重后的语录名次排序。
        """
        merged: dict[str, dict[str, Any]] = {}
        field_scores: dict[str, dict[str, float]] = {}
        channels = (("dense", dense_hits, self.dense_weight), ("sparse", sparse_hits, self.sparse_weight))
        for channel, hits, weight in channels:
            if not weight:
                continue
            seen: set[str] = set()
            seen_fields: set[tuple[str, str]] = set()
            ordered = sorted(hits, key=lambda hit: (-hit.score, str(hit.id)))
            for position, point in enumerate(ordered, 1):
                payload = point.payload or {}
                quote_id = _row_quote_id(payload) or f"point:{point.id}"
                field_name = str(payload.get("field") or "content")
                if (quote_id, field_name) in seen_fields:
                    continue
                seen_fields.add((quote_id, field_name))
                scores = field_scores.setdefault(quote_id, {})
                scores[field_name] = scores.get(field_name, 0.0) + 1.0 / (position / weight + 1.0)
                if field_name == "trigger" and quote_id in merged:
                    merged[quote_id].update(payload, point_id=str(point.id))
                if quote_id in seen:
                    continue
                seen.add(quote_id)
                rank = len(seen)
                contribution = 1.0 / (rank / weight + 1.0)
                if quote_id not in merged:
                    merged[quote_id] = {
                        **payload, "quote_id": quote_id, "point_id": str(point.id),
                        "recall_score": 0.0, "dense_score": 0.0, "sparse_score": 0.0,
                    }
                row = merged[quote_id]
                if contribution > row["recall_score"] and row.get("field") != "trigger":
                    row["point_id"] = str(point.id)
                    for key in ("point_key", "field"):
                        if key in payload:
                            row[key] = payload[key]
                row["recall_score"] += contribution
                row[f"{channel}_score"] = round(float(point.score), 4)
                row[f"{channel}_rank"] = rank
        for quote_id, row in merged.items():
            scores = field_scores[quote_id]
            if "trigger" in scores or row.get("is_original_post") or (
                "trigger_content" in scores and row.get("trigger") and "content" not in scores
            ):
                row["recall_score"] = _combine_quote_recall_scores(scores)
        return sorted(merged.values(), key=lambda row: (-row["recall_score"], row["quote_id"]))

    def _rerank(self, query: str, candidates: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """
        [二次精排重排]
        召回（Recall）为了速度，算法比较简单粗暴，排名往往不够准。
        这里调用专门的交叉编码器模型（Reranker），把用户问题和前面找出来的二三十条候选答案，
        挨个放进大模型里“细品”（一对一进行深度阅读理解打分），然后重新排序。
        这能极大提高最终传给 GPT 的前几个文档的准确率。
        """
        if not candidates:
            return []
        reranker = self._reranker_or_create()
        plans = []
        for row in candidates:
            trigger, content = _quote_trigger_and_content(row)
            if trigger and row.get("field") in ("trigger", "trigger_content"):
                plans.append({"trigger": trigger, "trigger_content": f"{trigger} [SEP] {content}"})
            elif row.get("is_original_post"):
                plans.append({"content": content})
            else:
                plans.append({"legacy": _rerank_passage(row)})
        unique = dict.fromkeys(passage for plan in plans for passage in plan.values())
        pairs = [(query, passage) for passage in unique]

        # 让重排模型重新打分
        rerank_scores = reranker.compute_score(pairs)
        if not hasattr(rerank_scores, "__iter__"):
            rerank_scores = [rerank_scores]
        scores = {pair[1]: float(score) for pair, score in zip(pairs, rerank_scores, strict=True)}
        reranked = []
        for row, plan in zip(candidates, plans, strict=True):
            fields = {name: scores[passage] for name, passage in plan.items()}
            final = fields["legacy"] if "legacy" in fields else _combine_quote_recall_scores(fields)
            reranked.append({**row, "score": round(row["recall_score"], 4), "rerank_score": final})
        reranked.sort(key=lambda row: row["rerank_score"], reverse=True)
        for row in reranked:
            row["rerank_score"] = round(row["rerank_score"], 4)
            row["recall_score"] = row["score"]
        return reranked

    def _client_or_create(self) -> QdrantClient:
        """
        [单例模式] 获取 Qdrant 本地向量数据库客户端。
        保证全局只初始化一次。
        """
        if self._client is None:
            from qdrant_client import QdrantClient

            self.db_path.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(self.db_path), force_disable_check_same_thread=True)
        return self._client

    def _embedder_or_create(self) -> BGEM3FlagModel:
        """
        [单例模式] 获取计算向量的 BGE-M3 大模型实例。
        这个模型非常吃显存，所以按需加载（懒加载），只有真正用到时才把它调到显存里。
        """
        if self._embedder is None:
            self._prepare_hf_environment()
            from FlagEmbedding import BGEM3FlagModel

            model_source = self._resolve_model_source(self.embedding_model_name)
            print(f"[vector] loading embedder {model_source} on {self.device}")
            self._embedder = BGEM3FlagModel(
                str(model_source),
                use_fp16=self.device == "cuda",
                devices=self.device,
                cache_dir=str(self.hf_cache_dir),
                batch_size=self.batch_size,
                return_dense=True,
                return_sparse=True,
            )
            print(
                f"[vector] embedder ready cache={self.hf_cache_dir} "
                f"model_size={_format_bytes(_model_cache_size(model_source, self.hf_cache_dir))} "
                f"accel_mem={_format_bytes(_accelerator_memory_allocated())}"
            )
        return self._embedder

    def _reranker_or_create(self) -> FlagReranker:
        """
        [单例模式] 获取重排打分模型实例。
        同样是懒加载，专用于检索后的最后一步精确排序。
        """
        if self._reranker is None:
            self._prepare_hf_environment()
            from FlagEmbedding import FlagReranker

            model_source = self._resolve_model_source(self.reranker_model_name)
            print(f"[vector] loading reranker {model_source} on {self.device}")
            self._reranker = FlagReranker(
                str(model_source),
                use_fp16=self.device == "cuda",
                devices=self.device,
                cache_dir=str(self.hf_cache_dir),
                batch_size=self.batch_size,
            )
            print(
                f"[vector] reranker ready cache={self.hf_cache_dir} "
                f"model_size={_format_bytes(_model_cache_size(model_source, self.hf_cache_dir))} "
                f"accel_mem={_format_bytes(_accelerator_memory_allocated())}"
            )
        return self._reranker

    def _prepare_hf_environment(self) -> None:
        """
        设置 HuggingFace 下载和缓存的环境变量。
        """
        os.environ.setdefault("HF_ENDPOINT", HF_ENDPOINT)
        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        self.hf_cache_dir.mkdir(parents=True, exist_ok=True)

    def _resolve_model_source(self, model_name: str) -> Path | str:
        """
        判断模型路径。如果本地有提前下载好的模型文件夹，优先走本地；否则走网络下载。
        """
        local_path = LOCAL_MODEL_ROOT / model_name.split("/")[-1]
        if local_path.exists():
            return local_path
        return model_name


def _point_id_from_key(point_key: str) -> int:
    # 用 point_key 生成稳定整数 id，增量 upsert 时同一条语录会覆盖旧向量。
    digest = hashlib.blake2b(point_key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False) & ((1 << 63) - 1)


def _row_quote_id(row: dict[str, Any]) -> str:
    return str(row.get("id") or row.get("quote_id") or row.get("source_id") or "").strip()


def _quote_trigger_and_content(row: dict[str, Any]) -> tuple[str, str]:
    trigger = str(row.get("trigger") or row.get("source_question") or "").strip()
    content = str(row.get("content") or "").strip()
    return trigger, content


def _combine_quote_recall_scores(field_scores: dict[str, float]) -> float:
    trigger_score = field_scores.get("trigger", 0.0)
    trigger_content_score = field_scores.get("trigger_content", 0.0)
    if trigger_score or trigger_content_score:
        return (
            TRIGGER_FIELD_WEIGHT * trigger_score
            + TRIGGER_CONTENT_FIELD_WEIGHT * trigger_content_score
        )
    content_score = field_scores.get("content", 0.0)
    return content_score * ORIGINAL_POST_BOOST


def _lexical_weights_to_sparse_vector(weights: dict[str, float]) -> models.SparseVector:
    """
    [格式转换]
    BGE-M3 模型输出的稀疏特征是 { "token单词": 权重 } 的形式。
    而 Qdrant 数据库只认纯数字的 { 维度序号: 权重 } 形式。
    所以我们要把单词通过 Hash 算法变成一串固定长度的整数编号。
    """
    from qdrant_client import models

    values: dict[int, float] = {}
    for key, value in (weights or {}).items():
        if value == 0:
            continue
        index = _sparse_index_from_key(key)
        values[index] = values.get(index, 0.0) + float(value)
    items = sorted(values.items())
    return models.SparseVector(
        indices=[index for index, _ in items],
        values=[score for _, score in items],
    )


def _sparse_index_from_key(key: str | int) -> int:
    """
    [单词转数字编号]
    这里用的是 blake2b 哈希算法，把一个字符串单词强行算成一个整数 ID。
    """
    text = str(key).strip()
    try:
        index = int(text)
    except ValueError:
        digest = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
        index = int.from_bytes(digest, "little", signed=False)
    return index & 0xFFFFFFFF


def _model_cache_size(model_name: Path | str, cache_dir: Path) -> int:
    """
    [监控统计] 计算大模型在本地硬盘上的缓存占用了多少字节，以便在启动时向终端汇报。
    """
    model_path = Path(model_name)
    if model_path.exists():
        return _directory_size(model_path)
    hub_dir = cache_dir / "hub" / f"models--{model_name.replace('/', '--')}"
    return _directory_size(hub_dir)


def _accelerator_memory_allocated() -> int:
    """
    [监控统计] 获取当前 GPU/NPU (cuda 或 mps) 被占用的显存字节数。
    """
    import torch

    if torch.cuda.is_available():
        return int(torch.cuda.memory_allocated())
    mps = getattr(torch, "mps", None)
    if mps is not None and hasattr(mps, "current_allocated_memory"):
        try:
            return int(mps.current_allocated_memory())
        except RuntimeError:
            return 0
    return 0


def _directory_size(path: Path) -> int:
    """
    [文件系统工具] 递归计算一个文件夹下所有文件的总大小。
    """
    if not path.exists():
        return 0
    total = 0
    for item in path.rglob("*"):
        if item.is_file():
            total += item.stat().st_size
    return total


def _format_bytes(size: int) -> str:
    """
    [文件系统工具] 把字节数转化成人类好读的格式，比如 1048576 变成 "1.00 MB"。
    """
    if size <= 0:
        return "0 B"
    units = ["B", "KB", "MB", "GB", "TB"]
    value = float(size)
    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"
        value /= 1024
    return f"{size} B"


def _query_filter(filters: SearchFilters) -> models.Filter | None:
    """同字段多选取并集，不同字段取交集；兼容旧索引缺省的时效性字段。"""
    from qdrant_client import models

    conditions = []
    for key, options in (
        ("domains", filters.domains),
        ("type", filters.quote_types),
        ("time_sensitivity", filters.time_sensitivities),
    ):
        if not options:
            continue
        condition = models.FieldCondition(key=key, match=models.MatchAny(any=options))
        if "unknown" in options and key != "domains":
            missing = models.IsEmptyCondition(is_empty=models.PayloadField(key=key))
            conditions.append(models.Filter(should=[condition, missing]))
        else:
            conditions.append(condition)
    if filters.date_from:
        threshold = datetime.fromisoformat(filters.date_from[:10]).replace(tzinfo=timezone.utc)
        conditions.append(models.FieldCondition(key="date", range=models.DatetimeRange(gte=threshold)))
    return models.Filter(must=conditions) if conditions else None


def _rerank_passage(row: dict[str, Any]) -> str:
    trigger = str(row.get("trigger") or row.get("source_question") or "").strip()
    content = str(row.get("content") or "").strip()
    if trigger and content and trigger != content:
        return f"原问题：{trigger}\n回答：{content}"
    return content or trigger
