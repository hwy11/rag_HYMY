from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from time import perf_counter
from typing import Any

from .config import RETRIEVAL_BACKEND
from .io import read_json, read_jsonl, write_json
from .models import TaggedQuote
from .retrieval import local


TOKEN_RE = re.compile(r"[a-zA-Z0-9]+|[\u4e00-\u9fff]")
_VECTOR_BACKEND: object | None = None
_VECTOR_LOCK = Lock()


@dataclass(slots=True)
class BuildIndexReport:
    """
    通用建库报告。
    不管底层是走 sparse (纯文本字面量) 还是 vector (神经网络向量)，
    都会统一包装成这个报告对象返回给上层 (CLI)。
    """
    backend: str
    indexed_count: int
    quote_count: int
    point_count: int
    elapsed_seconds: float = 0.0
    points_per_second: float = 0.0
    peak_vram_bytes: int = 0
    disk_usage_bytes: int = 0
    device: str = "cpu"
    collection_name: str | None = None
    added_quote_count: int = 0
    added_point_count: int = 0


def build_index(
    tagged_path: Path,
    index_path: Path,
    backend: str | None = None,
    incremental: bool = False,
    *, semantic: bool | None = None,
) -> BuildIndexReport:
    selected_backend = (backend or RETRIEVAL_BACKEND).lower()
    if incremental and selected_backend != "vector":
        raise ValueError("--incremental 只适用于 vector，本地索引请全量重建。")
    if selected_backend in ("local", "max"):
        start = perf_counter()
        if selected_backend == "max":
            from .retrieval import precision

            if semantic is False:
                raise ValueError("精度 Max 需要语义索引")
            precision.download_model()
            semantic = True
        count, model = local.build(tagged_path, index_path, semantic)
        elapsed = perf_counter() - start
        return BuildIndexReport(
            backend=selected_backend, indexed_count=count, quote_count=count, point_count=count,
            elapsed_seconds=elapsed, points_per_second=count / elapsed,
            disk_usage_bytes=local.local_path(index_path).stat().st_size,
            collection_name="FTS5 + BGE INT8" if model else "FTS5",
        )
    if selected_backend == "sparse":
        rows = read_jsonl(tagged_path)
        docs = [TaggedQuote.from_dict(row) for row in rows]
        doc_tokens = [_tokenize(_search_text(doc)) for doc in docs]
        doc_freq: Counter[str] = Counter()
        for tokens in doc_tokens:
            doc_freq.update(set(tokens))
        total = max(len(docs), 1)
        idf = {token: math.log((1 + total) / (1 + freq)) + 1 for token, freq in doc_freq.items()}
        vectors = [_vectorize(tokens, idf) for tokens in doc_tokens]
        payload = {
            "backend": "sparse",
            "quote_count": len(docs),
            "point_count": len(docs),
            "docs": [doc.to_dict() for doc in docs],
            "idf": idf,
            "vectors": vectors,
        }
        index_path.parent.mkdir(parents=True, exist_ok=True)
        index_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        return BuildIndexReport(
            backend="sparse",
            indexed_count=len(docs),
            quote_count=len(docs),
            point_count=len(docs),
        )
    if selected_backend != "vector":
        raise ValueError(f"Unsupported backend: {selected_backend}")
    rows = read_jsonl(tagged_path)
    metadata_path = index_path.with_suffix(".vector.json")
    meta = read_json(metadata_path) if incremental and metadata_path.exists() else {}
    if incremental and (meta.get("backend") != "vector" or "indexed_quote_ids" not in meta):
        raise ValueError("缺少可增量更新的向量索引，请先运行 build-index --backend vector。")
    indexed_quote_ids = set(meta.get("indexed_quote_ids", []))
    if incremental and not indexed_quote_ids.issubset({str(row.get("id")) for row in rows}):
        raise ValueError("语料已有删除，请全量重建向量索引。")
    rows_to_index = (
        [row for row in rows if str(row.get("id") or "") not in indexed_quote_ids]
        if incremental
        else rows
    )
    if incremental and not rows_to_index:
        return BuildIndexReport(
            backend="vector",
            indexed_count=int(meta.get("point_count") or 0),
            quote_count=len(rows),
            point_count=int(meta.get("point_count") or 0),
            device=str(meta.get("device") or "cpu"),
            collection_name=meta.get("collection_name"),
            added_quote_count=0,
            added_point_count=0,
        )

    vector_backend = _get_vector_backend()
    previous_point_count = int(meta.get("point_count") or 0)
    if incremental:
        vector_report = vector_backend.append_index(rows_to_index)
        all_quote_ids = sorted(indexed_quote_ids | {str(row.get("id") or "") for row in rows_to_index if row.get("id")})
        total_points = previous_point_count + vector_report.point_count
    else:
        vector_report = vector_backend.rebuild_index(rows)
        all_quote_ids = sorted(str(row.get("id") or "") for row in rows if row.get("id"))
        total_points = vector_report.point_count

    write_json(
        metadata_path,
        {
            "backend": "vector",
            "quote_count": len(rows),
            "point_count": total_points,
            "indexed_quote_ids": all_quote_ids,
            "collection_name": vector_report.collection_name,
            "device": vector_report.device,
            "encode_seconds": round(vector_report.encode_seconds, 4),
            "total_seconds": round(vector_report.total_seconds, 4),
            "points_per_second": round(vector_report.points_per_second, 4),
            "disk_usage_bytes": vector_report.disk_usage_bytes,
            "peak_vram_bytes": vector_report.peak_vram_bytes,
        },
    )
    return BuildIndexReport(
        backend="vector",
        indexed_count=total_points,
        quote_count=len(rows),
        point_count=total_points,
        elapsed_seconds=vector_report.total_seconds,
        points_per_second=vector_report.points_per_second,
        peak_vram_bytes=vector_report.peak_vram_bytes,
        disk_usage_bytes=vector_report.disk_usage_bytes,
        device=vector_report.device,
        collection_name=vector_report.collection_name,
        added_quote_count=len(rows_to_index) if incremental else len(rows),
        added_point_count=vector_report.point_count,
    )


def search_index(
    index_path: Path,
    query: str,
    top_k: int = 12,
    domain: str | None = None,
    domains: list[str] | None = None,
    quote_type: str | None = None,
    quote_types: list[str] | None = None,
    date_from: str | None = None,
    time_sensitivities: list[str] | None = None,
    preferred_time_sensitivity: str | None = None,
    backend: str | None = None,
    context: str = "",
) -> list[dict[str, Any]]:
    selected_backend = (backend or RETRIEVAL_BACKEND).lower()
    query = query.strip()
    if not query or top_k <= 0:
        return []
    domains = domains or ([domain] if domain else [])
    quote_types = quote_types or ([quote_type] if quote_type else [])
    if selected_backend == "max":
        from .retrieval import precision

        if not local.index_info(index_path)[1]:
            raise RuntimeError("精度 Max 需要语义索引，请运行 python -m hymy_rag build-index --backend max")
        filters = (domains, quote_types, time_sensitivities or [], date_from, preferred_time_sensitivity)
        pool = max(top_k, precision.POOL)
        candidates = local.search(index_path, query, pool * 2, *filters)[:pool]
        excerpt = precision.context_excerpt(query, context)
        if excerpt:
            extended = local.search(index_path, excerpt + "\n" + query[:100], pool, *filters)
            seen = {row["id"] for row in candidates}
            candidates.extend(row for row in extended[:24] if row["id"] not in seen)
        return precision.rerank(query, candidates, top_k, excerpt)
    if selected_backend == "local":
        return local.search(index_path, query, top_k, domains, quote_types, time_sensitivities or [],
                            date_from, preferred_time_sensitivity)
    if selected_backend == "vector":
        return _get_vector_backend().search(
            query=query,
            top_k=top_k,
            filters=_search_filters(
                domains=domains,
                quote_types=quote_types,
                date_from=date_from,
                time_sensitivities=time_sensitivities or [],
                preferred_time_sensitivity=preferred_time_sensitivity,
            ),
        )

    if selected_backend != "sparse":
        raise ValueError(f"Unsupported backend: {selected_backend}")
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or "idf" not in payload:
        raise ValueError("缺少 sparse 索引，请运行 build-index --backend sparse")
    idf: dict[str, float] = payload["idf"]
    query_vector = _vectorize(_tokenize(query), idf)
    allowed_domains = set(domains)
    allowed_types = set(quote_types)
    allowed_time_sensitivities = set(time_sensitivities or [])
    scored: list[tuple[float, dict[str, Any]]] = []
    for doc, vector in zip(payload["docs"], payload["vectors"]):
        if allowed_domains and not allowed_domains.intersection(doc.get("domains", [])):
            continue
        if allowed_types and doc.get("type") not in allowed_types:
            continue
        if date_from and not _date_at_least(doc.get("date", "unknown"), date_from):
            continue
        if allowed_time_sensitivities and doc.get("time_sensitivity") not in allowed_time_sensitivities:
            continue
        score = _cosine(query_vector, vector)
        score += _time_sensitivity_bonus(doc, preferred_time_sensitivity)
        if score > 0:
            scored.append((score, doc))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [{**doc, "score": round(score, 4)} for score, doc in scored[:top_k]]


def _search_text(doc: TaggedQuote) -> str:
    """
    (仅用于 sparse 后端) 将一条语料的多个字段（正文、领域、原问题）拼成一段大文本，方便后续分词
    """
    parts = [
        doc.content,
        " ".join(doc.domains),
        doc.source_question,
    ]
    return "\n".join(part for part in parts if part)


def _tokenize(text: str) -> list[str]:
    """
    (仅用于 sparse 后端) 简易分词器：
    提取英文/数字单词，并且对中文部分做 2-gram 和 3-gram 的滑动切分
    """
    basic = TOKEN_RE.findall(text.lower())
    compact = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    grams: list[str] = []
    for size in (2, 3):
        grams.extend(compact[index : index + size] for index in range(max(len(compact) - size + 1, 0)))
    return basic + grams


def _vectorize(tokens: list[str], idf: dict[str, float]) -> dict[str, float]:
    """
    (仅用于 sparse 后端) 根据 TF-IDF 算法，把分词结果变成一个简单的字面量频率向量，并归一化
    """
    counts = Counter(token for token in tokens if token in idf)
    if not counts:
        return {}
    total = sum(counts.values())
    vector = {token: (count / total) * idf[token] for token, count in counts.items()}
    norm = math.sqrt(sum(value * value for value in vector.values())) or 1
    return {token: value / norm for token, value in vector.items()}


def _cosine(left: dict[str, float], right: dict[str, float]) -> float:
    """
    (仅用于 sparse 后端) 计算两个纯文本向量的余弦相似度
    """
    if len(left) > len(right):
        left, right = right, left
    return sum(value * right.get(token, 0.0) for token, value in left.items())


def _date_at_least(value: str, threshold: str) -> bool:
    if value == "unknown":
        return False
    normalized = value[:10]
    target = threshold[:10]
    return normalized >= target


def _time_sensitivity_bonus(doc: dict[str, Any], preferred: str | None) -> float:
    if not preferred:
        return 0.0
    return 0.05 if doc.get("time_sensitivity") == preferred else 0.0


def _get_vector_backend() -> object:
    global _VECTOR_BACKEND
    with _VECTOR_LOCK:
        if _VECTOR_BACKEND is None:
            from .retrieval.vector_backend import VectorBackend

            _VECTOR_BACKEND = VectorBackend()
    return _VECTOR_BACKEND


def _search_filters(**kwargs: Any) -> object:
    from .retrieval.vector_backend import SearchFilters

    return SearchFilters(**kwargs)
