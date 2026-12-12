from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

ROOT_PATH = Path(__file__).resolve().parents[1]
if str(ROOT_PATH) not in sys.path:
    sys.path.insert(0, str(ROOT_PATH))

from src.hymy_rag.config import BACKENDS, FINAL_TOP_K, RETRIEVAL_BACKEND, ROOT
from src.hymy_rag.io import write_json
from src.hymy_rag.search import search_index


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a lightweight retrieval eval set.")
    parser.add_argument("--eval-file", type=Path, default=ROOT / "data" / "eval" / "retrieval_eval_seed.json")
    parser.add_argument("--index", type=Path, default=ROOT / "data" / "index" / "quotes_index.json")
    parser.add_argument("--backend", choices=BACKENDS, default=RETRIEVAL_BACKEND)
    parser.add_argument("--top-k", type=int, default=FINAL_TOP_K)
    parser.add_argument("--use-domains", action="store_true")
    parser.add_argument("--summary", action="store_true", help="Hide per-query results in the terminal.")
    parser.add_argument("--json-out", type=Path, help="Write metrics and per-query diagnostics to a JSON file.")
    args = parser.parse_args()
    if args.top_k < 1:
        parser.error("--top-k must be positive")
    inputs = (args.eval_file, args.index, args.index.with_suffix(".sqlite3"), args.index.with_suffix(".vector.json"))
    if args.json_out and args.json_out.resolve() in {path.resolve() for path in inputs}:
        parser.error("--json-out must not overwrite an input file")

    rows = json.loads(args.eval_file.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        parser.error("--eval-file must contain a non-empty list")
    report = evaluate(rows, args.index, args.backend, args.top_k, args.use_domains)
    report["eval_file"] = args.eval_file.name
    if args.json_out:
        write_json(args.json_out, report)
    print(f"backend={args.backend} top_k={args.top_k} queries={len(rows)} labelled={report['labelled']}")
    if report["metrics"]:
        print(" ".join(f"{name}={value:.4f}" for name, value in report["metrics"].items()))
    else:
        print("No ideal_ids or ideal_source_ids yet; showing diagnostic retrieval only.")
    print("latency_ms " + " ".join(f"{name}={value:.3f}" for name, value in report["latency_ms"].items()))
    if not args.summary:
        _print_results(report["queries"])


def evaluate(
    rows: list[dict[str, Any]], index: Path, backend: str, top_k: int, use_domains: bool = False
) -> dict[str, Any]:
    report: list[dict[str, Any]] = []
    latencies: list[float] = []
    for item in rows:
        domains = item.get("domains") if use_domains else []
        context = item.get("context") or ""
        id_field = "id" if item.get("ideal_ids") else "source_id"
        ideal_ids = {str(value) for value in item.get(f"ideal_{id_field}s", [])}
        start = perf_counter()
        results = search_index(
            index_path=index,
            query=item["query"],
            top_k=top_k,
            domains=domains,
            backend=backend,
            context=context,
        )
        latencies.append((perf_counter() - start) * 1000)
        results = results[:top_k]
        result_ids = [str(row.get(id_field) or row.get("quote_id") or row.get("id") or "") for row in results]
        rank = _first_hit_rank(result_ids, ideal_ids)
        report.append(
            {
                "id": item["id"],
                "query": item["query"],
                "context": context,
                "latency_ms": latencies[-1],
                "id_field": id_field,
                f"ideal_{id_field}s": sorted(ideal_ids),
                "result_ids": result_ids,
                "first_hit_rank": rank,
                "recall": len(ideal_ids.intersection(result_ids)) / len(ideal_ids) if ideal_ids else None,
                "top_results": [_slim_result(row) for row in results],
            }
        )

    labelled = [item for item in report if item["recall"] is not None]
    count = len(labelled)
    metrics = {}
    if count:
        ranks = [item["first_hit_rank"] for item in labelled if item["first_hit_rank"] is not None]
        metrics = {
            "hit@1": ranks.count(1) / count,
            f"hit@{top_k}": len(ranks) / count,
            f"recall@{top_k}": sum(item["recall"] for item in labelled) / count,
            f"mrr@{top_k}": sum(1 / rank for rank in ranks) / count,
        }
    return {
        "backend": backend,
        "top_k": top_k,
        "use_domains": use_domains,
        "labelled": count,
        "metrics": metrics,
        "latency_ms": {
            "first": latencies[0],
            "p50": median(latencies),
            "p95": sorted(latencies)[math.ceil(0.95 * len(latencies)) - 1],
        },
        "queries": report,
    }


def _print_results(report: list[dict[str, Any]]) -> None:
    for item in report:
        print(f"\n{item['id']} {item['query']} ({item['latency_ms']:.3f} ms)")
        for index, row in enumerate(item["top_results"], 1):
            print(
                f"{index}. {row['id']} | {row['source_id']} | {row['date']} | {row['domains']} | {row['type']} | "
                f"field={row['field']} | recall={row['score']} | rerank={row['rerank_score']}"
            )
            print(f"   content: {row['content']}")
            if row["trigger"]:
                print(f"   trigger: {row['trigger']}")


def _first_hit_rank(result_ids: list[str], ideal_ids: set[str]) -> int | None:
    for index, result_id in enumerate(result_ids, 1):
        if result_id in ideal_ids:
            return index
    return None


def _slim_result(row: dict[str, Any]) -> dict[str, Any]:
    domains = "、".join(row.get("domains") or [])
    trigger = str(row.get("trigger") or row.get("source_question") or "").replace("\n", " ").strip()
    content = str(row.get("content") or "").replace("\n", " ").strip()
    return {
        "id": str(row.get("id") or row.get("quote_id") or ""),
        "source_id": str(row.get("source_id") or row.get("id") or ""),
        "date": row.get("date", "unknown"),
        "domains": domains,
        "type": row.get("type", "unknown"),
        "field": row.get("field", "-"),
        "score": row.get("score", 0),
        "rerank_score": row.get("rerank_score", "-"),
        "content": content[:120],
        "trigger": trigger[:120],
    }


if __name__ == "__main__":
    main()
