from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="导出检索对照图所需的匿名统计和逐题名次")
    parser.add_argument("sparse", type=Path)
    parser.add_argument("local", type=Path)
    parser.add_argument("--max", type=Path)
    parser.add_argument("--quote-count", type=int, required=True)
    parser.add_argument("--output", type=Path, default=Path("src/hymy_rag/static/comparison.json"))
    args = parser.parse_args()
    result = {"date": date.today().isoformat(), "quote_count": args.quote_count}
    cases = []
    reports = [("sparse", args.sparse), ("local", args.local)]
    if args.max:
        reports.append(("max", args.max))
    for backend, path in reports:
        report = json.loads(path.read_text(encoding="utf-8"))
        rows = report["queries"]
        if report["backend"] != backend or report["top_k"] != 8 or report["use_domains"] or report["labelled"] != len(rows):
            parser.error(f"需要未使用领域过滤、全部标注且 top-k 为 8 的 {backend} 报告。")
        keys = [(row["id"], row["query"], row.get("context", ""), row["ideal_ids"]) for row in rows]
        if cases and cases != keys:
            parser.error("两次评测的题目、背景、标签或顺序不一致。")
        cases = keys
        result[backend] = {
            "metrics": {key: round(value, 6) for key, value in report["metrics"].items()},
            "latency": {key: round(value, 3) for key, value in report["latency_ms"].items()},
            "ranks": [row["first_hit_rank"] for row in rows],
        }
    result["queries"] = [question for _, question, _, _ in cases]
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
