from __future__ import annotations

import io
import json
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import export_comparison
from scripts.run_retrieval_eval import evaluate


class EvaluationTest(unittest.TestCase):
    def test_context_reaches_backend_and_must_match_across_reports(self):
        case = {"id": "city", "query": "在哪里工作", "context": "留在上海", "ideal_ids": ["target"]}
        with patch("scripts.run_retrieval_eval.search_index", return_value=[]) as search:
            report = evaluate([case], Path("index.json"), "max", top_k=8)
        self.assertEqual(search.call_args.kwargs["context"], case["context"])
        self.assertEqual(report["queries"][0]["context"], case["context"])
        sparse = json.dumps({**report, "backend": "sparse"})
        local = json.dumps({**report, "backend": "local"})
        args = ["export_comparison.py", "sparse.json", "local.json", "--quote-count", "1"]
        with (
            patch("sys.argv", args),
            patch.object(Path, "read_text", side_effect=[sparse, local]),
            patch.object(Path, "write_text") as output,
        ):
            export_comparison.main()
            self.assertNotIn(case["context"], output.call_args.args[0])
        report["queries"][0]["context"] = "留在北京"
        with (
            patch("sys.argv", [*args, "--max", "max.json"]),
            patch("sys.stderr", new_callable=io.StringIO) as error,
            patch.object(Path, "read_text", side_effect=[sparse, local, json.dumps(report)]),
            patch.object(Path, "write_text") as output,
            self.assertRaises(SystemExit),
        ):
            export_comparison.main()
        output.assert_not_called()
        self.assertIn("背景", error.getvalue())

    def test_unique_ids_and_partial_recall(self) -> None:
        rows = [
            {"id": "first", "query": "提问一", "ideal_ids": ["a", "b"], "domains": ["职业"]},
            {"id": "second", "query": "提问二", "ideal_ids": ["b"]},
            {"id": "third", "query": "提问三", "ideal_source_ids": ["7"]},
            {"id": "fourth", "query": "提问四", "ideal_source_ids": []},
        ]
        wrong = {"id": "other", "source_id": "7"}
        first = {"id": "a", "source_id": "7"}
        second = {"id": "b", "source_id": "7"}
        results = [[wrong, first, first, second], [first], [wrong], []]
        with (
            patch("scripts.run_retrieval_eval.search_index", side_effect=results) as search,
            patch("scripts.run_retrieval_eval.perf_counter", side_effect=[0, 3, 4, 5, 6, 10, 11, 13]),
        ):
            report = evaluate(rows, Path("index.json"), "local", top_k=3, use_domains=True)

        self.assertEqual(search.call_args_list[0].kwargs["domains"], ["职业"])
        self.assertEqual(report["labelled"], 3)
        self.assertEqual(report["queries"][0]["first_hit_rank"], 2)
        self.assertIsNone(report["queries"][1]["first_hit_rank"])
        self.assertIsNone(report["queries"][3]["recall"])
        self.assertEqual(report["metrics"], {"hit@1": 1 / 3, "hit@3": 2 / 3, "recall@3": 0.5, "mrr@3": 0.5})
        self.assertEqual(report["latency_ms"], {"first": 3000, "p50": 2500, "p95": 4000})

    def test_unlabelled_queries_only_report_latency_and_results(self) -> None:
        rows = [{"id": "seed", "query": "示例", "domains": ["消费"], "ideal_source_ids": []}]
        with patch("scripts.run_retrieval_eval.search_index", return_value=[]) as search:
            report = evaluate(rows, Path("index.json"), "sparse", top_k=8)
        self.assertEqual(search.call_args.kwargs["domains"], [])
        self.assertEqual(report["metrics"], {})
        self.assertEqual(report["labelled"], 0)
        self.assertEqual(report["latency_ms"]["first"], report["latency_ms"]["p95"])


if __name__ == "__main__":
    unittest.main()
