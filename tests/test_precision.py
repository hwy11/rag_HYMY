from __future__ import annotations

import os
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

from src.hymy_rag import config
from src.hymy_rag.io import read_json
from src.hymy_rag.retrieval import precision
from src.hymy_rag.search import search_index


class AcceleratorTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(config._detect_device.cache_clear)

    def test_auto_and_explicit_devices(self):
        torch = Mock()
        with patch.dict(sys.modules, torch=torch), patch.dict(os.environ, HYMY_DEVICE="auto"):
            for cuda, mps, expected in ((True, True, "cuda"), (False, True, "mps"), (False, False, "cpu")):
                torch.cuda.is_available.return_value = cuda
                torch.backends.mps.is_available.return_value = mps
                config._detect_device.cache_clear()
                self.assertEqual(config._detect_device(), expected)
            config._detect_device.cache_clear()
            os.environ["HYMY_DEVICE"] = "cuda"
            with self.assertRaisesRegex(RuntimeError, "CUDA"):
                config._detect_device()
            os.environ["HYMY_DEVICE"] = "not-a-device"
            with self.assertRaises(ValueError):
                config._detect_device()

    def test_cuda_retry_keeps_all_candidates_in_order(self):
        ranker = object.__new__(precision.Reranker)
        ranker.device = "cuda"
        ranker.batch_limit = 8
        ranker.prefix = ranker.suffix = []
        ranker.torch = Mock()
        ranker.torch.cuda.OutOfMemoryError = MemoryError
        ranker.torch.inference_mode.return_value = nullcontext()
        ranker.tokenizer = Mock(return_value={"input_ids": [[1], [2, 2, 2], [3, 3]]})
        ranker._forward = Mock(side_effect=[MemoryError(), [2.0], [3.0], [1.0]])
        self.assertEqual(ranker.score("查询", ("甲", "乙", "丙")), (1.0, 2.0, 3.0))
        self.assertEqual(ranker.batch_limit, 1)


class PrecisionTest(unittest.TestCase):
    def test_long_context_constraints_reach_both_recall_and_reranking(self):
        self.assertEqual(precision.context_excerpt("怎么选", " 刚毕业 "), "刚毕业")
        self.assertEqual(precision.context_excerpt("怎么选", "  "), "")
        query = "求职经历" * 150 + "怎么选工作？"
        with (
            patch("src.hymy_rag.search.local.index_info", return_value=(1, True)),
            patch("src.hymy_rag.search.local.search", return_value=[{"id": "a", "content": "答复", "score": 1}]) as recall,
            patch.object(precision, "_scores", return_value=(1.0,)) as scores,
        ):
            for city in ("北京", "上海"):
                constraint = f"必须在{city}，预算不超过5000元"
                context = "甲" * 400 + constraint + "乙" * 400
                excerpt = precision.context_excerpt(query, context)
                self.assertLessEqual(len(excerpt), precision.CONTEXT_LIMIT)
                self.assertIn(constraint, excerpt)
                search_index(Path("index.json"), query, 1, backend="max", context=context)
                self.assertIn(constraint, recall.call_args.args[1][:64])
                self.assertIn(constraint, scores.call_args.args[0])

    def test_max_reuses_filters_and_context_and_scores_each_unique_passage_once(self):
        primary = {"id": "a", "source_id": "1", "content": "答复", "score": 1.2}
        secondary = {**primary, "id": "b", "source_question": "原题", "score": 0.6}
        with (
            patch("src.hymy_rag.search.local.index_info", return_value=(3, True)),
            patch("src.hymy_rag.search.local.search", side_effect=[[primary, {**primary, "id": "c"}],
                                                                  [primary, secondary]]) as recall,
            patch.object(precision, "_scores", return_value=(-4.0, 4.0)) as scores,
        ):
            results = search_index(Path("index.json"), "工作", 1, backend="max", domain="职业", context="刚毕业")
        self.assertEqual(results[0]["id"], "b")
        self.assertEqual(results[0]["candidate_count"], 3)
        self.assertEqual(results[0]["recall_rank"], 3)
        self.assertEqual(len(scores.call_args.args[1]), 2)
        self.assertIn("原题", scores.call_args.args[1][1])
        self.assertIn("刚毕业", scores.call_args.args[0])
        for call in recall.call_args_list:
            self.assertEqual(call.args[3], ["职业"])
        self.assertNotIn("final_score", primary)

    def test_max_never_silently_falls_back_to_lexical_only(self):
        with patch("src.hymy_rag.search.local.index_info", return_value=(10, False)):
            with self.assertRaisesRegex(RuntimeError, "语义索引"):
                search_index(Path("index.json"), "职业", backend="max")

    def test_web_fast_override_and_max_history(self):
        from fastapi.testclient import TestClient
        from src.hymy_rag import webapp

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(webapp, "HISTORY_PATH", Path(tmp) / "history.json"),
            patch.object(webapp, "CLIPBOARD", Path(tmp) / "clipboard.md"),
            patch.object(webapp, "is_current", return_value=True),
            patch.object(webapp, "build_prompt_package", return_value="package"),
            patch.object(webapp, "search_index", return_value=[{"id": "a", "content": "正文"}]) as search,
            patch.object(precision, "device_label", return_value="MPS"),
            TestClient(webapp.create_app(default_max=True)) as client,
        ):
            request = {"question": "工作", "context": "毕业"}
            result = client.post("/api/generate", json=request).json()
            self.assertEqual(result["device"], "MPS")
            self.assertEqual(search.call_args.kwargs["context"], "毕业")
            self.assertEqual(read_json(webapp.HISTORY_PATH)[0]["backend"], "max")
            result = client.post("/api/search", json={**request, "backend": "local"}).json()
            self.assertEqual(result["backend"], "local")
            self.assertIsNone(result["device"])
            self.assertEqual(client.post("/api/search", json={**request, "backend": "bogus"}).status_code, 422)
