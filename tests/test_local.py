from __future__ import annotations

import sqlite3
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
from unittest.mock import patch

from src.hymy_rag.io import read_json, write_jsonl
from src.hymy_rag.retrieval import encoder, local
from src.hymy_rag.search import build_index, search_index


class LocalIndexTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.index = self.root / "index.json"
        self.tagged = self.root / "data.jsonl"
        self.rows = [
            {"id": "batch1-1", "source_id": "1", "content": "先补充睡眠", "trigger": "早上学习效率低怎么办",
             "domains": ["健康", "学习"], "type": "方法论", "date": "2025-05-01", "time_sensitivity": "长期"},
            {"id": "batch2-1", "source_id": "1", "content": "学习效率与练习频率有关", "domains": ["学习"], "type": "观点"},
            {"id": "batch3-2", "source_id": "2", "content": "投资前要做好准备", "key_concepts": ["ETF"]},
        ]
        write_jsonl(self.tagged, self.rows)
        build_index(self.tagged, self.index, "local", semantic=False)

    def search(self, text, **kwargs):
        return search_index(self.index, text, backend="local", **kwargs)

    def test_question_and_concepts_retained_across_source_id_collisions(self):
        self.assertEqual(local.index_info(self.index), (3, False))
        self.assertEqual({row["id"] for row in self.search("学习效率")}, {"batch1-1", "batch2-1"})
        self.assertEqual(self.search("早上学习效率低")[0]["field"], "source_question")
        self.assertEqual(self.search("ｅｔｆ")[0]["id"], "batch3-2")
        self.assertEqual(self.search("ｅｔｆ")[0]["field"], "concepts")
        self.assertEqual(self.search("健康")[0]["field"], "concepts")
        for query in ("   ", " （）", "\" -- * ", "noresults998877"):
            self.assertEqual(self.search(query), [])

    def test_fingerprint_tracks_source_replacements_and_legacy_databases(self):
        with patch.object(local.hashlib, "sha256", wraps=local.hashlib.sha256) as digest:
            self.assertTrue(local.is_current(self.index, self.tagged))
            digest.assert_not_called()
            write_jsonl(self.tagged, [{**self.rows[0], "content": "先修复睡眠"}, *self.rows[1:]])
            self.assertFalse(local.is_current(self.index, self.tagged))
            self.assertFalse(local.is_current(self.index, self.tagged))
            digest.assert_called_once()
        write_jsonl(self.tagged, self.rows)
        self.assertTrue(local.is_current(self.index, self.tagged))
        self.assertFalse(local.is_current(self.index, self.root / "missing.jsonl"))
        legacy = self.root / "legacy.json"
        self.assertFalse(local.is_current(legacy, self.tagged))
        with closing(sqlite3.connect(local.local_path(legacy))) as database, database:
            database.execute("CREATE TABLE info (generation TEXT, count INTEGER, model TEXT)")
            database.execute("INSERT INTO info VALUES ('old', 3, '')")
        self.assertFalse(local.is_current(legacy, self.tagged))

    def test_source_changed_mid_build_preserves_previous_index(self):
        with patch.object(local, "_fingerprint", side_effect=["before", "after"]):
            with self.assertRaisesRegex(RuntimeError, "语料发生变化"):
                build_index(self.tagged, self.index, "local", semantic=False)
        self.assertTrue(local.is_current(self.index, self.tagged))

    def test_filters_before_cutoff_and_unknown_dates(self):
        self.assertEqual(self.search("学习", top_k=1, domain="健康", quote_type="方法论",
                                     date_from="2025-04-01", time_sensitivities=["长期"])[0]["id"], "batch1-1")
        self.assertFalse(self.search("学习", date_from="2026-01-01"))
        self.assertFalse(self.search("学习", domains=["健康' OR 1=1 --"]))
        self.assertFalse(self.search("学习", time_sensitivities=["中期"]))

    def test_rebuild_preserves_previous_snapshot_on_failure(self):
        build_index(self.tagged, self.index, "sparse")
        write_jsonl(self.tagged, [self.rows[0], {"content": ""}])
        with self.assertRaises(ValueError):
            build_index(self.tagged, self.index, "local", semantic=False)
        self.assertEqual(len(self.search("学习")), 2)
        write_jsonl(self.tagged, self.rows[2:])
        build_index(self.tagged, self.index, "local", semantic=False)
        self.assertFalse(self.search("学习"))
        self.assertEqual(read_json(self.index)["quote_count"], 3)

    @unittest.skipUnless(encoder.installed(), "local model not installed")
    def test_offline_semantic_rebuild_and_parallel_reads(self):
        try:
            encoder.get_encoder()
        except RuntimeError as error:
            self.skipTest(str(error))
        with patch.object(encoder, "download_model", side_effect=AssertionError):
            build_index(self.tagged, self.index, "local")
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(self.search, ["早上学习效率低"] * 8))
            self.assertTrue(all(result == results[0] for result in results))
            self.assertGreater(results[0][0]["dense_score"], 0)
            write_jsonl(self.tagged, self.rows[2:])
            build_index(self.tagged, self.index, "local")
            self.assertEqual([hit["id"] for hit in self.search("投资")], ["batch3-2"])


class WebTest(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from src.hymy_rag import webapp

        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        root = Path(folder.name)
        self.clipboard = root / "clipboard.md"
        self.history = root / "history.json"
        self.index = root / "quotes.json"
        tagged = root / "tagged.jsonl"
        write_jsonl(tagged, [{"id": "ref-1", "content": "学习要循序渐进", "domains": ["教育"]}])
        build_index(tagged, self.index, "local", semantic=False)
        (root / "meta_thinking.md").write_text("设定" * 500, encoding="utf-8")
        replacement = patch.multiple(webapp, TAGGED=tagged, INDEX=self.index, PERSONA_DIR=root,
                                     HISTORY_PATH=self.history, CLIPBOARD=self.clipboard, RETRIEVAL_BACKEND="local")
        replacement.start()
        self.addCleanup(replacement.stop)
        backend = patch("src.hymy_rag.search.RETRIEVAL_BACKEND", "local")
        backend.start()
        self.addCleanup(backend.stop)
        self.client = TestClient(webapp.create_app())
        self.addCleanup(self.client.close)

    def test_preview_is_read_only_and_generation_is_bounded(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/api/meta").json()["domain_counts"], {"教育": 1})
        request = {"question": "学习", "context": "准备考试", "max_tokens": 100}
        self.assertEqual(self.client.post("/api/search", json=request).json()["retrieved"][0]["id"], "ref-1")
        self.assertFalse(self.clipboard.exists() or self.history.exists())
        result = self.client.post("/api/generate", json=request).json()
        self.assertLessEqual(result["token_estimate"], 100)
        self.assertIn("准备考试", result["markdown"])
        self.assertIn("学习要循序渐进", result["markdown"])
        self.assertIn("ref-1", result["markdown"])
        self.assertEqual(result["markdown"], self.clipboard.read_text(encoding="utf-8"))
        self.assertEqual(read_json(self.history)[0]["question"], "学习")

    def test_reject_invalid_requests_without_writes(self):
        for fields in ({"question": " "}, {"persona": "../escape.md"}, {"max_tokens": 1}, {"top_k": 0}):
            response = self.client.post("/api/generate", json={"question": "学习", **fields})
            self.assertIn(response.status_code, [400, 422])
        self.assertFalse(self.clipboard.exists() or self.history.exists())

    def test_stale_index_cannot_publish_previous_quotes(self):
        write_jsonl(self.index.with_name("tagged.jsonl"), [{"id": "ref-1", "content": "更新后的内容"}])
        for endpoint in ("search", "generate"):
            response = self.client.post(f"/api/{endpoint}", json={"question": "学习"})
            self.assertEqual(response.status_code, 409)
        self.assertFalse(self.clipboard.exists() or self.history.exists())

    def test_failed_save_preserves_both_previous_files(self):
        response = self.client.post("/api/generate", json={"question": "学习", "top_k": 50})
        self.assertEqual(response.status_code, 200)
        previous = read_json(self.history)
        self.assertEqual(previous[0]["retrieved_count"], 1)
        for operation in ("write_json", "write_text"):
            with patch(f"src.hymy_rag.webapp.{operation}", side_effect=OSError("disk full")):
                failed = self.client.post("/api/generate", json={"question": "新问题"})
            self.assertEqual(failed.status_code, 400)
            self.assertEqual(read_json(self.history), previous)
            self.assertEqual(self.clipboard.read_text(encoding="utf-8"), response.json()["markdown"])
