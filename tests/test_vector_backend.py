from __future__ import annotations

import tempfile
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.hymy_rag.retrieval.vector_backend import SearchFilters, VectorBackend


def point(identifier, quote_id, score, field="content"):
    return SimpleNamespace(
        id=identifier,
        score=score,
        payload={"id": quote_id, "source_id": "1", "field": field},
    )


class VectorRankingTest(unittest.TestCase):
    def setUp(self):
        self.backend = VectorBackend(device="cpu", batch_size=2, dense_weight=0.5, sparse_weight=0.5)

    def test_rrf_combines_fields_without_counting_a_duplicate_rank(self):
        dense = [point(1, "a", -0.1), point(2, "a", -0.2, "trigger_content"), point(3, "b", -0.3)]
        sparse = [point(4, "b", 3000, "trigger_content"), point(5, "c", 2)]
        rows = self.backend._fuse_hits(dense, sparse)
        self.assertEqual([row["id"] for row in rows], ["b", "a", "c"])
        self.assertAlmostEqual(rows[0]["recall_score"], 1 / 5 + 1 / 3)
        self.assertEqual(rows[0]["field"], "trigger_content")
        self.assertEqual(rows[0]["dense_rank"], 2)
        self.assertEqual(rows[0]["sparse_rank"], 1)
        self.assertEqual(rows[0]["dense_score"], -0.3)
        self.assertEqual(rows, self.backend._fuse_hits(dense[::-1], sparse[::-1]))

    def test_trigger_and_answer_reranked_once_per_unique_pair_before_rounding(self):
        self.backend._reranker = Mock()
        self.backend._reranker.compute_score.return_value = [0.30101, 0.30102]
        candidates = [
            {"id": "a", "source_question": "why", "content": "same", "recall_score": 0.3},
            {"id": "b", "trigger": "why", "content": "same", "recall_score": 0.2},
            {"id": "c", "content": "other", "recall_score": 0.1},
        ]
        rows = self.backend._rerank("query", candidates)
        self.assertEqual([row["id"] for row in rows], ["c", "a", "b"])
        self.backend._reranker.compute_score.assert_called_once_with(
            [("query", "原问题：why\n回答：same"), ("query", "other")]
        )

    def test_concurrent_cache_reuses_ranking_and_isolates_results(self):
        rows = [{"domains": ["work"]}, {"domains": ["education"]}]
        with patch.object(self.backend, "_search", return_value=rows) as retrieve:
            with ThreadPoolExecutor(max_workers=4) as pool:
                results = list(pool.map(self.backend.search, ["test"] * 10))
            results[0][0]["domains"].clear()
            self.assertEqual(self.backend.search(" test ", top_k=1), rows[:1])
            self.assertEqual(self.backend.search(""), [])
            self.assertEqual(self.backend.search("test", top_k=0), [])
            self.assertEqual(retrieve.call_count, 1)
            self.backend.search("test", filters=SearchFilters(domains=["work"]))
            self.assertEqual(retrieve.call_count, 2)


def encode(texts, **kwargs):
    scores = [0.2 if "target" in text else 1.0 for text in texts]
    return {
        "dense_vecs": [array("f", [score, 1 - score]) for score in scores],
        "lexical_weights": [{"3": score} for score in scores],
    }


@unittest.skipUnless(find_spec("qdrant_client") and find_spec("tqdm"), "Requires qdrant-client and tqdm")
class VectorQdrantTest(unittest.TestCase):
    def setUp(self):
        from qdrant_client import QdrantClient

        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.backend = VectorBackend(
            db_path=Path(temporary.name), device="cpu", batch_size=2, recall_top_k=1,
            dense_weight=0.7, sparse_weight=0.3,
        )
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.backend._client = self.client
        self.backend._embedder = Mock()
        self.backend._embedder.encode.side_effect = encode
        self.backend._reranker = Mock()
        self.backend._reranker.compute_score.side_effect = lambda pairs: [1.0] * len(pairs)

    def test_both_channels_filter_before_candidate_cutoff(self):
        target = {"id": "right", "content": "target", "domains": ["work"], "type": "tip", "date": "2026-02-01"}
        distractors = [
            {"domains": ["other"]}, {"type": "other"}, {"time_sensitivity": "short"},
            {"date": "unknown"}, {"date": "2026-01-31"},
        ]
        rows = [
            {**target, "id": str(position), "content": "query", **overrides}
            for position, overrides in enumerate(distractors)
        ]
        self.backend.rebuild_index([*rows, target])
        filters = SearchFilters(
            domains=["education", "work"], quote_types=["tip"],
            date_from="2026-02-01", time_sensitivities=["unknown"],
        )
        result = self.backend.search("query", top_k=1, filters=filters)[0]
        self.assertEqual((result["id"], result["dense_rank"], result["sparse_rank"]), ("right", 1, 1))
        filters.domains = ["education"]
        self.assertFalse(self.backend.search("query", top_k=1, filters=filters))
        self.backend._reranker.compute_score.assert_called_once()
        self.assertEqual(self.backend._embedder.encode.call_count, 2)
        self.assertEqual(self.backend._embedder.encode.call_args_list[0].kwargs["batch_size"], 2)

    def test_legacy_migration_and_failed_rebuild_preserve_valid_index(self):
        from qdrant_client import models

        name = self.backend.collection_name
        self.client.create_collection(name, vectors_config={"dense": models.VectorParams(size=2, distance=models.Distance.COSINE)})
        self.backend.rebuild_index([{"id": "a", "content": "first", "trigger": "why"}])
        self.assertEqual(self.backend.search("query")[0]["id"], "a")
        self.assertEqual(self.client.count(name).count, 2)
        with self.assertRaises(ValueError):
            self.backend.rebuild_index([])
        self.backend._embedder.encode.side_effect = [encode(["a"] * 32), RuntimeError("interrupted")]
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            self.backend.rebuild_index([{"id": str(number), "content": str(number)} for number in range(33)])
        self.assertEqual(len(self.client.get_collections().collections), 1)
        self.backend._embedder.encode.side_effect = encode
        self.assertEqual(self.backend.search("uncached")[0]["id"], "a")
        self.backend.rebuild_index([{"id": "new", "content": "second"}])
        self.assertEqual(self.backend.search("query")[0]["id"], "new")
        self.assertEqual(len(self.client.get_collections().collections), 1)
        self.assertEqual(self.client.count(name).count, 1)

    def test_failed_alias_switch_keeps_old_results_and_cleans_staging(self):
        self.backend.rebuild_index([{"id": "old", "content": "first"}])
        with patch.object(self.client, "update_collection_aliases", return_value=False):
            with self.assertRaises(RuntimeError):
                self.backend.rebuild_index([{"id": "new", "content": "second"}])
        self.assertEqual(len(self.client.get_collections().collections), 1)
        self.assertEqual(self.backend.search("query")[0]["id"], "old")
