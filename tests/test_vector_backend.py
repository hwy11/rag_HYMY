from __future__ import annotations

import tempfile
import unittest
from array import array
from concurrent.futures import ThreadPoolExecutor
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from src.hymy_rag.io import read_json, write_json, write_jsonl
from src.hymy_rag.retrieval.vector_backend import SearchFilters, VectorBackend
from src.hymy_rag.search import build_index


def point(identifier, quote_id, score, field="content"):
    return SimpleNamespace(
        id=identifier,
        score=score,
        payload={"id": quote_id, "source_id": "1", "field": field},
    )


class IncrementalMetadataTest(unittest.TestCase):
    def test_append_reads_the_vector_manifest_not_sparse_json(self):
        with tempfile.TemporaryDirectory() as folder, patch("src.hymy_rag.search._get_vector_backend") as backend:
            index = Path(folder) / "index.json"
            tagged = Path(folder) / "tagged.jsonl"
            write_json(index, {"backend": "sparse"})
            first = {"id": "a", "content": "回答一"}
            second = {"id": "b", "content": "回答二"}
            write_jsonl(tagged, [first])
            report = SimpleNamespace(point_count=2, total_seconds=1, encode_seconds=1, points_per_second=2,
                                     disk_usage_bytes=10, peak_vram_bytes=0, device="cpu", collection_name="quotes")
            backend.return_value.rebuild_index.return_value = report
            backend.return_value.append_index.return_value = report
            build_index(tagged, index, "vector")
            write_jsonl(tagged, [first, second])
            added = build_index(tagged, index, "vector", incremental=True)
            duplicate = build_index(tagged, index, "vector", incremental=True)
            backend.return_value.append_index.assert_called_once_with([second])
            self.assertEqual((added.point_count, added.added_quote_count), (4, 1))
            self.assertEqual((duplicate.point_count, duplicate.added_quote_count), (4, 0))
            self.assertEqual(read_json(index), {"backend": "sparse"})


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

    def test_trigger_first_weights_apply_to_fusion_and_unique_rerank_pairs(self):
        trigger = point(1, "a", 0.8, "trigger")
        combined = point(2, "a", 1.0, "trigger_content")
        for hit in (trigger, combined):
            hit.payload.update(trigger="why", content="answer")
        post = point(3, "post", 0.5)
        post.payload.update(content="post", is_original_post=True)
        rows = self.backend._fuse_hits([combined, trigger, post], [trigger])
        self.assertEqual([row["field"] for row in rows], ["trigger", "content"])
        self.assertAlmostEqual(rows[0]["recall_score"], 0.7 * (1 / 5 + 1 / 3) + 0.3 / 3)
        self.assertAlmostEqual(rows[1]["recall_score"], 1.25 / 7)
        self.backend._reranker = Mock()
        self.backend._reranker.compute_score.return_value = [1.0, 0.5, 0.8]
        ranked = self.backend._rerank("query", [*rows, {**rows[0], "id": "second"}])
        self.assertEqual([row["rerank_score"] for row in ranked], [1.0, 0.85, 0.85])
        self.backend._reranker.compute_score.assert_called_once_with(
            [("query", "why"), ("query", "why [SEP] answer"), ("query", "post")]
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

    def test_append_reuses_collection_and_invalidates_cached_results(self):
        self.assertEqual(self.backend.append_index([]).point_count, 0)
        first = {"id": "old", "source_id": "1", "content": "post"}
        self.assertEqual(self.backend.append_index([first]).point_count, 1)
        self.assertEqual(len(self.backend.search("query")), 1)
        reply = {"id": "new", "source_id": "1", "content": "reply", "trigger": "why"}
        report = self.backend.append_index([reply])
        self.assertEqual((report.quote_count, report.point_count), (1, 2))
        self.assertEqual(self.backend._embedder.encode.call_args.args[0], ["why", "why [SEP] reply"])
        self.assertEqual({row["id"] for row in self.backend.search("query")}, {"old", "new"})
        self.backend.append_index([reply])
        self.assertEqual(self.client.count(self.backend.collection_name).count, 3)
        self.assertEqual(len(self.client.get_collections().collections), 1)
