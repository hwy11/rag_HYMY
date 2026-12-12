from __future__ import annotations

import json
import tempfile
import unittest
from datetime import date
from pathlib import Path
from unittest.mock import patch

from src.hymy_rag.cleaning import load_clean_quotes, load_clean_quotes_report
from src.hymy_rag.distill import export_corpora, export_domain_corpora, export_master_corpus
from src.hymy_rag.io import count_jsonl, merge_jsonl_by_id, read_json, read_jsonl, write_json, write_jsonl
from src.hymy_rag.package import build_prompt_package, estimate_tokens
from src.hymy_rag.tagging import (
    ACTIVE_BATCH_MANIFEST,
    TaggedImportError,
    TaggingConfigError,
    import_tagged,
    make_batches,
    tag_single_batch,
)


class IngestPipelineTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.raw = self.root / "raw.json"
        self.clean = self.root / "clean.jsonl"
        self.tagged = self.root / "tagged"
        self.batches = self.root / "batches"
        self.prompt = Path(__file__).resolve().parents[1] / "prompts" / "tagging_prompt.md"

    def test_identical_short_answers_keep_context_and_unique_ids(self) -> None:
        reply = {"id": 0, "question": "最近应该考虑换一份工作吗？", "answer": "可以"}
        write_json(self.raw, [reply, dict(reply, question="现在应该换一座城市生活吗？"), reply])
        report = load_clean_quotes_report([self.raw])
        self.assertEqual(report.dedup_counts["exact_duplicate"], 1)
        first, second = report.quotes
        self.assertEqual(first.id, "raw-0")
        self.assertEqual(second.source_id, "0")
        self.assertTrue(second.id.startswith("raw-0~"))
        self.assertEqual(report.quotes, load_clean_quotes([self.raw]))

    def test_small_edits_reversing_advice_or_changing_amounts_survive(self) -> None:
        answer = "根据目前家庭的实际条件，建议每个月拿出家庭收入的30%用来还贷，其余用来储蓄和消费。"
        variants = [answer, answer.replace("30%", "50%"), answer.replace("建议", "不建议"), "……", "！！！"]
        write_json(self.raw, [{"id": index, "content": text} for index, text in enumerate(variants)])
        quotes = load_clean_quotes([self.raw], filter_level="none")
        self.assertEqual([quote.content for quote in quotes], variants)

    def test_import_keeps_distinct_records_but_not_duplicate_exports(self) -> None:
        entry = {"id": "same", "source_id": 0, "content": "原始回答", "trigger": "原始问题"}
        write_json(self.raw, [entry, dict(entry, trigger="另一问题"), dict(entry, content="补充回答"), entry])
        result = import_tagged([self.raw], self.clean)
        self.assertEqual(result.count, 3)
        rows = read_jsonl(self.clean)
        self.assertEqual(len({row["id"] for row in rows}), 3)
        self.assertEqual(rows[0]["id"], "same")
        self.assertEqual(rows[0]["source_id"], "0")
        self.assertEqual(rows[1]["source_question"], "另一问题")
        self.assertEqual(count_jsonl(self.clean), 3)

    def test_failed_import_never_publishes_a_partial_snapshot(self) -> None:
        original = [{"id": "saved", "content": "已有记录"}]
        write_jsonl(self.clean, original)
        for data, error in [([], TaggedImportError), ([*original, {"id": 1}], ValueError)]:
            with self.subTest(error=error):
                write_json(self.raw, data)
                with self.assertRaises(error):
                    import_tagged([self.raw], self.clean)
                self.assertEqual(read_jsonl(self.clean), original)
                self.assertEqual(set(self.root.iterdir()), {self.clean, self.raw})

    def test_merge_updates_old_records_and_retains_collisions_within_import(self) -> None:
        write_jsonl(self.clean, [{"id": "same", "content": "旧版"}, {"id": "other", "content": "不变"}])
        replacement = {"id": "same", "content": "修订版", "source_question": "问题一"}
        variant = dict(replacement, source_question="问题二")
        write_json(self.raw, [replacement, variant, replacement])
        result = import_tagged([self.raw], self.clean, merge=True)
        self.assertEqual((result.count, result.added_count, result.updated_count), (3, 1, 1))
        rows = read_jsonl(self.clean)
        self.assertEqual([row["content"] for row in rows], ["修订版", "不变", "修订版"])
        self.assertTrue(rows[-1]["id"].startswith("same~"))
        repeated = import_tagged([self.raw], self.clean, merge=True)
        self.assertEqual((repeated.count, repeated.added_count, repeated.updated_count), (3, 0, 2))
        self.assertEqual(read_jsonl(self.clean), rows)
        write_json(self.raw, [])
        with self.assertRaises(TaggedImportError):
            import_tagged([self.raw], self.clean, merge=True)
        self.assertEqual(read_jsonl(self.clean), rows)

    def test_merge_respects_custom_key_and_numeric_zero(self) -> None:
        write_jsonl(self.clean, [{"ref": 0, "content": "旧版"}])
        updated = {"ref": "0", "content": "新版"}
        self.assertEqual(merge_jsonl_by_id(self.clean, iter([updated, {}]), id_field="ref"), [updated])

    def test_optional_context_and_legacy_template_keep_question_and_source(self) -> None:
        persona = self.root / "meta_thinking.md"
        persona.write_text("设定" * 500, encoding="utf-8")
        template = self.root / "template.md"
        result = {"id": "quote-7", "source_question": "原题", "trigger": "备用", "content": "正文"}
        args = ("问题", [result], template, self.root, self.root / "package.md")
        prefix = "{persona}\n{retrieved_quotes}\n{question}"
        template.write_text(prefix + "{context_block}", encoding="utf-8")
        package = build_prompt_package(*args[:4], output_path=None, current_context="  ")
        self.assertFalse(args[-1].exists())
        self.assertNotIn("当下处境", package)
        self.assertIn("原问题：原题", package)
        self.assertNotIn("备用", package)
        limited = build_prompt_package(*args, current_context=" 背景 ", max_tokens=100)
        self.assertIn("出处:quote-7", limited)
        self.assertIn("问题\n\n---\n\n# 当下处境\n\n背景", limited)
        self.assertLessEqual(estimate_tokens(limited), 100)
        template.write_text(prefix + "\n{current_date}\n{current_context}", encoding="utf-8")
        legacy = build_prompt_package(*args, current_context="背景", max_tokens=100)
        self.assertIn(f"问题\n{date.today().isoformat()}\n背景", legacy)
        self.assertIn("出处:quote-7", legacy)
        self.assertLessEqual(estimate_tokens(legacy), 100)

    def test_dry_run_does_not_delete_or_create_any_files(self) -> None:
        original = {"id": "one", "content": "回答", "domains": ["学习"], "type": "方法论"}
        write_jsonl(self.clean, [original])
        write_json(self.tagged / "pending_01_batch_001_tagged.json", [original])
        summary = make_batches(self.clean, self.batches, self.prompt, 1, True, True, self.tagged)
        self.assertFalse(self.batches.exists())
        self.assertEqual(summary["input_tokens_estimate"], 0)
        self.assertEqual(summary["record_count"], 0)
        write_json(self.batches / ACTIVE_BATCH_MANIFEST, {"batch_files": ["pending_01_batch_001.json"]})
        write_json(self.batches / "pending_01_batch_001.json", [original])
        before = {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()}
        make_batches(self.clean, self.batches, self.prompt, 1, dry_run=True, tagged_dir=self.tagged)
        self.assertEqual(before, {path: path.read_bytes() for path in self.root.rglob("*") if path.is_file()})

    def test_incremental_batches_match_the_record_not_just_the_id(self) -> None:
        original = {"id": "shared", "content": "相同的回答", "source_question": "原问题", "domains": ["学习"], "type": "方法论"}
        changed = {"id": "shared", "content": "相同的回答", "trigger": "另一个问题"}
        existing = self.tagged / "pending_01_batch_001_tagged.json"
        write_json(existing, [original])
        write_jsonl(self.clean, [original, changed])
        summary = make_batches(self.clean, self.batches, self.prompt, 1, skip_existing=True, tagged_dir=self.tagged)
        self.assertEqual(summary["record_count"], 1)
        self.assertEqual(read_json(existing), [original])
        batch_name, = read_json(self.batches / ACTIVE_BATCH_MANIFEST)["batch_files"]
        self.assertNotEqual(batch_name, "pending_01_batch_001.json")
        row, = read_json(self.batches / batch_name)
        self.assertTrue(row["id"].startswith("shared~"))
        write_json(self.tagged / "new_tagged.json", [{**original, **row, "source_question": row["trigger"]}])
        rerun = make_batches(self.clean, self.batches, self.prompt, 1, skip_existing=True, tagged_dir=self.tagged)
        self.assertEqual(rerun["batch_count"], 0)

    @patch("src.hymy_rag.tagging._call_remote_tagger")
    def test_remote_batch_uses_question_and_preserves_model_type(self, remote) -> None:
        question = "请问建议先准备哪项考试？"
        row = {"id": "one", "content": "有一次我在学校门口碰到了以前的同学。", "source_question": question}
        write_json(self.raw, [row])
        remote.return_value = ([{"id": "one", "type": "故事案例", "domains": ["教育"]}], {})
        output = self.tagged / "result.json"
        args = (self.raw, self.prompt, output, "", "", "")
        tag_single_batch(*args)
        payload = json.loads(remote.call_args.kwargs["user_prompt"].splitlines()[-1])
        self.assertEqual(payload[0]["trigger"], question)
        self.assertEqual(read_json(output)[0]["type"], "故事案例")
        self.assertTrue(tag_single_batch(*args).skipped_existing)
        write_json(self.raw, [dict(row, content="内容已经变化")])
        with self.assertRaises(TaggingConfigError):
            tag_single_batch(*args)
        write_json(self.raw, [row, dict(row, content="同一批次重复 ID")])
        with self.assertRaisesRegex(TaggingConfigError, "重复 id"):
            tag_single_batch(*args)
        write_json(self.raw, [row])
        write_json(output, [row])
        with self.assertRaisesRegex(TaggingConfigError, "不匹配"):
            tag_single_batch(*args)
        remote.assert_called_once()

    def test_one_pass_distillation_matches_separate_exports(self) -> None:
        quote = {"id": "same", "content": "一条回答", "trigger": "原问题", "type": "方法论", "domains": ["职业", "教育"]}
        write_jsonl(self.clean, [quote, dict(quote, type="故事案例")])
        combined = self.root / "combined"
        separate = self.root / "separate"
        self.assertEqual(export_corpora(self.clean, combined), (2, 1))
        export_domain_corpora(self.clean, separate)
        export_master_corpus(self.clean, separate / "_master.md")
        for path in combined.glob("*.md"):
            self.assertEqual(path.read_bytes(), (separate / path.name).read_bytes())
        self.assertIn("原问题：原问题", (combined / "教育.md").read_text(encoding="utf-8"))
