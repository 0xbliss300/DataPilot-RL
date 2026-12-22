"""不依赖 GPU 和 Transformers 的版本隔离与训练数据回归测试。"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from datapilot.benchmark import (PREVIOUS_TRAIN_MANIFEST, check_predictions, identity,
                                 sql_tasks, training_tasks)
from datapilot.evaluate import evaluate, format_ex, score
from datapilot.model import resume_index
from datapilot.sft.sft_data import audit, encode_example


class Tokenizer:
    """用字符编号模拟聊天模板，验证掩码和结束标记位置。"""
    eos_token_id = 0

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        prefix = [1, 2, 3]
        if add_generation_prompt:
            return prefix
        return prefix + list(map(ord, messages[1]["content"])) + [0, 10]

    def decode(self, tokens):
        return "".join(map(chr, tokens))


class BenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dev = sql_tasks("dev")
        cls.task = cls.dev[0]
        cls.pred = dict(**identity(cls.task), raw=cls.task["gold_sql"], complete=True)

    def test_ex_percentage(self):
        self.assertEqual(format_ex([{"ex": 1}, {"ex": 0}, {"ex": 0}]), "EX 1/3 (33.33%)")
        self.assertEqual(format_ex([{"ex": 0}]), "EX 0/1 (0.00%)")
        self.assertEqual(format_ex([{"ex": 1}]), "EX 1/1 (100.00%)")

    def test_splits(self):
        self.assertEqual(len(self.dev), 100)
        self.assertEqual(len(sql_tasks("test")), 120)
        self.assertEqual(len(sql_tasks("challenge")), 200)
        self.assertEqual(len(training_tasks()), 1200)
        self.assertEqual(len(training_tasks(grpo=True)), 160)
        self.assertEqual(PREVIOUS_TRAIN_MANIFEST["samples"], 480)
        self.assertTrue(all(t["kind"] == "sql" for t in self.dev))

    def test_mixed_versions_and_order(self):
        for patch in (dict(id="other"), dict(data_version="d2-v1"), dict(seed=123),
                      dict(prompt_hash="old"), dict(manifest_hash="old"), dict(complete="false")):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                check_predictions([self.task], [dict(self.pred, **patch)])
        with self.assertRaises(ValueError):
            check_predictions(self.dev, [self.pred])
        with self.assertRaises(ValueError):
            check_predictions(self.dev, [self.pred, self.pred], partial=True)
        with self.assertRaises(ValueError):
            check_predictions([dict(self.task, question="同编号新题")], [self.pred])

    def test_resume_and_drift(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "dev.jsonl"
            self.assertEqual(resume_index(path, self.dev, False), 0)
            line = json.dumps(self.pred)
            path.write_text(line + "\n", encoding="utf8")
            with self.assertRaises(FileExistsError):
                resume_index(path, self.dev, False)
            self.assertEqual(resume_index(path, self.dev, True), 1)
            with self.assertRaises(ValueError):
                sql_tasks("dev", path.parent)
            path.write_text(line, encoding="utf8")
            with self.assertRaises(ValueError):
                resume_index(path, self.dev, True)

    def test_adapter_resume(self):
        info = dict(adapter="sft-v1", adapter_sha256="a", adapter_config_sha256="b")
        with TemporaryDirectory() as folder:
            path = Path(folder) / "sft.jsonl"
            path.write_text(json.dumps(dict(self.pred, **info)) + "\n", encoding="utf8")
            self.assertEqual(resume_index(path, self.dev, True, info), 1)
            for other in (None, dict(info, adapter_sha256="c"), dict(info, adapter_config_sha256="c")):
                with self.assertRaises(ValueError):
                    resume_index(path, self.dev, True, other)

    def test_invalid_snapshots(self):
        snapshots = self.task["snapshots"]
        for bad in ([], snapshots[:1], snapshots[:1] * 2):
            with self.assertRaises(ValueError):
                score(dict(self.task, snapshots=bad), self.pred)

    def test_replay_uses_raw_prediction(self):
        row = evaluate([self.task], [dict(self.pred, ex=0, snapshots={}, sql="bad")])[0]
        self.assertEqual(row["ex"], 1)
        self.assertEqual(row["sql"], self.task["gold_sql"])

    def test_training_examples(self):
        tasks = training_tasks()
        stats = audit(tasks, Tokenizer())
        self.assertEqual((stats["samples"], stats["distinct_pairs"]), (1200, 1192))
        self.assertEqual(stats["template_families"], 100)
        sample = encode_example(tasks[0], Tokenizer())
        self.assertEqual(sample["labels"][:4], [-100, -100, -100, ord("S")])
        self.assertEqual(sample["labels"][-1], 0)
        self.assertEqual(len(sample["labels"]), len(sample["input_ids"]))
        with self.assertRaises(ValueError):
            encode_example(self.task, Tokenizer())
        with self.assertRaises(ValueError):
            audit([tasks[0], dict(tasks[0], gold_sql="SELECT 0")], Tokenizer())

    def test_reference_errors_stop_scoring(self):
        for field in ("data_hash", "result_hash"):
            first, second = self.task["snapshots"]
            changed = [dict(first, **{field: "unexpected"}), second]
            with self.subTest(field=field), self.assertRaises(ValueError):
                score(dict(self.task, snapshots=changed), self.pred)

    def test_bad_chat_template(self):
        class WrongPrefix(Tokenizer):
            def apply_chat_template(self, messages, tokenize, add_generation_prompt):
                if add_generation_prompt:
                    return [99]
                return super().apply_chat_template(messages, tokenize, add_generation_prompt)

        task = training_tasks()[0]
        with self.assertRaisesRegex(ValueError, "提示不一致"):
            encode_example(task, WrongPrefix())
        tokenizer = Tokenizer()
        tokenizer.eos_token_id = 999999
        with self.assertRaisesRegex(ValueError, "结束标记"):
            encode_example(task, tokenizer)
