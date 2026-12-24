"""D4 分组、判分和数据隔离回归，无需 GPU。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from datapilot.grpo import pool, train_grpo as train
from datapilot.grpo.eval_study import trim


class TrainingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = pool.load_pool()

    def test_trim_batch_padding(self):
        self.assertEqual(trim([5, 7, 2, 2], {7, 2}), ([5, 7], True))
        self.assertEqual(trim([5, 6], {7, 2}), ([5, 6], False))

    def test_inputs(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.side_effect = lambda msgs, **kw: msgs[0]["content"]
        rows = train.examples(self.tasks, tokenizer, 42)
        self.assertEqual(rows, train.examples(self.tasks, tokenizer, 42))
        self.assertEqual(len({r["task_id"] for r in rows}), 500)
        for row in rows:
            self.assertEqual(set(row), {"task_id", "prompt"})
            self.assertNotIn("result_hash", row["prompt"])
            self.assertNotIn("SELECT ", row["prompt"])

    def test_interleaved_and_truncated(self):
        a, b = self.tasks[:2]
        tasks = {t["id"]: t for t in (a, b)}
        results = train.score_batch(tasks, [a["id"], b["id"], a["id"], b["id"]],
                                    [a["gold_sql"], "SELECT 999999", a["gold_sql"], b["gold_sql"]],
                                    [[1], [1], [9], [1]], 1, 2)
        self.assertEqual([c["multi"] for c in results], [1, 0, 0, 1])
        self.assertEqual([c["index"] for c in results], list(range(4)))
        self.assertFalse(results[2]["complete"])

    @patch.object(train, "score_batch")
    def test_branch_and_order(self, score):
        score.return_value = [dict(single=1, multi=i % 2, complete=True, tokens=2) for i in range(4)]
        rows = [dict(task_id="a", prompt="Q")]
        state = SimpleNamespace(global_step=0)
        with TemporaryDirectory() as folder:
            for branch, expected in [("single", [1]*4), ("multi", [0, 1, 0, 1])]:
                reward, history = train.make_reward({}, rows, branch, 1, 2, 4, Path(folder))
                with self.assertRaises(ValueError):
                    reward(["Q"]*4, [], [], ["a", "b"]*2, state)
                self.assertEqual(reward(["Q"]*4, ["sql"]*4, [[1]]*4, ["a"]*4, state), expected)
                self.assertEqual(history[0]["mixed"], branch == "multi")

    def test_budget(self):
        import yaml
        cfg = yaml.safe_load(Path("configs/grpo.yaml").read_text(encoding="utf8"))
        study = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf8"))
        opts = train.settings(cfg, study, 5)
        self.assertEqual(opts["generation_batch_size"], 4)
        self.assertEqual(opts["num_generations"], 4)
        self.assertFalse(opts["shuffle_dataset"])
        with self.assertRaises(ValueError):
            train.settings(dict(cfg, gradient_accumulation_steps=2), study, 5)
        with self.assertRaises(ValueError):
            train.settings(cfg, study, 0)

    def test_study_options(self):
        import yaml
        cfg = yaml.safe_load(Path("configs/grpo.yaml").read_text(encoding="utf8"))
        study = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf8"))
        long = train.study_options(cfg, study, "scale")
        self.assertEqual(long["max_steps"], 200)
        self.assertEqual(long["num_generations"], 8)
        self.assertEqual(long["generation_batch_size"], 8)
        self.assertEqual(long["gradient_accumulation_steps"]*long["per_device_train_batch_size"], 8)
        for arm in ("single", "staged", "dynamic"):
            self.assertEqual(train.study_options(cfg, study, arm), dict(long, max_steps=20))

    def test_staged(self):
        for reason, expected in [("TRUNCATED", 0), ("syntax_error", 0), ("timeout", 0),
                                 ("unknown_column", .05), ("column_count", .1), ("row_count", .2)]:
            row = dict(complete=reason != "TRUNCATED", multi=0, single=0,
                       reasons=dict(simple=reason, split=reason))
            self.assertEqual(train.staged_reward(row), expected)
        self.assertEqual(train.staged_reward(dict(row, single=1)), .4)
        self.assertEqual(train.staged_reward(dict(row, single=1, multi=1)), 1)

    @patch.object(train, "score_batch")
    def test_dynamic_rejects_constant_group_before_update(self, score):
        rows = [dict(task_id=k, prompt=k) for k in "abc"]
        state = SimpleNamespace(global_step=0)
        with TemporaryDirectory() as folder:
            fn, accepted = train.make_reward({}, rows, "multi", 1, 2, 8, Path(folder), True)
            for k, rewards in zip("abc", [[0]*8, [1]*8, [0, 1]*4]):
                score.return_value = [dict(multi=v, complete=True, tokens=2) for v in rewards]
                self.assertEqual(fn([k]*8, ["sql"]*8, [[1]]*8, [k]*8, state), rewards)
            self.assertEqual([r["accepted"] for r in fn.attempts], [False, False, True])
            self.assertEqual([r["task_id"] for r in accepted], ["c"])
