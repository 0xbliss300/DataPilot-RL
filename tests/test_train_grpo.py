"""D4 分组、判分和数据隔离回归，无需 GPU。"""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from datapilot.grpo import pool, train_grpo as train


class TrainingTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tasks = pool.load_pool()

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
