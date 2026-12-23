"""训练侧固定反例、抽样、同批双评分的回归测试。"""
from collections import Counter
from pathlib import Path
from unittest import TestCase

from data.fixtures.controlled import cases, diagnose
from datapilot.grpo.compare import failures
from datapilot.grpo.preflight import K, metadata, paths, select_tasks
from datapilot.grpo.reward_audit import grade, group_stats, validate


class PreflightTests(TestCase):
    def test_controlled_split(self):
        for name, left, right, *_ in cases():
            if name not in {"fanout", "refund_threshold"}:
                continue
            for table in ("orders", "order_items", "products"):
                self.assertEqual(left[table], right[table])
            totals = []
            for data in (left, right):
                amounts = Counter()
                for order, cents in data["refunds"]:
                    amounts[order] += cents
                totals.append(amounts)
            self.assertEqual(*totals)
            self.assertNotEqual(left["refunds"], right["refunds"])
        self.assertEqual(len(diagnose()), 5)

    def test_train_only(self):
        tasks = select_tasks()
        self.assertEqual(tasks, select_tasks())
        self.assertEqual(len(tasks), 20)
        self.assertEqual(len({t["template"] for t in tasks}), 20)
        self.assertTrue(all(t["split"] == "train" and t["grpo"] for t in tasks))

    def test_reject_missing_and_mixed(self):
        task = select_tasks()[0]
        candidates = [dict(index=i, raw="SELECT 1", complete=True) for i in range(K)]
        group = dict(**metadata(task, 0), candidates=candidates)
        validate([task], [group])
        for patch in (dict(candidates=candidates[:-1]), dict(group_seed=0),
                      dict(candidates=candidates[::-1]), dict(data_version="old")):
            with self.assertRaises(ValueError):
                validate([task], [dict(group, **patch)])

    def test_mixed_group_count(self):
        groups = [dict(candidates=[dict(single=int(i < total), multi=int(i < actual))
                                  for i in range(K)]) for total, actual in [(4, 4), (0, 0), (2, 0)]]
        stats = group_stats(groups)
        self.assertEqual(stats["single"], dict(positive=6, all_correct=1, all_wrong=1, mixed=1))
        self.assertEqual(stats["multi"], dict(positive=4, all_correct=1, all_wrong=2, mixed=0))

    def test_restricted_grading(self):
        task = select_tasks()[0]
        rows = [dict(raw=task["gold_sql"], complete=True),
                dict(raw="DELETE FROM orders", complete=True),
                dict(raw=task["gold_sql"], complete=False)]
        graded = grade(task, dict(candidates=rows))["candidates"]
        self.assertEqual([r["multi"] for r in graded], [1, 0, 0])
        self.assertEqual(graded[2]["reasons"]["simple"], "TRUNCATED")

    def test_adapter_binding(self):
        task = select_tasks()[0]
        info = dict(adapter="sft-v2", adapter_sha256="weights", adapter_config_sha256="cfg")
        candidates = [dict(index=i, raw="SELECT 1", complete=True) for i in range(K)]
        group = dict(**metadata(task, 0), **info, candidates=candidates)
        validate([task], [group], info)
        for key in info:
            with self.assertRaises(ValueError):
                validate([task], [group], dict(info, **{key: "changed"}))
        with self.assertRaises(ValueError):
            validate([task], [group])
        with self.assertRaises(ValueError):
            paths(Path("artifacts/base"))
        self.assertEqual(len(set(paths() + paths(Path("artifacts/sft-v1"))
                                 + paths(Path("artifacts/sft-v2")))), 6)

    def test_candidate_denominators(self):
        reasons = dict(simple="unknown_column", split="unknown_column")
        rows = [dict(single=0, multi=0, reasons=reasons), dict(single=1, multi=0),
                dict(single=1, multi=1), dict(single=0, multi=0)]
        stats = group_stats([dict(candidates=rows)])
        self.assertEqual((stats["groups"], stats["candidates"]), (1, 4))
        self.assertEqual((stats["unknown_column"], stats["disagreements"]), (1, 1))

    def test_dev_errors_count_questions(self):
        error = dict(matched=False, reason="unknown_column")
        rows = [dict(ex=1), dict(ex=0, snapshots=dict(simple=error, split=error)),
                dict(ex=0, snapshots=dict(simple=dict(matched=True), split=error))]
        self.assertEqual(failures(rows), {"unknown_column": 2})

    def test_independent_pool(self):
        from datapilot.grpo import pool
        from datapilot.executor import _validate

        tasks = pool.load_pool()
        self.assertEqual(list(pool.generate()), tasks)
        for task in tasks:
            self.assertIsNone(_validate(task["gold_sql"]), task["id"])
        selected = select_tasks(True)
        self.assertEqual(len({t["template"] for t in selected}), 20)
        self.assertEqual(selected, select_tasks(True))
        self.assertEqual(metadata(selected[0], 0)["manifest_hash"], pool.HASH)
        self.assertNotEqual(paths(), paths(independent=True))
        copied = dict(tasks[0], question=select_tasks()[0]["question"])
        with self.assertRaisesRegex(ValueError, "question"):
            pool.validate([copied, *tasks[1:]])
