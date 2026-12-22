"""训练侧固定反例、抽样、同批双评分的回归测试。"""
from collections import Counter
from unittest import TestCase

from data.fixtures.controlled import cases, diagnose
from datapilot.grpo.preflight import K, metadata, select_tasks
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
