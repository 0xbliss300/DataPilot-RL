"""纯 CPU 验证正式评测切分绑定、模板族 bootstrap 与汇总统计。"""
import unittest

from datapilot.benchmark import check_split_predictions, split_identity, sql_tasks
from datapilot.eval_release import cluster_bootstrap_diff, load_eval_config, summarize_model


class EvalReleaseTests(unittest.TestCase):
    def test_split_identity_guards(self):
        test_task = sql_tasks("test")[0]
        chal_task = sql_tasks("challenge")[0]
        pred = dict(**split_identity(test_task, "test"), raw=test_task["gold_sql"], complete=True)
        check_split_predictions([test_task], [pred], "test")
        # 禁止将 test 预测混作 challenge 预测
        with self.assertRaises(ValueError):
            check_split_predictions([chal_task], [pred], "challenge")
        with self.assertRaises(ValueError):
            split_identity(test_task, "challenge")
        with self.assertRaises(ValueError):
            split_identity(test_task, "train")

    def test_eval_config_matches_study(self):
        cfg = load_eval_config()
        self.assertEqual(cfg["splits"], ["test", "challenge"])
        self.assertEqual([m["id"] for m in cfg["models"]], ["B", "G", "C"])
        self.assertEqual(cfg["bootstrap"]["repetitions"], 2000)

    def test_cluster_bootstrap_and_summary(self):
        rows_a = [
            dict(id="t-1", template="f1", ex=1, raw="SELECT 1", complete=True, elapsed_ms=10, tokens=5,
                 snapshots=dict(simple=dict(matched=True, reason="match"),
                                split=dict(matched=True, reason="match"),
                                held=dict(matched=True, reason="match"))),
            dict(id="t-2", template="f2", ex=0, raw="SELECT 2", complete=True, elapsed_ms=20, tokens=6,
                 snapshots=dict(simple=dict(matched=True, reason="match"),
                                split=dict(matched=False, reason="value_or_order"),
                                held=dict(matched=False, reason="value_or_order"))),
        ]
        rows_b = [
            dict(rows_a[0], ex=0, raw="SELECT 0"),
            dict(rows_a[1], ex=0, raw="SELECT 2"),
        ]
        diff = cluster_bootstrap_diff(rows_a, rows_b, repetitions=200, seed=42)
        self.assertAlmostEqual(diff["diff"], 0.5)
        self.assertEqual(diff["a_only_ids"], ["t-1"])
        self.assertEqual(diff["b_only_ids"], [])
        self.assertEqual(diff["text_changed"], 1)
        self.assertLessEqual(diff["ci_low"], diff["diff"])
        self.assertGreaterEqual(diff["ci_high"], diff["diff"])

        summary = summarize_model(rows_a)
        self.assertEqual(summary["ex"], 1)
        self.assertEqual(summary["simple_ok"], 2)
        self.assertEqual(summary["false_pos"], 1)
        self.assertEqual(summary["failure_reasons"], {"split:value_or_order": 1})


if __name__ == "__main__":
    unittest.main()
