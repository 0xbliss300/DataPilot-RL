import unittest
from dataclasses import replace
from unittest.mock import patch

from data.fixtures.registry import Purpose, REGISTRY, register
from data.fixtures.sales_eval import DATABASES
from data.fixtures.verify import verify
from src.datapilot.executor import Executor


class AcceptanceTests(unittest.TestCase):
    def test_file_pipeline(self):
        report = verify()
        rows = report["scores"]
        self.assertEqual(rows["A"]["scores"], [0, 1, 0])
        self.assertEqual(rows["B"]["scores"], [1, 1, 1])
        self.assertEqual([rows[k]["reward"] for k in ("A", "B", "write")], [0, 1, 0])
        self.assertEqual(rows["write"]["attempts"], 0)
        self.assertEqual(set(report["counterexamples"]),
                         {"fanout", "lost_row", "month_end", "equal_paid"})
        for pair in report["counterexamples"].values():
            self.assertNotEqual(pair["correct"], pair["incorrect"])

    def test_data_separation(self):
        self.assertEqual(set(DATABASES), {"double", "single", "both"})
        for role in (Purpose.PROBE, Purpose.AUDIT, Purpose.HIDDEN):
            self.assertTrue(DATABASES.keys().isdisjoint(REGISTRY[role]))
        item = REGISTRY[Purpose.REWARD]["double"]
        with self.assertRaises(ValueError):
            register({Purpose.REWARD: [item], Purpose.HIDDEN: [
                replace(item, db_id="copy", refunds=item.refunds[::-1])]})

    def test_ast_before_process(self):
        executor = Executor({"db": "unused.sqlite"})
        with patch("subprocess.run") as run:
            for sql in ["WITH x AS (SELECT 1) DELETE FROM orders",
                        "SELECT 1; SELECT 2", "ATTACH 'x' AS foo", "DROP TABLE refunds"]:
                r = executor.execute("db", sql)
                self.assertEqual((r.status, r.attempts), ("rejected", 0))
            run.assert_not_called()
