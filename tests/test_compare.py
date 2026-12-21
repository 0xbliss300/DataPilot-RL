import unittest

from data.fixtures.sales_eval import executor, QUERY_A, QUERY_B
from data.fixtures.sales_eval import db, EMPTY, MISSING, ASC, DESC
from src.datapilot.compare import CompareSpec, compare
from src.datapilot.executor import ExecutionResult


def table(*rows, columns=("value",), status="ok", truncated=False):
    return ExecutionResult(status, list(columns), list(rows), None, 0, truncated, 1)


class CompareTests(unittest.TestCase):
    def test_empty(self):
        expected = db.execute("double", EMPTY)
        self.assertTrue(compare(expected, expected).matched)
        self.assertEqual(compare(db.execute("double", MISSING), expected).reason, "column_count")
        self.assertFalse(compare(table(), table((1,))).matched)

    def test_order(self):
        a, b = [db.execute("double", sql) for sql in (ASC, DESC)]
        self.assertTrue(compare(a, b).matched)
        self.assertFalse(compare(a, b, CompareSpec(ordered=True)).matched)

    def test_same_length_different_counts(self):
        self.assertFalse(compare(table((1,), (1,), (2,)), table((1,), (2,), (2,))).matched)

    def test_null(self):
        for value in (0, ""):
            self.assertFalse(compare(table((None,)), table((value,))).matched)

    def test_cents(self):
        spec = CompareSpec(cents=(0,))
        correct = table((13500,))
        for sql, match in [(QUERY_A, False), (QUERY_B, True)]:
            self.assertEqual(compare(executor.execute("double", sql), correct, spec).matched, match)
        self.assertFalse(compare(table((13500.0,)), correct, spec).matched)

    def test_ratio_by_key(self):
        spec = CompareSpec(ratios=(1,), key=(0,), abs_tol=0.001)
        def rates(*rows):
            return table(*rows, columns=("id", "rate"))
        ref = rates((1, 0.2), (2, 0.4))
        self.assertTrue(compare(rates((2, 0.4001), (1, 0.2)), ref, spec).matched)
        self.assertFalse(compare(rates((2, 0.41), (1, 0.2)), ref, spec).matched)
        self.assertFalse(compare(rates((1, 0.2), (1, 0.4)), ref, spec).matched)
        with self.assertRaises(ValueError):
            compare(ref, rates((1, 0.2), (1, 0.4)), spec)

    def test_incomplete_results(self):
        for bad in (table(truncated=True), table(status="error"), table(status="rejected")):
            self.assertFalse(compare(bad, table()).matched)
            with self.assertRaises(ValueError):
                compare(table(), bad)
