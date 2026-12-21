import unittest
from unittest.mock import Mock

from data.fixtures.sales_eval import BAD_COLUMN, DATABASES, QUERIES, WRITE, executor
from data.fixtures.sales import DETAIL, QUERY_A, QUERY_B
from src.datapilot.executor import Executor


class ExecutorTests(unittest.TestCase):
    def test_success_is_not_correctness(self):
        for sql, amount in [(QUERY_A, 23500), (QUERY_B, 13500)]:
            result = executor.execute("double", sql)
            self.assertEqual(result.status, "ok")
            self.assertEqual(result.rows, [(amount,)])
            self.assertEqual(result.attempts, 1)
            self.assertGreaterEqual(result.elapsed_ms, 0)

    def test_unknown_column(self):
        result = executor.execute("double", BAD_COLUMN)
        self.assertEqual((result.status, result.error_code), ("error", "unknown_column"))
        self.assertNotIn("missing_amount", repr(result))

    def test_write_never_opens_database(self):
        factory = Mock()
        result = Executor({"demo": factory}, QUERIES).execute("demo", WRITE)
        factory.assert_not_called()
        self.assertEqual((result.status, result.attempts), ("rejected", 0))

    def test_row_limit(self):
        small = Executor(DATABASES, QUERIES, max_rows=2)
        result = small.execute("double", DETAIL)
        self.assertEqual(result.columns, ["id", "paid_cents", "cents"])
        self.assertEqual(len(result.rows), 2)
        self.assertTrue(result.truncated)
        self.assertFalse(small.execute("single", DETAIL).truncated)

    def test_timeout(self):
        sql = ("WITH RECURSIVE t(x) AS (VALUES(1) UNION ALL "
               "SELECT x+1 FROM t WHERE x<1000000) SELECT SUM(x) FROM t")
        result = Executor(DATABASES, [sql], timeout_ms=1).execute("single", sql)
        self.assertEqual(result.error_code, "timeout")

    def test_unknown_database_interrupts_evaluation(self):
        with self.assertRaises(KeyError):
            executor.execute("missing", QUERY_A)
