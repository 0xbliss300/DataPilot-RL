import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from data.fixtures.sales import CASES, snapshot
from data.fixtures.sales import QUERY_B
from data.fixtures.sales_eval import DATABASES
from src.datapilot.executor import Executor


class FileExecutorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.path = Path(folder.name) / "快照 #1.sqlite"
        with snapshot(CASES[0][1]) as db:
            db.commit()
            target = sqlite3.connect(cls.path)
            try:
                db.backup(target)
            finally:
                target.close()

    def run_sql(self, sql, **options):
        return Executor({"demo": self.path}, **options).execute("demo", sql)

    def test_generated_queries(self):
        self.assertEqual(self.run_sql(QUERY_B).rows, [(13500,)])
        query = "SELECT '; DELETE' AS 文本, NULL, x'00FF', 1.5; -- end"
        self.assertEqual(self.run_sql(query).rows, [("; DELETE", None, b"\0\xff", 1.5)])
        self.assertEqual(self.run_sql("SELECT count(*) FROM orders").rows, [(3,)])

    def test_denied_sql(self):
        before = self.path.read_bytes()
        for sql in [
            "UPDATE orders SET id=0", "PRAGMA query_only=OFF", "ATTACH ':memory:' AS x",
            "WITH t AS (SELECT 1) DELETE FROM orders RETURNING id",
            "SELECT 1; SELECT 2", "SELECT 1; DROP TABLE orders",
            "SELECT load_extension('missing')", "SELECT * FROM sqlite_master",
            "SELECT * FROM pragma_table_info('orders')",
        ]:
            with self.subTest(sql=sql):
                r = self.run_sql(sql)
                self.assertEqual((r.status, r.attempts, r.rows), ("rejected", 0, []))
        self.assertEqual(before, self.path.read_bytes())

    def test_errors(self):
        for sql, code in [
            ("SELECT FROM orders", "syntax_error"),
            ("SELECT * FROM missing", "unknown_table"),
            ("SELECT missing FROM orders", "unknown_column"),
            ("SELECT 1\0", "invalid_sql"),
        ]:
            with self.subTest(sql=sql):
                r = self.run_sql(sql)
                self.assertEqual(r.error_code, code)
                self.assertNotIn("missing", repr(r))

    def test_limits(self):
        sql = "SELECT '分' AS x"
        self.assertEqual(self.run_sql(sql, max_sql_bytes=len(sql)).error_code, "sql_too_long")
        # ["x"] 5 字节，["分"] 7 字节
        self.assertEqual(self.run_sql(sql, max_bytes=12).rows, [("分",)])
        result = self.run_sql(sql, max_bytes=11)
        self.assertTrue(result.truncated)
        self.assertEqual(result.rows, [])
        self.assertEqual(self.run_sql(sql, max_bytes=4).error_code, "result_too_large")
        self.assertTrue(self.run_sql("SELECT id FROM orders", max_rows=1).truncated)

    def test_process_timeout_and_recovery(self):
        query = "WITH RECURSIVE t(x) AS (VALUES(1) UNION ALL SELECT x+1 FROM t) SELECT sum(x) FROM t"
        self.assertEqual(self.run_sql(query, timeout_ms=150).error_code, "timeout")
        self.assertEqual(self.run_sql("SELECT 1").rows, [(1,)])

    def test_configuration_errors(self):
        with self.assertRaises(ValueError):
            Executor(DATABASES)
        with self.assertRaises(FileNotFoundError):
            Executor({"demo": self.path.with_suffix(".missing")}).execute("demo", "SELECT 1")
        for option in [dict(timeout_ms=float("nan")), dict(max_bytes=0),
                       dict(max_sql_bytes=-2), dict(max_rows=1.5)]:
            with self.assertRaises(ValueError):
                Executor({}, **option)

    def test_column_permissions(self):
        for query in ("SELECT paid_cents FROM orders", "SELECT * FROM orders",
                      "SELECT count(*) FROM refunds", "SELECT id FROM orders WHERE day > '2020'"):
            with self.subTest(query=query):
                result = self.run_sql(query, permissions={"orders": ["id"]})
                self.assertEqual((result.status, result.attempts), ("rejected", 0))
        self.assertEqual(self.run_sql("SELECT id FROM orders ORDER BY id",
                                      permissions={"orders": ["id"]}).rows, [(1,), (2,), (3,)])

    def test_corrupt_database_is_infrastructure_failure(self):
        bad = self.path.with_suffix(".broken")
        bad.write_bytes(b"invalid SQLite snapshot" * 100)
        with self.assertRaises(RuntimeError):
            Executor({"db": bad}, timeout_ms=2000).execute("db", "SELECT 1")

    def test_read_only_authorization(self):
        allowed = {"orders": ["id"]}
        for query in ["WITH t AS (SELECT paid_cents FROM orders) SELECT * FROM t",
                      "SELECT (SELECT sum(cents) FROM refunds) FROM orders",
                      "SELECT sqlite_version()"]:
            with self.subTest(query=query):
                r = self.run_sql(query, permissions=allowed)
                self.assertEqual((r.status, r.attempts), ("rejected", 0))
