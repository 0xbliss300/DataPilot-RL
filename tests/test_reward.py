"""净销售额回归测试。预期奖励独立写出，避免用被测代码生成答案。"""

import unittest
from functools import partial

from data.fixtures.sales import CASES, QUERY_A, QUERY_B, snapshot
from src.datapilot.compare import CompareSpec
from src.datapilot.executor import ExecutionResult, Executor
from src.datapilot.reward import Case, Scorer


def run_case(name, refunds, expected):
    executor = Executor({name: partial(snapshot, refunds)}, (QUERY_A, QUERY_B))
    target = ExecutionResult("ok", ["net_cents"], [(expected,)], None, 0, False, 0)
    case = Case({name: target}, CompareSpec(cents=(0,)))
    scorer = Scorer(executor, {name: case})
    return {label: scorer.score(name, sql).reward
            for label, sql in (("A", QUERY_A), ("B", QUERY_B))}


class RewardTests(unittest.TestCase):
    def test_two_refunds(self):
        self.assertEqual(run_case(*CASES[0]), {"A": 0, "B": 1})

    def test_one_refund(self):
        self.assertEqual(run_case(*CASES[1]), {"A": 1, "B": 1})

    def test_both_orders_refunded(self):
        self.assertEqual(run_case(*CASES[2]), {"A": 0, "B": 1})
        with snapshot(CASES[2][1]) as db:
            self.assertEqual(db.execute(QUERY_A).fetchall(), [(22700,)])
            self.assertEqual(db.execute(QUERY_B).fetchall(), [(12700,)])

    def test_split_refund(self):
        # 同一笔 1500 分退款拆成两笔，净额应保持不变。
        merged = [(1, 1500), (2, 800)]
        split = [(1, 1000), (1, 500), (2, 800)]
        self.assertEqual(run_case("合并退款", merged, 12700), {"A": 1, "B": 1})
        self.assertEqual(run_case("拆分退款", split, 12700), {"A": 0, "B": 1})

    def test_snapshots_are_independent(self):
        with snapshot([]) as first, snapshot([]) as second:
            first.execute("INSERT INTO refunds VALUES (1, 800)")
            self.assertEqual(second.execute("SELECT * FROM refunds").fetchall(), [])
