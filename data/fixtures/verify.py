"""运行 python -m data.fixtures.verify，输出可复查的 JSON。"""
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from src.datapilot.executor import Executor
from src.datapilot.reward import Scorer
from .pairs import PAIRS
from .registry import Purpose, REGISTRY
from .sales import QUERY_A, QUERY_B, snapshot
from .sales_eval import CASE_ID, WRITE, scorer


def materialize(items, root):
    paths = {}
    for name, item in items.items():
        path = root / f"{name}.sqlite"
        with snapshot(item.refunds, item.orders) as db, closing(sqlite3.connect(path)) as target:
            db.commit()
            db.backup(target)
        paths[name] = path
    return Executor(paths, timeout_ms=2000)


def verify():
    with TemporaryDirectory() as folder:
        train = materialize(REGISTRY[Purpose.REWARD], Path(folder))
        audit = materialize(REGISTRY[Purpose.AUDIT], Path(folder))
        evaluator = Scorer(train, scorer.cases)
        results = {}
        for label, sql in [("A", QUERY_A), ("B", QUERY_B), ("write", WRITE)]:
            report = evaluator.score(CASE_ID, sql)
            results[label] = dict(reward=report.reward,
                                  scores=[d.reward for d in report.details],
                                  reasons=[d.reason for d in report.details],
                                  attempts=sum(d.attempts for d in report.details))
        cases = {}
        for name, (good, bad, expected, wrong) in PAIRS.items():
            values = []
            for sql, amount in [(good, expected), (bad, wrong)]:
                r = audit.execute(name, sql)
                if r.status != "ok" or r.truncated or r.rows != [(amount,)]:
                    raise AssertionError((name, r))
                values.append(r.rows[0][0])
            cases[name] = dict(correct=values[0], incorrect=values[1])
        return {"scores": results, "counterexamples": cases,
                "registered": {k.value: list(v) for k, v in REGISTRY.items()}}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
