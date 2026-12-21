"""离线评测。每个候选单独在同一道题的所有快照上评分。"""

from dataclasses import dataclass

from .compare import CompareSpec, compare
from .executor import ExecutionResult, Executor


@dataclass(frozen=True)
class Case:
    targets: dict[str, ExecutionResult]
    spec: CompareSpec


@dataclass(frozen=True)
class SnapshotScore:
    db_id: str
    reward: int
    reason: str
    attempts: int


@dataclass(frozen=True)
class Score:
    reward: int
    details: tuple[SnapshotScore, ...]


class Scorer:
    def __init__(self, executor: Executor, cases: dict[str, Case]):
        self.executor = executor
        self.cases = cases

    def score(self, case_id: str, sql: str) -> Score:
        case = self.cases[case_id]
        if not case.targets:
            raise ValueError("题目没有登记快照")

        details = []
        for db_id, expected in case.targets.items():
            # 执行器或标准答案的异常直接向上传递，不伪造零分。
            actual = self.executor.execute(db_id, sql)
            result = compare(actual, expected, case.spec)
            details.append(SnapshotScore(db_id, int(result.matched),
                                         result.reason, actual.attempts))

        # 先收集所有快照的诊断信息，再取同一条 SQL 的最低分。
        return Score(min(item.reward for item in details), tuple(details))
