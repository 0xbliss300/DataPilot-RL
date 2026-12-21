"""按题目约定比较完整的 SQLite 结果。列按位置对应，忽略别名。"""

from collections import Counter
from dataclasses import dataclass
from math import isclose, isfinite

from .executor import ExecutionResult


@dataclass(frozen=True)
class CompareSpec:
    ordered: bool = False
    cents: tuple[int, ...] = ()  # 金额列下标，从 0 开始
    ratios: tuple[int, ...] = ()
    abs_tol: float = 0.0
    key: tuple[int, ...] = ()  # 无序比率题的唯一业务键


@dataclass(frozen=True)
class Comparison:
    matched: bool
    reason: str


def compare(actual: ExecutionResult, expected: ExecutionResult,
            spec: CompareSpec = CompareSpec()) -> Comparison:
    if expected.status != "ok" or expected.truncated:
        raise ValueError("标准结果执行失败或不完整")
    width = len(expected.columns)
    if not width or any(i < 0 or i >= width for i in spec.cents + spec.ratios + spec.key):
        raise ValueError("检查标准列数及列下标")
    if set(spec.ratios).intersection(spec.cents + spec.key):
        raise ValueError("比率列不能同时作为金额列或匹配键")
    if not isfinite(spec.abs_tol) or spec.abs_tol < 0:
        raise ValueError("绝对容差必须是非负有限数")
    keyed = bool(spec.ratios) and not spec.ordered
    if keyed and not spec.key:
        raise ValueError("无序比率题需要唯一业务键")

    def valid(rows):
        for row in rows:
            if len(row) != width:
                return False
            for i in spec.cents:
                if row[i] is not None and type(row[i]) is not int:
                    return False
            for i in spec.ratios:
                value = row[i]
                if value is not None and (type(value) not in (int, float) or not isfinite(value)):
                    return False
        return True

    def index(rows):
        return {tuple(row[i] for i in spec.key): row for row in rows}

    right = expected.rows
    if not valid(right):
        raise ValueError("标准结果的行宽或数据类型不符合约定")
    if keyed:
        reference = index(right)
        if len(reference) != len(right) or any(None in k for k in reference):
            raise ValueError("标准业务键重复或为空")

    if actual.status != "ok":
        return Comparison(False, actual.error_code or actual.status)
    if actual.truncated:
        return Comparison(False, "truncated")
    if len(actual.columns) != width:
        return Comparison(False, "column_count")
    left = actual.rows
    if len(left) != len(right):
        return Comparison(False, "row_count")
    if not valid(left):
        return Comparison(False, "invalid_row")

    if not spec.ordered and not spec.ratios:
        matched = Counter(left) == Counter(right)
    else:
        if keyed:
            candidate = index(left)
            if candidate.keys() != reference.keys():
                return Comparison(False, "key_mismatch")
            left = [candidate[k] for k in reference]

        def equal(i, a, b):
            if i in spec.ratios and a is not None and b is not None:
                return isclose(a, b, rel_tol=0, abs_tol=spec.abs_tol)
            return a == b

        matched = all(equal(i, a, b) for x, y in zip(left, right)
                      for i, (a, b) in enumerate(zip(x, y)))

    return Comparison(matched, "match" if matched else "value_or_order")
