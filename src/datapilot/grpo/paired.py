"""独立训练池。只用预定义的口径错误选择快照，不使用模型输出。"""
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import sqlite3

from ..benchmark import read
from ..dataset import digest, paired_records, populate
from . import pool

VERSION = "grpo-refund-v2"
FILE = Path(f"data/manifests/{VERSION}.jsonl")
HASH = "440ed3bd3ebf62d6ba6f3072bc6df84f5143ee3c35c370be8f140f7b0ee8a3cc"
METRICS = {
    "count": ("共有多少笔订单？", "COUNT(*)", []),
    "paid": ("实付合计为多少分？没有订单计零。", "COALESCE(SUM(paid_cents),0)", [0]),
    "detail": ("列出订单编号和下单日期。", "id,day", []),
    "daily": ("按下单日统计订单数，返回日期和订单数。", "day,COUNT(*)", []),
    "days": ("涉及多少个不同的下单日期？", "COUNT(DISTINCT day)", []),
}


def query(metric, start, limit, total, high):
    """构造标准查询或对照查询，阈值以分计，按订单去重。"""
    op = ">=" if high else "<"
    condition = (f"GROUP BY order_id HAVING SUM(cents){op}{limit}" if total
                 else f"WHERE cents{op}{limit}")
    group = " GROUP BY day" if metric == "daily" else ""
    return (f"SELECT {METRICS[metric][1]} FROM orders WHERE day>='{start}' "
            f"AND id IN (SELECT order_id FROM refunds {condition}){group}")


def reference(tables, metric, start, limit, total, high):
    """独立按订单聚合或逐笔比较，返回排序后的标准结果与入选订单数。"""
    amounts = defaultdict(list)
    for oid, cents in tables["refunds"]:
        amounts[oid].append(cents)
    selected = []
    for oid, day, paid in tables["orders"]:
        if day < start or oid not in amounts:
            continue
        values = [sum(amounts[oid])] if total else amounts[oid]
        if any((v >= limit) == high for v in values):
            selected.append((oid, day, paid))
    counts = defaultdict(int)
    for _, day, _ in selected:
        counts[day] += 1
    rows = {"count": [(len(selected),)], "paid": [(sum(p for _, _, p in selected),)],
            "detail": [(oid, day) for oid, day, _ in selected],
            "daily": list(counts.items()), "days": [(len(counts),)]}
    return sorted(rows[metric]), len(selected)


def snapshots(seed, gold, foil, params):
    """只接收两边均非空且错误口径恰好只在 simple 通过的样本。"""
    result = []
    for variant in ("simple", "split"):
        tables = paired_records(seed, variant)
        expected, size = reference(tables, *params)
        if not size:
            return None
        with closing(sqlite3.connect(":memory:")) as db:
            populate(db, tables)
            if sorted(db.execute(gold)) != expected:
                raise ValueError((seed, variant, gold))
            matches = sorted(db.execute(foil)) == expected
            if matches != (variant == "simple"):
                return None
        result.append(dict(variant=variant, data_hash=digest(tables), result_hash=digest(expected)))
    return result


def generate():
    """生成 20 族各 10 题，每题最多尝试 100 个独立种子。"""
    index = 0
    for total in (False, True):
        for high in (False, True):
            for metric, (ask, _, cents) in METRICS.items():
                family = f"pair_{'total' if total else 'event'}_{'ge' if high else 'lt'}_{metric}"
                for j in range(10):
                    start, limit = f"2025-03-{j+1:02}", 180+15*j
                    label = "有退款且累计退款金额" if total else "存在单笔退款金额"
                    op = "至少为" if high else "低于"
                    question = f"从{start}起下单且{label}{op}{limit}分的订单中，{ask}"
                    params = (metric, start, limit, total, high)
                    gold = query(*params)
                    foil = query(metric, start, limit, not total, high)
                    first = 200000 + index*100
                    index += 1
                    for seed in range(first, first+100):
                        pair = snapshots(seed, gold, foil, params)
                        if pair:
                            break
                    else:
                        raise ValueError(f"未构造出反例 {family}-{j+1}")
                    yield dict(id=f"{family}-{j+1}", template=family, split="train", kind="sql",
                               grpo=True, db_family="paired_refunds", seed=seed, question=question,
                               gold_sql=gold, ordered=False, cents=cents, snapshots=pair)


def load_pool():
    """读取冻结清单，遇到摘要漂移或跨版本重叠时停止。"""
    rows = read(FILE)
    if digest(rows) != HASH:
        raise ValueError("退款清单漂移")
    pool.validate(rows, families=20, extra=pool.load_pool())
    return rows


if __name__ == "__main__":
    rows = list(generate())
    pool.validate(rows, families=20, extra=pool.load_pool())
    if digest(rows) != HASH:
        raise ValueError(digest(rows))
    if not FILE.exists():
        with FILE.open("x", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
    if rows != load_pool():
        raise ValueError("重新生成结果不一致")
    print(len(rows), HASH)
