"""独立 GRPO 训练清单。按订单筛选后聚合，Python 逐单核对两份快照。"""
from collections import Counter
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3

from ..benchmark import MANIFESTS, read, sql_tasks
from ..dataset import digest, populate, records

VERSION = "grpo500-v1"
FILE = Path(f"data/manifests/{VERSION}.jsonl")
HASH = "efc47537809ce10dd80515a82ba2fde991e420880e096e478d7716c4e79a0ce6"
# 聚合粒度固定为订单，避免退款、明细的多对多关联。
METRICS = {
    "days": ("共有多少个不同的下单日期？", "COUNT(DISTINCT day)", []),
    "range": ("最低和最高实付金额分别是多少分？无订单时两项均返回0。",
              "COALESCE(MIN(paid_cents),0),COALESCE(MAX(paid_cents),0)", [0, 1]),
    "daily": ("按下单日返回日期、订单笔数和实付合计（分）。",
              "day,COUNT(*),SUM(paid_cents)", [2]),
    "count": ("订单笔数与实付总额（分）分别是多少？无订单时总额计零。",
              "COUNT(*),COALESCE(SUM(paid_cents),0)", [1]),
    "detail": ("列出订单编号、下单日期和实付金额（分）。", "id,day,paid_cents", [2]),
}


def filters(j):
    """每个条件同时给出自然语言、SQL 和独立的逐单判定函数。"""
    amount = 2000 + 300*j
    refund = 210 + 22*j
    qty = 3 + j
    sku = j + 1
    category = "ABCDEFGHIJ"[j]
    return {
        "refund": (f"累计退款低于{refund}分且有退款的订单",
                   f"id IN (SELECT order_id FROM refunds GROUP BY order_id HAVING SUM(cents)<{refund})",
                   lambda p, r, items: 0 < sum(r) < refund),
        "net": (f"扣除全部退款后净额低于{amount}分的订单",
                f"paid_cents-COALESCE((SELECT SUM(cents) FROM refunds WHERE order_id=orders.id),0)<{amount}",
                lambda p, r, items: p-sum(r) < amount),
        "units": (f"整单商品总件数超过{qty}件的订单",
                  f"id IN (SELECT order_id FROM order_items GROUP BY order_id HAVING SUM(qty)>{qty})",
                  lambda p, r, items: sum(items.values()) > qty),
        "paid": (f"实付在{amount}至{amount+3200}分之间（含两端）的订单",
                 f"paid_cents BETWEEN {amount} AND {amount+3200}",
                 lambda p, r, items: amount <= p <= amount+3200),
        "without": (f"未购买商品编号{sku}的订单",
                    f"id NOT IN (SELECT order_id FROM order_items WHERE product_id={sku})",
                    lambda p, r, items: sku not in items),
        "category": (f"含类别{category}商品的订单",
                     "id IN (SELECT order_id FROM order_items i JOIN products p ON i.product_id=p.id "
                     f"WHERE p.category='{category}')",
                     lambda p, r, items: category in items.categories),
        "none": (f"实付不足{amount}分且没有退款的订单",
                 f"paid_cents<{amount} AND id NOT IN (SELECT order_id FROM refunds)",
                 lambda p, r, items: p < amount and not r),
        "event": (f"至少有一笔单笔退款超过{refund}分的订单",
                  f"id IN (SELECT order_id FROM refunds WHERE cents>{refund})",
                  lambda p, r, items: any(v > refund for v in r)),
        "small": (f"每种商品购买量均不超过2件且实付至少{amount}分的订单",
                  f"paid_cents>={amount} AND id NOT IN (SELECT order_id FROM order_items WHERE qty>2)",
                  lambda p, r, items: p >= amount and max(items.values()) <= 2),
        "many": (f"购买至少两种不同商品且实付超过{amount}分的订单",
                 f"paid_cents>{amount} AND id IN (SELECT order_id FROM order_items GROUP BY order_id "
                 "HAVING COUNT(DISTINCT product_id)>=2)",
                 lambda p, r, items: p > amount and len(items) >= 2),
    }


def reference(tables, start, end, predicate, metric):
    """用 Python 计算闭区间内符合条件的订单结果，金额以整数分计。"""
    categories = dict(tables["products"])
    selected = []
    for oid, day, paid in tables["orders"]:
        refunds = [v for k, v in tables["refunds"] if k == oid]
        items = Counter({sku: q for k, sku, q in tables["order_items"] if k == oid})
        items.categories = {categories[k] for k in items}
        if start <= day <= end and predicate(paid, refunds, items):
            selected.append((oid, day, paid))
    days = sorted({d for _, d, _ in selected})
    values = [p for _, _, p in selected]
    if metric == "days":
        return [(len(days),)]
    if metric == "range":
        return [(min(values, default=0), max(values, default=0))]
    if metric == "count":
        return [(len(values), sum(values))]
    if metric == "daily":
        return [(day, sum(d == day for _, d, _ in selected),
                 sum(p for _, d, p in selected if d == day)) for day in days]
    return sorted(selected)


def generate():
    """50 个筛选与指标组合，每组 10 个日期窗口。只执行本模块定义的标准 SQL。"""
    for j in range(10):
        start, end = f"2025-03-{j+2:02}", f"2025-03-{j+19:02}"
        for i, (key, (label, where, check)) in enumerate(filters(j).items()):
            for k, (metric, (ask, fields, cents)) in enumerate(METRICS.items()):
                family = f"rl_{key}_{metric}"
                seed = 120000 + 50*j + 5*i + k
                question = f"下单日期在{start}至{end}（含首尾）的{label}，{ask}"
                sql = f"SELECT {fields} FROM orders WHERE day BETWEEN '{start}' AND '{end}' AND {where}"
                if metric == "daily":
                    sql += " GROUP BY day"
                snapshots = []
                for variant in ("simple", "split"):
                    tables = records("train", seed, variant)
                    expected = reference(tables, start, end, check, metric)
                    with closing(sqlite3.connect(":memory:")) as db:
                        populate(db, tables)
                        if sorted(db.execute(sql)) != expected:
                            raise ValueError((family, seed, variant))
                    snapshots.append(dict(variant=variant, data_hash=digest(tables), result_hash=digest(expected)))
                yield dict(id=f"{family}-{j+1}", template=family, split="train", kind="sql",
                           grpo=True, db_family="train", seed=seed, question=question,
                           gold_sql=sql, ordered=False, cents=cents, snapshots=snapshots)


def validate(rows, *, families=50, extra=()):
    """拒绝跨集合重复的题目、SQL 骨架、模板、种子及快照。"""
    other = [r for split in MANIFESTS for r in sql_tasks(split)]
    other.extend(extra)
    size = families * 10
    if len(rows) != size or set(Counter(r["template"] for r in rows).values()) != {10}:
        raise ValueError("题库规模异常")
    for key in ("id", "seed", "template", "question", "gold_sql"):
        values = {r[key] for r in rows}
        if len(values) != (families if key == "template" else size) or values.intersection(r[key] for r in other):
            raise ValueError(f"清单重叠: {key}")
    def shape(r):
        return re.sub(r"'[^']*'|[0-9]+", "?", "".join(r["gold_sql"].lower().split()))
    shapes = {shape(r) for r in rows}
    if len(shapes) != families or shapes.intersection(map(shape, other)):
        raise ValueError("SQL 模板重叠")
    hashes = {s["data_hash"] for r in rows for s in r["snapshots"]}
    if len(hashes) != size * 2 or hashes.intersection(s["data_hash"] for r in other for s in r["snapshots"]):
        raise ValueError("快照重复")


def load_pool():
    """读取冻结的独立训练集，摘要不一致时中止。"""
    rows = read(FILE)
    if digest(rows) != HASH:
        raise ValueError("GRPO 清单漂移")
    validate(rows)
    return rows


if __name__ == "__main__":
    rows = list(generate())
    validate(rows)
    if digest(rows) != HASH:
        raise ValueError("生成结果摘要不一致")
    print(len(rows), digest(rows))
    if FILE.exists():
        if load_pool() != rows:
            raise ValueError("重新生成结果不一致")
    else:
        with FILE.open("x", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
