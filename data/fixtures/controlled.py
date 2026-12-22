"""训练侧固定诊断，不进入冻结清单、在线探针或正式评测。金额单位为分。"""
from contextlib import closing
import sqlite3

from datapilot.dataset import populate
from .pairs import MARCH, TOTAL
from .sales import QUERY_A, QUERY_B

ORDERS = [(1, "2025-03-01", 10000), (2, "2025-03-10", 5000)]
ITEMS = [(1, 1, 2), (1, 2, 1), (2, 1, 1)]
PRODUCTS = [(1, "A"), (2, "B")]
WHOLE = [(1, 1500)]
SPLIT = [(1, 1000), (1, 500)]


def tables(orders=ORDERS, refunds=WHOLE):
    """返回独立四表数据，避免一个案例的修改污染另一个案例。"""
    return dict(orders=list(orders), order_items=list(ITEMS),
                products=list(PRODUCTS), refunds=list(refunds))


def cases():
    """返回各对控制库、变体库、正确与错误查询，以及独立手算的标量预期值。"""
    # 前两组共用同一对数据库。退款总额仍为 1500，拆成两笔后均低于 1200。
    yield "fanout", tables(), tables(refunds=SPLIT), QUERY_B, QUERY_A, (13500, 13500, 23500)
    yield ("refund_threshold", tables(), tables(refunds=SPLIT),
           "SELECT COUNT(*) FROM (SELECT order_id FROM refunds GROUP BY order_id HAVING SUM(cents)<1200)",
           "SELECT COUNT(DISTINCT order_id) FROM refunds WHERE cents<1200", (0, 0, 1))
    # 仅撤去第二单的退款，检验无退款订单是否仍计入销售额。
    yield ("lost_row", tables(refunds=WHOLE + [(2, 800)]), tables(), QUERY_B,
           QUERY_B.replace("LEFT JOIN", "INNER JOIN"), (12700, 13500, 8500))
    yield ("month_end", tables(), tables([ORDERS[0], (2, "2025-04-01", 5000)]),
           MARCH, MARCH.replace("day <", "day <="), (15000, 10000, 15000))
    yield ("equal_paid", tables(), tables([ORDERS[0], (2, "2025-03-10", 10000)]),
           TOTAL, TOTAL.replace("SUM(", "SUM(DISTINCT "), (15000, 20000, 10000))


def diagnose():
    """只执行本文件登记的固定 SQL。若手算值与实际不符则停止。"""
    results = {}
    for name, control, changed, good, bad, expected in cases():
        values = []
        for data in (control, changed):
            with closing(sqlite3.connect(":memory:")) as db:
                populate(db, data)
                db.execute("PRAGMA query_only=ON")
                values.append([db.execute(query).fetchone()[0] for query in (good, bad)])
        before, after, wrong = expected
        if values != [[before, before], [after, wrong]] or after == wrong:
            raise ValueError(f"控制反例失效: {name} {values}")
        results[name] = dict(control=values[0], changed=values[1])
    return results
