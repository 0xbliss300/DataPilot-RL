import sqlite3
from contextlib import closing, contextmanager


ORDERS = [
    (1, "2025-03-01", 10000),
    (2, "2025-03-10", 5000),
    (3, "2025-04-01", 7000),  # 检查月份边界
]

# 每行是 (订单号, 退款金额)，单位为分。预期值由手算得到。
CASES = [
    ("同一订单退两笔", [(1, 1000), (1, 500)], 13500),
    ("只退一笔", [(1, 1000)], 14000),
    ("两个订单都有退款", [(1, 1000), (1, 500), (2, 800)], 12700),
]

@contextmanager
def snapshot(refunds, orders=ORDERS):
    """每次创建独立的内存库，退出 with 时关闭连接。"""
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE orders(id INTEGER PRIMARY KEY, day TEXT, paid_cents INTEGER)")
        db.execute("CREATE TABLE refunds(order_id INTEGER, cents INTEGER)")
        db.executemany("INSERT INTO orders VALUES (?, ?, ?)", orders)
        db.executemany("INSERT INTO refunds VALUES (?, ?)", refunds)
        yield db


DETAIL = """
SELECT o.id, o.paid_cents, r.cents
FROM orders o LEFT JOIN refunds r ON o.id = r.order_id
WHERE o.day >= '2025-03-01' AND o.day < '2025-04-01'
ORDER BY o.id, r.cents DESC
"""

QUERY_A = """
SELECT SUM(o.paid_cents) - COALESCE(SUM(r.cents), 0)
FROM orders o LEFT JOIN refunds r ON o.id = r.order_id
WHERE o.day >= '2025-03-01' AND o.day < '2025-04-01'
"""

QUERY_B = """
WITH r AS (
    SELECT order_id, SUM(cents) AS total FROM refunds GROUP BY order_id
)
SELECT SUM(o.paid_cents - COALESCE(r.total, 0))
FROM orders o LEFT JOIN r ON o.id = r.order_id
WHERE o.day >= '2025-03-01' AND o.day < '2025-04-01'
"""
