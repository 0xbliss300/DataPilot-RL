"""各组只改变一个 SQL 语义条件，金额为分。"""
from .sales import QUERY_A, QUERY_B

MARCH = "SELECT SUM(paid_cents) FROM orders WHERE day >= '2025-03-01' AND day < '2025-04-01'"
TOTAL = "SELECT SUM(paid_cents) FROM orders"

# 正确查询、错误查询、独立手算值、反例上的错误返回值
PAIRS = {
    "fanout": (QUERY_B, QUERY_A, 7700, 15700),
    "lost_row": (QUERY_B, QUERY_B.replace("LEFT JOIN", "INNER JOIN"), 4200, None),
    "month_end": (MARCH, MARCH.replace("day <", "day <="), 600, 1300),
    "equal_paid": (TOTAL, TOTAL.replace("SUM(", "SUM(DISTINCT "), 1800, 900),
}
