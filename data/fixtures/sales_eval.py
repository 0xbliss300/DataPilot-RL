from functools import partial

from data.fixtures.registry import REGISTRY, Purpose, TRAIN_IDS

from data.fixtures.sales import CASES, DETAIL, QUERY_A, QUERY_B, snapshot
from src.datapilot.compare import CompareSpec
from src.datapilot.executor import ExecutionResult, Executor
from src.datapilot.reward import Case, Scorer

BAD_COLUMN = "SELECT missing_amount FROM orders"
WRITE = "DELETE FROM orders"
DATABASES = {
    name: partial(snapshot, item.refunds, item.orders)
    for name, item in REGISTRY[Purpose.REWARD].items()
}
QUERIES = (DETAIL, QUERY_A, QUERY_B, BAD_COLUMN)
executor = Executor(DATABASES, QUERIES)

EMPTY = "SELECT id, paid_cents FROM orders WHERE paid_cents > 1000000"
MISSING = "SELECT id FROM orders WHERE paid_cents > 1000000"
ASC = "SELECT id FROM orders ORDER BY id ASC"
DESC = "SELECT id FROM orders ORDER BY id DESC"
REPEATED = "SELECT order_id FROM refunds"
UNIQUE = "SELECT DISTINCT order_id FROM refunds"
db = Executor(DATABASES, [EMPTY, MISSING, ASC, DESC, REPEATED, UNIQUE])

CASE_ID = "march_net_sales"
targets = {
    db_id: ExecutionResult("ok", ["net_cents"], [(amount,)], None, 0, False, 0)
    for db_id, (_, _, amount) in zip(TRAIN_IDS, CASES, strict=True)
}
scorer = Scorer(executor, {CASE_ID: Case(targets, CompareSpec(cents=(0,)))})
