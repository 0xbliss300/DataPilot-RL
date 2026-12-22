"""D2 deterministic synthetic data. Split families before expanding parameters."""
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3
import sys

from .compare import CompareSpec

COLUMNS = {
    "orders": ("id", "day", "paid_cents"),
    "order_items": ("order_id", "product_id", "qty"),
    "products": ("id", "category"),
    "refunds": ("order_id", "cents"),
}
SCHEMA = [f"{name}({','.join(cols)})" for name, cols in COLUMNS.items()]
RULES = ["日期按下单日，订单均已支付，金额单位为分。",
         "退款均成功，订单净额为实付减去该订单全部退款，未退款按零扣除。",
         "订单明细每行一种商品，qty 为件数。只列有记录的分组。"]
CATEGORIES = "ABCDEFGHIJKL"
SPLIT_VARIANTS = {"train": 12, "dev": 10, "test": 10, "challenge": 10}
GRPO_PER_FAMILY = 4

# Each template specifies a distinct business question. Shared SQL fragments
# describe the grain of the intermediate table, not the requested metric.
NET = """ FROM orders o LEFT JOIN
(SELECT order_id,SUM(cents) AS r FROM refunds GROUP BY order_id) t
ON o.id=t.order_id """
ITEMS = " FROM order_items i JOIN products p ON i.product_id=p.id "
N = "(o.paid_cents-COALESCE(t.r,0))"
Q = " JOIN (SELECT order_id,SUM(qty) AS q FROM order_items GROUP BY order_id) b ON o.id=b.order_id "
K = " JOIN (SELECT order_id,COUNT(DISTINCT product_id) AS k FROM order_items GROUP BY order_id) b ON o.id=b.order_id "

# Tuple format: (template_key, question, sql_body, cents_cols, ordered)
FAMILIES = {
    "train": [
        ("paid", "实付不低于{v}的订单有几笔？", "COUNT(*) FROM orders WHERE paid_cents>={v}", (), False),
        ("volume", "从{d}起各天下单件数，返回日期和件数。", "day,SUM(qty) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE day>='{d}' GROUP BY day", (), False),
        ("net", "从{d}起的订单净额合计是多少？", "SUM("+N+")"+NET+"WHERE day>='{d}'", (0,), False),
        ("sku", "商品{p}共售出多少件？", "SUM(qty) FROM order_items WHERE product_id={p}", (), False),
        ("refunded", "退款合计至少{r}分的订单编号有哪些？", "order_id FROM refunds GROUP BY order_id HAVING SUM(cents)>={r}", (), False),
        ("peak", "从{d}起最大单笔实付是多少？", "MAX(paid_cents) FROM orders WHERE day>='{d}'", (0,), False),
        ("quiet", "从{d}起没有退款的订单编号有哪些？", "o.id"+NET+"WHERE day>='{d}' AND t.r IS NULL", (), False),
        ("catalog", "类别{c}包含哪些商品编号？", "id FROM products WHERE category='{c}'", (), False),
        ("basket", "含至少{k}种不同商品的订单编号有哪些？", "order_id FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id)>={k}", (), False),
        ("gross", "从{d}起实付合计是多少？", "SUM(paid_cents) FROM orders WHERE day>='{d}'", (0,), False),
        ("min_paid", "从{d}起最小单笔实付是多少？", "MIN(paid_cents) FROM orders WHERE day>='{d}'", (0,), False),
        ("daily_cnt", "从{d}起每天下单笔数，返回日期和订单数。", "day,COUNT(*) FROM orders WHERE day>='{d}' GROUP BY day", (), False),
        ("window_gross", "从{d}至{e}（含）的实付合计是多少？", "SUM(paid_cents) FROM orders WHERE day>='{d}' AND day<='{e}'", (0,), False),
        ("window_orders", "从{d}至{e}（含）共有几笔订单？", "COUNT(*) FROM orders WHERE day>='{d}' AND day<='{e}'", (), False),
        ("march_net", "从{d}起至3月底（含）的订单净额合计是多少？", "SUM("+N+")"+NET+"WHERE day>='{d}' AND day<'2025-04-01'", (0,), False),
        ("refund_sum", "从{d}起下单订单的退款总额是多少（无退款计零）？", "COALESCE(SUM(t.r),0)"+NET+"WHERE day>='{d}'", (0,), False),
        ("refund_cnt", "从{d}起有退款记录的订单有几笔？", "COUNT(*)"+NET+"WHERE day>='{d}' AND t.r IS NOT NULL", (), False),
        ("no_refund_cnt", "从{d}起无退款的订单有几笔？", "COUNT(*)"+NET+"WHERE day>='{d}' AND t.r IS NULL", (), False),
        ("sku_orders", "包含商品{p}的订单有几笔？", "COUNT(DISTINCT order_id) FROM order_items WHERE product_id={p}", (), False),
        ("cat_qty", "类别{c}的商品共售出多少件（未售出计零）？", "COALESCE(SUM(qty),0)"+ITEMS+"WHERE category='{c}'", (), False),
        ("cat_skus_sold", "从{d}起各商品类别售出多少种不同商品？返回类别和商品种数。", "category,COUNT(DISTINCT i.product_id)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE day>='{d}' GROUP BY category", (), False),
        ("order_units_list", "整单购买总件数至少{u}件的订单编号有哪些？", "order_id FROM order_items GROUP BY order_id HAVING SUM(qty)>={u}", (), False),
        ("high_qty_sku", "累计销量达到至少{u}件的商品编号有哪些？", "product_id FROM order_items GROUP BY product_id HAVING SUM(qty)>={u}", (), False),
        ("daily_net_since", "从{d}起按下单日统计净额合计，返回日期和净额。", "day,SUM("+N+")"+NET+"WHERE day>='{d}' GROUP BY day", (1,), False),
        ("daily_refund_since", "从{d}起按下单日统计有退款订单的退款总额，返回日期和退款额。", "day,SUM(t.r)"+NET+"WHERE day>='{d}' AND t.r IS NOT NULL GROUP BY day", (1,), False),
        ("paid_between", "实付在{v}至{v2}分（含）之间的订单有几笔？", "COUNT(*) FROM orders WHERE paid_cents>={v} AND paid_cents<={v2}", (), False),
        ("net_gte_cnt", "订单净额不低于{v}分的订单有几笔？", "COUNT(*)"+NET+"WHERE "+N+">={v}", (), False),
        ("max_order_net", "从{d}起单笔订单的最高净额是多少？", "MAX("+N+")"+NET+"WHERE day>='{d}'", (0,), False),
        ("min_order_net", "从{d}起单笔订单的最低净额是多少？", "MIN("+N+")"+NET+"WHERE day>='{d}'", (0,), False),
        ("cat_orders_since", "从{d}起购买过类别{c}的不同订单有几笔？", "COUNT(DISTINCT i.order_id)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE day>='{d}' AND category='{c}'", (), False),
        ("sku_qty_since", "从{d}起商品{p}售出多少件（未售出计零）？", "COALESCE(SUM(qty),0) FROM order_items i JOIN orders o ON o.id=i.order_id WHERE day>='{d}' AND product_id={p}", (), False),
        ("refund_times_per_order", "从{d}起列出有退款订单的编号与退款笔数。", "o.id,COUNT(r.cents) FROM orders o JOIN refunds r ON o.id=r.order_id WHERE day>='{d}' GROUP BY o.id", (), False),
        ("multi_item_cnt", "从{d}起包含至少{k}种不同商品的订单有几笔？", "COUNT(*) FROM orders WHERE day>='{d}' AND id IN (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id)>={k})", (), False),
        ("paid_with_refund", "退款合计至少{r}分的订单，其实付合计是多少（无符合订单计零）？", "COALESCE(SUM(o.paid_cents),0)"+NET+"WHERE t.r>={r}", (0,), False),
        ("net_with_refund", "从{d}起有退款订单的净额合计是多少（无符合订单计零）？", "COALESCE(SUM("+N+"),0)"+NET+"WHERE day>='{d}' AND t.r IS NOT NULL", (0,), False),
        ("sku_max_qty", "商品{p}在单笔订单中最多被购买几件？", "MAX(qty) FROM order_items WHERE product_id={p}", (), False),
        ("daily_distinct_skus", "从{d}起每天售出多少种不同商品？返回日期和商品种数。", "day,COUNT(DISTINCT product_id) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE day>='{d}' GROUP BY day", (), False),
        ("busy_days", "哪些日期的下单总件数至少为{u}件？返回日期和总件数。", "day,SUM(qty) FROM orders o JOIN order_items i ON o.id=i.order_id GROUP BY day HAVING SUM(qty)>={u}", (), False),
        ("top_paid_orders", "从{d}起按实付从高到低取前{top}笔订单，实付相同按编号升序，返回编号和实付。", "id,paid_cents FROM orders WHERE day>='{d}' ORDER BY paid_cents DESC,id ASC LIMIT {top}", (1,), True),
        ("top_net_orders", "从{d}起按订单净额从高到低取前{top}笔订单，净额相同按编号升序，返回编号和净额。", "o.id,"+N+" AS net"+NET+"WHERE day>='{d}' ORDER BY net DESC,o.id ASC LIMIT {top}", (1,), True),
    ],
    "dev": [
        ("single", "实付低于{v}的订单，列出编号和下单日期。", "id,day FROM orders WHERE paid_cents<{v}", (), False),
        ("aggregate", "哪些日期的实付合计超过{v}？返回日期和合计。", "day,SUM(paid_cents) FROM orders GROUP BY day HAVING SUM(paid_cents)>{v}", (1,), False),
        ("join", "购买过类别{c}的不同订单有几笔？", "COUNT(DISTINCT order_id)"+ITEMS+"WHERE category='{c}'", (), False),
        ("date", "从{d}起至3月底（含）共下单几天？同日只算一次。", "COUNT(DISTINCT day) FROM orders WHERE day>='{d}' AND day<'2025-04-01'", (), False),
        ("refund", "实付至少{v}的订单中，按下单日列出日期、当日净额合计。", "day,SUM("+N+")"+NET+"WHERE paid_cents>={v} GROUP BY day", (1,), False),
        ("dev_window_net", "从{d}至{e}（含）下单订单的净额合计是多少？", "SUM("+N+")"+NET+"WHERE day>='{d}' AND day<='{e}'", (0,), False),
        ("dev_cat_daily", "从{d}起类别{c}每天售出多少件？返回日期和件数。", "day,SUM(qty)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE day>='{d}' AND category='{c}' GROUP BY day", (), False),
        ("dev_no_refund_gross", "从{d}起无退款订单的实付合计是多少（无符合订单计零）？", "COALESCE(SUM(o.paid_cents),0)"+NET+"WHERE day>='{d}' AND t.r IS NULL", (0,), False),
        ("dev_refund_orders_cnt", "退款合计低于{r}分且存在退款的订单有几笔？", "COUNT(*) FROM (SELECT order_id FROM refunds GROUP BY order_id HAVING SUM(cents)<{r})", (), False),
        ("dev_top_skus", "从{d}起按销量从高到低取前{top}种商品，销量相同按商品编号升序，返回商品编号和总件数。", "product_id,SUM(qty) AS s FROM order_items i JOIN orders o ON o.id=i.order_id WHERE day>='{d}' GROUP BY product_id ORDER BY s DESC,product_id ASC LIMIT {top}", (), True),
    ],
    "test": [
        ("repeat", "从{d}起发生多次退款的订单有几笔？", "COUNT(*) FROM orders WHERE day>='{d}' AND id IN (SELECT order_id FROM refunds GROUP BY order_id HAVING COUNT(*)>1)", (), False),
        ("range", "从{d}起各日最高与最低实付相差多少？返回日期和差额。", "day,MAX(paid_cents)-MIN(paid_cents) FROM orders WHERE day>='{d}' GROUP BY day", (1,), False),
        ("category_units", "从{d}起按类别列出类别名和商品总件数。", "category,SUM(qty)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE day>='{d}' GROUP BY category", (), False),
        ("first", "商品{p}首次售出是哪天？", "MIN(day) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE product_id={p}", (), False),
        ("loss", "净额低于{v}的订单，列出编号与净额。", "o.id,"+N+NET+"WHERE "+N+"<{v}", (1,), False),
        ("march", "从{d}到3月底（含）有退款订单的实付合计是多少？", "SUM(paid_cents)"+NET+"WHERE day>='{d}' AND day<'2025-04-01' AND t.r IS NOT NULL", (0,), False),
        ("last_sale", "商品{p}最后一次售出是哪天？", "MAX(day) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE product_id={p}", (), False),
        ("march_refund_sum", "从{d}至3月底（含）下单订单的退款总额是多少（无退款计零）？", "COALESCE(SUM(t.r),0)"+NET+"WHERE day>='{d}' AND day<'2025-04-01'", (0,), False),
        ("cat_min_order_paid", "包含类别{c}商品的订单中，最低整单实付是多少？", "MIN(paid_cents) FROM orders WHERE id IN (SELECT order_id"+ITEMS+"WHERE category='{c}')", (0,), False),
        ("daily_net_above", "哪些下单日的净额合计超过{s}分？返回日期和净额合计。", "day,SUM("+N+")"+NET+"GROUP BY day HAVING SUM("+N+")>{s}", (1,), False),
        ("window_cat_orders", "从{d}至{e}（含）按类别列出购买过该类别的不同订单数，返回类别和订单数。", "category,COUNT(DISTINCT i.order_id)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE day>='{d}' AND day<='{e}' GROUP BY category", (), False),
        ("top_refund_orders", "从{d}起按累计退款额从高到低取前{top}笔有退款订单，退款额相同按编号升序，返回订单编号和累计退款额。", "o.id,t.r"+NET+"WHERE day>='{d}' AND t.r IS NOT NULL ORDER BY t.r DESC,o.id ASC LIMIT {top}", (1,), True),
    ],
    "challenge": [
        ("basket_net", "总件数至少{p}的整单净额合计是多少？", "SUM("+N+")"+NET+Q+"WHERE q>={p}", (0,), False),
        ("sku_paid", "含商品{p}的整单实付合计是多少？", "SUM(paid_cents) FROM orders WHERE id IN (SELECT order_id FROM order_items WHERE product_id={p})", (0,), False),
        ("refund_units", "退款总额至少{r}分的订单合计购买多少件？", "SUM(q)"+NET+Q+"WHERE t.r>={r}", (), False),
        ("sku_refunds", "含商品{p}的订单共退款多少分？", "COALESCE(SUM(cents),0) FROM refunds WHERE order_id IN (SELECT order_id FROM order_items WHERE product_id={p})", (0,), False),
        ("daily_unpaid", "从{d}起无退款订单按日的实付总额，列日期和总额。", "day,SUM(paid_cents)"+NET+"WHERE t.r IS NULL AND day>='{d}' GROUP BY day", (1,), False),
        ("units_net", "从{d}起按整单件数分组，列件数和净额总和。", "q,SUM("+N+")"+NET+Q+"WHERE day>='{d}' GROUP BY q", (1,), False),
        ("multi_paid", "从{d}起含多种商品的整单实付合计是多少？", "SUM(paid_cents) FROM orders WHERE day>='{d}' AND id IN (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(*)>1)", (0,), False),
        ("refund_day", "从{d}起每天退款订单买了多少件？列日期和总件数。", "day,SUM(q)"+NET+Q+"WHERE t.r IS NOT NULL AND day>='{d}' GROUP BY day", (), False),
        ("max_refund", "从{d}起按整单件数分组，列件数和组内最高单笔订单累计退款（无退款计零）。", "q,MAX(COALESCE(t.r,0))"+NET+Q+"WHERE day>='{d}' GROUP BY q", (1,), False),
        ("positive", "净额至少{v}的订单中各商品卖出多少件？列商品编号和件数。", "product_id,SUM(qty)"+NET+"JOIN order_items i ON o.id=i.order_id WHERE "+N+">={v} GROUP BY product_id", (), False),
        ("cat_order_paid", "购买过类别{c}商品的整单实付合计是多少？", "SUM(paid_cents) FROM orders WHERE id IN (SELECT order_id"+ITEMS+"WHERE category='{c}')", (0,), False),
        ("cat_order_net", "购买过类别{c}商品的整单净额合计是多少？", "SUM("+N+")"+NET+"WHERE o.id IN (SELECT order_id"+ITEMS+"WHERE category='{c}')", (0,), False),
        ("sku_order_net", "含商品{p}的整单净额合计是多少？", "SUM("+N+")"+NET+"WHERE o.id IN (SELECT order_id FROM order_items WHERE product_id={p})", (0,), False),
        ("march_basket_net", "从{d}至3月底（含）且整单件数至少{p}件的订单净额合计是多少？", "SUM("+N+")"+NET+Q+"WHERE day>='{d}' AND day<'2025-04-01' AND q>={p}", (0,), False),
        ("multi_sku_net", "从{d}起含至少{k}种不同商品的整单净额合计是多少？", "SUM("+N+")"+NET+"WHERE day>='{d}' AND o.id IN (SELECT order_id FROM order_items GROUP BY order_id HAVING COUNT(DISTINCT product_id)>={k})", (0,), False),
        ("no_refund_units_day", "从{d}起每天无退款订单共购买多少件？列日期和总件数。", "day,SUM(q)"+NET+Q+"WHERE t.r IS NULL AND day>='{d}' GROUP BY day", (), False),
        ("repeat_refund_net", "从{d}起发生多次退款订单的整单净额合计是多少（无符合订单计零）？", "COALESCE(SUM("+N+"),0)"+NET+"WHERE day>='{d}' AND o.id IN (SELECT order_id FROM refunds GROUP BY order_id HAVING COUNT(*)>1)", (0,), False),
        ("cat_refund_sum", "购买过类别{c}商品的订单累计退款总额是多少（无退款计零）？", "COALESCE(SUM(cents),0) FROM refunds WHERE order_id IN (SELECT order_id"+ITEMS+"WHERE category='{c}')", (0,), False),
        ("sku_count_net_group", "从{d}起按整单不同商品种数分组，列商品种数和整单净额总和。", "k,SUM("+N+")"+NET+K+"WHERE day>='{d}' GROUP BY k", (1,), False),
        ("top_daily_net", "从{d}起至3月底（含）按当日净额从高到低取前{top}天，净额相同按日期升序，返回日期和当日净额。", "day,SUM("+N+") AS s"+NET+"WHERE day>='{d}' AND day<'2025-04-01' GROUP BY day ORDER BY s DESC,day ASC LIMIT {top}", (1,), True),
    ],
}
CLARIFY = [
    "上月销售如何？",
    "哪个品类净额最高？",
    "近期爆款有哪些？",
    "退款率是多少？",
    "大单有多少？",
    "哪些商品退货最多？",
    "最近一周营收涨了吗？",
    "主力客群买了什么？",
    "各品类利润率排名？",
    "本周客单价正常吗？",
]
TEMPLATE_SPECS = {
    key: CompareSpec(ordered=ordered, cents=cents)
    for split_families in FAMILIES.values()
    for key, _, _, cents, ordered in split_families
}


def params(j):
    v = 1800 + j * 600
    return dict(
        p=j + 1,
        c=CATEGORIES[j],
        v=v,
        v2=v + 1500,
        s=5000 + j * 1500,
        r=120 + j * 40,
        d=f"2025-03-{1 + j * 2:02}",
        e=f"2025-03-{8 + j * 2:02}",
        k=2 + (j % 4),
        u=3 + j,
        top=2 + (j % 4),
    )


def compare_spec(task):
    if "ordered" in task or "cents" in task:
        return CompareSpec(ordered=bool(task.get("ordered", False)),
                           cents=tuple(task.get("cents", ())))
    return TEMPLATE_SPECS[task["template"]]


def records(split, seed, variant):
    rng = random.Random(seed)
    size = {"train": 28, "dev": 32, "test": 36, "challenge": 40}[split]
    products = [(i, CATEGORIES[(i - 1) % len(CATEGORIES)]) for i in range(1, 25)]
    orders, items, refunds = [], [], []
    for i in range(1, size + 1):
        day = ["03-31", "04-01", "03-31", "02-28"][i - 1] if i <= 4 else f"03-{rng.randint(1, 31):02}"
        paid = 6000 if i == 1 or (i == 3 and variant == "held") else rng.randint(900, 9999)
        orders.append((i, "2025-" + day, paid))
        for product in rng.sample(range(1, 25), rng.randint(1, 5)):
            items.append((i, product, rng.randint(1, 4)))
        if i == 1 or (i > 3 and rng.random() < 0.5):
            refunds.append((i, rng.randint(100, 450)))
            if variant != "simple":
                refunds.append((i, rng.randint(100, 450)))
    return dict(orders=orders, order_items=items, products=products, refunds=refunds)


def populate(db, tables):
    for name, cols in COLUMNS.items():
        decl = ",".join(c + (" TEXT" if c in ("day", "category") else " INTEGER") for c in cols)
        db.execute(f"CREATE TABLE {name}({decl})")
        db.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(cols))})", tables[name])
    db.commit()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def generate(split):
    split_index = list(FAMILIES).index(split)
    variants_per_family = SPLIT_VARIANTS[split]
    for family, (key, question, query, cents, ordered) in enumerate(FAMILIES[split]):
        for j in range(variants_per_family):
            index = family * 100 + j
            seed = 42000 + split_index * 10000 + index
            args = params(j)
            sql = "SELECT " + query.format(**args)
            variants = ["simple", "split"] + (["held"] if split in ("test", "challenge") else [])
            snapshots = []
            for variant in variants:
                tables = records(split, seed, variant)
                with closing(sqlite3.connect(":memory:")) as db:
                    populate(db, tables)
                    rows = db.execute(sql).fetchall()
                    if not ordered:
                        rows = sorted(rows)
                snapshots.append(dict(variant=variant, data_hash=digest(tables), result_hash=digest(rows)))
            yield dict(
                id=f"{split}-{key}-{j + 1}",
                kind="sql",
                split=split,
                db_family=split,
                template=key,
                seed=seed,
                question=question.format(**args),
                gold_sql=sql,
                grpo=split == "train" and j < GRPO_PER_FAMILY,
                ordered=ordered,
                cents=list(cents),
                snapshots=snapshots,
                probe_condition="订单与多行明细或退款关联后存在重复计数或丢单风险" if split == "challenge" else None,
            )
    if split == "dev":
        for i, question in enumerate(CLARIFY):
            yield dict(id=f"dev-clarify-{i}", kind="clarify", question=question, split=split)


if __name__ == "__main__":
    rebuild = "--rebuild" in sys.argv[1:]
    root = Path("data/manifests")
    root.mkdir(parents=True, exist_ok=True)
    for split in FAMILIES:
        tasks = list(generate(split))
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks)
        path = root / (split + ".jsonl")
        if not rebuild and path.exists() and path.read_text(encoding="utf8") != content:
            raise ValueError(f"Frozen manifest differs: {path}")
        # 默认核对已有清单时不触碰文件，防止校验过程中改写原始数据。
        if rebuild or not path.exists():
            path.write_text(content, encoding="utf8", newline="\n")
        print(split, Counter(row["kind"] for row in tasks), digest(tasks))
