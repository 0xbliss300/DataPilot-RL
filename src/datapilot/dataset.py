"""D2 deterministic synthetic data. Split families before expanding parameters."""
import argparse
from collections import Counter
from contextlib import closing
import hashlib
import json
from pathlib import Path
import random
import sqlite3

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
# 前 40 个训练模板族为原始基线（480 条，含 160 条 GRPO 采样题），顺序、种子与标记保持不变。
ORIGINAL_TRAIN_FAMILIES = 40
# 新增 60 个训练模板族分配独立随机种子区间（90000~95911），与原训练/评测切分完全隔离。
EXTRA_TRAIN_SEED_BASE = 90000

# 新增 60 个训练模板族按能力类别的分组登记，便于统计校验与测试核对。
EXTRA_TRAIN_CATEGORIES = {
    "单表查询与条件过滤": (
        "orders_id_paid_gte",
        "orders_window_paid_list",
        "orders_paid_open_range",
        "orders_distinct_days_paid_gt",
        "orders_paid_lte_sorted",
        "orders_paid_lt_sum",
        "orders_since_paid_lt_cnt",
        "items_sku_qty_filter",
        "items_distinct_skus_qty",
        "products_two_cats_sorted",
        "refunds_record_cnt_gte",
        "refunds_distinct_orders_gte",
    ),
    "单表与多表查询对照": (
        "contrast_paid_gte_since",
        "contrast_net_gte_since",
        "contrast_paid_has_refund",
        "contrast_paid_no_refund",
        "contrast_with_sku_cnt",
        "contrast_without_sku_cnt",
        "contrast_sku_with_refund",
        "contrast_sku_no_refund",
    ),
    "多表 JOIN 与字段归属": (
        "join_cat_sku_qty_all",
        "join_cat_sku_qty_since",
        "join_sku_daily_qty",
        "join_cat_window_qty",
        "join_daily_distinct_cats",
        "join_order_refund_records",
        "join_order_agg_refund_list",
        "join_order_agg_items_list",
        "join_order_agg_items_paid_sum",
        "join_sku_paid_order_detail",
    ),
    "GROUP BY 与聚合函数": (
        "agg_daily_gross_since",
        "agg_daily_min_max_paid",
        "agg_sku_order_cnt_since",
        "agg_order_sku_and_qty",
        "agg_daily_refund_events_orders",
        "agg_cat_orders_and_qty",
        "agg_refund_sum_by_order_since",
        "agg_daily_avg_paid",
    ),
    "日期范围与时间边界": (
        "date_before_excl_cnt",
        "date_on_or_before_gross",
        "date_after_excl_orders",
        "date_cross_feb_mar_units",
        "date_cross_mar_apr_gross",
        "date_march_start_paid_cnt",
    ),
    "ORDER BY 与 Top-K": (
        "topk_days_by_orders",
        "topk_orders_by_skus",
        "topk_cats_by_qty",
        "bottomk_paid_orders",
        "topk_days_by_gross",
    ),
    "退款、净额与重复计数": (
        "net_order_list_since",
        "net_paid_and_refund_totals",
        "net_daily_gross_and_net",
        "net_orders_between_cnt",
        "net_daily_paid_and_units",
        "net_sum_paid_gte",
    ),
    "子查询、HAVING 与复杂组合": (
        "subq_days_having_orders",
        "subq_cats_having_qty",
        "subq_in_cat_orders_list",
        "subq_not_exists_cat_cnt",
        "subq_units_and_refund_cnt",
    ),
}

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
        # =====================================================================
        # 以下为扩充的 60 个训练模板族（共 720 条样本），每族提供 4 种语义等价中文表达。
        # =====================================================================
        # --- 1. 单表查询与条件过滤（12 族 / 144 条）---
        ("orders_id_paid_gte", (
            "实付金额不低于{v}分的订单有哪些？返回订单编号和实付金额。",
            "帮我列出实付达到{v}分及以上的订单，返回编号和实付。",
            "查询订单实付不少于{v}分的记录，输出订单编号与实付金额。",
            "哪些订单的实付金额至少为{v}分？按订单编号、实付金额两列返回。",
        ), "id,paid_cents FROM orders WHERE paid_cents>={v}", (1,), False),
        ("orders_window_paid_list", (
            "从{d}至{e}（含）期间实付不低于{v_lo}分的订单有哪些？返回编号、下单日期和实付金额。",
            "列出下单日在{d}到{e}（含首尾）且实付至少{v_lo}分的订单，返回编号、日期和实付。",
            "查询{d}至{e}（均含）实付达到{v_lo}分及以上的订单，输出订单编号、下单日和实付。",
            "筛选{d}到{e}（含）内实付不少于{v_lo}分的订单，按编号、日期、实付金额返回。",
        ), "id,day,paid_cents FROM orders WHERE day>='{d}' AND day<='{e}' AND paid_cents>={v_lo}", (2,), False),
        ("orders_paid_open_range", (
            "实付严格大于{v_lo}分且严格小于{v_hi}分的订单有哪些？返回订单编号和实付金额。",
            "列出实付高于{v_lo}分并低于{v_hi}分（不含边界）的订单，输出编号和实付。",
            "查询实付金额处于{v_lo}分到{v_hi}分之间（均不含端点）的订单，返回编号与实付。",
            "哪些订单实付超过{v_lo}分且不足{v_hi}分？返回订单编号和实付金额。",
        ), "id,paid_cents FROM orders WHERE paid_cents>{v_lo} AND paid_cents<{v_hi}", (1,), False),
        ("orders_distinct_days_paid_gt", (
            "哪些日期出现过实付高于{v}分的订单？去重返回下单日期。",
            "列出存在实付超过{v}分订单的下单日期，同日只保留一条。",
            "查询有订单实付严格大于{v}分的日期，返回不重复的日期列表。",
            "实付金额超过{v}分的订单分布在哪些下单日？去重列出日期。",
        ), "DISTINCT day FROM orders WHERE paid_cents>{v}", (), False),
        ("orders_paid_lte_sorted", (
            "实付不超过{v_hi}分的订单有哪些？按订单编号升序返回编号和实付金额。",
            "列出实付在{v_hi}分及以下的订单，按编号从小到大排序，返回订单编号和实付。",
            "查询实付金额小于等于{v_hi}分的订单，结果按订单编号升序输出编号与实付。",
            "帮我找出实付至多为{v_hi}分的订单，按编号升序排列并返回编号和实付。",
        ), "id,paid_cents FROM orders WHERE paid_cents<={v_hi} ORDER BY id ASC", (1,), True),
        ("orders_paid_lt_sum", (
            "实付低于{v}分的订单，其实付总金额是多少（无符合订单计零）？",
            "统计实付严格小于{v}分的所有订单实付合计，没有记录时返回零。",
            "实付不足{v}分的订单共支付了多少分（若无符合记录则计零）？",
            "计算实付金额小于{v}分的订单实付之和，无满足条件的订单时计零。",
        ), "COALESCE(SUM(paid_cents),0) FROM orders WHERE paid_cents<{v}", (0,), False),
        ("orders_since_paid_lt_cnt", (
            "从{d}起实付低于{v_hi}分的订单共有几笔？",
            "统计下单日不早于{d}且实付小于{v_hi}分的订单数量。",
            "帮我查一下，{d}及之后下单且实付不足{v_hi}分的订单有多少笔？",
            "自{d}起（含当日）实付严格小于{v_hi}分的订单笔数是多少？",
        ), "COUNT(*) FROM orders WHERE day>='{d}' AND paid_cents<{v_hi}", (), False),
        ("items_sku_qty_filter", (
            "订单明细中商品编号不小于{p}且单行购买件数至少{q_line}件的记录有哪些？返回订单编号、商品编号和件数。",
            "列出商品编号大于等于{p}且购买件数达到{q_line}件及以上的明细，输出订单编号、商品编号和购买件数。",
            "查询单条明细里商品编号不少于{p}、件数不低于{q_line}的记录，返回订单编号、商品编号和件数。",
            "筛选商品编号至少为{p}且单笔明细件数至少{q_line}件的行，返回订单编号、商品编号和件数。",
        ), "order_id,product_id,qty FROM order_items WHERE product_id>={p} AND qty>={q_line}", (), False),
        ("items_distinct_skus_qty", (
            "哪些商品曾在单笔订单明细中被购买至少{q_line}件？去重返回商品编号。",
            "列出出现过单行购买件数不少于{q_line}件的商品编号，结果去重。",
            "查询在任意订单明细中件数达到{q_line}件及以上的不同商品编号。",
            "单笔明细购买量不低于{q_line}件的商品有哪些？去重输出商品编号。",
        ), "DISTINCT product_id FROM order_items WHERE qty>={q_line}", (), False),
        ("products_two_cats_sorted", (
            "类别{c}或类别{c2}的商品有哪些？按商品编号升序返回商品编号和类别。",
            "列出属于类别{c}和类别{c2}的全部商品，按编号从小到大返回商品编号与类别。",
            "查询商品类别为{c}或{c2}的记录，按商品编号升序输出编号和类别。",
            "帮我找出类别属于{c}、{c2}的商品，按编号升序返回商品编号及类别。",
        ), "id,category FROM products WHERE category IN ('{c}','{c2}') ORDER BY id ASC", (), True),
        ("refunds_record_cnt_gte", (
            "单笔退款金额不低于{r_lo}分的退款记录共有多少条？",
            "统计退款表中金额达到{r_lo}分及以上的退款发生了多少次。",
            "有多少笔单次退款记录的金额至少为{r_lo}分？",
            "查一下单笔退款不少于{r_lo}分的退款记录条数。",
        ), "COUNT(*) FROM refunds WHERE cents>={r_lo}", (), False),
        ("refunds_distinct_orders_gte", (
            "存在单笔退款不低于{r_lo}分的订单编号有哪些？结果去重。",
            "哪些订单至少有一笔退款记录的金额达到{r_lo}分及以上？去重返回订单编号。",
            "列出发生过单次退款不少于{r_lo}分的不同订单编号。",
            "查询单笔退款金额大于等于{r_lo}分所涉及的订单编号（去重）。",
        ), "DISTINCT order_id FROM refunds WHERE cents>={r_lo}", (), False),
        # --- 2. 单表与多表查询对照（8 族 / 96 条）---
        ("contrast_paid_gte_since", (
            "从{d}起实付金额不低于{v_lo}分的订单有哪些？返回订单编号和实付金额。",
            "列出{d}及以后下单且实付达到{v_lo}分及以上的订单，输出编号和实付。",
            "查询自{d}起（含）实付不少于{v_lo}分的订单，返回订单编号与实付金额。",
            "自{d}起哪些订单的实付至少为{v_lo}分？返回编号和实付。",
        ), "id,paid_cents FROM orders WHERE day>='{d}' AND paid_cents>={v_lo}", (1,), False),
        ("contrast_net_gte_since", (
            "从{d}起订单净额不低于{v_lo}分的订单有哪些？返回订单编号和订单净额。",
            "列出{d}及以后下单且扣除全部退款后净额达到{v_lo}分及以上的订单，输出编号和净额。",
            "查询自{d}起（含）净额不少于{v_lo}分的订单，返回订单编号与订单净额。",
            "自{d}起哪些订单的净额至少为{v_lo}分？返回编号和净额。",
        ), "o.id,"+N+NET+"WHERE o.day>='{d}' AND "+N+">={v_lo}", (1,), False),
        ("contrast_paid_has_refund", (
            "实付不低于{v_lo}分且存在退款的订单有哪些？返回订单编号和实付金额。",
            "列出实付达到{v_lo}分及以上并且发生过退款的订单，输出编号和实付。",
            "查询实付不少于{v_lo}分且有退款记录的订单，返回订单编号与实付金额。",
            "哪些实付至少{v_lo}分的订单出现过退款？返回编号和实付。",
        ), "o.id,o.paid_cents FROM orders o WHERE o.paid_cents>={v_lo} AND EXISTS (SELECT 1 FROM refunds r WHERE r.order_id=o.id)", (1,), False),
        ("contrast_paid_no_refund", (
            "实付不低于{v_lo}分且没有退款的订单有哪些？返回订单编号和实付金额。",
            "列出实付达到{v_lo}分及以上并且从未退款的订单，输出编号和实付。",
            "查询实付不少于{v_lo}分且无退款记录的订单，返回订单编号与实付金额。",
            "哪些实付至少{v_lo}分的订单没有发生退款？返回编号和实付。",
        ), "o.id,o.paid_cents FROM orders o WHERE o.paid_cents>={v_lo} AND NOT EXISTS (SELECT 1 FROM refunds r WHERE r.order_id=o.id)", (1,), False),
        ("contrast_with_sku_cnt", (
            "从{d}起包含商品{p}的订单有几笔？",
            "统计{d}及之后下单且购买了商品{p}的订单数量。",
            "自{d}起（含）有多少笔订单含有商品{p}？",
            "查询下单日不早于{d}且明细中包含商品{p}的订单笔数。",
        ), "COUNT(*) FROM orders o WHERE o.day>='{d}' AND EXISTS (SELECT 1 FROM order_items i WHERE i.order_id=o.id AND i.product_id={p})", (), False),
        ("contrast_without_sku_cnt", (
            "从{d}起不包含商品{p}的订单有几笔？",
            "统计{d}及之后下单且未购买商品{p}的订单数量。",
            "自{d}起（含）有多少笔订单不含商品{p}？",
            "查询下单日不早于{d}且明细中没有商品{p}的订单笔数。",
        ), "COUNT(*) FROM orders o WHERE o.day>='{d}' AND NOT EXISTS (SELECT 1 FROM order_items i WHERE i.order_id=o.id AND i.product_id={p})", (), False),
        ("contrast_sku_with_refund", (
            "包含商品{p}且存在退款的订单编号有哪些？结果去重。",
            "列出购买了商品{p}并且有退款记录的不同订单编号。",
            "哪些含有商品{p}的订单发生过退款？去重返回订单编号。",
            "查询既包含商品{p}又有退款的订单，去重输出订单编号。",
        ), "DISTINCT i.order_id FROM order_items i JOIN refunds r ON i.order_id=r.order_id WHERE i.product_id={p}", (), False),
        ("contrast_sku_no_refund", (
            "包含商品{p}但没有退款的订单编号有哪些？",
            "列出购买了商品{p}且无退款记录的订单编号。",
            "哪些含有商品{p}的订单未发生退款？返回订单编号。",
            "查询包含商品{p}并且从未退款的订单，输出订单编号。",
        ), "i.order_id FROM order_items i LEFT JOIN refunds r ON i.order_id=r.order_id WHERE i.product_id={p} AND r.order_id IS NULL", (), False),
        # --- 3. 多表 JOIN 与字段归属（10 族 / 120 条）---
        ("join_cat_sku_qty_all", (
            "类别{c}下各已售商品分别卖出了多少件？返回商品编号和总件数。",
            "按商品统计类别{c}的累计销量，输出商品编号与售出件数。",
            "列出类别{c}中每个有销售记录的商品编号及其总购买件数。",
            "查询属于类别{c}的各商品总销量，返回商品编号和总件数。",
        ), "i.product_id,SUM(i.qty)"+ITEMS+"WHERE p.category='{c}' GROUP BY i.product_id", (), False),
        ("join_cat_sku_qty_since", (
            "从{d}起类别{c}下各已售商品分别卖出多少件？返回商品编号和总件数。",
            "统计{d}及之后类别{c}各商品的销量，输出商品编号与总件数。",
            "自{d}起（含）类别{c}中有售出的商品各自卖出几件？返回商品编号和件数。",
            "列出下单日不早于{d}且属于类别{c}的各商品编号及累计销量。",
        ), "i.product_id,SUM(i.qty)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' AND p.category='{c}' GROUP BY i.product_id", (), False),
        ("join_sku_daily_qty", (
            "从{d}起商品{p}每天售出多少件？返回日期和件数。",
            "统计{d}及之后商品{p}按订单下单日汇总的销量，返回日期与总件数。",
            "自{d}起（含）各天分别卖出了多少件商品{p}？输出下单日期和件数。",
            "按日期列出从{d}起商品{p}的每日销售件数，返回日期和件数。",
        ), "o.day,SUM(i.qty) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE o.day>='{d}' AND i.product_id={p} GROUP BY o.day", (), False),
        ("join_cat_window_qty", (
            "从{d}至{e}（含）类别{c}的商品共售出多少件（未售出计零）？",
            "统计下单日在{d}到{e}（含首尾）期间类别{c}的总销量，无销售计零。",
            "{d}至{e}（均含）类别{c}合计卖出多少件商品（若无记录则返回零）？",
            "计算{d}到{e}（含）内类别{c}商品的累计售出件数，未售出计零。",
        ), "COALESCE(SUM(i.qty),0)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' AND o.day<='{e}' AND p.category='{c}'", (), False),
        ("join_daily_distinct_cats", (
            "从{d}起每天售出多少种不同商品类别？返回日期和类别数。",
            "按订单下单日统计{d}及之后每日涉及的不同商品类别数量，输出日期和类别数。",
            "自{d}起（含）各天下单的商品覆盖了几个不同类别？返回日期与类别种数。",
            "列出从{d}起每天产生销量的不同类别数量，返回日期和类别数。",
        ), "o.day,COUNT(DISTINCT p.category) FROM orders o JOIN order_items i ON o.id=i.order_id JOIN products p ON i.product_id=p.id WHERE o.day>='{d}' GROUP BY o.day", (), False),
        ("join_order_refund_records", (
            "从{d}起下单订单中，单笔退款不低于{r_lo}分的退款明细有哪些？返回订单编号、下单日期和该笔退款金额。",
            "列出下单日不早于{d}且单次退款至少{r_lo}分的退款记录，输出订单编号、下单日和退款金额。",
            "查询{d}及之后下单订单里金额达到{r_lo}分及以上的逐笔退款，返回订单编号、日期与单笔退款额。",
            "自{d}起（含）哪些退款记录的金额不少于{r_lo}分？返回所属订单编号、订单日期和退款金额。",
        ), "o.id,o.day,r.cents FROM orders o JOIN refunds r ON o.id=r.order_id WHERE o.day>='{d}' AND r.cents>={r_lo}", (2,), False),
        ("join_order_agg_refund_list", (
            "从{d}起列出每笔订单的编号和累计退款总额（未退款计零）。",
            "查询{d}及之后下单的全部订单，返回订单编号及其退款合计（无退款按零显示）。",
            "自{d}起（含）每笔订单一共退款多少分？保留未退款订单并计零，返回编号和退款总额。",
            "统计下单日不早于{d}的每笔订单累计退款金额（无退款计零），输出订单编号和退款额。",
        ), "o.id,COALESCE(t.r,0)"+NET+"WHERE o.day>='{d}'", (1,), False),
        ("join_order_agg_items_list", (
            "从{d}起列出每笔订单的编号、实付金额和整单购买总件数。",
            "查询{d}及之后下单的订单，返回订单编号、实付金额及所购商品总件数。",
            "自{d}起（含）每笔订单的实付和总件数各是多少？输出订单编号、实付和件数。",
            "汇总{d}起各订单的实付金额与商品总件数，按订单编号、实付金额、总件数返回。",
        ), "o.id,o.paid_cents,b.q FROM orders o"+Q+"WHERE o.day>='{d}'", (1,), False),
        ("join_order_agg_items_paid_sum", (
            "从{d}起整单购买总件数至少{q_ord}件的订单，其实付合计是多少（无符合订单计零）？",
            "统计{d}及之后下单且整单件数达到{q_ord}件及以上的订单实付总金额（无记录计零）。",
            "自{d}起（含）购买总件数不少于{q_ord}件的订单共实付多少分（无符合订单计零）？",
            "计算下单日不早于{d}且整单总件数不低于{q_ord}件的订单实付之和（无符合计零）。",
        ), "COALESCE(SUM(o.paid_cents),0) FROM orders o"+Q+"WHERE o.day>='{d}' AND b.q>={q_ord}", (0,), False),
        ("join_sku_paid_order_detail", (
            "实付不低于{v_lo}分且包含商品{p}的订单中，列出订单编号、下单日期和该商品购买件数。",
            "查询整单实付达到{v_lo}分及以上并购买了商品{p}的记录，返回订单编号、下单日和商品{p}的件数。",
            "哪些实付不少于{v_lo}分的订单买了商品{p}？输出订单编号、日期及该商品件数。",
            "列出包含商品{p}且整单实付至少{v_lo}分的订单编号、下单日期与对应购买件数。",
        ), "o.id,o.day,i.qty FROM orders o JOIN order_items i ON o.id=i.order_id WHERE o.paid_cents>={v_lo} AND i.product_id={p}", (), False),
        # --- 4. GROUP BY 与聚合函数（8 族 / 96 条）---
        ("agg_daily_gross_since", (
            "从{d}起按日统计实付总金额，返回日期和实付合计。",
            "统计{d}及之后每天的订单实付总额，输出下单日期与当日实付合计。",
            "自{d}起（含）各天下单的实付金额之和分别是多少？返回日期和总额。",
            "按订单下单日汇总从{d}起的实付金额，返回日期和实付总金额。",
        ), "day,SUM(paid_cents) FROM orders WHERE day>='{d}' GROUP BY day", (1,), False),
        ("agg_daily_min_max_paid", (
            "从{d}起每天的最低和最高单笔实付分别是多少？返回日期、最低实付和最高实付。",
            "按日统计{d}及之后下单订单的最小与最大实付金额，输出日期、最低实付、最高实付。",
            "列出从{d}起各下单日的单笔实付最小值和最大值，返回日期、最小值和最大值。",
            "自{d}起（含）每日订单实付的下限和上限各是多少？返回日期、最低实付和最高实付。",
        ), "day,MIN(paid_cents),MAX(paid_cents) FROM orders WHERE day>='{d}' GROUP BY day", (1, 2), False),
        ("agg_sku_order_cnt_since", (
            "从{d}起各已售商品分别出现在多少笔不同订单中？返回商品编号和订单数。",
            "统计{d}及之后每种售出商品涉及的订单笔数，输出商品编号与不同订单数。",
            "自{d}起（含）按商品统计购买过该商品的订单数，返回商品编号和订单数。",
            "列出从{d}起每个有销售的商品编号及其对应的不同订单数量。",
        ), "i.product_id,COUNT(DISTINCT i.order_id) FROM order_items i JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY i.product_id", (), False),
        ("agg_order_sku_and_qty", (
            "从{d}起每笔订单分别买了多少种不同商品和多少件商品？返回订单编号、商品种数和总件数。",
            "统计{d}及之后各订单的不同商品种数与购买总件数，输出订单编号、种数和总件数。",
            "自{d}起（含）按订单列出编号、包含的商品种数以及商品总件数。",
            "查询下单日不早于{d}的每笔订单所含商品种数和总购买件数，返回订单编号、商品种数、总件数。",
        ), "o.id,COUNT(DISTINCT i.product_id),SUM(i.qty) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY o.id", (), False),
        ("agg_daily_refund_events_orders", (
            "从{d}起有退款订单的各下单日，分别发生多少次退款、涉及多少笔退款订单？返回日期、退款次数和退款订单数。",
            "按订单下单日统计{d}及之后有退款日期的退款记录笔数和不同退款订单数，返回日期、退款次数、退款订单数。",
            "自{d}起（含）每天共产生几次退款记录及多少笔有退款的订单？输出日期、退款次数和退款订单数。",
            "统计从{d}起各下单日的退款发生次数与涉及的不同订单笔数（仅列有退款的日期），返回日期、退款次数、退款订单数。",
        ), "o.day,COUNT(*),COUNT(DISTINCT r.order_id) FROM orders o JOIN refunds r ON o.id=r.order_id WHERE o.day>='{d}' GROUP BY o.day", (), False),
        ("agg_cat_orders_and_qty", (
            "从{d}起各商品类别分别有多少笔不同订单购买以及共售出多少件？返回类别、订单数和总件数。",
            "按类别统计{d}及之后涉及的不同订单数与总销量，输出类别、订单数和总件数。",
            "自{d}起（含）每个有销售的类别分别对应几笔订单、卖出几件商品？返回类别、订单数、总件数。",
            "列出下单日不早于{d}的各商品类别及其不同订单笔数和累计售出件数。",
        ), "p.category,COUNT(DISTINCT i.order_id),SUM(i.qty)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY p.category", (), False),
        ("agg_refund_sum_by_order_since", (
            "从{d}起列出有退款订单的编号和累计退款金额。",
            "统计{d}及之后下单且存在退款的每笔订单退款总额，返回订单编号和退款合计。",
            "自{d}起（含）发生过退款的订单各自累计退了多少分？输出订单编号与退款总额。",
            "按订单汇总从{d}起有退款记录的订单退款金额，返回订单编号和累计退款额。",
        ), "o.id,SUM(r.cents) FROM orders o JOIN refunds r ON o.id=r.order_id WHERE o.day>='{d}' GROUP BY o.id", (1,), False),
        ("agg_daily_avg_paid", (
            "从{d}起每天订单的平均实付金额是多少？返回日期和平均实付。",
            "按日计算{d}及之后下单订单的实付均值，输出日期与平均实付金额。",
            "自{d}起（含）各下单日的单笔平均实付是多少分？返回日期和均值。",
            "统计下单日不早于{d}的每日订单平均实付，返回日期和平均实付金额。",
        ), "day,AVG(paid_cents) FROM orders WHERE day>='{d}' GROUP BY day", (), False),
        # --- 5. 日期范围与时间边界（6 族 / 72 条）---
        ("date_before_excl_cnt", (
            "在{d_end}之前（不含当天）下单的订单共有几笔？",
            "统计下单日期早于{d_end}（不包括{d_end}）的订单数量。",
            "严格早于{d_end}的订单有多少笔？",
            "查询下单日在{d_end}之前且不含当日的订单笔数。",
        ), "COUNT(*) FROM orders WHERE day<'{d_end}'", (), False),
        ("date_on_or_before_gross", (
            "截至{d_end}（含当天）的订单实付合计是多少（无符合订单计零）？",
            "统计下单日期在{d_end}及以前的订单实付总金额，无记录计零。",
            "在{d_end}及之前（含当日）下单的所有订单共实付多少分（无订单计零）？",
            "计算下单日不晚于{d_end}（含）的订单实付之和，无满足条件订单计零。",
        ), "COALESCE(SUM(paid_cents),0) FROM orders WHERE day<='{d_end}'", (0,), False),
        ("date_after_excl_orders", (
            "在{d}之后（不含当天）下单的订单有哪些？返回订单编号和下单日期。",
            "列出下单日期晚于{d}（不包括{d}）的订单，输出编号与日期。",
            "查询严格晚于{d}下单的订单，返回订单编号和下单日期。",
            "哪些订单是在{d}以后（不含当日）下的单？返回编号和下单日。",
        ), "id,day FROM orders WHERE day>'{d}'", (), False),
        ("date_cross_feb_mar_units", (
            "从2025-02-28至{feb_end}（含首尾）每天下单商品共多少件？返回日期和总件数。",
            "按日统计2025-02-28到{feb_end}（均含）期间售出的商品件数，输出日期和件数。",
            "列出2025-02-28起至{feb_end}（含）各下单日的购买总件数，返回日期与总件数。",
            "查询跨月区间2025-02-28至{feb_end}（含）每日的下单件数，返回日期和件数。",
        ), "o.day,SUM(i.qty) FROM orders o JOIN order_items i ON o.id=i.order_id WHERE o.day>='2025-02-28' AND o.day<='{feb_end}' GROUP BY o.day", (), False),
        ("date_cross_mar_apr_gross", (
            "从{apr_start}至2025-04-01（含首尾）每天实付合计是多少？返回日期和实付合计。",
            "按日统计{apr_start}到2025-04-01（均含）的订单实付总额，输出日期与实付合计。",
            "列出跨月期间{apr_start}至2025-04-01（含）每日实付总金额，返回日期和总额。",
            "查询从{apr_start}起至2025-04-01（含当日）各天的实付金额合计，返回日期和实付合计。",
        ), "day,SUM(paid_cents) FROM orders WHERE day>='{apr_start}' AND day<='2025-04-01' GROUP BY day", (1,), False),
        ("date_march_start_paid_cnt", (
            "从2025-03-01至{d_end}（含首尾）且实付不低于{v_lo}分的订单有几笔？",
            "统计2025-03-01到{d_end}（均含）期间实付达到{v_lo}分及以上的订单数量。",
            "3月初2025-03-01起至{d_end}（含）实付不少于{v_lo}分的订单共有多少笔？",
            "查询下单日在2025-03-01至{d_end}（含）且实付至少{v_lo}分的订单笔数。",
        ), "COUNT(*) FROM orders WHERE day>='2025-03-01' AND day<='{d_end}' AND paid_cents>={v_lo}", (), False),
        # --- 6. ORDER BY 与 Top-K（5 族 / 60 条）---
        ("topk_days_by_orders", (
            "从{d}起按订单数从高到低取前{top}天，订单数相同按日期升序，返回日期和订单数。",
            "找出{d}及之后下单笔数最多的前{top}个日期（并列按日期升序），输出日期和订单数。",
            "自{d}起（含）按当日订单数量降序取前{top}天，同数量按日期从小到大排，返回日期与订单数。",
            "查询从{d}起订单数排名前{top}的下单日，订单数并列时按日期升序，返回日期和订单数。",
        ), "day,COUNT(*) AS c FROM orders WHERE day>='{d}' GROUP BY day ORDER BY c DESC,day ASC LIMIT {top}", (), True),
        ("topk_orders_by_skus", (
            "从{d}起按订单内不同商品种数从高到低取前{top}笔订单，种数相同按订单编号升序，返回订单编号和商品种数。",
            "找出{d}及之后包含商品种类最多的前{top}笔订单（并列按订单编号升序），输出订单编号和商品种数。",
            "自{d}起（含）按不同商品种数降序取前{top}笔订单，种数一致按编号升序，返回订单编号与种数。",
            "查询从{d}起购买商品种数排名前{top}的订单，种数相同时按编号升序，返回编号和商品种数。",
        ), "o.id,COUNT(DISTINCT i.product_id) AS k FROM orders o JOIN order_items i ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY o.id ORDER BY k DESC,o.id ASC LIMIT {top}", (), True),
        ("topk_cats_by_qty", (
            "从{d}起按商品总销量从高到低取前{top}个类别，销量相同按类别升序，返回类别和总件数。",
            "找出{d}及之后售出总件数最多的前{top}个商品类别（并列按类别名称升序），输出类别和总件数。",
            "自{d}起（含）按类别销量降序取前{top}名，件数相同按类别字母升序，返回类别与总件数。",
            "查询从{d}起累计购买件数排名前{top}的商品类别，销量一致按类别升序，返回类别和总件数。",
        ), "p.category,SUM(i.qty) AS s"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY p.category ORDER BY s DESC,p.category ASC LIMIT {top}", (), True),
        ("bottomk_paid_orders", (
            "从{d}起按实付从低到高取前{top}笔订单，实付相同按订单编号升序，返回编号和实付。",
            "找出{d}及之后实付金额最低的前{top}笔订单（并列按编号升序），输出订单编号和实付金额。",
            "自{d}起（含）按实付金额升序取最靠前的{top}笔订单，实付一致按编号升序，返回编号与实付。",
            "查询从{d}起实付最少的{top}笔订单，金额相同时按编号从小到大排，返回订单编号和实付。",
        ), "id,paid_cents FROM orders WHERE day>='{d}' ORDER BY paid_cents ASC,id ASC LIMIT {top}", (1,), True),
        ("topk_days_by_gross", (
            "从{d}起按当日实付合计从高到低取前{top}天，实付相同按日期升序，返回日期和当日实付合计。",
            "找出{d}及之后单日实付总额最高的前{top}天（并列按日期升序），输出日期和实付合计。",
            "自{d}起（含）按日实付总金额降序取前{top}个下单日，金额一致按日期升序，返回日期与实付总额。",
            "查询从{d}起每日实付合计排名前{top}的日期，并列时按日期升序，返回日期和当日实付合计。",
        ), "day,SUM(paid_cents) AS s FROM orders WHERE day>='{d}' GROUP BY day ORDER BY s DESC,day ASC LIMIT {top}", (1,), True),
        # --- 7. 退款、净额与重复计数（6 族 / 72 条）---
        ("net_order_list_since", (
            "从{d}起列出每笔订单的编号、实付金额和订单净额。",
            "查询{d}及之后下单的所有订单，返回订单编号、实付金额以及扣除全部退款后的净额。",
            "自{d}起（含）每笔订单的实付与净额分别是多少？输出订单编号、实付和净额。",
            "列出下单日不早于{d}的全部订单编号、实付金额和净额（未退款按零扣除）。",
        ), "o.id,o.paid_cents,"+N+NET+"WHERE o.day>='{d}'", (1, 2), False),
        ("net_paid_and_refund_totals", (
            "实付不低于{v_lo}分的订单，其实付总金额和累计退款总额各是多少（无符合或无退款计零）？返回实付合计和退款合计。",
            "统计实付达到{v_lo}分及以上订单的实付总额与退款总额（无记录按零），输出实付合计、退款合计。",
            "查询实付不少于{v_lo}分的订单总实付和总退款（均无则计零），按实付总额、退款总额两列返回。",
            "计算实付至少{v_lo}分订单的实付之和与累计退款之和（无符合或无退款计零），返回实付合计和退款合计。",
        ), "COALESCE(SUM(o.paid_cents),0),COALESCE(SUM(t.r),0)"+NET+"WHERE o.paid_cents>={v_lo}", (0, 1), False),
        ("net_daily_gross_and_net", (
            "从{d}起按日统计实付合计和订单净额合计，返回日期、实付合计和净额合计。",
            "列出{d}及之后每天的订单实付总额与扣除退款后的净额总额，输出日期、实付合计、净额合计。",
            "自{d}起（含）各下单日的总实付和总净额分别是多少？返回日期、实付总额和净额总额。",
            "按订单下单日汇总从{d}起的实付总金额与净额总金额，返回日期、实付合计、净额合计。",
        ), "o.day,SUM(o.paid_cents),SUM("+N+")"+NET+"WHERE o.day>='{d}' GROUP BY o.day", (1, 2), False),
        ("net_orders_between_cnt", (
            "订单净额在{v_lo}至{v_hi}分（含）之间的订单共有几笔？",
            "统计扣除全部退款后净额处于{v_lo}分到{v_hi}分（含首尾）的订单数量。",
            "有多少笔订单的净额不低于{v_lo}分且不超过{v_hi}分？",
            "查询订单净额大于等于{v_lo}分并且小于等于{v_hi}分的订单笔数。",
        ), "COUNT(*)"+NET+"WHERE "+N+">={v_lo} AND "+N+"<={v_hi}", (), False),
        ("net_daily_paid_and_units", (
            "从{d}起按日统计订单实付总额和下单商品总件数，返回日期、实付总额和总件数。",
            "汇总{d}及之后每天的实付合计与购买总件数，输出日期、实付总额、总件数。",
            "自{d}起（含）各天订单共实付多少分、共买多少件商品？返回日期、实付合计和商品总件数。",
            "按日列出从{d}起的订单实付总金额与商品购买总件数，返回日期、实付总额、总件数。",
        ), "o.day,SUM(o.paid_cents),SUM(b.q) FROM orders o"+Q+"WHERE o.day>='{d}' GROUP BY o.day", (1,), False),
        ("net_sum_paid_gte", (
            "实付不低于{v_lo}分的订单，其订单净额合计是多少（无符合订单计零）？",
            "统计实付达到{v_lo}分及以上的订单扣除全部退款后的净额总和（无记录计零）。",
            "实付不少于{v_lo}分的所有订单净额一共是多少分（若无符合订单则计零）？",
            "计算实付金额至少为{v_lo}分的订单净额之和，无符合订单时计零。",
        ), "COALESCE(SUM("+N+"),0)"+NET+"WHERE o.paid_cents>={v_lo}", (0,), False),
        # --- 8. 子查询、HAVING 与复杂组合（5 族 / 60 条）---
        ("subq_days_having_orders", (
            "从{d}起哪些日期的下单笔数至少为{m_ord}笔？返回日期和订单数。",
            "找出{d}及之后订单数量达到{m_ord}笔及以上的下单日，输出日期和订单数。",
            "自{d}起（含）每天下单不少于{m_ord}笔的日期有哪些？返回日期与订单笔数。",
            "筛选从{d}起单日订单数不低于{m_ord}笔的日期，返回日期和订单数。",
        ), "day,COUNT(*) FROM orders WHERE day>='{d}' GROUP BY day HAVING COUNT(*)>={m_ord}", (), False),
        ("subq_cats_having_qty", (
            "从{d}起哪些商品类别的售出总件数至少为{m_qty}件？返回类别和总件数。",
            "找出{d}及之后累计销量达到{m_qty}件及以上的类别，输出类别和总件数。",
            "自{d}起（含）卖出不少于{m_qty}件的商品类别有哪些？返回类别与售出件数。",
            "筛选从{d}起总购买件数不低于{m_qty}件的商品类别，返回类别和总件数。",
        ), "p.category,SUM(i.qty)"+ITEMS+"JOIN orders o ON o.id=i.order_id WHERE o.day>='{d}' GROUP BY p.category HAVING SUM(i.qty)>={m_qty}", (), False),
        ("subq_in_cat_orders_list", (
            "从{d}起购买过类别{c}商品的订单有哪些？返回订单编号和实付金额。",
            "列出{d}及之后下单且包含类别{c}商品的订单，输出订单编号与实付金额。",
            "自{d}起（含）哪些订单买过类别{c}的商品？返回订单编号和整单实付。",
            "查询下单日不早于{d}且含有类别{c}商品的订单，返回编号和实付金额。",
        ), "id,paid_cents FROM orders WHERE day>='{d}' AND id IN (SELECT i.order_id"+ITEMS+"WHERE p.category='{c}')", (1,), False),
        ("subq_not_exists_cat_cnt", (
            "从{d}起未购买类别{c}商品的订单有几笔？",
            "统计{d}及之后下单且不含任何类别{c}商品的订单数量。",
            "自{d}起（含）有多少笔订单没有买过类别{c}的商品？",
            "查询下单日不早于{d}并且明细中不包含类别{c}商品的订单笔数。",
        ), "COUNT(*) FROM orders o WHERE o.day>='{d}' AND NOT EXISTS (SELECT 1"+ITEMS+"WHERE i.order_id=o.id AND p.category='{c}')", (), False),
        ("subq_units_and_refund_cnt", (
            "整单购买总件数至少{q_ord}件且累计退款至少{r_lo}分的订单有几笔？",
            "统计商品总件数达到{q_ord}件及以上并且退款合计不少于{r_lo}分的订单数量。",
            "同时满足整单件数不低于{q_ord}件、退款总额不低于{r_lo}分的订单有多少笔？",
            "查询购买总件数至少{q_ord}件且总退款金额达到{r_lo}分及以上的订单笔数。",
        ), "COUNT(*) FROM (SELECT order_id FROM order_items GROUP BY order_id HAVING SUM(qty)>={q_ord}) b JOIN (SELECT order_id FROM refunds GROUP BY order_id HAVING SUM(cents)>={r_lo}) r ON b.order_id=r.order_id", (), False),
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
    """按样本下标 j 生成确定性业务参数。保留前 11 个既有键，新增键仅服务于扩充模板。"""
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
        # 新增训练模板使用的业务参数，覆盖金额边界、跨月日期、件数与聚合阈值。
        v_lo=1500 + j * 400,
        v_hi=5500 + j * 350,
        r_lo=150 + j * 25,
        c2=CATEGORIES[(j + 3) % len(CATEGORIES)],
        d_end=f"2025-03-{9 + j * 2:02}",
        feb_end=f"2025-03-{5 + j * 2:02}",
        apr_start=f"2025-03-{6 + j * 2:02}",
        q_line=2 + (j % 3),
        m_ord=2 + (j % 2),
        m_qty=3 + (j % 4),
        q_ord=4 + (j % 4),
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


def paired_records(seed, variant):
    """只拆分部分退款，配对快照中每单退款总分和其他三张表保持不变。"""
    if variant not in ("simple", "split"):
        raise ValueError("未知退款快照")
    tables = records("train", seed, "simple")
    if variant == "split":
        refunds = []
        for oid, cents in tables["refunds"]:
            if oid % 3:
                refunds.extend([(oid, cents // 2), (oid, cents - cents // 2)])
            else:
                refunds.append((oid, cents))
        tables["refunds"] = refunds
    return tables


def populate(db, tables):
    for name, cols in COLUMNS.items():
        decl = ",".join(c + (" TEXT" if c in ("day", "category") else " INTEGER") for c in cols)
        db.execute(f"CREATE TABLE {name}({decl})")
        db.executemany(f"INSERT INTO {name} VALUES ({','.join('?' * len(cols))})", tables[name])
    db.commit()


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def select_question_template(question, j):
    """单字符串模板直接返回；多问法元组按每 3 组参数切换一种问法，实现 4 问法 × 3 参数分布。"""
    if isinstance(question, (tuple, list)):
        return question[(j // 3) % len(question)]
    return question


def generate(split):
    """按切分确定性生成题目及多快照摘要。前 40 个训练模板族完全保留原种子和 GRPO 标记。"""
    split_index = list(FAMILIES).index(split)
    variants_per_family = SPLIT_VARIANTS[split]
    for family, (key, question, query, cents, ordered) in enumerate(FAMILIES[split]):
        is_extra_train = split == "train" and family >= ORIGINAL_TRAIN_FAMILIES
        for j in range(variants_per_family):
            if is_extra_train:
                # 新增训练模板使用 90000 起独立种子区间，避免与原训练集及评测集冲突。
                seed = EXTRA_TRAIN_SEED_BASE + (family - ORIGINAL_TRAIN_FAMILIES) * 100 + j
            else:
                index = family * 100 + j
                seed = 42000 + split_index * 10000 + index
            args = params(j)
            sql = "SELECT " + query.format(**args)
            question_template = select_question_template(question, j)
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
                question=question_template.format(**args),
                gold_sql=sql,
                # 仅保留原有 40 个训练模板族的前 4 题作为 160 条 GRPO 采样集，新增样本默认 false。
                grpo=split == "train" and family < ORIGINAL_TRAIN_FAMILIES and j < GRPO_PER_FAMILY,
                ordered=ordered,
                cents=list(cents),
                snapshots=snapshots,
                probe_condition="订单与多行明细或退款关联后存在重复计数或丢单风险" if split == "challenge" else None,
            )
    if split == "dev":
        for i, question in enumerate(CLARIFY):
            yield dict(id=f"dev-clarify-{i}", kind="clarify", question=question, split=split)


def main(argv=None):
    """核对或安全重建冻结清单。--rebuild-train 仅重建训练集，严禁改写评测划分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--rebuild", action="store_true", help="重建全部切分清单")
    group.add_argument("--rebuild-train", action="store_true",
                       help="仅重建 train.jsonl，同时校验 dev/test/challenge 保持冻结不变")
    args = parser.parse_args(argv)
    root = Path("data/manifests")
    root.mkdir(parents=True, exist_ok=True)
    for split in FAMILIES:
        tasks = list(generate(split))
        content = "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in tasks)
        path = root / (split + ".jsonl")
        allow_write = args.rebuild or (args.rebuild_train and split == "train")
        if not allow_write and path.exists() and path.read_text(encoding="utf8") != content:
            raise ValueError(f"Frozen manifest differs: {path}")
        # 默认核对已有清单时不触碰文件，防止校验过程中改写原始数据。
        if allow_write or not path.exists():
            path.write_text(content, encoding="utf8", newline="\n")
        print(split, Counter(row["kind"] for row in tasks), digest(tasks))


if __name__ == "__main__":
    main()
