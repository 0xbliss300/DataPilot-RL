"""Cross-check the SQL answers with independent Python aggregations."""
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
import unittest

from datapilot.benchmark import MANIFESTS, PREVIOUS_TRAIN_MANIFEST
from datapilot.dataset import (CATEGORIES, COLUMNS, EXTRA_TRAIN_CATEGORIES, EXTRA_TRAIN_SEED_BASE,
                               FAMILIES, ORIGINAL_TRAIN_FAMILIES, digest, generate, params,
                               populate, records)
from datapilot.evaluate import score
from datapilot.executor import _query, _validate
from datapilot.prompts import prompt


def reference(task, tables):
    j = int(task["id"].split("-")[-1]) - 1
    args = params(j)
    p = args["p"]
    cat = args["c"]
    price = args["v"]
    price_hi = args["v2"]
    sum_thresh = args["s"]
    refund = args["r"]
    start = args["d"]
    end = args["e"]
    min_skus = args["k"]
    min_units = args["u"]
    top = args["top"]
    v_lo = args["v_lo"]
    v_hi = args["v_hi"]
    r_lo = args["r_lo"]
    c2 = args["c2"]
    d_end = args["d_end"]
    feb_end = args["feb_end"]
    apr_start = args["apr_start"]
    q_line = args["q_line"]
    m_ord = args["m_ord"]
    m_qty = args["m_qty"]
    q_ord = args["q_ord"]

    products = dict(tables["products"])
    paid, dates = {}, {}
    units, refunded, times = Counter(), Counter(), Counter()
    skus = defaultdict(dict)
    for i, day, amount in tables["orders"]:
        paid[i], dates[i] = amount, day
    for i, prod, qty in tables["order_items"]:
        units[i] += qty
        skus[i][prod] = qty
    for i, amount in tables["refunds"]:
        refunded[i] += amount
        times[i] += 1
    net = {i: paid[i] - refunded[i] for i in paid}
    since = [i for i in paid if dates[i] >= start]
    window = [i for i in paid if start <= dates[i] <= end]
    march = [i for i in paid if start <= dates[i] <= "2025-03-31"]
    containing = [i for i in paid if p in skus[i]]
    cat_orders = [i for i in paid if any(products[prod] == cat for prod in skus[i])]
    days = set(dates.values())

    def total(values):
        values = list(values)
        return sum(values) if values else None

    def group(ids, keys, amounts, op=sum):
        groups = defaultdict(list)
        for i in ids:
            groups[keys[i]].append(amounts[i])
        return [(key, op(values)) for key, values in groups.items()]

    def items(ids, key):
        counter = Counter()
        for i in ids:
            for prod, qty in skus[i].items():
                counter[key(prod)] += qty
        return list(counter.items())

    match task["template"]:
        # train (40)
        case "paid": return [(sum(v >= price for v in paid.values()),)]
        case "volume": return group(since, dates, units)
        case "net": return [(total(net[i] for i in since),)]
        case "sku": return [(total(skus[i][p] for i in containing),)]
        case "refunded": return [(i,) for i in paid if refunded[i] >= refund]
        case "peak": return [(max((paid[i] for i in since), default=None),)]
        case "quiet": return [(i,) for i in since if not times[i]]
        case "catalog": return [(prod,) for prod, c in products.items() if c == cat]
        case "basket": return [(i,) for i in paid if len(skus[i]) >= min_skus]
        case "gross": return [(total(paid[i] for i in since),)]
        case "min_paid": return [(min((paid[i] for i in since), default=None),)]
        case "daily_cnt": return group(since, dates, {i: 1 for i in paid})
        case "window_gross": return [(total(paid[i] for i in window),)]
        case "window_orders": return [(len(window),)]
        case "march_net": return [(total(net[i] for i in march),)]
        case "refund_sum": return [(sum(refunded[i] for i in since),)]
        case "refund_cnt": return [(sum(times[i] > 0 for i in since),)]
        case "no_refund_cnt": return [(sum(times[i] == 0 for i in since),)]
        case "sku_orders": return [(len(containing),)]
        case "cat_qty":
            return [(sum(qty for i in paid for prod, qty in skus[i].items() if products[prod] == cat),)]
        case "cat_skus_sold":
            groups = defaultdict(set)
            for i in since:
                for prod in skus[i]:
                    groups[products[prod]].add(prod)
            return [(c, len(prods)) for c, prods in groups.items()]
        case "order_units_list": return [(i,) for i in paid if units[i] >= min_units]
        case "high_qty_sku":
            return [(prod,) for prod, qty in items(paid, lambda x: x) if qty >= min_units]
        case "daily_net_since": return group(since, dates, net)
        case "daily_refund_since": return group([i for i in since if times[i]], dates, refunded)
        case "paid_between": return [(sum(price <= v <= price_hi for v in paid.values()),)]
        case "net_gte_cnt": return [(sum(n >= price for n in net.values()),)]
        case "max_order_net": return [(max((net[i] for i in since), default=None),)]
        case "min_order_net": return [(min((net[i] for i in since), default=None),)]
        case "cat_orders_since":
            return [(sum(any(products[prod] == cat for prod in skus[i]) for i in since),)]
        case "sku_qty_since": return [(sum(skus[i].get(p, 0) for i in since),)]
        case "refund_times_per_order": return [(i, times[i]) for i in since if times[i]]
        case "multi_item_cnt": return [(sum(len(skus[i]) >= min_skus for i in since),)]
        case "paid_with_refund": return [(sum(paid[i] for i in paid if refunded[i] >= refund),)]
        case "net_with_refund": return [(sum(net[i] for i in since if times[i]),)]
        case "sku_max_qty": return [(max((skus[i][p] for i in containing), default=None),)]
        case "daily_distinct_skus":
            groups = defaultdict(set)
            for i in since:
                groups[dates[i]].update(skus[i].keys())
            return [(d, len(prods)) for d, prods in groups.items()]
        case "busy_days":
            return [(d, q) for d, q in group(paid, dates, units) if q >= min_units]
        case "top_paid_orders":
            return sorted(((i, paid[i]) for i in since), key=lambda x: (-x[1], x[0]))[:top]
        case "top_net_orders":
            return sorted(((i, net[i]) for i in since), key=lambda x: (-x[1], x[0]))[:top]

        # 新增训练集模板独立 Python 参考计算（60 族）
        # 1. 单表查询与条件过滤（12）
        case "orders_id_paid_gte":
            return [(i, paid[i]) for i in paid if paid[i] >= price]
        case "orders_window_paid_list":
            return [(i, dates[i], paid[i]) for i in window if paid[i] >= v_lo]
        case "orders_paid_open_range":
            return [(i, paid[i]) for i in paid if v_lo < paid[i] < v_hi]
        case "orders_distinct_days_paid_gt":
            return [(d,) for d in {dates[i] for i in paid if paid[i] > price}]
        case "orders_paid_lte_sorted":
            return sorted(((i, paid[i]) for i in paid if paid[i] <= v_hi), key=lambda x: x[0])
        case "orders_paid_lt_sum":
            return [(sum(paid[i] for i in paid if paid[i] < price),)]
        case "orders_since_paid_lt_cnt":
            return [(sum(paid[i] < v_hi for i in since),)]
        case "items_sku_qty_filter":
            return [(i, prod, qty) for i, prod, qty in tables["order_items"]
                    if prod >= p and qty >= q_line]
        case "items_distinct_skus_qty":
            return [(prod,) for prod in {prod for _, prod, qty in tables["order_items"]
                                         if qty >= q_line}]
        case "products_two_cats_sorted":
            return sorted(((prod, c) for prod, c in products.items() if c in (cat, c2)),
                          key=lambda x: x[0])
        case "refunds_record_cnt_gte":
            return [(sum(cents >= r_lo for _, cents in tables["refunds"]),)]
        case "refunds_distinct_orders_gte":
            return [(oid,) for oid in {oid for oid, cents in tables["refunds"] if cents >= r_lo}]

        # 2. 单表与多表查询对照（8）
        case "contrast_paid_gte_since":
            return [(i, paid[i]) for i in since if paid[i] >= v_lo]
        case "contrast_net_gte_since":
            return [(i, net[i]) for i in since if net[i] >= v_lo]
        case "contrast_paid_has_refund":
            return [(i, paid[i]) for i in paid if paid[i] >= v_lo and times[i] > 0]
        case "contrast_paid_no_refund":
            return [(i, paid[i]) for i in paid if paid[i] >= v_lo and times[i] == 0]
        case "contrast_with_sku_cnt":
            return [(sum(p in skus[i] for i in since),)]
        case "contrast_without_sku_cnt":
            return [(sum(p not in skus[i] for i in since),)]
        case "contrast_sku_with_refund":
            return [(i,) for i in containing if times[i] > 0]
        case "contrast_sku_no_refund":
            return [(i,) for i in containing if times[i] == 0]

        # 3. 多表 JOIN 与字段归属（10）
        case "join_cat_sku_qty_all":
            counter = Counter()
            for i in paid:
                for prod, qty in skus[i].items():
                    if products[prod] == cat:
                        counter[prod] += qty
            return list(counter.items())
        case "join_cat_sku_qty_since":
            counter = Counter()
            for i in since:
                for prod, qty in skus[i].items():
                    if products[prod] == cat:
                        counter[prod] += qty
            return list(counter.items())
        case "join_sku_daily_qty":
            counter = Counter()
            for i in since:
                if p in skus[i]:
                    counter[dates[i]] += skus[i][p]
            return list(counter.items())
        case "join_cat_window_qty":
            return [(sum(qty for i in window for prod, qty in skus[i].items()
                         if products[prod] == cat),)]
        case "join_daily_distinct_cats":
            groups = defaultdict(set)
            for i in since:
                for prod in skus[i]:
                    groups[dates[i]].add(products[prod])
            return [(d, len(cats)) for d, cats in groups.items()]
        case "join_order_refund_records":
            return [(oid, dates[oid], cents) for oid, cents in tables["refunds"]
                    if dates[oid] >= start and cents >= r_lo]
        case "join_order_agg_refund_list":
            return [(i, refunded[i]) for i in since]
        case "join_order_agg_items_list":
            return [(i, paid[i], units[i]) for i in since if units[i] > 0]
        case "join_order_agg_items_paid_sum":
            return [(sum(paid[i] for i in since if units[i] >= q_ord),)]
        case "join_sku_paid_order_detail":
            return [(i, dates[i], skus[i][p]) for i in containing if paid[i] >= v_lo]

        # 4. GROUP BY 与聚合函数（8）
        case "agg_daily_gross_since":
            return group(since, dates, paid)
        case "agg_daily_min_max_paid":
            groups = defaultdict(list)
            for i in since:
                groups[dates[i]].append(paid[i])
            return [(d, min(vs), max(vs)) for d, vs in groups.items()]
        case "agg_sku_order_cnt_since":
            groups = defaultdict(set)
            for i in since:
                for prod in skus[i]:
                    groups[prod].add(i)
            return [(prod, len(ords)) for prod, ords in groups.items()]
        case "agg_order_sku_and_qty":
            return [(i, len(skus[i]), units[i]) for i in since if skus[i]]
        case "agg_daily_refund_events_orders":
            ev = Counter()
            ords = defaultdict(set)
            for oid, _ in tables["refunds"]:
                if dates[oid] >= start:
                    ev[dates[oid]] += 1
                    ords[dates[oid]].add(oid)
            return [(d, ev[d], len(ords[d])) for d in ev]
        case "agg_cat_orders_and_qty":
            ords = defaultdict(set)
            qtys = Counter()
            for i in since:
                for prod, qty in skus[i].items():
                    c = products[prod]
                    ords[c].add(i)
                    qtys[c] += qty
            return [(c, len(ords[c]), qtys[c]) for c in qtys]
        case "agg_refund_sum_by_order_since":
            return [(i, refunded[i]) for i in since if times[i] > 0]
        case "agg_daily_avg_paid":
            return group(since, dates, paid, lambda a: sum(a) / len(a))

        # 5. 日期范围与时间边界（6）
        case "date_before_excl_cnt":
            return [(sum(dates[i] < d_end for i in paid),)]
        case "date_on_or_before_gross":
            return [(sum(paid[i] for i in paid if dates[i] <= d_end),)]
        case "date_after_excl_orders":
            return [(i, dates[i]) for i in paid if dates[i] > start]
        case "date_cross_feb_mar_units":
            return group([i for i in paid if "2025-02-28" <= dates[i] <= feb_end], dates, units)
        case "date_cross_mar_apr_gross":
            return group([i for i in paid if apr_start <= dates[i] <= "2025-04-01"], dates, paid)
        case "date_march_start_paid_cnt":
            return [(sum("2025-03-01" <= dates[i] <= d_end and paid[i] >= v_lo for i in paid),)]

        # 6. ORDER BY 与 Top-K（5）
        case "topk_days_by_orders":
            return sorted(group(since, dates, {i: 1 for i in paid}),
                          key=lambda x: (-x[1], x[0]))[:top]
        case "topk_orders_by_skus":
            return sorted(((i, len(skus[i])) for i in since if skus[i]),
                          key=lambda x: (-x[1], x[0]))[:top]
        case "topk_cats_by_qty":
            return sorted(items(since, products.get), key=lambda x: (-x[1], x[0]))[:top]
        case "bottomk_paid_orders":
            return sorted(((i, paid[i]) for i in since), key=lambda x: (x[1], x[0]))[:top]
        case "topk_days_by_gross":
            return sorted(group(since, dates, paid), key=lambda x: (-x[1], x[0]))[:top]

        # 7. 退款、净额与重复计数（6）
        case "net_order_list_since":
            return [(i, paid[i], net[i]) for i in since]
        case "net_paid_and_refund_totals":
            return [(sum(paid[i] for i in paid if paid[i] >= v_lo),
                     sum(refunded[i] for i in paid if paid[i] >= v_lo))]
        case "net_daily_gross_and_net":
            gross_g, net_g = defaultdict(int), defaultdict(int)
            for i in since:
                gross_g[dates[i]] += paid[i]
                net_g[dates[i]] += net[i]
            return [(d, gross_g[d], net_g[d]) for d in gross_g]
        case "net_orders_between_cnt":
            return [(sum(v_lo <= net[i] <= v_hi for i in paid),)]
        case "net_daily_paid_and_units":
            paid_g, qty_g = defaultdict(int), defaultdict(int)
            for i in since:
                if units[i] > 0:
                    paid_g[dates[i]] += paid[i]
                    qty_g[dates[i]] += units[i]
            return [(d, paid_g[d], qty_g[d]) for d in paid_g]
        case "net_sum_paid_gte":
            return [(sum(net[i] for i in paid if paid[i] >= v_lo),)]

        # 8. 子查询、HAVING 与复杂组合（5）
        case "subq_days_having_orders":
            return [(d, cnt) for d, cnt in group(since, dates, {i: 1 for i in paid})
                    if cnt >= m_ord]
        case "subq_cats_having_qty":
            return [(c, qty) for c, qty in items(since, products.get) if qty >= m_qty]
        case "subq_in_cat_orders_list":
            return [(i, paid[i]) for i in since if i in cat_orders]
        case "subq_not_exists_cat_cnt":
            return [(sum(i not in cat_orders for i in since),)]
        case "subq_units_and_refund_cnt":
            return [(sum(units[i] >= q_ord and refunded[i] >= r_lo for i in paid),)]

        # dev (10)
        case "single": return [(i, dates[i]) for i in paid if paid[i] < price]
        case "aggregate": return [(d, v) for d, v in group(paid, dates, paid) if v > price]
        case "join": return [(len(cat_orders),)]
        case "date": return [(sum(start <= d <= "2025-03-31" for d in days),)]
        case "refund": return group([i for i in paid if paid[i] >= price], dates, net)
        case "dev_window_net": return [(total(net[i] for i in window),)]
        case "dev_cat_daily":
            counter = Counter()
            for i in since:
                qty = sum(q for prod, q in skus[i].items() if products[prod] == cat)
                if qty:
                    counter[dates[i]] += qty
            return list(counter.items())
        case "dev_no_refund_gross": return [(sum(paid[i] for i in since if not times[i]),)]
        case "dev_refund_orders_cnt": return [(sum(times[i] > 0 and refunded[i] < refund for i in paid),)]
        case "dev_top_skus":
            return sorted(items(since, lambda x: x), key=lambda x: (-x[1], x[0]))[:top]

        # test (12)
        case "repeat": return [(sum(times[i] > 1 for i in since),)]
        case "range": return group(since, dates, paid, lambda a: max(a) - min(a))
        case "category_units": return items(since, products.get)
        case "first": return [(min((dates[i] for i in containing), default=None),)]
        case "loss": return [(i, n) for i, n in net.items() if n < price]
        case "march": return [(total(paid[i] for i in march if times[i]),)]
        case "last_sale": return [(max((dates[i] for i in containing), default=None),)]
        case "march_refund_sum": return [(sum(refunded[i] for i in march),)]
        case "cat_min_order_paid": return [(min((paid[i] for i in cat_orders), default=None),)]
        case "daily_net_above":
            return [(d, n) for d, n in group(paid, dates, net) if n > sum_thresh]
        case "window_cat_orders":
            groups = defaultdict(set)
            for i in window:
                for prod in skus[i]:
                    groups[products[prod]].add(i)
            return [(c, len(ords)) for c, ords in groups.items()]
        case "top_refund_orders":
            return sorted(((i, refunded[i]) for i in since if times[i]),
                          key=lambda x: (-x[1], x[0]))[:top]

        # challenge (20)
        case "basket_net": return [(total(net[i] for i in paid if units[i] >= p),)]
        case "sku_paid": return [(total(paid[i] for i in containing),)]
        case "refund_units": return [(total(units[i] for i in paid if refunded[i] >= refund),)]
        case "sku_refunds": return [(sum(refunded[i] for i in containing),)]
        case "daily_unpaid": return group([i for i in since if not times[i]], dates, paid)
        case "units_net": return group(since, units, net)
        case "multi_paid": return [(total(paid[i] for i in since if len(skus[i]) > 1),)]
        case "refund_day": return group([i for i in since if times[i]], dates, units)
        case "max_refund": return group(since, units, refunded, max)
        case "positive": return items([i for i in paid if net[i] >= price], lambda x: x)
        case "cat_order_paid": return [(total(paid[i] for i in cat_orders),)]
        case "cat_order_net": return [(total(net[i] for i in cat_orders),)]
        case "sku_order_net": return [(total(net[i] for i in containing),)]
        case "march_basket_net": return [(total(net[i] for i in march if units[i] >= p),)]
        case "multi_sku_net": return [(total(net[i] for i in since if len(skus[i]) >= min_skus),)]
        case "no_refund_units_day": return group([i for i in since if not times[i]], dates, units)
        case "repeat_refund_net": return [(sum(net[i] for i in since if times[i] > 1),)]
        case "cat_refund_sum": return [(sum(refunded[i] for i in cat_orders),)]
        case "sku_count_net_group":
            return group(since, {i: len(skus[i]) for i in paid}, net)
        case "top_daily_net":
            return sorted(group(march, dates, net), key=lambda x: (-x[1], x[0]))[:top]

        case _: raise AssertionError(task["id"])


class DatasetTests(unittest.TestCase):
    def test_frozen_splits(self):
        seen = set()
        seen_ids = set()
        seen_seeds = set()
        all_template_sql = set()
        all_template_q = set()
        cat_re = f"[{CATEGORIES[0]}-{CATEGORIES[-1]}]|\\d+"

        for split, n in zip(FAMILIES, (1200, 110, 120, 200), strict=True):
            tasks = list(generate(split))
            frozen = Path(__file__).resolve().parents[1] / "data/manifests" / (split + ".jsonl")
            self.assertEqual(tasks, [json.loads(s) for s in frozen.read_text(encoding="utf8").splitlines()])
            self.assertEqual(digest(tasks), MANIFESTS[split])
            self.assertEqual(len(tasks), n)
            self.assertEqual(sum(bool(t.get("grpo")) for t in tasks), 160 if split == "train" else 0)
            keys = set()
            by_template_sql = {}
            by_template_qs = defaultdict(set)
            for t in tasks:
                self.assertNotIn(t["id"], seen_ids)
                seen_ids.add(t["id"])
                if t["kind"] == "clarify":
                    continue
                self.assertNotIn(t["seed"], seen_seeds)
                seen_seeds.add(t["seed"])
                self.assertIsNone(_validate(t["gold_sql"]), t["id"])
                norm_sql = re.sub(r"'[^']*'|\d+", "?", t["gold_sql"])
                norm_q = re.sub(cat_re, "?", t["question"])
                by_template_sql.setdefault(t["template"], norm_sql)
                by_template_qs[t["template"]].add(norm_q)
                keys.update([t["db_family"], t["template"], t["seed"], norm_sql, norm_q])
                self.assertTrue(keys.isdisjoint(seen), keys & seen)
                text = prompt(t["question"])
                for forbidden in ("gold_sql", "13500", "snapshots", "result_hash", t["gold_sql"]):
                    self.assertNotIn(forbidden, text)
                for s in t["snapshots"]:
                    data = records(split, t["seed"], s["variant"])
                    ref_rows = reference(t, data)
                    expected = ref_rows if t.get("ordered") else sorted(ref_rows)
                    self.assertEqual(digest(expected), s["result_hash"], (t["id"], s["variant"]))
            for tmpl, norm_sql in by_template_sql.items():
                self.assertNotIn(norm_sql, all_template_sql, f"Duplicate canonical SQL: {tmpl}")
                all_template_sql.add(norm_sql)
                for norm_q in by_template_qs[tmpl]:
                    self.assertNotIn(norm_q, all_template_q, f"Duplicate canonical question: {tmpl}")
                    all_template_q.add(norm_q)
            seen.update(keys)

    def test_train_expansion_integrity(self):
        """校验训练集 1200 条完整保留原 480 条、无新增重复、分类配额准确且双快照均可安全执行。"""
        train = list(generate("train"))
        self.assertEqual(len(FAMILIES["train"]), 100)
        self.assertEqual(len(train), 1200)
        # 前 480 条必须与扩充前的冻结摘要完全一致，确保顺序、种子、题号和 GRPO 标记无漂移。
        self.assertEqual(digest(train[:480]), PREVIOUS_TRAIN_MANIFEST["sha256"])
        self.assertEqual(sum(t["grpo"] for t in train[:480]), 160)
        self.assertTrue(all(not t["grpo"] for t in train[480:]))
        self.assertTrue(all(EXTRA_TRAIN_SEED_BASE <= t["seed"] <= 99999 for t in train[480:]))

        # 核对新增 60 个模板族的类别数量与多问法要求（每族至少 3 种等价中文表达）。
        expected_counts = {
            "单表查询与条件过滤": 12,
            "单表与多表查询对照": 8,
            "多表 JOIN 与字段归属": 10,
            "GROUP BY 与聚合函数": 8,
            "日期范围与时间边界": 6,
            "ORDER BY 与 Top-K": 5,
            "退款、净额与重复计数": 6,
            "子查询、HAVING 与复杂组合": 5,
        }
        self.assertEqual({k: len(v) for k, v in EXTRA_TRAIN_CATEGORIES.items()}, expected_counts)
        extra_families = FAMILIES["train"][ORIGINAL_TRAIN_FAMILIES:]
        self.assertEqual([f[0] for f in extra_families],
                         [k for ks in EXTRA_TRAIN_CATEGORIES.values() for k in ks])
        for key, question, *_ in extra_families:
            self.assertIsInstance(question, tuple, key)
            self.assertGreaterEqual(len(set(question)), 3, key)

        # 新增 720 条无重复问答对，且所有 2400 次快照在只读权限限制下均正确执行且不截断。
        new_pairs = {(t["question"], t["gold_sql"]) for t in train[480:]}
        self.assertEqual(len(new_pairs), 720)
        perms = {k.lower(): sorted({c.lower() for c in cols}) for k, cols in COLUMNS.items()}
        for t in train:
            for snap in t["snapshots"]:
                tables = records("train", t["seed"], snap["variant"])
                with closing(sqlite3.connect(":memory:")) as db:
                    populate(db, tables)
                    res = _query(db, t["gold_sql"], 100, 2000, 1048576, perms)
                self.assertEqual(res.status, "ok", (t["id"], snap["variant"], res.error_code))
                self.assertFalse(res.truncated, (t["id"], snap["variant"]))
                for col in t["cents"]:
                    for row in res.rows:
                        self.assertTrue(row[col] is None or type(row[col]) is int, (t["id"], col, row))

    def test_score(self):
        dev_tasks = [t for t in generate("dev") if t["kind"] == "sql"]
        task = dev_tasks[0]
        pred = dict(id=task["id"], raw=task["gold_sql"], complete=True)
        self.assertEqual(score(task, pred)["ex"], 1)
        self.assertEqual(score(task, dict(pred, complete=False))["ex"], 0)
        self.assertEqual(score(task, dict(pred, raw="DELETE FROM orders"))["ex"], 0)

        ordered_task = next(t for t in dev_tasks if t["ordered"])
        ordered_pred = dict(id=ordered_task["id"], raw=ordered_task["gold_sql"], complete=True)
        self.assertEqual(score(ordered_task, ordered_pred)["ex"], 1)

        challenge_task = next(generate("challenge"))
        challenge_pred = dict(id=challenge_task["id"], raw=challenge_task["gold_sql"], complete=True)
        self.assertEqual(score(challenge_task, challenge_pred)["ex"], 1)
