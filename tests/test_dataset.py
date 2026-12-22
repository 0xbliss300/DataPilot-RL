"""Cross-check the SQL answers with independent Python aggregations."""
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
import unittest

from datapilot.dataset import CATEGORIES, FAMILIES, digest, generate, params, records
from datapilot.evaluate import score
from datapilot.executor import _validate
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

        for split, n in zip(FAMILIES, (480, 110, 120, 200), strict=True):
            tasks = list(generate(split))
            frozen = Path(__file__).resolve().parents[1] / "data/manifests" / (split + ".jsonl")
            self.assertEqual(tasks, [json.loads(s) for s in frozen.read_text(encoding="utf8").splitlines()])
            self.assertEqual(len(tasks), n)
            self.assertEqual(sum(bool(t.get("grpo")) for t in tasks), 160 if split == "train" else 0)
            keys = set()
            by_template = {}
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
                by_template.setdefault(t["template"], (norm_sql, norm_q))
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
            for tmpl, (norm_sql, norm_q) in by_template.items():
                self.assertNotIn(norm_sql, all_template_sql, f"Duplicate canonical SQL: {tmpl}")
                self.assertNotIn(norm_q, all_template_q, f"Duplicate canonical question: {tmpl}")
                all_template_sql.add(norm_sql)
                all_template_q.add(norm_q)
            seen.update(keys)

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
