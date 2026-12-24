"""验证两份退款快照的控制变量、反例、题目隔离和采样绑定。"""
from collections import Counter
from pathlib import Path
from unittest import TestCase
from unittest.mock import Mock

from datapilot.dataset import paired_records
from datapilot.executor import _validate
from datapilot.grpo import paired, pool
from datapilot.grpo.preflight import metadata, paths, select_tasks
from datapilot.grpo.reward_audit import diversity, grade, validate
from datapilot.grpo.train_grpo import examples, settings


class PairedTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = paired.load_pool()

    def test_frozen_and_isolated(self):
        self.assertEqual(list(paired.generate()), self.rows)
        for row in self.rows:
            self.assertIsNone(_validate(row["gold_sql"]))
        old = pool.load_pool()
        copied = dict(self.rows[0], question=old[0]["question"])
        with self.assertRaisesRegex(ValueError, "question"):
            pool.validate([copied, *self.rows[1:]], families=20, extra=old)

    def test_only_refund_granularity_changes(self):
        def totals(rows):
            amounts = Counter()
            for oid, cents in rows:
                self.assertGreater(cents, 0)
                amounts[oid] += cents
            return amounts

        for task in self.rows:
            a, b = [paired_records(task["seed"], v) for v in ("simple", "split")]
            for key in ("orders", "products", "order_items"):
                self.assertEqual(a[key], b[key])
            self.assertGreater(len(b["refunds"]), len(a["refunds"]))
            self.assertEqual(totals(a["refunds"]), totals(b["refunds"]))

    def test_restricted_counterexample(self):
        # 相同日期和阈值下，互换单笔与累计口径，两类错误都应只通过 simple。
        by_id = {t["id"]: t for t in self.rows}
        for target, wrong in [("total", "event"), ("event", "total")]:
            task = by_id[f"pair_{target}_lt_count-1"]
            foil = by_id[f"pair_{wrong}_lt_count-1"]
            group = dict(candidates=[dict(raw=t["gold_sql"], complete=True) for t in (task, foil)])
            rows = grade(task, group)["candidates"]
            self.assertEqual([(r["single"], r["multi"]) for r in rows], [(1, 1), (1, 0)])

    def test_train_order_matches_trainer(self):
        tokenizer = Mock()
        tokenizer.apply_chat_template.return_value = "prompt"
        for use_pairs, source in [(True, paired), (False, pool)]:
            training = examples(source.load_pool(), tokenizer, 42)
            selected = select_tasks(not use_pairs, use_pairs, True)
            self.assertEqual([r["task_id"] for r in training[:20]], [t["id"] for t in selected])
            self.assertNotEqual(paths(None, not use_pairs, use_pairs, True),
                                paths(None, not use_pairs, use_pairs))
        with self.assertRaises(ValueError):
            select_tasks(train_order=True)

    def test_fresh_tasks(self):
        seen = {t["id"] for order in (False, True)
                for t in select_tasks(use_pairs=True, train_order=order)}
        tasks = select_tasks(use_pairs=True, fresh=True)
        self.assertEqual(len({t["template"] for t in tasks}), 20)
        self.assertFalse(seen.intersection(t["id"] for t in tasks))
        self.assertEqual(tasks, select_tasks(use_pairs=True, fresh=True))
        with self.assertRaises(ValueError):
            select_tasks(use_pairs=True, fresh=True, train_order=True)

    def test_temperature_binding(self):
        task = self.rows[0]
        candidates = [dict(index=i, raw="SELECT 1", complete=True) for i in range(4)]
        group = dict(**metadata(task, 0, 1.1), candidates=candidates)
        validate([task], [group], temperature=1.1)
        with self.assertRaises(ValueError):
            validate([task], [group])
        self.assertEqual(metadata(task, 0)["sampling"]["temperature"], 0.8)
        self.assertEqual(len({paths(use_pairs=True, fresh=fresh, temperature=t)
                              for fresh in (False, True) for t in (0.8, 1.1, 1.2)}), 6)

    def test_mixed_signal_quality(self):
        def candidate(a, b, reason):
            return dict(single=a, multi=b, raw=reason, complete=True,
                        reasons=dict(simple="match" if a else reason, split=reason))

        good = candidate(1, 1, "match")
        wrong = candidate(1, 0, "row_count")
        invalid = candidate(0, 0, "unknown_column")
        groups = [dict(candidates=cs) for cs in
                  ([good, good, wrong, invalid], [good, good, good, invalid], [wrong]*4)]
        stats = diversity(groups)
        self.assertEqual(stats["multi"]["mixed"], 2)
        self.assertEqual(stats["executable_mixed"], 1)
        self.assertEqual(stats["changed_groups"], 1)
        self.assertEqual(stats["distinct_within_groups"], 6)

    def test_eight_candidates(self):
        task = self.rows[0]
        rows = [dict(index=i, raw="SELECT 1", complete=True, single=1, multi=int(i<4),
                     reasons=dict(simple="match", split="match" if i<4 else "row_count")) for i in range(8)]
        group = dict(**metadata(task, 0, 1.2, 8), candidates=rows)
        validate([task], [group], temperature=1.2, k=8)
        self.assertEqual(diversity([group])["multi"]["mixed"], 1)
        self.assertEqual(diversity([group])["single"]["all_correct"], 1)
        self.assertNotEqual(paths(k=8), paths(k=4))
        with self.assertRaises(ValueError):
            validate([task], [group], temperature=1.2)

    def test_version_binding(self):
        import yaml
        tasks = select_tasks(use_pairs=True)
        self.assertEqual(len({t["template"] for t in tasks}), 20)
        self.assertEqual(metadata(tasks[0], 0)["manifest_hash"], paired.HASH)
        self.assertNotEqual(paths(use_pairs=True), paths(independent=True))
        self.assertEqual(tasks, select_tasks(use_pairs=True))
        cfg = yaml.safe_load(Path("configs/grpo.yaml").read_text(encoding="utf8"))
        study = yaml.safe_load(Path("configs/study.yaml").read_text(encoding="utf8"))
        self.assertEqual(settings(cfg, study, 20, True), settings(cfg, study, 20))
        study["training"]["paired_manifest"] = str(pool.FILE)
        with self.assertRaises(ValueError):
            settings(cfg, study, 20, True)
