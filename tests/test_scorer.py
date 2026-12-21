import unittest
from dataclasses import replace

from data.fixtures.sales_eval import BAD_COLUMN, WRITE, executor
from data.fixtures.sales_eval import CASE_ID, QUERY_A, QUERY_B, scorer, targets
from src.datapilot.compare import CompareSpec
from src.datapilot.reward import Case, Scorer


class ScorerTests(unittest.TestCase):
    def test_all_snapshots_per_candidate(self):
        for sql, scores, total in [(QUERY_A, [0, 1, 0], 0), (QUERY_B, [1, 1, 1], 1)]:
            result = scorer.score(CASE_ID, sql)
            self.assertEqual([s.reward for s in result.details], scores)
            self.assertEqual([s.attempts for s in result.details], [1, 1, 1])
            self.assertEqual(result.reward, total)

    def test_single_snapshot_false_positive(self):
        case = Case({"single": targets["single"]}, CompareSpec(cents=(0,)))
        self.assertEqual(Scorer(executor, {"one": case}).score("one", QUERY_A).reward, 1)

    def test_candidate_errors(self):
        for sql, attempts in [(BAD_COLUMN, 1), (WRITE, 0)]:
            result = scorer.score(CASE_ID, sql)
            self.assertEqual(result.reward, 0)
            self.assertEqual([s.attempts for s in result.details], [attempts] * 3)
            self.assertTrue(all(s.reason != "match" for s in result.details))

    def test_invalid_reference_after_wrong_answer(self):
        bad = replace(targets["single"], truncated=True)
        case = Case({**targets, "single": bad}, CompareSpec())
        with self.assertRaises(ValueError):
            Scorer(executor, {"bad": case}).score("bad", QUERY_A)

    def test_configuration_error(self):
        for data, error in [({}, ValueError), ({"missing": targets["single"]}, KeyError)]:
            with self.assertRaises(error):
                Scorer(executor, {"bad": Case(data, CompareSpec())}).score("bad", QUERY_B)
