"""Verify the frozen survey, saved decisions and independently recomputed counts."""

import json
import re
import unittest
from itertools import combinations
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd

from experiments.evaluate_hierarchy import TOPIC
from experiments.evaluate_third_survey import OUTPUT, frozen_file
from experiments.paths import DATA
from experiments.reports.third_survey_report import build_report


class ThirdSurveyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = pd.read_csv(OUTPUT / "assignments.csv").set_index("id")
        cls.metrics = pd.read_csv(OUTPUT / "metrics.csv").set_index("method")
        cls.truth = pd.read_csv(frozen_file("author-key.csv")).set_index("id").reference_group

    def test_fresh_questions(self):
        blind = pd.read_csv(frozen_file("blind-review.csv"), keep_default_na=False).set_index("id")
        self.assertTrue(blind.reference_group.eq("").all())
        self.assertEqual(blind.index.nunique(), 36)
        self.assertEqual(self.truth.value_counts().to_dict(), dict.fromkeys(TOPIC, 6))
        self.assertEqual(self.rows.reference_group.to_dict(), self.truth.to_dict())
        for col in ("question", "answer_scale"):
            self.assertEqual(self.rows[col].to_dict(), blind[col].to_dict())

        def wording(frame):
            return {re.sub(r"\W+", "", q.casefold()) for q in frame.question}

        old = set()
        for file in ["first-survey/questions.csv", "seeds/few-shot-extra.csv", "seeds/refund-time-seeds.csv",
                     "second-survey/blind-review.csv"]:
            old.update(wording(pd.read_csv(DATA / file)))
        self.assertEqual(len(wording(blind) - old), 36)

    def test_metrics(self):
        self.assertEqual(len(self.metrics), 56)
        pairs = list(combinations(self.truth.index, 2))
        expected = {(a,b) for a,b in pairs if self.truth[a] == self.truth[b]}
        self.assertEqual(len(expected), 90)
        for method, summary in self.metrics.iterrows():
            with self.subTest(method=method):
                p = self.rows[method]
                self.assertFalse(p.isna().any())
                actual = {(a,b) for a,b in pairs if p[a] == p[b]}
                tp = len(expected & actual)
                self.assertEqual(summary.pairs, 630)
                self.assertEqual(summary.tp, tp)
                self.assertEqual(summary.fp, len(actual - expected))
                self.assertEqual(summary.fn, len(expected - actual))
                self.assertEqual(summary.tn, 630 - len(expected | actual))
                self.assertAlmostEqual(summary.precision, tp / max(1, len(actual)))
                self.assertAlmostEqual(summary.recall, tp / 90)
                self.assertAlmostEqual(summary.f1, 2 * tp / (len(actual) + 90))
                if summary.intents:
                    correct = p.eq(self.truth)
                    self.assertEqual(summary.correct, correct.sum())
                    self.assertAlmostEqual(summary.accuracy, correct.mean())
                    self.assertEqual("" if pd.isna(summary.wrong_ids) else summary.wrong_ids, " ".join(p.index[~correct]))
                    self.assertAlmostEqual(summary.macro_f1, np.mean([
                        2*(correct & p.eq(g)).sum()/(6+p.eq(g).sum()) for g in TOPIC]))
                    self.assertEqual(summary.topic_correct, p.map(TOPIC).eq(self.truth.map(TOPIC)).sum())
                else:
                    self.assertTrue(pd.isna(summary.accuracy))

    def test_routing(self):
        scores = pd.read_csv(OUTPUT / "routing-scores.csv")
        np.testing.assert_allclose(scores.hybrid, .8*scores.semantic + .2*scores.keyword, atol=1e-6)
        for qid, s in scores.groupby("id"):
            topics = s[s.level == "topic"].set_index("label")
            intents = s[s.level == "centroid"].set_index("label")
            route = topics.hybrid.idxmax()
            branch = intents[intents.index.map(TOPIC) == route]
            for method, col in [("routed_centroid", "hybrid"), ("hybrid_route_only", "semantic"),
                                ("routed_top_two", "top_two")]:
                self.assertEqual(self.rows.at[qid, "kw20%_" + method], branch[col].idxmax())
        for method in ["flat_centroid", "routed_centroid"]:
            previous = "flat" if method == "flat_centroid" else method
            self.assertTrue(self.rows["kw0%_" + method].eq(self.rows["hierarchy_6_" + previous]).all())
        traces = json.loads((OUTPUT / "hierarchy.json").read_text())
        for n, runs in traces["runs"].items():
            self.assertEqual(len(runs), 36)
            for row in runs:
                self.assertEqual(self.rows.at[row["id"], f"hierarchy_{n}_routed_llm"],
                                 max(row["choices"], key=row["choices"].get))

    def test_saved_report(self):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            for name in ("assignments.csv", "metrics.csv", "routing-scores.csv"):
                copyfile(OUTPUT / name, output / name)
            build_report(output)
            html = (output / "index.html").read_text(encoding="utf-8")
        self.assertEqual(html, (OUTPUT / "index.html").read_text(encoding="utf-8"))
        self.assertEqual(html.count("<details"), len(self.metrics))
        self.assertEqual(html.count("<details open>"), 1)
        first = html.split("</details>")[0]
        self.assertIn(self.rows.at["V35", "question"], first)
        self.assertIn("Refund approval<small>0.7210</small>", first)
        self.assertIn("Refund processing time<small>0.6975</small>", first)
        for name in re.findall(r'href="([^"]+)"', html):
            self.assertTrue((OUTPUT / name).is_file())
