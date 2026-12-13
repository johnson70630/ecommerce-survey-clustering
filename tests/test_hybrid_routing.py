"""Verify six-intent comparisons using the offline artifacts."""

import json
import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.evaluate_hierarchy import OUTPUT as PREVIOUS
from experiments.evaluate_hybrid_routing import OUTPUT, TOPIC, WEIGHTS, best_two, term_vectors


class HybridRoutingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.metrics = pd.read_csv(OUTPUT / "metrics.csv")
        cls.rows = pd.read_csv(OUTPUT / "assignments.csv")
        cls.scores = pd.read_csv(OUTPUT / "scores.csv")

    def test_seed_only_vocabulary_and_per_group_selection(self):
        seeds = pd.DataFrame({"question": ["box", "card", "parcel", "order"]}, index=list("abcd"))
        queries = pd.DataFrame({"question": ["box unknownword"]}, index=["S"])
        terms = term_vectors(seeds, queries)
        self.assertNotIn("unknownword", terms)
        labels = pd.Series(["A", "B", "A", "B"], index=seeds.index)
        similarities = pd.DataFrame([[0.6, 0.9, 0.5, 0.8]], columns=seeds.index)
        scores, ids = best_two(similarities, labels)
        self.assertEqual(ids.iloc[0].tolist(), ["a c", "b d"])
        np.testing.assert_allclose(scores.iloc[0], [0.55, 0.85])

    def test_baseline_and_scores(self):
        old = pd.read_csv(PREVIOUS / "assignments.csv").query("intents == 6").set_index("id")
        base = self.rows.query("keyword_weight == 0").set_index("id")
        for new, prior in [("flat_centroid", "flat"), ("route", "route"),
                           ("routed_centroid", "routed_centroid")]:
            self.assertEqual(base[new].to_dict(), old[prior].to_dict())
        s = self.scores
        self.assertEqual(len(s), 8 * 18 * len(WEIGHTS))
        np.testing.assert_allclose(s.blended, (1-s.keyword_weight)*s.semantic
                                   + s.keyword_weight*s.keyword, atol=1e-6)
        intents = s[s.level == "centroid"]
        np.testing.assert_allclose(intents.top_two, (intents.score_1 + intents.score_2)/2)
        for r in self.rows.itertuples():
            records = s[(s.keyword_weight == r.keyword_weight) & (s.id == r.id)].set_index("name")
            self.assertEqual(records[records.level == "topic"].blended.idxmax(), r.route)
            all_scores = records[records.level == "centroid"]
            branch = all_scores[all_scores.index.map(TOPIC) == r.route]
            self.assertEqual(r.flat_centroid, all_scores.blended.idxmax())
            self.assertEqual(r.flat_top_two, all_scores.top_two.idxmax())
            self.assertEqual(r.routed_centroid, branch.blended.idxmax())
            self.assertEqual(r.routed_top_two, branch.top_two.idxmax())
            self.assertEqual(r.hybrid_route_only, branch.semantic.idxmax())

    def test_metrics_and_report(self):
        html = (OUTPUT / "index.html").read_text()
        report = json.loads(html.split('id="data">')[1].split("</script>")[0])
        self.assertEqual(len(report["metrics"]), 5 * len(WEIGHTS))
        self.assertEqual(len(report["assignments"]), 18 * len(WEIGHTS))
        self.assertEqual(len(report["seeds"]), 30)
        for m in self.metrics.itertuples():
            frame = self.rows[self.rows.keyword_weight == m.keyword_weight].set_index("id")
            y, pred = frame.reference_group, frame[m.method]
            self.assertEqual(m.correct, (y == pred).sum())
            self.assertEqual(m.topic_correct, (y.map(TOPIC) == pred.map(TOPIC)).sum())
            self.assertAlmostEqual(m.accuracy, (pred == y).mean())
            self.assertAlmostEqual(m.macro_f1, np.mean([
                2*((y == g) & (pred == g)).sum() / ((y == g).sum() + (pred == g).sum())
                for g in TOPIC]))
            pairs = list(combinations(frame.index, 2))
            true = {(a,b) for a,b in pairs if y[a] == y[b]}
            assigned = {(a,b) for a,b in pairs if pred[a] == pred[b]}
            hits = len(true & assigned)
            self.assertEqual(m.pairs, 153)
            self.assertAlmostEqual(m.precision, hits / len(assigned))
            self.assertAlmostEqual(m.recall, hits / len(true))
            self.assertAlmostEqual(m.f1, 2*hits / (len(true) + len(assigned)))
