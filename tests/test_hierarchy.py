"""Offline checks for all three methods in the saved survey replay."""

import json
import unittest
from itertools import combinations

import numpy as np
import pandas as pd

from experiments.evaluate_hierarchy import METHODS, OUTPUT, TOPIC
from experiments.paths import SECOND_RESULTS


class HierarchyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.traces = json.loads((OUTPUT / "traces.json").read_text())
        cls.summary = pd.read_csv(OUTPUT / "metrics.csv").set_index(["intents", "method"])
        cls.rows = pd.read_csv(OUTPUT / "assignments.csv").set_index(["intents", "id"])

    def test_replay_and_baseline(self):
        html = (OUTPUT / "index.html").read_text()
        payload = html.split('id="payload">')[1].split("</script>")[0]
        self.assertEqual(json.loads(payload), self.traces)
        previous = pd.read_csv(SECOND_RESULTS / "few-shot/assignments.csv")
        baseline = previous.query("shots == 5 and method == 'centroid'").set_index("id")
        self.assertEqual(baseline.predicted.to_dict(), self.rows.loc[5].flat.to_dict())
        self.assertEqual(len(self.rows), 36)
        self.assertEqual(len(self.summary), 6)

    def test_paths(self):
        for count, rows in self.traces["runs"].items():
            self.assertEqual(len({row["id"] for row in rows}), 18)
            for row in rows:
                with self.subTest(size=count, qid=row["id"]):
                    scores = row["scores"]
                    self.assertEqual(len(scores), int(count))
                    route = max(row["topics"], key=row["topics"].get)
                    self.assertEqual(route, row["route"])
                    allowed = {g for g in scores if TOPIC[g] == route}
                    self.assertEqual(set(row["choices"]), allowed)
                    self.assertAlmostEqual(sum(row["choices"].values()), 1, places=5)
                    self.assertEqual(row["flat"], max(scores, key=scores.get))
                    self.assertEqual(row["routed_centroid"], max(allowed, key=scores.get))
                    self.assertEqual(row["routed_llm"], max(allowed, key=row["choices"].get))
                    self.assertEqual(row["prompt"].count("\n- "), len(allowed) * 5)
                    for group in allowed:
                        self.assertIn(group, row["prompt"])
                    for m in METHODS:
                        self.assertEqual(row[m], self.rows.at[(int(count), row["id"]), m])

    def test_metrics(self):
        for (count, method), m in self.summary.iterrows():
            rows = self.rows.loc[count]
            truth, pred = rows.reference, rows[method]
            self.assertEqual(m.intent_correct, truth.eq(pred).sum())
            self.assertEqual(m.topic_correct, pred.map(TOPIC).eq(rows.expected_topic).sum())
            self.assertEqual(m.intent_correct + m.missing_label + m.wrong_topic_available
                             + m.wrong_intent_in_topic, len(rows))
            self.assertAlmostEqual(m.accuracy, truth.eq(pred).mean())
            self.assertAlmostEqual(m.conditional_accuracy, m.intent_correct / m.eligible)
            f1s = [2 * ((truth == g) & (pred == g)).sum() /
                   ((truth == g).sum() + (pred == g).sum()) for g in TOPIC]
            self.assertAlmostEqual(m.macro_f1, np.mean(f1s))
            pairs = list(combinations(rows.index, 2))
            expected = {(a, b) for a, b in pairs if truth[a] == truth[b]}
            predicted = {(a, b) for a, b in pairs if pred[a] == pred[b]}
            hits = len(expected & predicted)
            self.assertEqual(m.pairs, len(pairs))
            self.assertAlmostEqual(m.precision, hits / len(predicted))
            self.assertAlmostEqual(m.recall, hits / len(expected))
            self.assertAlmostEqual(m.f1, 2 * hits / (len(expected) + len(predicted)))
