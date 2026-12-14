"""Run with python -m unittest test_few_shot after generating the reports."""

import json
from itertools import combinations
from unittest import TestCase

import numpy as np
import pandas as pd

from experiments.evaluate_few_shot import OUTPUT, REVIEW_MARGIN, load_pool, predict, selections
from experiments.paths import SECOND_RESULTS


class FewShotTests(TestCase):
    def test_pool_and_selections(self):
        pool = load_pool()
        for shots in (1, 3, 5):
            runs = list(selections(pool, shots))
            self.assertEqual(len(set(runs)), 26 if shots < 5 else 1)
            for ids in runs:
                self.assertEqual(len(set(ids)), 5 * shots)
                self.assertTrue(pool.loc[list(ids)].group.value_counts().eq(shots).all())

    def test_two_best_per_group(self):
        seeds = pd.DataFrame({"group": ["A", "A", "A", "B", "B", "B"],
                              "question": ["apple", "berry", "lime", "pear", "nut", "kiwi"]},
                             index=list("abcdef"))
        query = pd.DataFrame({"question": ["fruit"]}, index=["q"])
        vectors = pd.DataFrame([[1, 0], [.8, .6], [0, 1], [.6, .8], [.6, .8], [0, 1], [1, 0]],
                               index=list("abcdefq"))
        cross = pd.DataFrame([[.2, .4, 1, .4, .6, 1]], columns=seeds.index, index=query.index)
        scores, _ = predict(seeds, query, vectors, cross)
        np.testing.assert_allclose(scores["nearest"], [[1, .6]])
        np.testing.assert_allclose(scores["top_two"], [[.9, .6]])
        np.testing.assert_allclose(scores["hybrid"], [[.72, .48]])
        np.testing.assert_allclose(scores["reranked"], [[.3, .5]])
        self.assertAlmostEqual(scores["centroid"][0, 0], 1.8 / np.hypot(1.8, 1.6))

    def test_comparison_evidence(self):
        html = (OUTPUT / "compare.html").read_text()
        data = json.loads(html.split('id="data">', 1)[1].split("</script>", 1)[0])
        rows = data["rows"]
        self.assertEqual(len(rows), 270)
        for row in rows:
            seeds = row["seeds"]
            self.assertEqual(len(seeds), row["shots"])
            cosines = sorted((s["cos"] for s in seeds), reverse=True)
            self.assertAlmostEqual(max(cosines), row["nearest"], places=5)
            self.assertAlmostEqual(np.mean(cosines) / row["norm"], row["centroid"], places=5)
            self.assertAlmostEqual(np.mean(cosines[:2]), row["top_two"], places=5)
            for seed in seeds:
                self.assertAlmostEqual(0.8 * seed["cos"] + 0.2 * seed["keyword"],
                                       seed["hybrid"], places=5)
            shortlist = sorted(seeds, key=lambda s: -s["hybrid"])[:2]
            self.assertEqual([s["id"] for s in shortlist], row["hybrid_ids"].split())
            self.assertAlmostEqual(np.mean([s["hybrid"] for s in shortlist]), row["hybrid"], places=5)
            self.assertAlmostEqual(np.mean([s["bert"] for s in shortlist]), row["reranked"], places=5)

    def test_saved_results(self):
        rows = pd.read_csv(OUTPUT / "assignments.csv")
        summary = pd.read_csv(OUTPUT / "metrics.csv")
        scores = pd.read_csv(OUTPUT / "scores.csv")
        original = pd.read_csv(SECOND_RESULTS / "reranking/assignments.csv").set_index("id")
        self.assertEqual(len(summary), 15)
        self.assertEqual(len(rows), 270)
        for run in summary.itertuples():
            group = rows[(rows.shots == run.shots) & (rows.method == run.method)].set_index("id")
            self.assertEqual(set(group.index), set(original.index))
            matrix = scores[scores.shots == run.shots].pivot(index="id", columns="group", values=run.method)
            np.testing.assert_allclose(matrix.max(axis=1).loc[group.index], group.score)
            self.assertTrue(group.review.eq(group.margin < REVIEW_MARGIN).all())
            self.assertEqual(group.predicted.eq(group.reference_group).sum(), run.correct)
            if run.shots == 1 and run.method != "reranked":
                baseline = "hybrid" if run.method == "hybrid" else "nearest_seed"
                self.assertTrue(group.predicted.eq(original[baseline]).all())
            counts = [0] * 4
            for a, b in combinations(group.itertuples(), 2):
                counts[2 * int(a.reference_group == b.reference_group) + int(a.predicted == b.predicted)] += 1
            self.assertEqual(counts, [run.tn, run.fp, run.fn, run.tp])
            html = (OUTPUT / f"{run.method}.html").read_text()
            self.assertEqual(html.count("<article>"), 54)
            for qid in group.index:
                self.assertIn(f'id="{qid}"', html)
