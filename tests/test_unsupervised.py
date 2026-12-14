"""Check label-independent metrics, matched questions and the original app control."""

import unittest
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.evaluate_unsupervised import OUTPUT, SURVEYS, cluster_methods, reference
from experiments.paths import EXAMPLES
from pipeline import load_questions


class UnsupervisedTests(unittest.TestCase):
    def test_separated_clouds(self):
        vectors = np.array([[1, 0], [0, 1], [10, 0.1], [0.1, 10]])
        for labels in cluster_methods(vectors, 2).values():
            np.testing.assert_array_equal(labels, [1, 2, 1, 2])

    def test_saved_partitions(self):
        assignments = pd.read_csv(OUTPUT / "assignments.csv")
        metrics = pd.read_csv(OUTPUT / "metrics.csv").set_index(["survey", "method"])
        self.assertEqual(len(metrics), 12)
        self.assertEqual(len(assignments), 66)
        controls = {
            "S1": ("first-survey/worked-review/model-suggestions.csv", "suggested_group"),
            "S2": ("second-survey/assignments.csv", "clustering_0.30"),
            "S3": ("third-survey/assignments.csv", "cluster_default"),
        }
        for survey, path, k in SURVEYS:
            subset = assignments[assignments.survey == survey].set_index("id")
            questions = load_questions(path).set_index("id")
            self.assertEqual(subset.index.tolist(), questions.index.tolist())
            for column in ["question", "answer_scale"]:
                self.assertEqual(subset[column].tolist(), questions[column].tolist())
            truth = reference(path, questions.index)
            self.assertEqual(subset.reference_group.tolist(), truth.tolist())
            file, column = controls[survey]
            previous = pd.read_csv(EXAMPLES / file).set_index("id")[column]
            self.assertEqual(subset.app_cutoff.to_dict(), previous.to_dict())
            pairs = list(combinations(questions.index, 2))
            expected = {p for p in pairs if truth[p[0]] == truth[p[1]]}
            for name in ("app_cutoff", "complete_k", "average_k", "kmeans"):
                with self.subTest(survey=survey, method=name):
                    groups = subset[name]
                    self.assertFalse(groups.isna().any())
                    if name != "app_cutoff":
                        self.assertEqual(groups.nunique(), k)
                    predicted = {p for p in pairs if groups[p[0]] == groups[p[1]]}
                    tp = len(expected & predicted)
                    row = metrics.loc[survey, name]
                    self.assertEqual(row.groups, groups.nunique())
                    self.assertEqual(row.singletons, groups.value_counts().eq(1).sum())
                    self.assertEqual(row.pairs, len(pairs))
                    self.assertEqual(row.tp, tp)
                    self.assertEqual(row.fp, len(predicted - expected))
                    self.assertEqual(row.fn, len(expected - predicted))
                    self.assertEqual(row.tn, len(pairs) - len(predicted | expected))
                    self.assertAlmostEqual(row.precision, tp / len(predicted))
                    self.assertAlmostEqual(row.recall, tp / len(expected))
                    self.assertAlmostEqual(row.f1, 2 * tp / (len(predicted) + len(expected)))
                    self.assertAlmostEqual(row.ari, adjusted_rand_score(truth, groups))
