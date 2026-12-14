"""Check survey-four predictions independently, without running inference."""

import json
import unittest

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.paths import DATA, EXAMPLES
from experiments.reports.comparison import best_by_method, compare, fixed_count_runs, score


class FourthResultsTests(unittest.TestCase):
    output = EXAMPLES / "fourth-survey"

    @classmethod
    def setUpClass(cls):
        cls.test = pd.read_csv(DATA / "fourth-survey/blind-review.csv", index_col="id")
        cls.truth = pd.read_csv(DATA / "fourth-survey/author-key.csv", index_col="id").reference_group
        cls.pred = pd.read_csv(cls.output / "predictions.csv", index_col="id")
        cls.review = pd.read_csv(cls.output / "review.csv", index_col="id")
        cls.metrics = pd.read_csv(cls.output / "metrics.csv", index_col="run")

    def test_same_ids_and_preselected_runs(self):
        configs = [*compare(), *fixed_count_runs()]
        selected = best_by_method(configs)
        self.assertEqual(self.pred.shape, (120, 59))
        self.assertTrue(self.pred.index.equals(self.test.index))
        self.assertFalse(self.pred.isna().any().any())
        self.assertCountEqual(self.pred, [row["run"] for row in configs])
        self.assertCountEqual(self.pred, self.metrics.index)
        self.assertEqual(len(selected), 18)
        self.assertCountEqual(self.metrics.index[self.metrics.selected],
                              [cfg["run"] for cfg in selected.values()])
        for field in ["question", "answer_scale"]:
            self.assertTrue(self.review[field].equals(self.test[field]))
        self.assertTrue(self.review.reference_group.equals(self.truth))
        for title, cfg in selected.items():
            self.assertTrue(self.review[title].equals(self.pred[cfg["run"]]))

    def test_recompute_all_metrics(self):
        for code, pred in self.pred.items():
            with self.subTest(run=code):
                row = self.metrics.loc[code]
                classified = pd.notna(row.intents)
                expected = score(self.truth.to_dict(), pred.to_dict(), classified)
                for field, value in expected.items():
                    if value is None:
                        if field == "pair_precision":
                            self.assertEqual(row[field], 0)
                        else:
                            self.assertTrue(pd.isna(row[field]))
                    else:
                        self.assertAlmostEqual(row[field], value)
                self.assertEqual(row.pairs, 7140)
                self.assertEqual(row.tp + row.fn, 1140)
                self.assertEqual(row.tn + row.fp, 6000)
                self.assertAlmostEqual(row.tp / 1140, row.pair_recall)
                self.assertAlmostEqual(row.tp / max(1, row.tp + row.fp), row.pair_precision)
                self.assertAlmostEqual(row.ari, adjusted_rand_score(self.truth, pred))
                self.assertEqual(row.groups, pred.nunique())
                self.assertEqual(row.singletons, pred.value_counts().eq(1).sum())
                if classified:
                    self.assertTrue(pred.isin(self.truth).all())
                    errors = " ".join(pred.index[pred.ne(self.truth)])
                    self.assertEqual(errors, "" if pd.isna(row.wrong_ids) else row.wrong_ids)

    def test_saved_routes(self):
        traces = json.loads((self.output / "hierarchy.json").read_text(encoding="utf-8"))
        for count in ("5", "6"):
            rows = traces["runs"][count]
            self.assertCountEqual([r["id"] for r in rows], self.test.index)
            for row in rows:
                self.assertEqual(row["question"], self.test.at[row["id"], "question"])
                self.assertEqual(max(row["choices"], key=row["choices"].get),
                                 self.pred.at[row["id"], f"hierarchy_{count}_routed_llm"])
        scores = pd.read_csv(self.output / "routing-scores.csv")
        self.assertTrue(scores.groupby("id").size().eq(8).all())
        self.assertEqual(len(scores), 960)
        self.assertLess((scores.hybrid - .8 * scores.semantic - .2 * scores.keyword).abs().max(), 1e-6)


class OpenAIResultsTests(FourthResultsTests):
    output = EXAMPLES / "fourth-survey-openai"
