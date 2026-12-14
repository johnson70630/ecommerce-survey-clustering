"""Verify saved classifier decisions, prompt boundaries and paired metrics offline."""

import json
import unittest
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from experiments import evaluate_classifiers as study
from experiments.reports.comparison import score


class ClassifierTests(unittest.TestCase):
    def test_inputs_are_the_original_prompts(self):
        trace = json.loads((study.ROUTES / "hierarchy.json").read_text(encoding="utf-8"))
        prompts, cases = study.load_cases()
        self.assertEqual(len(cases), 240)
        self.assertEqual(len(prompts), 180)
        for count, rows in trace["runs"].items():
            for row in rows:
                digest, _ = cases[count, row["id"]]
                request = prompts[digest]
                self.assertEqual(request["messages"], [
                    {"role": "system", "content": trace["system"]},
                    {"role": "user", "content": row["prompt"]},
                ])
                self.assertEqual(row["route"], max(row["topics"], key=row["topics"].get))
                self.assertEqual(row["prompt"].count("\n- "), 5 * len(row["choices"]))
                for letter, name in zip("ABC", row["choices"]):
                    self.assertIn(f"{letter}. {name} — ", row["prompt"])

    @patch.object(study, "api_key", side_effect=AssertionError)
    def test_cached_replay(self, _key):
        with TemporaryDirectory() as tmp:
            output = Path(tmp)
            copyfile(study.OUTPUT / "responses.jsonl", output / "responses.jsonl")
            study.predict(output)
            study.score(output)
            for name in ("predictions.csv", "review.csv", "metrics.csv", "run.json"):
                self.assertEqual((output / name).read_bytes(), (study.OUTPUT / name).read_bytes())

    def test_scores(self):
        metrics = pd.read_csv(study.OUTPUT / "metrics.csv").set_index(["intents", "classifier"])
        baseline = pd.read_csv(study.ROUTES / "metrics.csv").set_index("run")
        review = pd.read_csv(study.OUTPUT / "review.csv")
        truth = pd.read_csv(study.SURVEY / "author-key.csv", index_col="id").reference_group
        self.assertEqual(len(metrics), 6)
        for count in (5, 6):
            data = review[review.intents == count].set_index("id")
            self.assertTrue(truth.equals(data.reference))
            outcome = data.outcome.value_counts()
            self.assertEqual(outcome.get("fixed", 0) - outcome.get("lost", 0),
                             metrics.at[(count, "openai"), "correct"] - metrics.at[(count, "qwen"), "correct"])
            for classifier in ("qwen", "openai", "centroid"):
                row = metrics.loc[count, classifier]
                for name, value in score(truth.to_dict(), data[classifier].to_dict(), True).items():
                    self.assertAlmostEqual(row[name], value)
                self.assertLessEqual(row.correct, row.eligible)
                self.assertEqual(row.pairs, 7140)
                if classifier != "openai":
                    suffix = "llm" if classifier == "qwen" else "centroid"
                    saved = baseline.loc[f"hierarchy_{count}_routed_{suffix}"]
                    for metric in ("accuracy", "macro_f1", "pair_f1"):
                        self.assertAlmostEqual(row[metric], saved[metric])
