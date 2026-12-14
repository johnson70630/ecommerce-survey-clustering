"""Verify the README table, linked charts and underlying measurements."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from experiments.paths import FOURTH_RESULTS, ROOT, SECOND_RESULTS
from experiments.reports.comparison import (
    END, START, best_by_method, build, compare, diagram_sections, fixed_count_runs, read,
)


class ComparisonTests(unittest.TestCase):
    def test_generated_files_are_current(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        self.assertIn(diagram_sections(), readme)
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            body = build(directory)
            self.assertEqual(body, readme[readme.index(START):readme.index(END) + len(END)])
            full = (directory / "docs/ALL-RESULTS.md").read_text(encoding="utf-8")
            self.assertEqual(len(re.findall(r"^\| \[", full, re.MULTILINE)), 56)
            for path in directory.rglob("*"):
                if path.is_file():
                    relative = path.relative_to(directory)
                    with self.subTest(path=relative):
                        self.assertEqual(path.read_bytes(), (ROOT / relative).read_bytes())
        targets = re.findall(r"^\| \[.*?\]\(#([^)]*)\)", body, re.MULTILINE)
        self.assertEqual(len(targets), 18)
        self.assertEqual(len(set(targets)), 18)
        for target in set(targets):
            with self.subTest(method=target):
                sections = re.split(r"^#{2,3} ", readme, flags=re.MULTILINE)
                section, = [s for s in sections if s.splitlines()[0].lower().replace(" ", "-") == target]
                image, = re.findall(r"!\[.+?\]\(([^)]+\.svg)\)", section)
                if target != "agglomerative-clustering":
                    self.assertEqual(image, f"examples/methods/{target}.svg")
                tree = ElementTree.parse(ROOT / image)
                self.assertIsNotNone(tree.find("{*}title"))
                self.assertIsNotNone(tree.find("{*}desc"))

    def test_readme_matches_both_embedding_models(self):
        text = (ROOT / "README.md").read_text(encoding="utf-8").split(START)[1].split(END)[0]
        models = [{r["method"]: r for r in read(FOURTH_RESULTS / model / "metrics.csv")
                   if r["selected"] == "True"} for model in ("minilm", "openai")]
        lines = [line for line in text.splitlines() if line.startswith("| [")]
        self.assertEqual(len(lines), 18)
        for line in lines:
            title = line.split("[")[1].split("]")[0]
            old, new = (results[title] for results in models)
            self.assertEqual(old["run"], new["run"])
            cells = [cell.strip() for cell in line.strip("|").split("|")]
            self.assertEqual(cells[5:], [f"{float(r['pair_f1']):.3f}" for r in (old, new)])
            if old["accuracy"]:
                a, b = float(old["accuracy"]), float(new["accuracy"])
                self.assertEqual(cells[2:5], [f"{a:.1%}", f"{b:.1%}", f"{100 * (b-a):+.1f}"])
            else:
                self.assertEqual(cells[2:5], ["—"] * 3)

    def test_selection_uses_survey_two_only(self):
        runs = [*compare(), *fixed_count_runs()]
        selected = best_by_method(runs)
        self.assertEqual(len(selected), 18)
        self.assertEqual(selected["Agglomerative clustering"]["run"], "complete_k")
        self.assertEqual(selected["Hybrid centroid"]["run"], "kw10%_flat_centroid")
        self.assertEqual(selected["Hybrid clustering"]["run"], "cluster_kw20%_cut0.61")
        self.assertEqual(selected["Routed hybrid centroid"]["run"], "kw20%_routed_centroid")
        for method, winner in selected.items():
            metric = "s2_accuracy" if winner["intents"] else "s2_pair_f1"
            self.assertEqual(winner[metric], max(r[metric] for r in runs if r["method"] == method))
        changed = best_by_method([
            dict(r, s3_accuracy=1, s3_pair_f1=1) if r["run"] != selected[r["method"]]["run"]
            else dict(r, s3_accuracy=0, s3_pair_f1=0) for r in runs
        ])
        for method in selected:
            self.assertEqual(selected[method]["run"], changed[method]["run"])

    def test_scores(self):
        runs = {r["run"]: r for r in compare()}
        self.assertEqual(len(runs), 56)
        controls = [runs["cluster_default"], runs["cluster_kw100%_cut0.59"]]
        for r in controls:
            self.assertIsNone(r["s2_accuracy"])
            self.assertIsNone(r["s3_accuracy"])
        self.assertIsNone(controls[1]["s2_pair_precision"])
        self.assertIsNone(controls[1]["s3_pair_precision"])
        for key in ("kw20%_routed_centroid", "kw20%_hybrid_route_only"):
            r = runs[key]
            self.assertEqual((r["s2_correct"], r["s3_correct"]), (18, 32))
            self.assertAlmostEqual(r["s3_pair_precision"], 70 / 94)
            self.assertAlmostEqual(r["s3_pair_recall"], 70 / 90)
            self.assertAlmostEqual(r["change_pp"], -100 / 9)

    def test_cutoff_example(self):
        pairs = read(SECOND_RESULTS / "hybrid-clustering/pair-scores.csv")
        self.assertEqual(len(pairs), 153)
        pair, = [p for p in pairs if p["left_id"] == "S02" and p["right_id"] == "S17"]
        self.assertAlmostEqual(float(pair["semantic"]), 0.710, places=3)
        self.assertAlmostEqual(float(pair["keyword"]), 0.289, places=3)
