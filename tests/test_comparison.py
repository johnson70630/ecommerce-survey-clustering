"""Verify the README table, linked charts and underlying measurements."""

import re
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

from experiments.paths import EXAMPLES, ROOT
from experiments.reports.comparison import END, OUTPUT, START, build, compare, read


class ComparisonTests(unittest.TestCase):
    def test_generated_files_are_current(self):
        readme = (ROOT / "README.md").read_text(encoding="utf-8")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            body = build(directory)
            self.assertEqual(body, readme[readme.index(START):readme.index(END) + len(END)])
            for path in directory.iterdir():
                with self.subTest(path=path.name):
                    self.assertEqual(path.read_bytes(), (OUTPUT / path.name).read_bytes())
        targets = re.findall(r"^\| \[.*?\]\(#([^)]*)\)", body, re.MULTILINE)
        self.assertEqual(len(targets), 56)
        self.assertEqual(len(set(targets)), 16)
        for target in set(targets):
            with self.subTest(method=target):
                sections = re.split(r"^#{2,3} ", readme, flags=re.MULTILINE)
                section, = [s for s in sections if s.splitlines()[0].lower().replace(" ", "-") == target]
                image, = re.findall(r"!\[.+?\]\(([^)]+\.svg)\)", section)
                tree = ElementTree.parse(ROOT / image)
                self.assertIsNotNone(tree.find("{*}title"))
                self.assertIsNotNone(tree.find("{*}desc"))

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
        pairs = read(EXAMPLES / "hybrid-clustering/pair-scores.csv")
        self.assertEqual(len(pairs), 153)
        pair, = [p for p in pairs if p["left_id"] == "S02" and p["right_id"] == "S17"]
        self.assertAlmostEqual(float(pair["semantic"]), 0.710, places=3)
        self.assertAlmostEqual(float(pair["keyword"]), 0.289, places=3)
