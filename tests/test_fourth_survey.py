"""Data-only checks for the survey-four holdout. No model imports or inference."""

import csv
import hashlib
import json
import re
import unittest
from collections import Counter
from math import comb
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
FROZEN = DATA / "fourth-survey"
# Pin the manifest from the data-only commit 62fd610 as well as its two CSVs.
MANIFEST_SHA256 = "0a5bf7c995dea59381da629be26c107db76321d1c991a214f16de9430d00b6b0"


def digest(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream, strict=True))


def wording(rows):
    return {re.sub(r"[^a-z0-9]", "", row["question"].casefold()) for row in rows}


class FourthSurveyTests(unittest.TestCase):
    def test_frozen_files(self):
        path = FROZEN / "frozen.json"
        self.assertEqual(digest(path), MANIFEST_SHA256)
        hashes = json.loads(path.read_text(encoding="utf-8"))["sha256"]
        self.assertEqual(set(hashes), {"blind-review.csv", "author-key.csv"})
        for name, expected in hashes.items():
            self.assertEqual(digest(FROZEN / name), expected, name)

    def test_blind_inputs_and_key(self):
        blind = read_csv(FROZEN / "blind-review.csv")
        key = read_csv(FROZEN / "author-key.csv")
        self.assertEqual(list(blind[0]), ["id", "question", "answer_scale", "reference_group"])
        self.assertEqual(list(key[0]), ["id", "reference_group"])
        for rows in (blind, key):
            self.assertEqual([r["id"] for r in rows], [f"W{i:03}" for i in range(1, 121)])
        for row in blind:
            self.assertEqual(row["reference_group"], "")
            self.assertTrue(row["question"].strip().endswith("?"))
            self.assertTrue(row["answer_scale"].strip())
        counts = Counter(r["reference_group"] for r in key)
        labels = {r["reference_group"] for r in read_csv(DATA / "third-survey/author-key.csv")}
        self.assertEqual(counts, dict.fromkeys(labels, 20))
        manifest = json.loads((FROZEN / "frozen.json").read_text(encoding="utf-8"))
        self.assertEqual(manifest["counts"], counts)
        total = comb(len(key), 2)
        same = sum(comb(n, 2) for n in counts.values())
        self.assertEqual(manifest["reference_pairs"], {
            "total": total, "same_intent": same, "different_intent": total - same,
        })

    def test_no_reused_wording(self):
        fresh = wording(read_csv(FROZEN / "blind-review.csv"))
        self.assertEqual(len(fresh), 120)
        for name in ("first-survey/questions.csv", "second-survey/blind-review.csv",
                     "third-survey/blind-review.csv", "seeds/few-shot-extra.csv",
                     "seeds/refund-time-seeds.csv"):
            self.assertFalse(fresh & wording(read_csv(DATA / name)), name)
