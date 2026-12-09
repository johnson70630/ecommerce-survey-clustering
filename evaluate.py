"""Compare threshold suggestions against labeled pairs. Write one CSV row per decision."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd

from pipeline import cluster_embeddings, embed_questions, load_questions

THRESHOLDS = tuple(step / 100 for step in range(30, 81))
TOGETHER = "group together"
SEPARATE = "keep separate"


def load_pairs(path: Path, question_ids: Sequence[str]) -> pd.DataFrame:
    columns = ["left_id", "right_id", "expected"]
    pairs = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=columns)
    if pairs.empty or not pairs["expected"].isin([TOGETHER, SEPARATE]).all():
        raise ValueError("Provide at least one pair and a valid label for every pair.")
    seen = set()
    known = set(question_ids)
    for pair in pairs.itertuples(index=False):
        key = frozenset([pair.left_id, pair.right_id])
        if len(key) != 2 or not key <= known or key in seen:
            raise ValueError(f"Unknown, repeated, or self-paired IDs: {pair.left_id}, {pair.right_id}")
        seen.add(key)
    return pairs[columns]


def evaluate(
    question_ids: Sequence[str],
    vectors: np.ndarray,
    pairs: pd.DataFrame,
    thresholds: Sequence[float],
) -> pd.DataFrame:
    """Score final cluster memberships after clustering the full question set."""
    runs = []
    for threshold in thresholds:
        groups = dict(zip(question_ids, cluster_embeddings(vectors, threshold), strict=True))
        same_group = pairs["left_id"].map(groups) == pairs["right_id"].map(groups)
        actual = np.where(same_group, TOGETHER, SEPARATE)
        outcomes = np.select(
            [actual == pairs["expected"], same_group],
            ["correct", "incorrect merge"],
            default="missed match",
        )
        runs.append(pairs.assign(threshold=threshold, actual=actual, outcome=outcomes))
    return pd.concat(runs, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("pairs", type=Path)
    parser.add_argument("--thresholds", nargs="+", type=float, default=THRESHOLDS)
    args = parser.parse_args()
    questions = load_questions(args.questions)
    ids = questions["id"].tolist()
    pairs = load_pairs(args.pairs, ids)
    vectors = embed_questions(questions["question"].tolist())
    evaluate(ids, vectors, pairs, args.thresholds).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
