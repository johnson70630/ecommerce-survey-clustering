"""Report group accuracy, review coverage and sensitivity to seed choice."""

import argparse
from itertools import product

import pandas as pd
from sklearn.metrics import classification_report

from experiments.compare_seeds import suggest_groups
from experiments.paths import FIRST
from pipeline import embed_questions, load_questions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("assignments", help="assignments.csv from evaluate_second_survey.py")
    args = parser.parse_args()
    test = pd.read_csv(args.assignments, dtype={"id": str}, keep_default_na=False).set_index("id")
    first = load_questions(FIRST / "questions.csv").set_index("id")
    split = pd.read_csv(FIRST / "seed-experiment.csv").set_index("id")
    texts = pd.concat([first.question, test.question])
    vectors = pd.DataFrame(embed_questions(texts.tolist()), index=texts.index)

    print(classification_report(test.reference_group, test.nearest_seed, digits=3, zero_division=0))
    correct = test.nearest_seed == test.reference_group
    coverage = []
    for cutoff in (0.0, 0.5, 0.6, 0.7):
        accepted = test.cosine_similarity >= cutoff
        coverage.append({"minimum_similarity": cutoff, "accepted": accepted.sum(),
                         "correct_accepted": (accepted & correct).sum(),
                         "sent_to_review": (~accepted).sum(),
                         "errors_sent_to_review": (~accepted & ~correct).sum()})
    print(pd.DataFrame(coverage).to_string(index=False))

    seed_pools = split.groupby("group", sort=False).groups.values()
    counts = []
    for ids in product(*seed_pools):
        seeds = split.loc[list(ids), "group"]
        suggestions = suggest_groups(vectors, seeds, test.index)
        counts.append((suggestions.suggested_group == test.reference_group).sum())
    frequencies = pd.Series(counts, name="correct_assignments").value_counts().sort_index()
    print(frequencies.rename("seed_sets").to_string())


if __name__ == "__main__":
    main()
