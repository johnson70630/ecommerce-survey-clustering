"""Evaluate frozen demo methods on a second survey with a supplied reference partition."""

import argparse
from itertools import combinations, product
from pathlib import Path

import pandas as pd
from sklearn.metrics import adjusted_rand_score

from experiments.compare_seeds import BASELINE_THRESHOLD, score_pairs, suggest_groups
from experiments.paths import DATA, FIRST
from pipeline import cluster_embeddings, embed_questions, load_questions

SURVEY = DATA / "second-survey/blind-review.csv"


def frozen_predictions(questions: pd.DataFrame) -> pd.DataFrame:
    first = load_questions(FIRST / "questions.csv").set_index("id")
    split = pd.read_csv(FIRST / "seed-experiment.csv").set_index("id")
    seeds = split.loc[split.role == "seed", "group"]
    if not questions.index.intersection(seeds.index).empty:
        raise ValueError("Seed and test question IDs must be distinct.")
    texts = pd.concat([first.loc[seeds.index, "question"], questions.question])
    vectors = pd.DataFrame(embed_questions(texts.tolist()), index=texts.index)
    result = suggest_groups(vectors, seeds, questions.index)
    result["clustering_0.30"] = cluster_embeddings(
        vectors.loc[questions.index].to_numpy(), BASELINE_THRESHOLD
    )
    return result.rename(columns={"suggested_group": "nearest_seed"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--labels", type=Path, required=True, help="CSV with id and reference_group")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    questions = load_questions(SURVEY).set_index("id")
    reference = pd.read_csv(args.labels, dtype=str, keep_default_na=False).set_index("id")
    labels = reference["reference_group"].str.strip()
    if not labels.index.is_unique or set(labels.index) != set(questions.index) or labels.eq("").any():
        raise ValueError("Provide one nonblank reference group per test ID.")
    labels = labels.loc[questions.index]
    predictions = frozen_predictions(questions)
    pairs = list(combinations(questions.index, 2))
    refund_pairs = list(product(labels.index[labels == "Refund approval"],
                                labels.index[labels == "Refund received"]))
    summary = []
    details = pd.DataFrame(pairs, columns=["left_id", "right_id"])
    details["expected_together"] = [labels[a] == labels[b] for a, b in pairs]
    for method in ["nearest_seed", "clustering_0.30"]:
        groups = predictions[method]
        scores = score_pairs(pairs, labels, groups)
        details[method] = [groups[a] == groups[b] for a, b in pairs]
        summary.append({
            "method": method, **scores, "ari": adjusted_rand_score(labels, groups),
            "approval_receipt_pairs": len(refund_pairs),
            "approval_receipt_merges": sum(groups[a] == groups[b] for a, b in refund_pairs),
        })
    args.output_dir.mkdir(parents=True, exist_ok=True)
    questions.join(labels).join(predictions).to_csv(args.output_dir / "assignments.csv")
    details.to_csv(args.output_dir / "pairs.csv", index=False)
    pd.DataFrame(summary).to_csv(args.output_dir / "metrics.csv", index=False)


if __name__ == "__main__":
    main()
