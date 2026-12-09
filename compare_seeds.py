"""Compare nearest labeled examples with the Milestone 3 clustering baseline."""

import argparse
from itertools import combinations, product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.metrics.pairwise import cosine_similarity

from pipeline import cluster_embeddings, embed_questions, load_questions

ROOT = Path(__file__).resolve().parent
BASELINE_THRESHOLD = 0.30


def suggest_groups(embeddings: pd.DataFrame, seeds: pd.Series, targets: pd.Index) -> pd.DataFrame:
    """Copy the closest seed's label. Exact ties follow seed order."""
    scores = cosine_similarity(embeddings.loc[targets], embeddings.loc[seeds.index])
    winners = scores.argmax(axis=1)
    return pd.DataFrame({
        "closest_seed": seeds.index.take(winners),
        "suggested_group": seeds.iloc[winners].to_numpy(),
        "cosine_similarity": scores[np.arange(len(targets)), winners],
    }, index=targets)


def score_pairs(pairs: list[tuple[str, str]], expected: pd.Series, assigned: pd.Series) -> dict:
    """Compare shared group membership, allowing arbitrary model group names."""
    truth = [expected[a] == expected[b] for a, b in pairs]
    predicted = [assigned[a] == assigned[b] for a, b in pairs]
    tn, fp, fn, tp = confusion_matrix(truth, predicted, labels=[False, True]).ravel()
    precision, recall, f1, _ = precision_recall_fscore_support(
        truth, predicted, average="binary", zero_division=0
    )
    return dict(pairs=len(pairs), tp=tp, fp=fp, fn=fn, tn=tn,
                precision=precision, recall=recall, f1=f1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=Path, default=ROOT / "data/questions.csv")
    parser.add_argument("--split", type=Path, default=ROOT / "data/seed-experiment.csv")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    questions = load_questions(args.questions).set_index("id")
    split = pd.read_csv(args.split, dtype=str, keep_default_na=False).set_index("id")
    if not split.index.is_unique:
        raise ValueError("Each question ID must appear only once in the split.")
    if set(questions.index) != set(split.index) or set(split["role"]) != {"seed", "holdout"}:
        raise ValueError("Provide one seed or holdout role per question, with both roles present.")
    if split["group"].str.strip().eq("").any():
        raise ValueError("Each question needs a reference group.")
    seeds = split.loc[split["role"] == "seed", "group"]
    held_out = split.index[split["role"] == "holdout"]
    if len(held_out) < 2:
        raise ValueError("At least two held-out questions are needed to score their pairs.")

    vectors = embed_questions(questions["question"].tolist())
    embeddings = pd.DataFrame(vectors, index=questions.index)
    suggestions = suggest_groups(embeddings, seeds, held_out)
    clusters = pd.Series(cluster_embeddings(vectors, BASELINE_THRESHOLD), index=questions.index)
    assignments = questions.loc[held_out].join(suggestions)
    assignments["baseline_cluster"] = clusters.loc[held_out]
    assignments["baseline_seed_ids"] = [
        " ".join(seeds.index[clusters.loc[seeds.index] == clusters[q]]) for q in held_out
    ]
    assignments["expected_group"] = split.loc[held_out, "group"]

    methods = {"nearest_seed": pd.concat([seeds, suggestions["suggested_group"]]),
               "clustering_0.30": clusters}
    comparisons = {"holdout_to_seed": list(product(held_out, seeds.index)),
                   "holdout_to_holdout": list(combinations(held_out, 2))}
    metrics = []
    for scope, pairs in comparisons.items():
        for method, labels in methods.items():
            scores = score_pairs(pairs, split["group"], labels)
            metrics.append({"scope": scope, "method": method, **scores})
    args.output_dir.mkdir(parents=True, exist_ok=True)
    assignments.to_csv(args.output_dir / "seed-assignments.csv")
    pd.DataFrame(metrics).to_csv(args.output_dir / "seed-comparison.csv", index=False)


if __name__ == "__main__":
    main()
