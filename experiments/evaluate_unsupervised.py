"""Compare clustering rules on identical, unlabeled vectors within each survey."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import normalize

from experiments.compare_seeds import score_pairs
from experiments.paths import DATA, EXAMPLES, FIRST
from pipeline import DEFAULT_THRESHOLD, cluster_embeddings, embed_questions, load_questions

OUTPUT = EXAMPLES / "unsupervised"
# Group counts are known from the survey design. No label is used for fitting.
SURVEYS = (
    ("S1", FIRST / "questions.csv", 5),
    ("S2", DATA / "second-survey/blind-review.csv", 6),
    ("S3", DATA / "third-survey/blind-review.csv", 6),
)


def cluster_methods(embeddings: np.ndarray, k: int) -> dict[str, np.ndarray]:
    """Return stable, first-appearance group IDs for each independent partition."""
    vectors = normalize(embeddings)
    models = {
        "complete_k": AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="complete"),
        "average_k": AgglomerativeClustering(n_clusters=k, metric="cosine", linkage="average"),
        "kmeans": KMeans(n_clusters=k, init="k-means++", n_init=20, random_state=42),
    }
    predictions = {"app_cutoff": cluster_embeddings(vectors, DEFAULT_THRESHOLD)}
    for name, model in models.items():
        codes, _ = pd.factorize(model.fit_predict(vectors), sort=False)
        predictions[name] = codes + 1
    return predictions


def reference(path: Path, ids: pd.Index) -> pd.Series:
    first = path.parent == FIRST
    key = path.with_name("seed-experiment.csv" if first else "author-key.csv")
    labels = pd.read_csv(key, dtype=str).set_index("id")
    truth = labels["group" if first else "reference_group"]
    if not truth.index.is_unique or set(truth.index) != set(ids) or truth.isna().any():
        raise ValueError(f"Missing or unexpected reference labels in {key}")
    return truth.loc[ids].rename("reference_group")


def run(output: Path = OUTPUT) -> None:
    summaries, assignments = [], []
    for survey, path, k in SURVEYS:
        questions = load_questions(path).set_index("id")
        predicted = cluster_methods(embed_questions(questions.question.tolist()), k)
        truth = reference(path, questions.index)
        table = questions.join(truth).assign(**predicted)
        table.insert(0, "survey", survey)
        assignments.append(table.reset_index())
        pairs = list(combinations(questions.index, 2))
        for method in predicted:
            groups = table[method]
            summaries.append(dict(
                survey=survey, method=method, questions=len(groups),
                setting=f"cutoff={DEFAULT_THRESHOLD:.2f}" if method == "app_cutoff" else f"k={k}",
                groups=groups.nunique(), singletons=int(groups.value_counts().eq(1).sum()),
                **score_pairs(pairs, truth, groups), ari=adjusted_rand_score(truth, groups),
            ))
    output.mkdir(parents=True, exist_ok=True)
    metrics = pd.DataFrame(summaries)
    metrics.to_csv(output / "metrics.csv", index=False)
    pd.concat(assignments, ignore_index=True).to_csv(output / "assignments.csv", index=False)
    print(metrics.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
