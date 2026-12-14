"""Calibrate hybrid complete-linkage clustering on survey one and score survey two."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from experiments.compare_seeds import score_pairs
from experiments.evaluate_second_survey import SURVEY
from experiments.paths import FIRST, SECOND_RESULTS
from pipeline import embed_questions, load_questions

WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0)
OUTPUT = SECOND_RESULTS / "hybrid-clustering"


def similarities(questions: pd.Series, vectors: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Fit keyword weights within each survey being clustered."""
    terms = TfidfVectorizer(stop_words="english").fit_transform(questions)
    return cosine_similarity(vectors), cosine_similarity(terms)


def cluster(scores: tuple[np.ndarray, np.ndarray], weight: float, cutoff: float) -> np.ndarray:
    semantic, lexical = scores
    similarity = (1 - weight) * semantic + weight * lexical
    distances = np.clip(1 - similarity, 0, 2)
    np.fill_diagonal(distances, 0)
    model = AgglomerativeClustering(
        metric="precomputed", linkage="complete", n_clusters=None, distance_threshold=cutoff
    )
    labels = model.fit_predict(distances)
    return pd.factorize(labels, sort=False)[0] + 1


def calibrate(scores: tuple[np.ndarray, np.ndarray], weight: float, reference: pd.Series) -> float:
    """Maximize pairwise F1, then prefer fewer false positives and a lower cutoff."""
    pairs = list(combinations(reference.index, 2))

    def quality(cutoff: float) -> tuple[float, int, float]:
        labels = pd.Series(cluster(scores, weight, cutoff), index=reference.index)
        metrics = score_pairs(pairs, reference, labels)
        return metrics["f1"], -metrics["fp"], -cutoff

    return max((step / 100 for step in range(1, 101)), key=quality)


def main() -> None:
    first = load_questions(FIRST / "questions.csv").set_index("id")
    second = load_questions(SURVEY).set_index("id")
    split = pd.read_csv(FIRST / "seed-experiment.csv").set_index("id")
    vectors = embed_questions([*first.question, *second.question])
    development = similarities(first.question, vectors[:len(first)])
    cutoffs = {w: calibrate(development, w, split.loc[first.index, "group"]) for w in WEIGHTS}

    test = similarities(second.question, vectors[len(first):])
    reference = pd.read_csv(SURVEY.with_name("author-key.csv")).set_index("id")
    pairs = list(combinations(second.index, 2))
    assignments = second[["question"]].join(reference)
    rows = []
    for weight, cutoff in cutoffs.items():
        groups = pd.Series(cluster(test, weight, cutoff), index=second.index)
        assignments[f"keyword_{weight:.2f}"] = groups
        metrics = score_pairs(pairs, assignments.reference_group, groups)
        rows.append({"keyword_weight": weight, "cutoff": cutoff, **metrics})
    report = pd.DataFrame(rows)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    # Keep the two inputs to each pair's distance for offline walkthroughs.
    semantic, keyword = test
    components = [
        (second.index[i], second.index[j], semantic[i, j], keyword[i, j])
        for i, j in combinations(range(len(second)), 2)
    ]
    pd.DataFrame(components, columns=["left_id", "right_id", "semantic", "keyword"]).to_csv(
        OUTPUT / "pair-scores.csv", index=False
    )
    assignments.to_csv(OUTPUT / "assignments.csv")
    report.to_csv(OUTPUT / "metrics.csv", index=False)
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
