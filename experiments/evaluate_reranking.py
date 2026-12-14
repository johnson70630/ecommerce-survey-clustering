"""Compare nearest seed, hybrid retrieval and reranking on the second survey."""

from itertools import combinations

import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from experiments.compare_seeds import score_pairs
from experiments.evaluate_second_survey import SURVEY
from experiments.paths import FIRST, SECOND_RESULTS
from pipeline import cluster_embeddings, embed_questions, load_questions

RERANKER = "cross-encoder/stsb-TinyBERT-L4"
OUTPUT = SECOND_RESULTS / "reranking"


def retrieve(questions: pd.Series, seeds: pd.Series, *,
             embeddings: pd.DataFrame | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """Rank the five examples for each query, fitting vocabulary on seeds only."""
    if embeddings is None:
        vectors = embed_questions([*seeds, *questions])
    else:
        vectors = embeddings.loc[seeds.index.append(questions.index)].to_numpy()
    query_vectors = vectors[len(seeds):]
    semantic = cosine_similarity(query_vectors, vectors[:len(seeds)])
    vectorizer = TfidfVectorizer(stop_words="english")
    seed_terms = vectorizer.fit_transform(seeds)
    lexical = cosine_similarity(vectorizer.transform(questions), seed_terms)
    scores = pd.DataFrame({
        "id": questions.index.repeat(len(seeds)),
        "seed_id": np.tile(seeds.index, len(questions)),
        "embedding": semantic.ravel(),
        "keyword": lexical.ravel(),
    })
    scores["hybrid"] = 0.8 * scores.embedding + 0.2 * scores.keyword
    scores["rank"] = scores.groupby("id").hybrid.rank(ascending=False, method="first").astype(int)
    return scores, query_vectors


def rerank(scores: pd.DataFrame, questions: pd.Series, seeds: pd.Series) -> pd.DataFrame:
    """Jointly score only the three highest-ranked candidates per question."""
    candidates = scores.loc[scores["rank"] <= 3].copy()
    pairs = [(questions[row.id], seeds[row.seed_id]) for row in candidates.itertuples()]
    model = CrossEncoder(RERANKER, device="cpu")
    candidates["reranker"] = model.predict(pairs, show_progress_bar=False)
    return candidates.sort_values(["id", "rank"])


def winners(scores: pd.DataFrame, column: str) -> pd.Series:
    best = scores.groupby("id")[column].idxmax()
    return scores.loc[best].set_index("id").group


def main() -> None:
    original = load_questions(FIRST / "questions.csv").set_index("id")
    split = pd.read_csv(FIRST / "seed-experiment.csv").set_index("id")
    labels = split.loc[split.role == "seed", "group"]
    seeds = original.loc[labels.index, "question"]
    questions = load_questions(SURVEY).set_index("id").question
    scores, vectors = retrieve(questions, seeds)
    scores["group"] = scores.seed_id.map(labels)
    candidates = rerank(scores, questions, seeds)
    predictions = pd.DataFrame({
        "nearest_seed": winners(scores, "embedding"),
        "hybrid": winners(scores, "hybrid"),
        "reranked": winners(candidates, "reranker"),
        "clustering_0.30": pd.Series(cluster_embeddings(vectors, 0.30), index=questions.index),
    })

    reference = pd.read_csv(SURVEY.with_name("author-key.csv")).set_index("id")
    truth = reference.loc[questions.index, "reference_group"]
    known = truth.isin(labels)
    in_top_three = candidates.group.eq(candidates.id.map(truth)).groupby(candidates.id).any()
    print(f"Known groups found in top three: {in_top_three.sum()}/{known.sum()}")
    pairs = list(combinations(questions.index, 2))
    summary = []
    for method, assigned in predictions.items():
        metrics = score_pairs(pairs, truth, assigned)
        if method != "clustering_0.30":
            metrics["correct_names"] = assigned.eq(truth).sum()
        summary.append({"method": method, **metrics})
    report = pd.DataFrame(summary).convert_dtypes()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    report.to_csv(OUTPUT / "metrics.csv", index=False)
    candidates.assign(seed_question=candidates.seed_id.map(seeds)).to_csv(
        OUTPUT / "candidates.csv", index=False
    )
    pd.concat([questions, truth, predictions], axis=1).to_csv(OUTPUT / "assignments.csv")
    print(report.to_string(index=False))


if __name__ == "__main__":
    main()
