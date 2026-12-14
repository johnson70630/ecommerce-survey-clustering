"""Compare one, three and five labeled examples per group on survey two."""

from itertools import combinations, product
from pathlib import Path
from random import Random

import numpy as np
import pandas as pd
from sentence_transformers import CrossEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from experiments.compare_seeds import score_pairs
from experiments.evaluate_reranking import RERANKER
from experiments.evaluate_second_survey import SURVEY
from experiments.paths import FIRST, SECOND_RESULTS, SEEDS
from experiments.reports.few_shot_report import build_report
from pipeline import embed_questions, load_questions

OUTPUT = SECOND_RESULTS / "few-shot"
REVIEW_MARGIN = 0.05


def load_pool() -> pd.DataFrame:
    """Keep the original seed first within each group, followed by the other Qs and Fs."""
    first = load_questions(FIRST / "questions.csv").set_index("id")
    split = pd.read_csv(FIRST / "seed-experiment.csv").set_index("id")
    extra_path = SEEDS / "few-shot-extra.csv"
    extra = load_questions(extra_path).set_index("id")
    extra["group"] = pd.read_csv(extra_path).set_index("id")["group"]
    first = first.join(split, validate="one_to_one")
    original = first.loc[first.role == "seed"]
    pool = pd.concat([original, first.loc[first.role == "holdout"], extra]).drop(columns="role")
    if (not pool.index.is_unique or pool.group.isna().any() or len(original) != 5
            or original.group.nunique() != 5 or len(pool) != 25
            or not pool.groupby("group").size().eq(5).all()):
        raise ValueError("Expected five distinct groups with five examples each.")
    return pool


def selections(pool: pd.DataFrame, shots: int):
    """Use nested prefixes first, then 25 distinct alternative subsets where possible."""
    by_group = [list(rows.index) for _, rows in pool.groupby("group", sort=False)]
    fixed = tuple(i for ids in by_group for i in ids[:shots])
    yield fixed
    if shots == 5:
        return
    rng = Random(42)
    seen = {fixed}
    while len(seen) < 26:
        ids = tuple(group[i] for group in by_group for i in sorted(rng.sample(range(5), shots)))
        if ids not in seen:
            seen.add(ids)
            yield ids


def model_scores(pool: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Cache all possible pairs once. Each run uses only its selected examples."""
    texts = pd.concat([pool.question, test.question])
    if not texts.index.is_unique or texts.str.strip().str.casefold().duplicated().any():
        raise ValueError("Seed and evaluation rows must have distinct IDs and wording.")
    vectors = pd.DataFrame(normalize(embed_questions(texts.tolist())), index=texts.index)
    return vectors, cross_scores(pool, test)


def cross_scores(pool: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """TinyBERT reads the question and example texts directly."""
    model = CrossEncoder(RERANKER, device="cpu")
    scores = model.predict(list(product(test.question, pool.question)), show_progress_bar=False)
    return pd.DataFrame(scores.reshape(len(test), -1), index=test.index, columns=pool.index)


def predict(seeds: pd.DataFrame, test: pd.DataFrame, vectors: pd.DataFrame,
            cross: pd.DataFrame, *, evidence: list[dict] | None = None,
            ) -> tuple[dict[str, np.ndarray], list[dict]]:
    """Return a question-by-group score matrix per method and the contributing examples."""
    query = vectors.loc[test.index]
    semantic = cosine_similarity(query, vectors.loc[seeds.index])
    tfidf = TfidfVectorizer(stop_words="english")
    terms = tfidf.fit_transform(seeds.question)
    keyword = cosine_similarity(tfidf.transform(test.question), terms)
    hybrid = 0.8 * semantic + 0.2 * keyword
    joint = cross.loc[test.index, seeds.index].to_numpy()
    centroids = vectors.loc[seeds.index].groupby(seeds.group, sort=False).mean()
    scores = {"centroid": cosine_similarity(query, centroids)}
    traces = []
    rows = np.arange(len(test))[:, None]
    for col, (label, positions) in enumerate(seeds.groupby("group", sort=False).indices.items()):
        def best_two(matrix: np.ndarray) -> np.ndarray:
            order = np.argsort(-matrix[:, positions], axis=1, kind="stable")
            return positions[order[:, :2]]

        top = best_two(semantic)
        shortlist = best_two(hybrid)
        for method, values in (
            ("nearest", semantic[rows, top[:, :1]]),
            ("top_two", semantic[rows, top]),
            ("hybrid", hybrid[rows, shortlist]),
            ("reranked", joint[rows, shortlist]),
        ):
            if method not in scores:
                scores[method] = np.empty_like(scores["centroid"], dtype=float)
            scores[method][:, col] = values.mean(axis=1)
        for i, question_id in enumerate(test.index):
            if evidence is not None:
                evidence.append({
                    "seeds": [
                        {"id": seeds.index[j], "cos": float(semantic[i, j]),
                         "keyword": float(keyword[i, j]), "hybrid": float(hybrid[i, j]),
                         "bert": float(joint[i, j]) if j in shortlist[i] else None}
                        for j in positions
                    ],
                    "norm": float(np.linalg.norm(centroids.iloc[col])),
                })
            traces.append({
                "id": question_id, "group": label,
                "semantic_ids": " ".join(seeds.index[top[i]]),
                "semantic_values": " ".join(f"{v:.6f}" for v in semantic[i, top[i]]),
                "hybrid_ids": " ".join(seeds.index[shortlist[i]]),
                "hybrid_values": " ".join(f"{v:.6f}" for v in hybrid[i, shortlist[i]]),
                "tinybert_values": " ".join(f"{v:.6f}" for v in joint[i, shortlist[i]]),
                **{method: matrix[i, col] for method, matrix in scores.items()},
            })
    return scores, traces


def evaluate(matrix: np.ndarray, groups: pd.Index, truth: pd.Series):
    order = np.argsort(-matrix, axis=1, kind="stable")
    ranked = np.take_along_axis(matrix, order, axis=1)
    margin = ranked[:, 0] - ranked[:, 1]
    assigned = pd.Series(groups.take(order[:, 0]), index=truth.index)
    correct = assigned.eq(truth)
    known = truth.isin(groups)
    accepted = margin >= REVIEW_MARGIN
    pairs = list(combinations(truth.index, 2))
    metrics = dict(
        correct=correct.sum(), accuracy=correct.mean(), known_accuracy=correct[known].mean(),
        macro_f1=f1_score(truth, assigned, average="macro", zero_division=0),
        **score_pairs(pairs, truth, assigned),
        auto_accepted=accepted.sum(), coverage=accepted.mean(), sent_to_review=(~accepted).sum(),
        correct_accepted=(accepted & correct).sum(), errors_flagged=(~accepted & ~correct).sum(),
    )
    detail = pd.DataFrame({
        "predicted": assigned, "score": ranked[:, 0], "runner_up": groups.take(order[:, 1]),
        "margin": margin, "review": ~accepted,
    })
    return metrics, detail


def run(output: Path) -> None:
    pool = load_pool()
    test = load_questions(SURVEY).set_index("id")
    vectors, cross = model_scores(pool, test)
    truth = pd.read_csv(SURVEY.with_name("author-key.csv")).set_index("id").reference_group
    if not truth.index.is_unique or set(truth.index) != set(test.index) or truth.isna().any():
        raise ValueError("Expected one reference per survey question.")
    truth = truth.loc[test.index]
    groups = pd.Index(pool.group.unique())
    reports, traces, predictions, evidence = [], [], [], []
    for shots in (1, 3, 5):
        for trial, ids in enumerate(selections(pool, shots)):
            seeds = pool.loc[list(ids)]
            scores, candidates = predict(
                seeds, test, vectors, cross, evidence=evidence if trial == 0 else None
            )
            if trial == 0:
                traces.extend(dict(shots=shots, **row) for row in candidates)
            for method, matrix in scores.items():
                metrics, detail = evaluate(matrix, groups, truth)
                reports.append(dict(shots=shots, method=method, trial=trial,
                                    seed_ids=" ".join(ids), **metrics))
                if trial == 0:
                    predictions.append(test.join(truth).join(detail).assign(shots=shots, method=method))
    output.mkdir(parents=True, exist_ok=True)
    results = pd.DataFrame(reports)
    fixed = results.loc[results.trial == 0].drop(columns="trial")
    fixed.to_csv(output / "metrics.csv", index=False)
    results.loc[results.trial > 0].to_csv(output / "seed-choices.csv", index=False)
    pd.concat(predictions).to_csv(output / "assignments.csv")
    pd.DataFrame(traces).to_csv(output / "scores.csv", index=False)
    build_report(output, pool, evidence)
    print(fixed.drop(columns="seed_ids").round(3).to_string(index=False))


if __name__ == "__main__":
    run(OUTPUT)
