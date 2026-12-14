"""Compare flat and routed centroid and top-two scoring on six survey intents."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity

from experiments.compare_seeds import score_pairs
from experiments.evaluate_hierarchy import SURVEY, TOPIC, centroid_scores, inputs
from experiments.paths import SECOND_RESULTS, TEMPLATES

OUTPUT = SECOND_RESULTS / "hybrid-routing"
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)


def term_vectors(pool, test):
    """Learn a shared vocabulary and IDF weights from the 30 labeled examples only."""
    tfidf = TfidfVectorizer(stop_words="english").fit(pool.question)
    texts = pd.concat([pool.question, test.question])
    return pd.DataFrame(tfidf.transform(texts).toarray(), index=texts.index,
                        columns=tfidf.get_feature_names_out())


def score_components(pool, queries, vectors):
    """Return query-by-topic, query-by-intent and query-by-seed cosine matrices."""
    return {
        "topic": centroid_scores(pool, vectors, queries, pool.group.map(TOPIC)),
        "centroid": centroid_scores(pool, vectors, queries, pool.group),
        "seed": pd.DataFrame(cosine_similarity(vectors.loc[queries], vectors.loc[pool.index]),
                             index=queries, columns=pool.index),
    }


def best_two(seed_scores, labels):
    """Select after blending the scores. Break ties by seed input order."""
    scores = {}
    selected = {}
    for intent, ids in labels.groupby(labels, sort=False).groups.items():
        values = seed_scores.loc[:, ids].to_numpy()
        order = np.argsort(-values, axis=1, kind="stable")[:, :2]
        scores[intent] = np.take_along_axis(values, order, axis=1).mean(axis=1)
        selected[intent] = [" ".join(ids.take(pair)) for pair in order]
    return (pd.DataFrame(scores, index=seed_scores.index),
            pd.DataFrame(selected, index=seed_scores.index))


def decide(scores, route=None):
    """In routed runs, exclude every intent outside the chosen branch."""
    if route is None:
        return scores.idxmax(axis=1)
    mask = pd.DataFrame({name: route.eq(TOPIC[name]) for name in scores})
    return scores.where(mask).idxmax(axis=1)


def predict(semantic, keyword, labels, weight):
    blend = {key: (1 - weight) * semantic[key] + weight * keyword[key] for key in semantic}
    route = blend["topic"].idxmax(axis=1)
    top_two, selected = best_two(blend["seed"], labels)
    predictions = pd.DataFrame({"route": route})
    for name, scores in [("centroid", blend["centroid"]), ("top_two", top_two)]:
        predictions["flat_" + name] = decide(scores)
        predictions["routed_" + name] = decide(scores, route)
    # Isolate what changes when only the router uses keyword information.
    predictions["hybrid_route_only"] = decide(semantic["centroid"], route)
    return predictions, blend, top_two, selected


def evaluate(predictions, truth):
    pairs = list(combinations(truth.index, 2))
    for name, assigned in predictions.drop(columns="route").items():
        topic = predictions.route if not name.startswith("flat") else assigned.map(TOPIC)
        right_topic = topic.eq(truth.map(TOPIC))
        right = assigned.eq(truth)
        yield {
            "method": name, "topic_correct": right_topic.sum(),
            "topic_accuracy": right_topic.mean(), "correct": right.sum(),
            "accuracy": right.mean(), "macro_f1": f1_score(truth, assigned, average="macro"),
            "wrong_topic": (~right_topic).sum(), "wrong_within_topic": (right_topic & ~right).sum(),
            "wrong_ids": " ".join(truth.index[~right]),
            **score_pairs(pairs, truth, assigned),
        }


def build_report(output, pool):
    data = {
        "seeds": pool.question.to_dict(),
        "topics": TOPIC,
        **{name: pd.read_csv(output / f"{name}.csv", keep_default_na=False).to_dict("records")
           for name in ("scores", "assignments", "metrics")},
    }
    template = (TEMPLATES / "hybrid_routing_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    report = template.replace("{{DATA}}", payload.replace("<", r"\u003c"))
    (output / "index.html").write_text(report, encoding="utf-8")


def run(output: Path = OUTPUT):
    pool, test, vectors = inputs()
    semantic = score_components(pool, test.index, vectors)
    terms = term_vectors(pool, test)
    keyword = score_components(pool, test.index, terms)
    runs = {w: predict(semantic, keyword, pool.group, w) for w in WEIGHTS}
    truth = pd.read_csv(SURVEY.with_name("author-key.csv")).set_index("id").reference_group
    if (not truth.index.is_unique or set(truth.index) != set(test.index)
            or set(truth) != set(pool.group)):
        raise ValueError("Provide the six reference intents and one label per survey ID.")
    truth = truth.loc[test.index]
    metrics, predictions, evidence = [], [], []
    for w, (pred, blend, top_two, selected) in runs.items():
        metrics.extend(dict(keyword_weight=w, **row) for row in evaluate(pred, truth))
        predictions.append(test.join(truth).join(pred).assign(keyword_weight=w))
        for qid in test.index:
            for level in ["topic", "centroid"]:
                for name, value in blend[level].loc[qid].items():
                    detail = dict(keyword_weight=w, id=qid, level=level, name=name,
                                  semantic=semantic[level].at[qid, name],
                                  keyword=keyword[level].at[qid, name], blended=value)
                    if level == "centroid":
                        a, b = selected.at[qid, name].split()
                        detail.update(seed_1=a, score_1=blend["seed"].at[qid, a],
                                      seed_2=b, score_2=blend["seed"].at[qid, b],
                                      top_two=top_two.at[qid, name])
                    evidence.append(detail)
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(metrics)
    summary.to_csv(output / "metrics.csv", index=False)
    pd.concat(predictions).to_csv(output / "assignments.csv")
    pd.DataFrame(evidence).to_csv(output / "scores.csv", index=False)
    build_report(output, pool)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    run()
