"""Replay the frozen survey-two methods on a separate 36-question survey."""

import hashlib
import json
from itertools import combinations
from pathlib import Path

import pandas as pd
from sklearn.metrics import f1_score

from experiments import evaluate_few_shot as few
from experiments import evaluate_hierarchy as hierarchy
from experiments import evaluate_hybrid as clustering
from experiments import evaluate_hybrid_routing as routing
from experiments import evaluate_reranking as retrieval
from experiments.compare_seeds import score_pairs
from experiments.paths import DATA, EXAMPLES, SECOND_RESULTS
from experiments.reports.third_survey_report import build_report
from pipeline import cluster_embeddings

SURVEY_DIR = DATA / "third-survey"
OUTPUT = EXAMPLES / "third-survey"


def frozen_file(name: str, directory: Path = SURVEY_DIR) -> Path:
    path = directory / name
    plan = json.loads((directory / "frozen.json").read_text())
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    if digest != plan["sha256"][name]:
        raise ValueError(f"{name} differs from the frozen input in {directory}")
    return path


def baseline(folder):
    return pd.read_csv(SECOND_RESULTS / folder / "metrics.csv")


def fixed_runs(pool, test, vectors, output):
    """Yield method, previous metrics, predictions and number of available intents."""
    old = baseline("reranking").set_index("method")
    query = vectors.loc[test.index].to_numpy()
    yield "cluster_default", old.loc["clustering_0.30"], cluster_embeddings(query, 0.30), 0
    scores = clustering.similarities(test.question, query)
    for _, config in baseline("hybrid-clustering").iterrows():
        groups = clustering.cluster(scores, config.keyword_weight, config.cutoff)
        yield f"cluster_kw{config.keyword_weight:.0%}_cut{config.cutoff:.2f}", config, groups, 0

    original = pool[pool.group != hierarchy.EXTRA]
    first = original.loc[list(next(few.selections(original, 1)))]
    scores, _ = retrieval.retrieve(test.question, first.question, embeddings=vectors)
    scores["group"] = scores.seed_id.map(first.group)
    candidates = retrieval.rerank(scores, test.question, first.question)
    yield "nearest_seed", old.loc["nearest_seed"], retrieval.winners(scores, "embedding"), 5
    yield "hybrid_seed", old.loc["hybrid"], retrieval.winners(scores, "hybrid"), 5
    yield "rerank_global3", old.loc["reranked"], retrieval.winners(candidates, "reranker"), 5

    cross = few.cross_scores(original, test)
    fixed = baseline("few-shot")
    for shots, configs in fixed.groupby("shots"):
        seeds = original.loc[configs.iloc[0].seed_ids.split()]
        by_method, _ = few.predict(seeds, test, vectors, cross)
        names = seeds.group.unique()
        for _, config in configs.iterrows():
            pred = names.take(by_method[config.method].argmax(axis=1))
            yield f"few_{shots}_{config.method}", config, pred, 5

    semantic = routing.score_components(pool, test.index, vectors)
    lexical = routing.score_components(pool, test.index, routing.term_vectors(pool, test))
    settings = baseline("hybrid-routing")
    details = []
    for weight, configs in settings.groupby("keyword_weight"):
        pred, blend, top, chosen = routing.predict(semantic, lexical, pool.group, weight)
        for _, config in configs.iterrows():
            yield f"kw{weight:.0%}_{config.method}", config, pred[config.method], 6
        if weight == 0.2:
            for qid in test.index:
                for level in ("topic", "centroid"):
                    for label, value in blend[level].loc[qid].items():
                        row = dict(id=qid, level=level, label=label,
                                   semantic=semantic[level].at[qid, label],
                                   keyword=lexical[level].at[qid, label], hybrid=value)
                        if level == "centroid":
                            row.update(top_two=top.at[qid, label], seed_ids=chosen.at[qid, label])
                        details.append(row)
    pd.DataFrame(details).to_csv(output / "routing-scores.csv", index=False)

    classifier = hierarchy.LetterClassifier()
    traces = {}
    for count, configs in baseline("hierarchy").groupby("intents"):
        seeds = pool if count == 6 else original
        traces[int(count)] = hierarchy.predict(seeds, test, vectors, classifier)
        frame = pd.DataFrame(traces[int(count)]).set_index("id")
        for _, config in configs.iterrows():
            yield f"hierarchy_{count}_{config.method}", config, frame[config.method], count
    (output / "hierarchy.json").write_text(json.dumps(
        {"model": hierarchy.LLM, "revision": classifier.revision, "system": hierarchy.SYSTEM,
         "runs": traces}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def compare(pred, truth, previous, count):
    stats = score_pairs(list(combinations(truth.index, 2)), truth, pred)
    stats.update(survey2_pair_f1=previous.f1, intents=count)
    if count:
        old_correct = next(previous[k] for k in ("correct", "intent_correct", "correct_names")
                           if k in previous)
        correct = pred.eq(truth)
        right_topic = pred.map(hierarchy.TOPIC).eq(truth.map(hierarchy.TOPIC))
        stats.update(survey2_correct=int(old_correct), survey2_accuracy=old_correct / 18,
                     correct=int(correct.sum()), accuracy=correct.mean(),
                     delta_pp=100 * (correct.mean() - old_correct / 18),
                     topic_correct=right_topic.sum(), within_topic_errors=(right_topic & ~correct).sum(),
                     macro_f1=f1_score(truth, pred, average="macro", zero_division=0),
                     wrong_ids=" ".join(truth.index[~correct]))
    return stats


def run(output=OUTPUT):
    output.mkdir(parents=True, exist_ok=True)
    pool, test, vectors = hierarchy.inputs(frozen_file("blind-review.csv"))
    predictions, configs = {}, {}
    for name, previous, assigned, count in fixed_runs(pool, test, vectors, output):
        predictions[name] = pd.Series(assigned, index=test.index)
        configs[name] = previous, count
    frame = pd.DataFrame(predictions, index=test.index)
    if frame.isna().any().any() or len(configs) != 56:
        raise ValueError("Missing predictions or configurations")
    # All predictions are complete before opening the reference key.
    truth = pd.read_csv(frozen_file("author-key.csv")).set_index("id").reference_group
    if (not truth.index.is_unique or set(truth.index) != set(test.index)
            or truth.value_counts().to_dict() != dict.fromkeys(hierarchy.INTENTS, 6)):
        raise ValueError("Expected six references per intent and one per ID")
    truth = truth.loc[test.index]
    metrics = pd.DataFrame([dict(method=name, **compare(pred, truth, *configs[name]))
                            for name, pred in frame.items()])
    test.join(truth).join(frame).to_csv(output / "assignments.csv")
    metrics.to_csv(output / "metrics.csv", index=False)
    build_report(output)
    print(metrics[["method", "survey2_correct", "correct", "accuracy", "macro_f1",
                   "precision", "recall", "f1", "wrong_ids"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
