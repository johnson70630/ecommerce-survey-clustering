"""Replay the existing 56 configurations and three fixed-count baselines on survey four."""

from itertools import combinations
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.metrics import adjusted_rand_score, f1_score

from experiments.compare_seeds import score_pairs
from experiments.evaluate_hierarchy import INTENTS, inputs
from experiments.evaluate_third_survey import fixed_runs, frozen_file
from experiments.evaluate_unsupervised import cluster_methods
from experiments.paths import DATA, FOURTH_RESULTS
from experiments.reports.comparison import best_by_method, compare, fixed_count_runs
from pipeline import MODEL_NAME, embed_questions

SURVEY = DATA / "fourth-survey"
OUTPUT = FOURTH_RESULTS / "minilm"


def predict(output: Path, *, encoder=embed_questions) -> pd.DataFrame:
    """Save every prediction by ID before reading any fourth-survey reference label."""
    pool, test, vectors = inputs(frozen_file("blind-review.csv", SURVEY), encoder=encoder)
    groups = cluster_methods(vectors.loc[test.index].to_numpy(), k=6)
    control = groups.pop("app_cutoff")
    predictions = pd.DataFrame(groups, index=test.index)
    for code, _, assigned, _ in fixed_runs(pool, test, vectors, output):
        predictions[code] = assigned
        print(f"{len(predictions.columns):2}/59  {code}", flush=True)
    if not predictions.cluster_default.eq(control).all():
        raise ValueError("The two app cutoff controls disagree")
    if predictions.shape != (120, 59) or predictions.isna().any().any():
        raise ValueError("Expected 59 complete assignments for 120 questions")
    predictions.to_csv(output / "predictions.csv")
    return test


def score(output: Path, test: pd.DataFrame, configs: list[dict]) -> pd.DataFrame:
    """Compare all partitions, scoring intent names only for classifiers."""
    predictions = pd.read_csv(output / "predictions.csv", index_col="id")
    if (not predictions.index.equals(test.index) or predictions.isna().any().any()
            or set(predictions) != {cfg["run"] for cfg in configs}):
        raise ValueError("Unexpected question IDs or configurations")
    key = frozen_file("author-key.csv", SURVEY)
    truth = pd.read_csv(key, index_col="id").reference_group.loc[test.index]
    if truth.value_counts().to_dict() != dict.fromkeys(INTENTS, 20):
        raise ValueError("Expected 20 references for each of the six intents")
    selected = {name: cfg["run"] for name, cfg in best_by_method(configs).items()}
    pairs = list(combinations(test.index, 2))
    rows = []
    for cfg in configs:
        run = cfg["run"]
        pred = predictions[run]
        row = {k: cfg[k] for k in ("run", "method", "intents", "seeds", "setting")}
        row.update(selected=run == selected[cfg["method"]], questions=len(test),
                   groups=pred.nunique(), singletons=pred.value_counts().eq(1).sum(),
                   **score_pairs(pairs, truth, pred), ari=adjusted_rand_score(truth, pred))
        if cfg["intents"]:
            correct = pred.eq(truth)
            row.update(correct=correct.sum(), accuracy=correct.mean(),
                       macro_f1=f1_score(truth, pred, average="macro", zero_division=0),
                       wrong_ids=" ".join(test.index[~correct]))
        rows.append(row)
    metrics = pd.DataFrame(rows).rename(columns={
        "precision": "pair_precision", "recall": "pair_recall", "f1": "pair_f1",
    })
    metrics.convert_dtypes().to_csv(output / "metrics.csv", index=False)
    review = predictions[list(selected.values())].rename(columns={v: k for k, v in selected.items()})
    test.join(truth).join(review).to_csv(output / "review.csv")
    return metrics


def run(output: Path = OUTPUT, *, encoder=embed_questions, model: str = MODEL_NAME) -> None:
    output.mkdir(parents=True, exist_ok=True)
    configs = [*fixed_count_runs(), *compare()]
    start = perf_counter()
    test = predict(output, encoder=encoder)
    print(f"{model} suite saved in {perf_counter() - start:.1f} seconds", flush=True)
    metrics = score(output, test, configs)
    print(metrics.loc[metrics.selected, ["method", "groups", "correct", "accuracy",
                                        "macro_f1", "pair_f1", "ari"]].round(3).to_string(index=False))


if __name__ == "__main__":
    run()
