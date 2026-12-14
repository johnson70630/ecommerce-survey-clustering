"""Match both survey-four result sets by run and question ID, without inference."""

from pathlib import Path

import pandas as pd

from experiments.paths import FOURTH_RESULTS

BASELINE = FOURTH_RESULTS / "minilm"
OPENAI = FOURTH_RESULTS / "openai"
SETTINGS = ["method", "intents", "seeds", "setting", "selected", "questions"]
SCORES = ["groups", "singletons", "correct", "accuracy", "macro_f1", "pair_precision",
          "pair_recall", "pair_f1", "ari"]


def comparison(left: Path = BASELINE, right: Path = OPENAI) -> pd.DataFrame:
    """Require the same data and settings, then count paired wins and losses."""
    def load(directory: Path, name: str, key: str = "id") -> pd.DataFrame:
        table = pd.read_csv(directory / name, index_col=key).sort_index()
        if not table.index.is_unique:
            raise ValueError(f"Duplicate {key} in {directory / name}")
        return table

    original = load(left, "metrics.csv", "run")
    new = load(right, "metrics.csv", "run")
    pd.testing.assert_frame_equal(original[SETTINGS], new[SETTINGS])
    fields = ["question", "answer_scale", "reference_group"]
    review = load(left, "review.csv")[fields]
    pd.testing.assert_frame_equal(review, load(right, "review.csv")[fields])
    truth = review.reference_group
    old_pred, new_pred = (load(folder, "predictions.csv") for folder in (left, right))
    for data in (old_pred, new_pred):
        if (data.shape != (120, 59) or data.isna().any().any()
                or not data.index.equals(truth.index) or set(data) != set(original.index)):
            raise ValueError("Question IDs or prediction columns differ")
    if not old_pred["cluster_kw100%_cut0.59"].equals(new_pred["cluster_kw100%_cut0.59"]):
        raise ValueError("Keyword-only control changed")
    result = original[SETTINGS].copy()
    for field in SCORES:
        result["minilm_" + field] = original[field]
        result["openai_" + field] = new[field]
    result["accuracy_delta_pp"] = 100 * (new.accuracy - original.accuracy)
    result["pair_f1_delta"] = new.pair_f1 - original.pair_f1
    for run in original.index[original.intents.notna()]:
        before, after = old_pred[run].eq(truth), new_pred[run].eq(truth)
        if before.sum() != original.at[run, "correct"] or after.sum() != new.at[run, "correct"]:
            raise ValueError(f"Incorrect saved totals for {run}")
        for name, mask in (("fixed", after & ~before), ("lost", before & ~after)):
            result.loc[run, name] = int(mask.sum())
            result.loc[run, name + "_ids"] = " ".join(truth.index[mask]) or None
    return result.loc[pd.read_csv(left / "metrics.csv").run]


def changed_labels(rows: pd.DataFrame) -> pd.DataFrame:
    """Show every changed classification, including switches between two wrong labels."""
    a = pd.read_csv(BASELINE / "predictions.csv", index_col="id")
    b = pd.read_csv(OPENAI / "predictions.csv", index_col="id")
    fields = ["question", "answer_scale", "reference_group"]
    questions = pd.read_csv(OPENAI / "review.csv", index_col="id")[fields]
    changes = []
    for run, config in rows.dropna(subset=["intents"]).iterrows():
        changed = questions.loc[a[run].ne(b[run])].copy()
        changed["minilm"] = a[run]
        changed["openai"] = b[run]
        changed["outcome"] = "both wrong"
        changed.loc[changed.minilm.eq(changed.reference_group), "outcome"] = "lost"
        changed.loc[changed.openai.eq(changed.reference_group), "outcome"] = "fixed"
        changed.insert(0, "run", run)
        changed.insert(1, "selected", config.selected)
        changes.append(changed)
    return pd.concat(changes)


def build() -> None:
    rows = comparison()
    rows.convert_dtypes().to_csv(FOURTH_RESULTS / "comparison.csv")
    changed_labels(rows).to_csv(FOURTH_RESULTS / "changes.csv")
    fields = ["method", "minilm_correct", "openai_correct", "accuracy_delta_pp",
              "fixed", "lost", "minilm_pair_f1", "openai_pair_f1"]
    print(rows.loc[rows.selected, fields].round(4).to_string())


if __name__ == "__main__":
    build()
