"""Suggest groups of survey questions from a CSV."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import BinaryIO

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.cluster import AgglomerativeClustering

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_THRESHOLD = 0.30
COLUMNS = ["id", "question", "answer_scale"]


def load_questions(path: Path | BinaryIO) -> pd.DataFrame:
    """Read survey fields as text, preserving the CSV's row order and wording."""
    rows = pd.read_csv(path, dtype=str, keep_default_na=False, usecols=COLUMNS)
    if rows.empty:
        raise ValueError("The CSV must contain at least one question.")
    for column in COLUMNS:
        if rows[column].str.strip().eq("").any():
            raise ValueError(f"Blank value in required column '{column}'.")
    if rows["id"].duplicated().any():
        raise ValueError("Question IDs must be unique.")
    return rows[COLUMNS]


def embed_questions(questions: Sequence[str]) -> np.ndarray:
    """Encode original question wording, returning one vector per question."""
    model = SentenceTransformer(MODEL_NAME, device="cpu")
    return model.encode(list(questions), convert_to_numpy=True, show_progress_bar=False)


def cluster_embeddings(vectors: np.ndarray, threshold: float) -> np.ndarray:
    """Assign group numbers in first-appearance order using complete linkage."""
    if not 0 <= threshold <= 2:
        raise ValueError("Cosine distance threshold must be between 0 and 2.")
    if vectors.ndim != 2 or len(vectors) == 0:
        raise ValueError("Expected a matrix with one row per question.")
    if len(vectors) == 1:
        return np.array([1])
    clustering = AgglomerativeClustering(
        n_clusters=None, metric="cosine", linkage="complete", distance_threshold=threshold
    )
    labels = clustering.fit_predict(vectors)
    codes, _ = pd.factorize(labels, sort=False)
    return codes + 1


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, help="Survey CSV with id, question, answer_scale")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    args = parser.parse_args()
    questions = load_questions(args.csv)
    vectors = embed_questions(questions["question"].tolist())
    groups = cluster_embeddings(vectors, args.threshold)
    questions.assign(suggested_group=groups).to_csv(sys.stdout, index=False)


if __name__ == "__main__":
    main()
