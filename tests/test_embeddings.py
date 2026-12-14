"""Exercise cache behavior, index alignment and report generation offline."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd

from experiments import evaluate_openai as api
from experiments.evaluate_reranking import retrieve
from experiments.paths import FOURTH_RESULTS
from experiments.reports.embedding_comparison import changed_labels, comparison


class EmbeddingTests(unittest.TestCase):
    @patch.object(api, "api_key", return_value="test")
    @patch.object(api.requests, "post")
    def test_response_alignment(self, post, _key):
        post.return_value.status_code = 200
        post.return_value.json.return_value = {
            "model": api.MODEL, "usage": {"total_tokens": 5},
            "data": [{"index": 1, "embedding": [0, 1]}, {"index": 0, "embedding": [1, 0]}],
        }
        vectors, tokens = api.request_vectors(["one", "two"])
        np.testing.assert_array_equal(vectors, np.eye(2))
        self.assertEqual(tokens, 5)
        post.return_value.json.return_value["data"][0]["index"] = 0
        with self.assertRaises(ValueError):
            api.request_vectors(["one", "two"])

    @patch.object(api, "request_vectors")
    def test_order_sensitive_cache(self, request):
        texts = [str(i) for i in range(150)]
        vectors = np.ones((150, api.DIMENSIONS), dtype=np.float32)
        request.return_value = vectors, 150
        with TemporaryDirectory() as tmp:
            for _ in range(2):
                np.testing.assert_array_equal(api.encode(texts, cache=Path(tmp)), vectors)
            request.assert_called_once_with(texts)
            api.encode(texts[::-1], cache=Path(tmp))
            self.assertEqual(request.call_count, 2)

    @patch("experiments.evaluate_reranking.embed_questions", side_effect=AssertionError)
    def test_retrieval_obeys_supplied_vectors(self, _local):
        vectors = pd.DataFrame([[0, 1], [1, 0], [1, 0]], index=["b", "q", "a"])
        scores, _ = retrieve(pd.Series({"q": "parcel"}), pd.Series({"a": "store", "b": "box"}),
                             embeddings=vectors)
        self.assertEqual(scores.embedding.tolist(), [1, 0])

    def test_saved_comparison(self):
        saved = pd.read_csv(FOURTH_RESULTS / "comparison.csv", index_col="run")
        results = comparison()
        pd.testing.assert_frame_equal(saved, results, check_dtype=False)
        changes = pd.read_csv(FOURTH_RESULTS / "changes.csv", index_col="id")
        pd.testing.assert_frame_equal(changes, changed_labels(results))
        for outcome in ("fixed", "lost"):
            totals = changes[changes.outcome == outcome].groupby("run").size()
            self.assertTrue(totals.reindex(results.index, fill_value=0).eq(results[outcome].fillna(0)).all())
        self.assertEqual(results.selected.sum(), 18)
        self.assertEqual(len(results), 59)
        named = results.dropna(subset=["intents"])
        self.assertTrue((named.openai_correct - named.minilm_correct).eq(named.fixed - named.lost).all())
