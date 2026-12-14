"""Replay survey four with OpenAI embeddings, keeping the local classifiers fixed."""

import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import requests

from experiments import evaluate_fourth_survey as survey
from experiments.paths import EXAMPLES, ROOT

MODEL = "text-embedding-3-large"
DIMENSIONS = 3072
OUTPUT = EXAMPLES / "fourth-survey-openai"
CACHE = ROOT / ".embedding-cache"


def api_key() -> str:
    """Read one variable without executing an env file or logging credentials."""
    value = os.environ.get("OPENAI_API_KEY", "")
    path = ROOT / ".env"
    if not value and path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            name, _, content = line.strip().removeprefix("export ").partition("=")
            if name.strip() == "OPENAI_API_KEY":
                value = content.strip().strip("'\"")
                break
    if not value or not value.isascii() or any(c.isspace() for c in value):
        raise RuntimeError("Set OPENAI_API_KEY in the environment or the repository .env")
    return value


def request_vectors(texts: list[str]) -> tuple[np.ndarray, int]:
    """Send only the texts to the official embeddings endpoint in one request."""
    try:
        response = requests.post(
            "https://api.openai.com/v1/embeddings",
            headers={"Authorization": f"Bearer {api_key()}"},
            json={"input": texts, "model": MODEL, "encoding_format": "float"},
            timeout=(10, 120), allow_redirects=False,
        )
    except requests.RequestException as error:
        raise RuntimeError(f"Embedding request failed ({type(error).__name__})") from None
    if response.status_code != 200:
        # Error messages can include part of the key. Expose only known error codes.
        code = "request_failed"
        try:
            reason = response.json()["error"]["code"]
            if reason in ("invalid_api_key", "insufficient_quota", "rate_limit_exceeded",
                          "model_not_found", "billing_hard_limit_reached"):
                code = reason
        except (ValueError, TypeError, KeyError):
            pass
        raise RuntimeError(f"Embeddings HTTP {response.status_code} ({code})")
    result = response.json()
    rows = sorted(result["data"], key=lambda row: row["index"])
    if result["model"] != MODEL or [r["index"] for r in rows] != list(range(len(texts))):
        raise ValueError("Unexpected model or input indices")
    return np.asarray([r["embedding"] for r in rows], dtype=np.float32), result["usage"]["total_tokens"]


def encode(texts: list[str], *, cache: Path = CACHE) -> np.ndarray:
    """Reuse vectors only for this model and this exact ordered list of texts."""
    if len(texts) != 150 or len(set(texts)) != 150:
        raise ValueError("Expected 30 seeds and 120 distinct survey questions")
    digest = hashlib.sha256(json.dumps([MODEL, texts]).encode()).hexdigest()
    path = cache / f"{digest}.npz"
    if path.exists():
        with np.load(path, allow_pickle=False) as data:
            vectors, tokens, seconds = data["vectors"], int(data["tokens"]), float(data["seconds"])
    else:
        start = perf_counter()
        vectors, tokens = request_vectors(texts)
        seconds = perf_counter() - start
    if (vectors.shape != (len(texts), DIMENSIONS) or not np.isfinite(vectors).all()
            or not np.linalg.norm(vectors, axis=1).all()):
        raise ValueError("Missing or malformed embeddings")
    print(f"{MODEL} {vectors.shape}, {tokens} tokens, {seconds:.3f}s original request, "
          f"cache hit={path.exists()}", flush=True)
    if not path.exists():
        cache.mkdir(parents=True, exist_ok=True)
        np.savez(path, vectors=vectors, tokens=tokens, seconds=seconds)
    return vectors


if __name__ == "__main__":
    survey.run(OUTPUT, encoder=encode, model=MODEL)
