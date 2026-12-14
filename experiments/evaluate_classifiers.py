"""Compare routed classifiers using survey four's saved OpenAI routes and prompts."""

import argparse
import csv
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
from time import perf_counter, sleep

import pandas as pd
import requests
from sklearn.metrics import f1_score

from experiments.compare_seeds import score_pairs
from experiments.evaluate_hierarchy import TOPIC
from experiments.evaluate_openai import OUTPUT as ROUTES, api_key
from experiments.evaluate_third_survey import frozen_file
from experiments.paths import DATA, FOURTH_RESULTS

MODEL = "gpt-5.4-mini-2026-03-17"
OUTPUT = FOURTH_RESULTS / "classifiers"
SURVEY = DATA / "fourth-survey"
OPTIONS = {"model": MODEL, "temperature": 0, "reasoning_effort": "none",
           "max_completion_tokens": 16, "store": False}


def payload(system: str, prompt: str) -> dict:
    return {**OPTIONS, "messages": [{"role": "system", "content": system},
                                     {"role": "user", "content": prompt}]}


def fingerprint(body: dict) -> str:
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()


def load_cases() -> tuple[dict, dict]:
    """Validate the blind questions, routes and answer order without reading the key."""
    with frozen_file("blind-review.csv", SURVEY).open(encoding="utf-8", newline="") as file:
        questions = {r["id"]: r["question"] for r in csv.DictReader(file)}
    trace = json.loads((ROUTES / "hierarchy.json").read_text(encoding="utf-8"))
    requests_by_id, cases = {}, {}
    for count in ("6", "5"):
        rows = trace["runs"][count]
        if [r["id"] for r in rows] != list(questions) or len(rows) != 120:
            raise ValueError("Saved routes do not match the frozen IDs")
        for row in rows:
            prompt = row["prompt"]
            choices = list(row["choices"])
            if (row["question"] != questions[row["id"]]
                    or not prompt.endswith(f"Survey question: {row['question']}\nAnswer with one letter.")
                    or row["route"] != max(row["topics"], key=row["topics"].get)
                    or len(choices) not in (2, 3)
                    or not all(f"{c}. {name} — " in prompt for c, name in zip("ABC", choices))):
                raise ValueError(f"Invalid trace for {row['id']}")
            body = payload(trace["system"], prompt)
            key = fingerprint(body)
            requests_by_id[key] = body
            cases[count, row["id"]] = (key, row)
    return requests_by_id, cases


def classify(body: dict, key: str) -> dict:
    """Return a letter and usage. Never print request headers or server error bodies."""
    start = perf_counter()
    for attempt in range(4):
        try:
            response = requests.post(
                "https://api.openai.com/v1/chat/completions", json=body,
                headers={"Authorization": f"Bearer {key}"}, timeout=(10, 60),
                allow_redirects=False,
            )
        except requests.RequestException as exc:
            raise RuntimeError(type(exc).__name__) from None
        if response.status_code == 200:
            break
        try:
            error = response.json()["error"]
            code = error.get("code")
            param = error.get("param")
        except (KeyError, TypeError, ValueError, AttributeError):
            code = param = None
        if (response.status_code in (429, 500, 502, 503, 504) and attempt < 3
                and code != "insufficient_quota"):
            sleep(2 ** (attempt + 1))
            continue
        detail = param if param in OPTIONS else "request"
        if code in ("insufficient_quota", "rate_limit_exceeded", "invalid_api_key", "model_not_found"):
            detail = code
        raise RuntimeError(f"Classifier HTTP {response.status_code} ({detail})")
    data = response.json()
    choice = data["choices"][0]["message"]
    answer = (choice.get("content") or "").strip()
    if data["model"] != MODEL or choice.get("refusal") or answer not in ("A", "B", "C"):
        raise ValueError("Expected a single valid letter from the pinned model")
    usage = data["usage"]
    return dict(letter=answer, input_tokens=usage["prompt_tokens"],
                cached_tokens=usage.get("prompt_tokens_details", {}).get("cached_tokens", 0),
                output_tokens=usage["completion_tokens"], seconds=round(perf_counter() - start, 4))


def predict(output: Path = OUTPUT) -> None:
    """Commit each unique response to disk so interrupted runs can resume."""
    prompts, cases = load_cases()
    output.mkdir(parents=True, exist_ok=True)
    cache = output / "responses.jsonl"
    saved = {}
    if cache.exists():
        for line in cache.read_text(encoding="utf-8").splitlines():
            entry = json.loads(line)
            saved[entry["sha256"]] = entry
    if set(saved) - set(prompts):
        raise ValueError("Saved response settings changed. Use a new output directory.")
    missing = [digest for digest in prompts if digest not in saved]
    print(f"{len(cases)} cases, {len(prompts)} unique prompts, {len(missing)} new requests", flush=True)
    if missing:
        token = api_key()

        def send(digest):
            return dict(sha256=digest, **classify(prompts[digest], token))

        with cache.open("a", encoding="utf-8") as stream, ThreadPoolExecutor(max_workers=3) as pool:
            for i in range(0, len(missing), 3):
                for entry in pool.map(send, missing[i:i+3]):
                    stream.write(json.dumps(entry) + "\n")
                    stream.flush()
                    saved[entry["sha256"]] = entry
                if len(saved) % 30 == 0 or len(saved) == len(prompts):
                    print(f"Saved {len(saved)} responses", flush=True)
    records = []
    for (count, qid), (digest, row) in cases.items():
        options = dict(zip("ABC", row["choices"]))
        letter = saved[digest]["letter"]
        if letter not in options:
            raise ValueError(f"Out-of-branch letter for {qid}")
        records.append(dict(intents=count, id=qid, route=row["route"], qwen=row["routed_llm"],
                            openai=options[letter], letter=letter, sha256=digest))
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def score(output: Path = OUTPUT) -> pd.DataFrame:
    """Read the key only after all decisions are saved. Check the two baselines by ID."""
    predictions = pd.read_csv(output / "predictions.csv", dtype={"intents": str})
    prompts, cases = load_cases()
    if (list(zip(predictions.intents, predictions.id)) != list(cases)
            or predictions.isna().any().any()):
        raise ValueError("Missing predictions or mismatched cases")
    responses = pd.read_json(output / "responses.jsonl", lines=True).set_index("sha256")
    if not responses.index.is_unique or set(prompts) != set(responses.index):
        raise ValueError("Response cache does not match the saved prompts")
    for row in predictions.itertuples():
        digest, trace = cases[row.intents, row.id]
        letter = responses.at[digest, "letter"]
        if (row.sha256 != digest or row.route != trace["route"] or row.qwen != trace["routed_llm"]
                or row.letter != letter or row.openai != dict(zip("ABC", trace["choices"])).get(letter)):
            raise ValueError(f"Classifier trace mismatch for {row.id}")
    baseline = pd.read_csv(ROUTES / "predictions.csv", index_col="id")
    truth = pd.read_csv(frozen_file("author-key.csv", SURVEY), index_col="id").reference_group
    pairs = list(combinations(truth.index, 2))
    metrics, review = [], []
    for count, part in predictions.groupby("intents", sort=False):
        frame = part.set_index("id").loc[truth.index].copy()
        if not baseline[f"hierarchy_{count}_routed_llm"].loc[truth.index].equals(frame.qwen):
            raise ValueError("Qwen predictions changed")
        frame["centroid"] = baseline[f"hierarchy_{count}_routed_centroid"]
        frame["question"] = [cases[count, qid][1]["question"] for qid in truth.index]
        frame["reference"] = truth
        eligible = pd.Series([truth[qid] in cases[count, qid][1]["choices"]
                              for qid in truth.index], index=truth.index)
        frame["eligible"] = eligible
        before, after = frame.qwen.eq(truth), frame.openai.eq(truth)
        frame["outcome"] = "both wrong"
        frame.loc[before & after, "outcome"] = "both correct"
        frame.loc[~before & after, "outcome"] = "fixed"
        frame.loc[before & ~after, "outcome"] = "lost"
        review.append(frame[["intents", "question", "reference", "route", "eligible",
                             "qwen", "openai", "centroid", "outcome"]])
        for classifier in ("qwen", "openai", "centroid"):
            assigned = frame[classifier]
            correct = assigned.eq(truth)
            metrics.append(dict(
                intents=int(count), classifier=classifier, questions=len(truth),
                topic_correct=int(frame.route.eq(truth.map(TOPIC)).sum()),
                eligible=int(eligible.sum()), correct=int(correct.sum()),
                accuracy=correct.mean(), conditional_accuracy=correct[eligible].mean(),
                macro_f1=f1_score(truth, assigned, average="macro", zero_division=0),
                **score_pairs(pairs, truth, assigned), wrong_ids=" ".join(truth.index[~correct]),
            ))
    result = pd.DataFrame(metrics).rename(columns={
        "precision": "pair_precision", "recall": "pair_recall", "f1": "pair_f1"})
    result.to_csv(output / "metrics.csv", index=False)
    pd.concat(review).to_csv(output / "review.csv")
    metadata = dict(**OPTIONS, responses=len(responses), input_tokens=int(responses.input_tokens.sum()),
                    cached_tokens=int(responses.cached_tokens.sum()),
                    output_tokens=int(responses.output_tokens.sum()),
                    median_request_seconds=round(responses.seconds.median(), 3),
                    p95_request_seconds=round(responses.seconds.quantile(0.95), 3))
    (output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Request missing decisions from OpenAI")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.live:
        predict(args.output_dir)
    print(score(args.output_dir).drop(columns="wrong_ids").round(4).to_string(index=False))
