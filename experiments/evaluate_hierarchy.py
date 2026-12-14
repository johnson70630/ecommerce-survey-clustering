"""Compare flat and routed intent classifiers using the second survey."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize

from experiments.compare_seeds import score_pairs
from experiments.evaluate_few_shot import load_pool
from experiments.evaluate_second_survey import SURVEY
from experiments.paths import SECOND_RESULTS, SEEDS, TEMPLATES
from pipeline import embed_questions, load_questions

OUTPUT = SECOND_RESULTS / "hierarchy"
LLM = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
EXTRA = "Refund processing time"
INTENTS = {
    "Arrival by promised date": ("Delivery", "Whether the order arrived by the promised deadline."),
    "Elapsed delivery time": ("Delivery", "Duration from placing an order to receiving the goods."),
    "Package condition": ("Delivery", "Physical state of the outer packaging when delivered."),
    "Refund approval": ("Refund", "The decision to accept or reject a refund request."),
    "Refund received": ("Refund", "Whether the money was returned or credited to the customer."),
    EXTRA: ("Refund", "Duration from approval or issuance to the money being returned."),
}
TOPIC = {name: definition[0] for name, definition in INTENTS.items()}
METHODS = ("flat", "routed_centroid", "routed_llm")
SYSTEM = ("You classify eCommerce survey questions by the measurement they ask about. "
          "Select the best matching intent. Reply with only its letter.")


def inputs(survey: Path = SURVEY, *, encoder=embed_questions):
    original = load_pool()
    path = SEEDS / "refund-time-seeds.csv"
    extra = load_questions(path).set_index("id")
    extra["group"] = pd.read_csv(path).set_index("id").group
    pool = pd.concat([original, extra])
    test = load_questions(survey).set_index("id")
    texts = pd.concat([pool.question, test.question])
    if not texts.index.is_unique or texts.str.strip().str.casefold().duplicated().any():
        raise ValueError("Seeds and queries need distinct IDs and wording.")
    if set(pool.group) != set(INTENTS) or not pool.groupby("group").size().eq(5).all():
        raise ValueError("Expected five seeds per intent.")
    vectors = pd.DataFrame(normalize(encoder(texts.tolist())), index=texts.index)
    return pool, test, vectors


def centroid_scores(seeds, vectors, queries, labels):
    centers = vectors.loc[seeds.index].groupby(labels, sort=False).mean()
    return pd.DataFrame(cosine_similarity(vectors.loc[queries], centers),
                        index=queries, columns=centers.index)


def prompt_for(question, seeds, options):
    blocks = []
    for letter, name in zip("ABC", options):
        examples = seeds.loc[seeds.group == name, "question"]
        blocks.append(f"{letter}. {name} — {INTENTS[name][1]}\n" +
                      "\n".join(f"- {text}" for text in examples))
    return "\n\n".join(blocks) + f"\n\nSurvey question: {question}\nAnswer with one letter."


class LetterClassifier:
    """Read next-token logits only for valid answer letters in the routed branch."""

    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.tokenizer = AutoTokenizer.from_pretrained(LLM, revision=REVISION)
        self.model = AutoModelForCausalLM.from_pretrained(
            LLM, revision=REVISION, dtype=torch.float32, use_safetensors=True
        ).eval()
        self.revision = REVISION
        self.letters = [self.tokenizer.encode(c, add_special_tokens=False) for c in "ABC"]
        if any(len(ids) != 1 for ids in self.letters):
            raise ValueError("Each answer must be a single token.")
        self.cache = {}

    def __call__(self, prompt, options):
        import torch

        if prompt not in self.cache:
            messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}]
            text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.tokenizer(text, add_special_tokens=False, return_tensors="pt")
            ids = [tokens[0] for tokens in self.letters[:len(options)]]
            with torch.inference_mode():
                logits = self.model(**inputs, use_cache=False, logits_to_keep=1).logits[0, -1, ids]
            self.cache[prompt] = torch.softmax(logits.float(), dim=0).tolist()
        return dict(zip(options, self.cache[prompt], strict=True))


def predict(seeds, test, vectors, classifier):
    topics = centroid_scores(seeds, vectors, test.index, seeds.group.map(TOPIC))
    intents = centroid_scores(seeds, vectors, test.index, seeds.group)
    predictions = []
    for qid, text in test.question.items():
        route = topics.loc[qid].idxmax()
        options = [name for name in intents if TOPIC[name] == route]
        prompt = prompt_for(text, seeds, options)
        llm = classifier(prompt, options)
        predictions.append(dict(
            id=qid, question=text, route=route, topics=topics.loc[qid].to_dict(),
            scores=intents.loc[qid].to_dict(), prompt=prompt, choices=llm,
            flat=intents.loc[qid].idxmax(), routed_centroid=intents.loc[qid, options].idxmax(),
            routed_llm=max(llm, key=llm.get),
        ))
    return predictions


def assess(rows, truth, count):
    """Separate routing failures, unsupported labels and within-topic mistakes."""
    frame = pd.DataFrame(rows).set_index("id")
    truth = truth.loc[frame.index]
    expected_topics = truth.map(TOPIC)
    available = truth.isin(rows[0]["scores"])
    pairs = list(combinations(frame.index, 2))
    reports = []
    for method in METHODS:
        predicted = frame[method]
        topics = predicted.map(TOPIC) if method == "flat" else frame.route
        same_topic = topics.eq(expected_topics)
        correct = predicted.eq(truth)
        eligible = same_topic & available
        reports.append({
            "intents": count, "method": method, "questions": len(rows),
            "topic_correct": int(same_topic.sum()), "topic_accuracy": same_topic.mean(),
            "intent_correct": int(correct.sum()), "accuracy": correct.mean(),
            "macro_f1": f1_score(truth, predicted, average="macro", zero_division=0),
            "missing_label": int((~available).sum()),
            "wrong_topic_available": int((~same_topic & available).sum()),
            "wrong_intent_in_topic": int((eligible & ~correct).sum()),
            "eligible": int(eligible.sum()),
            "conditional_accuracy": correct[eligible].mean() if eligible.any() else None,
            **score_pairs(pairs, truth, predicted),
        })
    return reports


def build_report(output: Path) -> None:
    """Rebuild the local replay from the recorded model outputs without inference."""
    payload = (output / "traces.json").read_text(encoding="utf-8")
    template = (TEMPLATES / "hierarchy_template.html").read_text(encoding="utf-8")
    report = template.replace("{{DATA}}", payload.replace("<", r"\u003c"))
    (output / "index.html").write_text(report, encoding="utf-8")


def run(output: Path):
    pool, test, vectors = inputs()
    classifier = LetterClassifier()
    runs = {}
    for count in (5, 6):
        seeds = pool[pool.group != EXTRA] if count == 5 else pool
        runs[count] = predict(seeds, test, vectors, classifier)
        print(f"Completed {count} intents, {len(classifier.cache)} unique LLM prompts", flush=True)

    truth = pd.read_csv(SURVEY.with_name("author-key.csv")).set_index("id").reference_group
    if (not truth.index.is_unique or set(truth.index) != set(test.index)
            or not truth.isin(INTENTS).all()):
        raise ValueError("Expected one valid reference label per survey ID.")
    metrics, assignments = [], []
    for count, rows in runs.items():
        metrics.extend(assess(rows, truth, count))
        for row in rows:
            label = truth[row["id"]]
            row.update(reference=label, expected_topic=TOPIC[label])
            assignments.append({"intents": count, **{
                key: row[key] for key in ("id", "question", "reference", "expected_topic",
                                          "route", *METHODS)
            }})
    output.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame(metrics)
    summary.to_csv(output / "metrics.csv", index=False)
    pd.DataFrame(assignments).to_csv(output / "assignments.csv", index=False)
    payload = dict(runs=runs, model=LLM, revision=classifier.revision, system=SYSTEM,
                   topics=TOPIC, metrics=summary.to_dict("records"),
                   seeds=pool.reset_index()[["id", "question", "group"]].to_dict("records"))
    (output / "traces.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    build_report(output)
    print(summary.round(3).to_string(index=False))


if __name__ == "__main__":
    run(OUTPUT)
