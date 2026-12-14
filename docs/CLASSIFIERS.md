# Qwen vs GPT-5.4 mini with the same routes

With all six intents available, **GPT-5.4 mini matched 119 of 120 reference labels**. It corrected 55 of the 56 Qwen misses and retained all 64 correct decisions. The routed centroid matched 112. All three methods received the same Delivery or Refund decision for each question.

[Review every question](../examples/fourth-survey/classifiers/review.csv) · [Metrics](../examples/fourth-survey/classifiers/metrics.csv) · [Original prompts and routes](../examples/fourth-survey/openai/hierarchy.json) · [Usage](../examples/fourth-survey/classifiers/run.json)

## What changed

We reused the [OpenAI embedding run](EMBEDDINGS.md) on the [frozen questions](../data/fourth-survey/). For each of the five- and six-intent settings, we replayed the stored topic decision and the exact system and user messages, including the question, intent definitions, letter order and five examples per available intent. The API received no survey answer key, expected label, answer scale, Qwen prediction or Qwen scores. We saved predictions before joining the reference key by ID.

The original Qwen2.5-1.5B-Instruct implementation selected the highest next-token score among valid letters. GPT-5.4 mini returned a letter at temperature zero with reasoning effort set to none. Every response passed the letter check. The models use different tokenizers and output interfaces, so these results compare the two implementations. The centroid uses cosine similarity within the same route and requires no language model.

| Intents | Classifier | Correct | Accuracy | Macro F1 | Pair F1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 6 | Qwen | 64/120 | 53.3% | 0.455 | 0.539 |
| 6 | Routed centroid | 112/120 | 93.3% | 0.933 | 0.874 |
| 6 | GPT-5.4 mini | **119/120** | **99.2%** | **0.992** | **0.983** |
| 5 | Qwen | 74/120 | 61.7% | 0.520 | 0.600 |
| 5 | Routed centroid | 92/120 | 76.7% | 0.706 | 0.695 |
| 5 | GPT-5.4 mini | **99/120** | **82.5%** | **0.769** | **0.822** |

Accuracy measures exact intent matches. Macro F1 weights the six reference labels equally. Pair F1 scores the 7,140 pairs of questions. In the six-intent run, GPT grouped 1,121 correct pairs, missed 19 and incorrectly joined 20.

The five-intent run reproduces the configuration selected on survey two for the original embedding table. It cannot output *Refund processing time*. That leaves only 100 questions with a correct answer available. GPT got 99 of those 100 right. The six-intent router sent all 120 questions to the correct topic, so the remaining mistake happened during intent selection.

## Follow two decisions

**W105** asks “Did the refund clear within the three days the shop quoted when it approved your claim?” Both models received the Refund branch. The question asks about a time limit after approval.

```mermaid
flowchart TD
    Q["W105 · Did the refund clear within three days?"] --> R["Saved topic · Refund"]
    R --> A["A · Refund approval"]
    R --> B["B · Refund received"]
    R --> C["C · Refund processing time"]
    B --> M["Qwen"]
    C --> G["GPT-5.4 mini and the reference key"]
```

**W011** asks “Has the retailer committed to paying you back, even if the credit has yet to appear?” All three classifiers chose *Refund received*. The frozen key says *Refund approval* because the respondent is judging the retailer’s commitment. The wording explicitly allows the credit to arrive later.

The questions and key are synthetic and lack independent human validation. This is a comparison on a previously analyzed benchmark. A fresh, independently labeled survey would better measure generalization.

## Cost and reproduction

The two runs share 60 identical prompts, leaving 180 unique API responses for 240 decisions. The saved calls used 43,529 input and 726 output tokens. At the [published GPT-5.4 mini rates](https://developers.openai.com/api/docs/models/gpt-5.4-mini), that is about **$0.036** before credits, excluding a separate single-prompt setup check. Median request latency was 0.863 seconds and the 95th percentile was 1.384 seconds. No new embeddings were requested. The original Qwen run did not record comparable request timings.

From the [project environment](../README.md#set-up-and-run), rebuild the scores offline and run the checks.

```sh
python -m experiments.evaluate_classifiers
python -m unittest tests.test_classifiers -v
```

The [classifier script](../experiments/evaluate_classifiers.py) accepts `--live` to request missing prompt hashes using the existing project key. With the complete [response log](../examples/fourth-survey/classifiers/responses.jsonl), replay needs no calls. For an independent live replication, use a separate output folder so the original results survive. This command sends the 180 unique prompts to OpenAI and incurs API charges.

```sh
python -m experiments.evaluate_classifiers --live --output-dir replication
```
