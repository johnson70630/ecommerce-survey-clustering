# Did the perfect scores repeat?

Both previous winners matched **32 of 36 intent labels (88.9%)**. No classifier scored higher. The two routers picked the correct broad topic, Delivery or Refund, for all 36 questions. A flat hybrid centroid made exactly the same predictions, so choosing a topic first added no correct answers on this survey.

[Open the comparison locally](../examples/third-survey/index.html) · [All metrics](../examples/third-survey/metrics.csv) · [Every prediction](../examples/third-survey/assignments.csv) · [Scores at 20% keyword weight](../examples/third-survey/routing-scores.csv)

## Test design

The [blank review sheet](../data/third-survey/blind-review.csv) contains 36 synthetic questions with unique wording and answer scales. Each of the six intents has six questions. The same author wrote the questions and the [reference key](../data/third-survey/author-key.csv). To review independently, fill out a copy of the blank sheet before opening the key or inspecting the mistakes.

The [test plan and file hashes](../data/third-survey/frozen.json) were committed before running the models. The evaluator produces every prediction before loading the key. It reuses survey two's examples, prompts, thresholds and weights. The two primary methods use five examples per intent and combine 80% MiniLM with 20% TF-IDF to choose a topic. One also uses that blend for intent selection. The other uses MiniLM alone for that step.

## Selected results

| Method | Intents | Survey 2 exact | Survey 3 exact | Survey 3 macro F1 | Survey 3 pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid topic → hybrid centroid | 6 | 18/18 (100%) | 32/36 (88.9%) | .890 | .761 |
| Hybrid topic → MiniLM centroid | 6 | 18/18 (100%) | 32/36 (88.9%) | .890 | .761 |
| Flat hybrid centroid | 6 | 16/18 (88.9%) | 32/36 (88.9%) | .890 | .761 |
| Flat or routed MiniLM centroid | 6 | 17/18 (94.4%) | 31/36 (86.1%) | .860 | .714 |
| Flat or routed hybrid top-2 | 6 | 17/18 (94.4%) | 31/36 (86.1%) | .864 | .707 |
| MiniLM topic → Qwen | 6 | 11/18 (61.1%) | 24/36 (66.7%) | .612 | .545 |
| TinyBERT per intent, five examples | 5 | 12/18 (66.7%) | 28/36 (77.8%) | .713 | .689 |
| Nearest seed, one example | 5 | 14/18 (77.8%) | 25/36 (69.4%) | .635 | .537 |
| Agglomerative, 10% keywords, cutoff 0.57 | — | — | — | — | .394 |
| Agglomerative, default cutoff 0.30 | — | — | — | — | .043 |

The report covers 56 configurations, including repeated controls across experiments. It uses the saved survey two metrics for comparison. Five-intent classifiers lack *Refund processing time*, which limits them to 30/36. Clustering returns numbered groups, so only pair metrics apply. When a run predicts zero pairs, the CSV records precision as zero and the report shows a dash.

For either primary method, 70 of 94 predicted pairs belonged together (74.5% precision). They recovered 70 of 90 reference pairs (77.8% recall). Pair F1 was 76.1%. A single misplaced question can break several pairs, which explains why pair F1 falls below exact accuracy.

## What changed?

**V28** asks “What was the delay between the store releasing the money and your bank making it available?” MiniLM slightly favored Delivery (0.552) over Refund (0.544). Adding 20% keyword similarity moved Refund ahead (0.489 vs 0.450). The routed centroid then selected *Refund processing time*. This was the only extra correct answer compared with routing using MiniLM alone.

The two primary methods shared four misses.

| ID | What the question measures | Predicted intent |
| --- | --- | --- |
| V17 | Elapsed delivery time. Same-day arrival measures duration from ordering. No promise is given. | Arrival by promised date |
| V18 | Refund approval. The question asks whether the team authorized payment. | Refund received |
| V24 | Package condition. The question asks about rips in the wrapping at delivery. | Arrival by promised date |
| V35 | Refund processing time. The question asks whether funds arrived within 48 hours of approval. | Refund approval |

**V35** asks “Was the refund in your account within 48 hours of the shop approving it?” The hybrid topic score favored Refund (0.793) over Delivery (0.441). Within Refund, the hybrid centroid ranked approval (0.7210) above receipt (0.6998) and processing time (0.6975). These scores measure similarity. The reference label follows the time interval between approval and receipt.

The small synthetic sample leaves uncertainty about real survey performance. An independent reviewer could check borderline labels such as V17. Future changes informed by these errors should be evaluated on a separate, unseen sample.

## Reproduce

Use the [project environment](../README.md#set-up-and-run). The first command downloads any uncached MiniLM, TinyBERT and Qwen weights and regenerates the comparison. The second rebuilds the HTML from the saved files alone. The tests check the saved results without running inference.

```sh
python -m experiments.evaluate_third_survey
python -m experiments.reports.third_survey_report
python -m unittest discover -v
```
