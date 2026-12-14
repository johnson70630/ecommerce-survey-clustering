# What changed when we switched embeddings?

**Hybrid centroid went from 97 to 113 correct answers out of 120.** The classifier kept five examples per intent and 10% keyword weight. With OpenAI embeddings it fixed 17 errors and introduced one. **K-means** had the largest gain among the four clustering methods selected on survey two. Its pair F1 rose from 0.583 to 0.879.

[Compare all 59 runs](../examples/fourth-survey/comparison.csv) · [See changed labels and wording](../examples/fourth-survey/changes.csv) · [MiniLM predictions](../examples/fourth-survey/minilm/predictions.csv) · [OpenAI predictions](../examples/fourth-survey/openai/predictions.csv)

We ran both encoders on the same [120 frozen survey questions](../data/fourth-survey/README.md). These are synthetic questions with AI-authored reference labels. Independent human review is pending. The [survey two selection rule](ALL-RESULTS.md#selection-rule) determined which configuration represents each method below. We kept every seed, cutoff, keyword weight, random state, TinyBERT reranker and routed Qwen prompt rule fixed. The Streamlit app still defaults to MiniLM.

## Discovering groups

Cluster numbers have no shared meaning across runs. For each of the 7,140 possible pairs, did both questions end up together? The reference key puts 1,140 pairs together. Precision is the share of proposed pairs that belong together. Recall is the share of reference pairs recovered. Pair F1 balances both.

| Method | Groups, MiniLM → OpenAI | MiniLM pair F1 | OpenAI pair F1 | OpenAI precision | OpenAI recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Complete linkage, k=6 | 6 → 6 | 0.507 | 0.755 | 75.4% | 75.5% |
| Average linkage, k=6 | 6 → 6 | 0.521 | 0.570 | 42.2% | 87.8% |
| K-means, k=6 | 6 → 6 | 0.583 | **0.879** | 87.8% | 88.0% |
| Hybrid clustering, 20% keywords, cutoff 0.61 | 35 → 34 | 0.217 | 0.262 | 78.2% | 15.7% |
| App control, complete linkage, cutoff 0.30 | 90 → 108 | 0.036 | 0.017 | 83.3% | 0.9% |

K-means with OpenAI grouped 1,003 correct pairs, merged 139 pairs incorrectly and missed 137. It knew the target group count. At the app’s fixed cutoff, OpenAI put 96 questions in groups of one and recovered just 10 correct pairs. The threshold needs calibration on separate development data for each encoder. We left it unchanged to measure the effect of swapping encoders.

## Assigning intent names

Each accuracy is out of 120 questions. Δ is the change in percentage points, calculated before rounding. Five-intent runs cannot predict *Refund processing time*, limiting them to 100 correct. The Qwen row uses the same five-intent setup as the README. The full results also include six-intent Qwen (62 → 64 correct).

| Method | Intents | MiniLM | OpenAI | Δ pp | Pair F1, MiniLM → OpenAI |
| --- | ---: | ---: | ---: | ---: | ---: |
| Hybrid centroid | 6 | 97 (80.8%) | 113 (94.2%) | +13.3 | 0.663 → 0.895 |
| Flat centroid | 6 | 101 (84.2%) | 112 (93.3%) | +9.2 | 0.711 → 0.874 |
| Routed centroid | 6 | 100 (83.3%) | 112 (93.3%) | +10.0 | 0.696 → 0.874 |
| Top two | 6 | 104 (86.7%) | 112 (93.3%) | +6.7 | 0.751 → 0.870 |
| Routed top two | 6 | 103 (85.8%) | 112 (93.3%) | +7.5 | 0.740 → 0.870 |
| Hybrid routing only | 6 | 100 (83.3%) | 111 (92.5%) | +9.2 | 0.696 → 0.858 |
| Routed hybrid centroid | 6 | 98 (81.7%) | 110 (91.7%) | +10.0 | 0.680 → 0.850 |
| Routed hybrid top two | 6 | 100 (83.3%) | 109 (90.8%) | +7.5 | 0.704 → 0.829 |
| Hybrid top two | 6 | 103 (85.8%) | 108 (90.0%) | +4.2 | 0.751 → 0.812 |
| Nearest seed | 5 | 79 (65.8%) | 89 (74.2%) | +8.3 | 0.524 → 0.651 |
| Per-intent reranking | 5 | 79 (65.8%) | 78 (65.0%) | -0.8 | 0.529 → 0.522 |
| Hybrid retrieval | 5 | 74 (61.7%) | 77 (64.2%) | +2.5 | 0.481 → 0.531 |
| Routed Qwen | 5 | 72 (60.0%) | 74 (61.7%) | +1.7 | 0.562 → 0.600 |
| Global reranking | 5 | 69 (57.5%) | 71 (59.2%) | +1.7 | 0.459 → 0.473 |

The highest accuracy over **all 59 configurations** was 113/120 (94.2%). Four runs tied at 10% keyword weight, namely flat and routed versions of both centroid and top two. The table uses the earlier settings even when another variant did better on this survey. The flat hybrid centroid scored 0.941 macro F1 and 0.895 pair F1. The flat semantic centroid got 112/120, just one question behind.

Across the 49 classification configurations, 45 improved in accuracy, three tied and one declined. These runs share examples and include repeated controls. They do not constitute 49 independent trials. The keyword-only control produced identical groups with both encoders.

## Two questions that changed

The hybrid centroid score is 0.9 × embedding cosine similarity + 0.1 × TF-IDF cosine similarity. To reproduce these numbers, use the semantic and keyword columns from the [MiniLM](../examples/fourth-survey/minilm/routing-scores.csv) and [OpenAI](../examples/fourth-survey/openai/routing-scores.csv) files. Their precomputed hybrid column uses 20% keywords for the routing experiment.

**W047** asks “For your on-time delivery, was the shipping carton in one piece when you received it?” The question measures package condition.

| Intent | Keyword score | MiniLM cosine | MiniLM blend | OpenAI cosine | OpenAI blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Arrival by promised date | 0.252 | 0.638 | **0.599** | 0.641 | 0.602 |
| Package condition | 0.368 | 0.603 | 0.580 | 0.802 | **0.758** |

**W077** asks “Is the voucher balance you used for this purchase available to spend again after the refund?” This was the one new hybrid centroid error. OpenAI’s semantic score alone favored *Refund received*. The keyword score favored *Refund approval* enough to reverse the decision.

| Intent | Keyword score | MiniLM cosine | MiniLM blend | OpenAI cosine | OpenAI blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| Refund received | 0.251 | 0.650 | **0.610** | 0.524 | 0.497 |
| Refund approval | 0.537 | 0.614 | 0.606 | 0.500 | **0.504** |

Six of the seven OpenAI hybrid centroid misses were refund receipt questions classified as approval. The other was W034, which mentioned carton damage while asking whether delivery was on schedule. Filter the [changes file](../examples/fourth-survey/changes.csv) to `kw10%_flat_centroid` for the individual switches. The [review file](../examples/fourth-survey/openai/review.csv) also includes unchanged predictions.

## Reproduce the comparison

Use the [project environment](../README.md#set-up-and-run). The saved comparison can be rebuilt offline without a key.

```sh
python -m experiments.reports.embedding_comparison
python -m experiments.reports.comparison
python -m unittest discover
```

To repeat inference, set `OPENAI_API_KEY` in the environment or the Git-ignored repository `.env`. The second command below sends just the 30 seed texts and 120 question texts to OpenAI on a cache miss. No answer scales, labels or IDs are sent. Model weights for TinyBERT and Qwen run locally. Keep the key and vector cache out of Git.

```sh
python -m experiments.evaluate_fourth_survey
python -m experiments.evaluate_openai
python -m experiments.reports.embedding_comparison
python -m experiments.reports.comparison
```

The original [MiniLM baseline](FOURTH-SURVEY.md) was published at `dc1f582`. Replaying the shared code reproduced all 7,080 MiniLM predictions. We compared MiniLM’s 384 dimensions with [text-embedding-3-large](https://developers.openai.com/api/docs/guides/embeddings/) at its default 3,072 dimensions. This tests a change of model, so the gain cannot be attributed to vector length alone.

One embedding request used 2,177 tokens in 2.666 seconds. At [the published rate](https://developers.openai.com/api/docs/models/text-embedding-3-large) of $0.13 per million tokens, that is about $0.00028 before credits. The prediction stage took 58.2 seconds with MiniLM and 59.2 seconds with cached OpenAI embeddings, excluding the initial API request. These single-run times include shared work and local classifiers. They are unsuitable for estimating per-query API latency.
