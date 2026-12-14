# Do keywords help with routing?

[Open the offline comparison](../examples/second-survey/hybrid-routing/index.html) after cloning the repository. The default uses 80% MiniLM cosine similarity and 20% TF-IDF cosine similarity. Select **0%** to recover the embedding baselines, or change the question to inspect the selected examples.

## What stays fixed

We reuse the [six-intent experiment](HIERARCHY.md) with 30 labeled seeds and 18 second-survey questions. Delivery covers the promised date, elapsed delivery time and package condition. Refund covers approval, receipt and processing time. Each intent has five seeds. The same TF-IDF vocabulary and IDF weights, fit on seed wording alone with English stop words removed, apply at both levels. A query with no retained terms has zero lexical similarity.

For each topic or intent, average the normalized MiniLM vectors and TF-IDF vectors separately. Calculate the query's cosine with each mean vector and blend those two scores. A topic uses 15 examples and an intent uses five.

- **Flat hybrid centroid** compares the six intent scores directly.
- **Routed hybrid centroid** picks the highest-scoring hybrid topic first. Only its three intent centroids can win.
- **Hybrid top-2 search** blends scores per seed, then averages the two strongest matches per intent. The routed variant filters by the same hybrid topic before choosing the winning intent.
- **Hybrid routing only** uses the hybrid topic decision and the original MiniLM intent centroids. This isolates the effect of adding keywords at the first step.

Ties follow seed and group input order. We calculate all intent scores for the replay, then restrict which can win in routed runs. The reference key is loaded after prediction. The experiment runs locally with MiniLM and TF-IDF alone.

## What changed

Correct intent names out of 18. The 20% column is the existing default. Other columns show sensitivity to keyword weight.

| Method | 0% | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat centroid | 17 | 17 | 16 | 17 | 16 |
| Routed centroid | 17 | 18 | 18 | 18 | 17 |
| Flat top-2 | 17 | 17 | 17 | 15 | 15 |
| Routed top-2 | 16 | 17 | 17 | 16 | 16 |
| Hybrid route then MiniLM centroid | 17 | 18 | 18 | 18 | 18 |

**S11 shows what routing changes.** The question asks how many business days passed before money was available. MiniLM scores Delivery 0.490 and Refund 0.473. TF-IDF retains “days” and “money” and scores the same topics 0.113 and 0.307. The 80/20 blend puts Refund ahead, 0.440 to 0.414. Flat hybrid centroid still prefers elapsed delivery time (0.552) to refund processing time (0.547). Filtering to the Refund branch removes that competitor.

**S02 shows how keywords can hurt.** Flat centroid switches from the right refund duration to elapsed delivery time at 20%. The routed methods keep it in Refund. **S14** has no terms in the seed vocabulary after filtering. Both top-two methods still favor approval over receipt at 20%. The centroid methods get it right.

All 18 correct means all 153 pair decisions also agree with the reference, including 18 positive pairs. The perfect run improves on the original routed centroid by one question. We used a previously examined survey and synthetic examples. Test on new, independently labeled questions before selecting a deployment weight.

## Reproduce

After [setup](../README.md#set-up-and-run), run these commands from the repository root.

```sh
python -m experiments.evaluate_hybrid_routing
python -m unittest tests.test_hybrid_routing
```

[Metrics for 25 runs](../examples/second-survey/hybrid-routing/metrics.csv) · [Predictions by question](../examples/second-survey/hybrid-routing/assignments.csv) · [Score breakdown and seed IDs](../examples/second-survey/hybrid-routing/scores.csv) · [Evaluation code](../experiments/evaluate_hybrid_routing.py)
