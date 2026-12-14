# Surveys two and three · all 56 configurations

[MiniLM across surveys](MINILM.md) · [CSV with pair precision and recall](../examples/comparison/metrics.csv) · [Inspect individual errors locally](../examples/third-survey/index.html)

This is the original replay. The [fixed-count clustering comparison](UNSUPERVISED.md) was added later and is included in the main README summary.

Each row uses the same configuration on [survey two](SECOND-SURVEY.md) and [survey three](THIRD-SURVEY.md). Accuracy counts correct intent names. Δ pp is the change in accuracy in percentage points. Macro F1 weights each of the six reference intents equally. Pair F1 compares which questions belong together.

The first seven runs cluster questions without assigning intent names. The app uses a 0.30 cutoff. Other clustering rows give keyword weight and cutoff calibrated on survey one. For classifiers, the setting identifies the study or keyword weight. Intents × seeds gives the number of labels and examples per label.

## Selection rule

The README ranks configurations for each method by S2 accuracy, then S2 pair F1. Clustering uses S2 pair F1 alone. For ties we prefer the keyword weight closest to the demo’s original 20%, then the lower weight, then fewer seeds, then the first recorded run. Scores on surveys three and four play no part in selection. The full table retains every run.

## All runs

Some studies repeat controls. With one seed per intent, centroid and top two both reduce to nearest seed. [Alternate seed sets](../examples/second-survey/few-shot/seed-choices.csv) are evaluated separately. The diagrams below show one decision per method.

| Method | Intents × seeds | Setting | S2 accuracy | S3 accuracy | Δ pp | Macro F1 · S2 → S3 | Pair F1 · S2 → S3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [Agglomerative clustering](../README.md#agglomerative-clustering) | — | App · 0.30 | — | — | — | — | 0.105 → 0.043 |
| [Hybrid clustering](#hybrid-clustering) | — | 0% · 0.53 | — | — | — | — | 0.429 → 0.321 |
| [Hybrid clustering](#hybrid-clustering) | — | 10% · 0.57 | — | — | — | — | 0.429 → 0.394 |
| [Hybrid clustering](#hybrid-clustering) | — | 20% · 0.61 | — | — | — | — | 0.429 → 0.369 |
| [Hybrid clustering](#hybrid-clustering) | — | 30% · 0.66 | — | — | — | — | 0.429 → 0.208 |
| [Hybrid clustering](#hybrid-clustering) | — | 50% · 0.76 | — | — | — | — | 0.375 → 0.207 |
| [Hybrid clustering](#hybrid-clustering) | — | 100% · 0.59 | — | — | — | — | 0.000 → 0.000 |
| [Nearest seed](#nearest-seed) | 5 × 1 | Original | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Hybrid retrieval](#hybrid-retrieval) | 5 × 1 | 20% · original | 12/18 (66.7%) | 24/36 (66.7%) | +0.0 | 0.610 → 0.613 | 0.522 → 0.512 |
| [Global reranking](#global-reranking) | 5 × 1 | 20% · top 3 | 8/18 (44.4%) | 21/36 (58.3%) | +13.9 | 0.425 → 0.536 | 0.222 → 0.425 |
| [Flat centroid](#flat-centroid) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Nearest seed](#nearest-seed) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Top two](#top-two) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Hybrid top two](#hybrid-top-two) | 5 × 1 | 20% · few-shot | 12/18 (66.7%) | 24/36 (66.7%) | +0.0 | 0.610 → 0.613 | 0.522 → 0.512 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 1 | 20% · few-shot | 6/18 (33.3%) | 21/36 (58.3%) | +25.0 | 0.319 → 0.534 | 0.172 → 0.423 |
| [Flat centroid](#flat-centroid) | 5 × 3 | Few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.660 | 0.696 → 0.563 |
| [Nearest seed](#nearest-seed) | 5 × 3 | Few-shot | 13/18 (72.2%) | 27/36 (75.0%) | +2.8 | 0.663 → 0.684 | 0.596 → 0.624 |
| [Top two](#top-two) | 5 × 3 | Few-shot | 13/18 (72.2%) | 26/36 (72.2%) | +0.0 | 0.663 → 0.660 | 0.596 → 0.563 |
| [Hybrid top two](#hybrid-top-two) | 5 × 3 | 20% · few-shot | 11/18 (61.1%) | 27/36 (75.0%) | +13.9 | 0.574 → 0.684 | 0.444 → 0.612 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 3 | 20% · few-shot | 11/18 (61.1%) | 25/36 (69.4%) | +8.3 | 0.554 → 0.640 | 0.391 → 0.554 |
| [Flat centroid](#flat-centroid) | 5 × 5 | Few-shot | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.778 → 0.686 | 0.800 → 0.612 |
| [Nearest seed](#nearest-seed) | 5 × 5 | Few-shot | 13/18 (72.2%) | 27/36 (75.0%) | +2.8 | 0.663 → 0.691 | 0.596 → 0.618 |
| [Top two](#top-two) | 5 × 5 | Few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.661 | 0.696 → 0.566 |
| [Hybrid top two](#hybrid-top-two) | 5 × 5 | 20% · few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.663 | 0.696 → 0.570 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 5 | 20% · few-shot | 12/18 (66.7%) | 28/36 (77.8%) | +11.1 | 0.600 → 0.713 | 0.500 → 0.689 |
| [Flat centroid](#flat-centroid) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed centroid](#routed-centroid) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Top two](#top-two) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed top two](#routed-top-two) | 6 × 5 | 0% keywords | 16/18 (88.9%) | 30/36 (83.3%) | -5.6 | 0.886 → 0.834 | 0.737 → 0.659 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 10% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 10% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 20% keywords | 16/18 (88.9%) | 32/36 (88.9%) | +0.0 | 0.875 → 0.890 | 0.800 → 0.761 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 20% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 20% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 20% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 20% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 30% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.705 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 30% keywords | **18/18 (100.0%)** | 31/36 (86.1%) | -13.9 | 1.000 → 0.864 | 1.000 → 0.705 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 30% keywords | 15/18 (83.3%) | 30/36 (83.3%) | +0.0 | 0.835 → 0.837 | 0.600 → 0.660 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 30% keywords | 16/18 (88.9%) | 30/36 (83.3%) | -5.6 | 0.886 → 0.837 | 0.737 → 0.660 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 30% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 50% keywords | 16/18 (88.9%) | 27/36 (75.0%) | -13.9 | 0.892 → 0.751 | 0.718 → 0.543 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 50% keywords | 17/18 (94.4%) | 27/36 (75.0%) | -19.4 | 0.943 → 0.751 | 0.865 → 0.543 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 50% keywords | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.835 → 0.746 | 0.600 → 0.539 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 50% keywords | 16/18 (88.9%) | 27/36 (75.0%) | -13.9 | 0.886 → 0.746 | 0.737 → 0.539 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 50% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Flat centroid](#flat-centroid) | 5 × 5 | Hierarchy study | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.778 → 0.686 | 0.800 → 0.612 |
| [Routed centroid](#routed-centroid) | 5 × 5 | Hierarchy study | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.762 → 0.686 | 0.714 → 0.612 |
| [Routed Qwen](#routed-qwen) | 5 × 5 | Hierarchy study | 12/18 (66.7%) | 28/36 (77.8%) | +11.1 | 0.558 → 0.717 | 0.582 → 0.685 |
| [Flat centroid](#flat-centroid) | 6 × 5 | Hierarchy study | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed centroid](#routed-centroid) | 6 × 5 | Hierarchy study | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed Qwen](#routed-qwen) | 6 × 5 | Hierarchy study | 11/18 (61.1%) | 24/36 (66.7%) | +5.6 | 0.511 → 0.612 | 0.483 → 0.545 |

## Worked decisions

### Hybrid clustering

![Blend the two similarities before clustering. At 20% keywords S02 and S17 merge. With keywords alone, their distance exceeds the cutoff.](../examples/comparison/hybrid-clustering.svg)

Blend the two similarities before clustering. At 20% keywords S02 and S17 merge. With keywords alone, their distance exceeds the cutoff. [All runs](#all-runs)

### Nearest seed

![Compare the question with each seed and copy the closest seed’s label. Q04 asks how many days delivery took.](../examples/comparison/nearest-seed.svg)

Compare the question with each seed and copy the closest seed’s label. Q04 asks how many days delivery took. [All runs](#all-runs)

### Hybrid retrieval

![Rank seeds by a weighted sum. On S07 the word “did” helps Q01 overtake Q04, changing a correct answer to a miss.](../examples/comparison/hybrid-retrieval.svg)

Rank seeds by a weighted sum. On S07 the word “did” helps Q01 overtake Q04, changing a correct answer to a miss. [All runs](#all-runs)

### Global reranking

![TinyBERT reads the question alongside each of the three best hybrid matches. On S03 it moves package condition above the correct deadline question.](../examples/comparison/global-reranking.svg)

TinyBERT reads the question alongside each of the three best hybrid matches. On S03 it moves package condition above the correct deadline question. [All runs](#all-runs)

### Per-intent reranking

![Keep two hybrid matches per intent and average their TinyBERT scores. Rescoring the same shortlist recovers S14.](../examples/comparison/per-intent-reranking.svg)

Keep two hybrid matches per intent and average their TinyBERT scores. Rescoring the same shortlist recovers S14. [All runs](#all-runs)

### Flat centroid

![Average the five normalized seed vectors in each intent, then compare S14 with each center. Refund received wins.](../examples/comparison/flat-centroid.svg)

Average the five normalized seed vectors in each intent, then compare S14 with each center. Refund received wins. [All runs](#all-runs)

### Hybrid centroid

![Build a semantic center and a keyword center for each intent. Comparing all six blended scores gives delivery time a narrow lead.](../examples/comparison/hybrid-centroid.svg)

Build a semantic center and a keyword center for each intent. Comparing all six blended scores gives delivery time a narrow lead. [All runs](#all-runs)

### Top two

![Average the two closest seed scores in each intent. On the same S14 question, refund approval wins by just 0.007.](../examples/comparison/top-two.svg)

Average the two closest seed scores in each intent. On the same S14 question, refund approval wins by just 0.007. [All runs](#all-runs)

### Hybrid top two

![Blend cosine and keyword scores for each seed before picking two per intent. S14 has no keyword overlap with these seeds.](../examples/comparison/hybrid-top-two.svg)

Blend cosine and keyword scores for each seed before picking two per intent. S14 has no keyword overlap with these seeds. [All runs](#all-runs)

### Routed centroid

![Pick the closest topic center first. On S11 the wrong topic excludes the correct intent before the second step.](../examples/comparison/routed-centroid.svg)

Pick the closest topic center first. On S11 the wrong topic excludes the correct intent before the second step. [All runs](#all-runs)

### Routed hybrid centroid

![Use the blend twice. V35 reaches Refund, then approval outscores processing time despite the 48-hour interval.](../examples/comparison/routed-hybrid-centroid.svg)

Use the blend twice. V35 reaches Refund, then approval outscores processing time despite the 48-hour interval. [All runs](#all-runs)

### Hybrid routing only

![Use keywords only at the topic stage. On V28 they change the route from Delivery to Refund, then MiniLM selects processing time.](../examples/comparison/hybrid-routing-only.svg)

Use keywords only at the topic stage. On V28 they change the route from Delivery to Refund, then MiniLM selects processing time. [All runs](#all-runs)

### Routed top two

![Within the selected topic, average the two best semantic matches per intent. S14 reaches Refund but still misses the specific event.](../examples/comparison/routed-top-two.svg)

Within the selected topic, average the two best semantic matches per intent. S14 reaches Refund but still misses the specific event. [All runs](#all-runs)

### Routed hybrid top two

![Choose the topic with the blended score. Inside Refund, the two strongest hybrid examples per intent put processing time first.](../examples/comparison/routed-hybrid-top-two.svg)

Choose the topic with the blended score. Inside Refund, the two strongest hybrid examples per intent put processing time first. [All runs](#all-runs)

### Routed Qwen

![Give Qwen the three definitions and examples in the chosen topic. It favors receipt even though S02 asks how long the wait was.](../examples/comparison/routed-qwen.svg)

Give Qwen the three definitions and examples in the chosen topic. It favors receipt even though S02 asks how long the wait was. [All runs](#all-runs)
