# How many examples does a group need?

[Compare all five methods](../examples/second-survey/few-shot/compare.html) on the same question. Choose S14 with five examples to see why the centroid and the top two similarities produce different labels. Select a method, then a group to inspect the highlighted evidence and calculation. The survey total counts correct names across all 18 questions.

[Compare example counts locally](../examples/second-survey/few-shot/centroid.html). Choose a method and a question, then expand **Show contributing seeds**. The three columns use 1, 3 and 5 examples per group. The bars show scores within the selected method.

## Follow S09

“Did the seller turn down your claim for your money back?” asks about a decision. The customer can answer it before any money moves.

| Examples per group | Refund approval cosine | Refund received cosine | Centroid prediction |
| ---: | ---: | ---: | --- |
| 1 | 0.6172 | 0.6184 | Refund received |
| 3 | 0.6579 | 0.6173 | Refund approval |
| 5 | 0.7148 | 0.6331 | Refund approval |

With one seed, we compare S09 with “Was your refund approved?” and “Has the refund appeared in your account?” With three, the approval group also includes “Did the retailer approve your refund request?” and “Was your application for a refund denied?” Each example contributes one normalized 384-dimensional MiniLM vector. Average the vectors within each group and compare S09 with each mean using cosine similarity. The label of the highest score wins. Only question wording enters the models.

S03 shows the opposite effect. The centroid gets it right with one example, wrong with three and right again with five. Check the five group scores in each column.

## What we ran

The pool combines [12 questions from survey one](../data/first-survey/questions.csv), their [existing labels](../data/first-survey/seed-experiment.csv) and [13 synthetic examples](../data/seeds/few-shot-extra.csv) written for this experiment. This reuses the first survey’s seven former holdouts as labeled examples for survey two. The original split and earlier results stay unchanged. Each fixed set starts with the original seed, then other first-survey examples in CSV order, then synthetic examples in CSV order. Every run scores the same 18 second-survey questions against the author's six reference labels.

| Method | 1 example | 3 examples | 5 examples | Pair F1 at 5 |
| --- | ---: | ---: | ---: | ---: |
| [Nearest seed](../examples/second-survey/few-shot/nearest.html) | 14/18 | 13/18 | 13/18 | 0.596 |
| [Centroid](../examples/second-survey/few-shot/centroid.html) | 14/18 | 14/18 | 15/18 | 0.800 |
| [Average of top two cosines](../examples/second-survey/few-shot/top_two.html) | 14/18 | 13/18 | 14/18 | 0.696 |
| [Average of top two hybrid scores](../examples/second-survey/few-shot/hybrid.html) | 12/18 | 11/18 | 14/18 | 0.696 |
| [TinyBERT on hybrid selections](../examples/second-survey/few-shot/reranked.html) | 6/18 | 11/18 | 12/18 | 0.500 |

For every seed selection, fit TF-IDF on the selected seeds alone and blend 80% embedding cosine with 20% keyword cosine. Keep up to two examples **per group**. TinyBERT averages its own scores on those same examples. With one seed per group this gives TinyBERT five candidates. The [earlier experiment](HYBRID.md) kept three candidates overall and got 8/18. The script caches all 450 pair scores to reuse across selections. Ties follow input order.

Across 25 alternate seed sets at each smaller size, the centroid averaged 12.12 correct with one example (range 9–15) and 14.48 with three (range 13–15). These draws vary the seeds while reusing the same questions. With five examples the entire pool is selected. We had already studied this small survey before writing synthetic examples. Validate on a fresh survey before generalizing.

## Read the metrics

- **Accuracy** counts exact labels. **Known accuracy** covers only the 15 questions with a represented category. **Macro F1** averages the six category F1 scores equally.
- **Pair precision, recall and F1** use all 153 question pairs. Five-example centroids recovered all 18 expected pairs and joined nine extra pairs. The three refund-processing questions went into elapsed delivery time with three delivery questions, producing 3 × 3 incorrect links.
- **Review coverage** uses an illustrative rule. Auto-accept if the top two group scores differ by at least 0.05. Scores have different scales across methods. This gap needs calibration. The five-example centroid would accept 17/18, including all three mistakes, and flag only S14, a correct prediction. Review flags leave predictions intact.

## Reproduce

Use the environment in the [README](../README.md). The first run downloads MiniLM and TinyBERT.

```sh
python -m experiments.evaluate_few_shot
python -m unittest tests.test_few_shot
```

Inspect the [fixed metrics](../examples/second-survey/few-shot/metrics.csv), [individual predictions](../examples/second-survey/few-shot/assignments.csv), [group scores and contributing IDs](../examples/second-survey/few-shot/scores.csv) and [alternate seed selections](../examples/second-survey/few-shot/seed-choices.csv). The evaluation regenerates the CSV files and the comparison and five individual method pages.
