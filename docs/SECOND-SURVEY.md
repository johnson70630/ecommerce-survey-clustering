# Frozen-model test on a second survey

**Reviewing blind?** Complete a copy of the [review sheet](../data/second-survey/blind-review.csv) before reading the results below. Give questions the same `reference_group` when they measure the same event or attribute. Opposite response directions can still belong together. The original names are *Arrival by promised date*, *Elapsed delivery time*, *Package condition*, *Refund approval*, and *Refund received*. Give a new measure its own name.

## Protocol

The test contains 18 newly authored demo questions, three for each of six intended measures. It includes refund processing time, which has no labeled seed. The questions and their [author reference](../data/second-survey/author-key.csv) were committed before inference. No independent reviewer supplied these provisional labels. Both methods received only the question wording.

- **Nearest seed** used the five original examples Q01, Q04, Q05, Q08 and Q11 and the original MiniLM encoder. Each test question received its closest seed's label.
- **Clustering** used complete linkage and cosine distance with the cutoff fixed at 0.30. Only the 18 new questions were clustered together.
- Both methods were scored on the same 153 unordered pairs. The reference has 18 same-group pairs and 135 different-group pairs. We also counted false merges across the nine approval/receipt pairs.

Open the [interactive evaluation explorer](../examples/second-survey/evaluation-explorer.html) in a browser from the local checkout to inspect the counts and formulas.

## Results against the author reference

| Method | Correct merges | Incorrect merges | Missed matches | Precision | Recall | F1 | Adjusted Rand index | Approval/receipt pairs merged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest seed | 16 | 12 | 2 | 57.1% | 88.9% | 0.696 | 0.645 | 3 of 9 |
| Clustering at 0.30 | 1 | 0 | 17 | 100% | 5.6% | 0.105 | 0.094 | 0 of 9 |

Clustering made only one merge, so its 100% precision rests on a single pair. Nearest seed recovered more matches but confused approval with receipt in three pairs.

Pairwise scores also mask naming errors. All three refund-processing-time questions were assigned to *Elapsed delivery time*. Those three questions correctly stayed together, yet each received the wrong name. Seeded classification got 14 of 15 known-group names right and zero of three new-group names right. [Assignments](../examples/second-survey/assignments.csv) · [Pair decisions](../examples/second-survey/pairs.csv) · [Metrics CSV](../examples/second-survey/metrics.csv)

## Named groups, seed choice and review workload

The original seed set gave the right group name to 14 of 18 questions. Macro-F1 across all six reference groups was 0.721. Elapsed delivery time had 50% precision and 100% recall. The five available labels covered none of the three refund-processing-time questions.

Across all 54 ways to choose one original example per known group, the number of correct assignments ranged from 11 to 14 out of 18, with a median of 13. The original seed set tied for the highest result. All runs used the same second survey and author reference.

| Minimum seed cosine similarity | Automatically assigned | Correct among assigned | Sent to review | Errors sent to review |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 18 | 14 | 0 | 0 |
| 0.50 | 13 | 10 | 5 | 1 |
| 0.60 | 5 | 4 | 13 | 3 |
| 0.70 | 0 | 0 | 18 | 4 |

The similarity cutoffs illustrate potential review workloads. Actual reviewer time and agreement require observations from people.

## Reproduce or score a blind review

From the repo root, run the following in the demo environment.

```sh
python -m experiments.evaluate_second_survey --labels data/second-survey/author-key.csv --output-dir examples/second-survey
python -m experiments.evaluate_seed_choices examples/second-survey/assignments.csv
```

For independent scoring, pass the completed reviewer's CSV to `--labels` and a different directory to `--output-dir`. Every test ID needs one nonblank group. The dedicated refund error count uses the exact names `Refund approval` and `Refund received`. The pairwise scores and adjusted Rand index use group membership, so those metrics are independent of the names chosen.
