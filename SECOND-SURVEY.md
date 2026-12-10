# Frozen-model test on a second survey

**Reviewing blind?** Complete a copy of the [review sheet](data/second-survey/blind-review.csv) before reading the results below. Give questions the same `reference_group` when they measure the same event or attribute. Opposite response directions can still belong together. The original names are *Arrival by promised date*, *Elapsed delivery time*, *Package condition*, *Refund approval*, and *Refund received*. Give a new measure its own name.

## Protocol

The test contains 18 newly authored demo questions, three for each of six intended measures. It includes refund processing time, which has no labeled seed. The questions and their [author reference](data/second-survey/author-key.csv) were committed before inference. No independent reviewer supplied these provisional labels. Both methods received only the question wording.

- **Nearest seed** used the five original examples Q01, Q04, Q05, Q08 and Q11 and the original MiniLM encoder. Each test question received its closest seed's label.
- **Clustering** used complete linkage and cosine distance with the cutoff fixed at 0.30. Only the 18 new questions were clustered together.
- Both methods were scored on the same 153 unordered pairs. The reference has 18 same-group pairs and 135 different-group pairs. We also counted false merges across the nine approval/receipt pairs.

## Results against the author reference

| Method | Correct merges | Incorrect merges | Missed matches | Precision | Recall | F1 | Adjusted Rand index | Approval/receipt pairs merged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest seed | 16 | 12 | 2 | 57.1% | 88.9% | 0.696 | 0.645 | 3 of 9 |
| Clustering at 0.30 | 1 | 0 | 17 | 100% | 5.6% | 0.105 | 0.094 | 0 of 9 |

Clustering made only one merge, so its 100% precision rests on a single pair. Nearest seed recovered more matches but confused approval with receipt in three pairs.

Pairwise scores also mask naming errors. All three refund-processing-time questions were assigned to *Elapsed delivery time*. Those three questions correctly stayed together, yet each received the wrong name. Seeded classification got 14 of 15 known-group names right and zero of three new-group names right. [Assignments](examples/second-survey/assignments.csv) · [Pair decisions](examples/second-survey/pairs.csv) · [Metrics CSV](examples/second-survey/metrics.csv)

## Reproduce or score a blind review

From the repo root, run the following in the demo environment.

```sh
python evaluate_second_survey.py --labels data/second-survey/author-key.csv --output-dir examples/second-survey
```

For independent scoring, pass the completed reviewer's CSV to `--labels` and a different directory to `--output-dir`. Every test ID needs one nonblank group. The dedicated refund error count uses the exact names `Refund approval` and `Refund received`. The pairwise scores and adjusted Rand index use group membership, so those metrics are independent of the names chosen.
