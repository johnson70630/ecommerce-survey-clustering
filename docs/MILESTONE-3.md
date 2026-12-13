# Milestone 3 — Choosing a starting threshold

The demo starts at **0.30**. On the 19 labeled pairs, it made zero incorrect merges and missed six matches. The Milestone 2 baseline of 0.40 also got 13 pairs right, with two incorrect merges and four missed matches.

## Expected decisions

[Pair labels](../data/first-survey/labeled_pairs.csv) encode the Milestone 1 judgments for every pair within delivery timing, package condition, and refunds. Ten pairs should group together and nine should stay separate. The labels serve as a reference when scoring suggestions. Cross-topic pairs are outside this evaluation.

## Actual run

From the repository root, run the evaluator in the pipeline's Python environment.

```sh
python -m experiments.evaluate_thresholds data/first-survey/questions.csv data/first-survey/labeled_pairs.csv --report metrics > examples/first-survey/threshold-metrics.csv
```

The evaluator encodes all 12 questions once. At each threshold it clusters the full set, then checks whether the two IDs in each labeled pair received the same group. The default `--report pairs` shows the expected decision, actual decision and outcome for each pair. [Recorded pair decisions](../examples/first-survey/threshold-evaluation.csv)

Each row in the metrics CSV counts true positives (TP, correctly grouped), false positives (FP, incorrect merges), false negatives (FN, missed matches), and true negatives (TN, correctly separate). Precision is TP / (TP + FP), recall is TP / (TP + FN), and F1 is 2TP / (2TP + FP + FN). The evaluator reports zero for a metric with a zero denominator. [Metrics for all 51 thresholds](../examples/first-survey/threshold-metrics.csv)

| Tested thresholds (step 0.01) | Incorrect merges | Missed matches | Correct out of 19 | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30–0.35 | 0 | 6 | 13 | 1.000 | 0.400 | 0.571 |
| 0.36–0.38 | 2 | 6 | 11 | 0.667 | 0.400 | 0.500 |
| 0.39–0.40 | 2 | 4 | 13 | 0.750 | 0.600 | 0.667 |
| 0.41–0.50 | 6 | 4 | 9 | 0.500 | 0.600 | 0.545 |
| 0.51–0.52 | 7 | 2 | 10 | 0.533 | 0.800 | 0.640 |
| 0.53–0.80 | 9 | 0 | 10 | 0.526 | 1.000 | 0.690 |

Maximizing F1 on these labels would select any tested threshold from 0.53 through 0.80. Each one groups all 19 labeled pairs, including all nine pairs that should stay separate.

We chose the fewest total errors, breaking ties by fewer incorrect merges and then the lowest tested threshold. At 0.30 the six missed pairs were Q01/Q02, Q02/Q03, Q05/Q07, Q06/Q07, Q10/Q11 and Q10/Q12. Moving to 0.40 recovered the two Q07 packaging matches, but grouped the day-count question Q04 with both deadline questions Q01 and Q03. At 0.51 the model finally grouped the opposite-worded Q01 and Q02, by which point Q04 was in their group too.

These results explain the initial setting for this 12-question sample. Performance on new survey questions still needs independent evaluation.
