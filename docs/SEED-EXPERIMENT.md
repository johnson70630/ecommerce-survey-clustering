# Using five labeled questions to suggest groups

One labeled example per known measure was enough to recover all seven remaining assignments on this split. The current complete-linkage baseline linked four of those seven questions to their expected seeds.

Open the [step-by-step explorer](../examples/first-survey/seed-explorer.html) in a browser from a local checkout. It shows each question’s five cosine similarities, its suggested group, and the baseline result.

## Experiment

We selected Q01 for arrival by the promised date, Q04 for elapsed delivery time, Q05 for package condition, Q08 for refund approval, and Q11 for refund receipt. Q11 explicitly mentions both the refund and the account. The assignment function only sees those five labels. The other seven labels from Milestone 1 are available for scoring. [Seed and evaluation split](../data/first-survey/seed-experiment.csv)

Both methods use the same MiniLM vectors from the original question wording. The seeded method assigns each remaining question to the seed with the highest cosine similarity. It always suggests a known group. The baseline runs the existing clustering function on all 12 questions at the established 0.30 distance threshold and can leave questions in single-question groups.

## Measured results

For each remaining question, we checked its relationship to each of the five seeds. Of the 35 pairs, seven should share a group. Precision measures how many suggested links are correct. Recall measures how many expected links were recovered.

| Method | Correct links | Incorrect links | Missed links | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Nearest labeled seed | 7 | 0 | 0 | 100% | 100% | 1.000 |
| Complete linkage at 0.30 | 4 | 0 | 3 | 100% | 57.1% | 0.727 |

For Q02, “Was your delivery late?”, the closest seed was Q01, “Did your order arrive on time?”, at cosine similarity 0.7222. The seeded method assigned both to the deadline group even though their Yes answers point in opposite directions. The baseline left Q02 alone. Q07 (box damage severity) and Q10 (money reaching the account) were the other two singletons recovered by the seeded method. [All seven assignments and their closest examples](../examples/first-survey/seed-assignments.csv)

We also checked the 21 pairs formed solely from the seven evaluation questions. Three pairs should share a group. The seeded method recovered all three with zero false positives. The baseline predicted no positive pairs, giving zero recall and undefined precision, recorded as zero in the CSV. The 19 within-topic pairs in Milestone 3 used a different denominator. [Metrics for both comparisons](../examples/first-survey/seed-comparison.csv)

This experiment assumes all five groups are already known. Q04 is the only elapsed-time example, so that group has no held-out positive example. The questions all come from the original demo, and its labels previously informed the choice of baseline threshold. The results describe this split. They do not establish performance for new surveys or unseen groups.

## Reproduce

From the repository root in the pipeline's Python environment, run the following command to regenerate the two result CSVs.

```sh
python -m experiments.compare_seeds --output-dir examples/first-survey
```
