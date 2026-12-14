# Survey data

The four surveys use synthetic English eCommerce questions. Each row has an ID, the original wording and an answer scale. Model inputs use only the wording. Join outcomes and reference labels by ID.

| Survey | Questions | Review sheet | Reference data |
| --- | ---: | --- | --- |
| 1 · Demo and development | 12 | [Sample CSV](first-survey/questions.csv) | [Labeled pairs](first-survey/labeled_pairs.csv) · [Seed split](first-survey/seed-experiment.csv) |
| 2 · Method selection | 18 | [Blank labels](second-survey/blind-review.csv) | [Key](second-survey/author-key.csv) |
| 3 · First replay | 36 | [Blank labels](third-survey/blind-review.csv) | [Key](third-survey/author-key.csv) · [Freeze](third-survey/frozen.json) |
| 4 · Embedding comparison | 120 | [Blank labels](fourth-survey/blind-review.csv) | [Key](fourth-survey/author-key.csv) · [Freeze](fourth-survey/frozen.json) |

The six-intent classifiers take their 30 labeled examples from survey one, [additional examples](seeds/few-shot-extra.csv) and [refund timing examples](seeds/refund-time-seeds.csv). Keep the frozen questions out of seed selection and tuning. For independent review, copy the blank sheet and record judgments before opening the key.

[Survey four label definitions](fourth-survey/) · [Saved results](../examples/) · [Run the app](../README.md#set-up-and-run)
