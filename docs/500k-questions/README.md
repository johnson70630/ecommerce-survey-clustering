# A one-time plan for 500,000 English survey questions

**Start at 1%, validate at 10%, then process 100%.** First, decide what belongs together. “Was your refund approved?” and “Did the money reach your account?” share a topic, but they measure different events. If the goal is to compare answers across surveys, keep them separate.

## What the demo showed

We tested 120 synthetic English questions across six intents. These scores help us choose what to try. We haven’t measured performance on the 2,500 surveys.

| Task | Method | Demo result |
| --- | --- | --- |
| Discover groups | [K-means with six groups](../EMBEDDINGS.md) | Pair F1 rose from 0.583 with MiniLM to 0.879 with OpenAI embeddings |
| Assign known labels | [Hybrid centroid](../EMBEDDINGS.md) with OpenAI embeddings and 10% keyword weight | 113/120 correct (94.2%) |
| Choose a label within a topic | [GPT-5.4 mini](../CLASSIFIERS.md) with the same OpenAI topic routing as Qwen | 119/120 correct (99.2%) vs 64/120 for Qwen |

Pair F1 measures how well the method groups pairs of questions. Accuracy measures whether it picks the correct label. The demo supplied the group count to K-means and labeled examples to the classifiers.

## Rollout · 1% → 10% → 100%

Each percentage is the share of all 500,000 questions covered by that stage. The counts are cumulative.

| Stage | Questions | What to check |
| --- | ---: | --- |
| 1% · Pilot | 5,000 | Sample across surveys and question types. Inspect groups, test methods and identify uncertain matches. |
| 10% · Scale validation | 50,000 | Check whether quality holds across more surveys. Measure throughput, API costs and how many questions need review. |
| 100% · Full run | 500,000 | Once quality and review workload are acceptable, process the remaining questions in batches. Export one row per question with its suggested group, reviewed group and review status. |

**Evaluate independently.** Ask reviewers to label 500–1,000 questions from surveys held out of development. Keep those labels out of tuning. Measure pair precision and recall, check label accuracy where categories exist and audit a sample of confident matches.

**Reuse the pilot work.** Preserve survey IDs, question IDs, wording and answer scales. Embed each unique wording once using OpenAI’s `text-embedding-3-large` if approved, or MiniLM locally. Keep the original rows for context.

**Choose the method.** If categories are unknown, try MiniBatch K-means at several group counts and have reviewers name the groups. For known categories, start with hybrid centroid and test GPT on uncertain matches. Allow unmatched questions to stay unassigned.

## What does 10% for GPT mean?

The **10% validation stage** covers 50,000 questions. The **10% GPT scenario** is a budgeting assumption. It assumes we send one in ten questions to GPT because the first pass left their labels uncertain.

- During validation, 10% of 50,000 would mean **5,000 questions sent to GPT**.
- Across the full dataset, 10% of 500,000 would mean **50,000 questions sent to GPT**.

Use the pilot to measure how often the first pass is uncertain. The actual share could be higher or lower than 10%. The demo’s 10% keyword weight is a separate setting that controls how much keyword similarity contributes to each hybrid score.

## Estimated OpenAI API cost for one full pass

| Scenario | Standard | Batch |
| --- | ---: | ---: |
| Embed all 500,000 questions | $0.94 | $0.47 |
| Embed all and send 50,000 (10%) to GPT | $12.02 | $6.01 |
| Embed all and send 500,000 (100%) to GPT | $111.71 | $55.85 |

These estimates use the demo averages of 14.5 tokens per question for [embeddings](https://developers.openai.com/api/docs/models/text-embedding-3-large) and 271 input plus 4 output tokens per [GPT request](https://developers.openai.com/api/docs/models/gpt-5.4-mini). [Batch pricing](https://developers.openai.com/api/docs/guides/batch) halves the API cost. Measure actual prompt lengths during the pilot.

**Budget for review separately.** Reviewing just 1% of the questions at 30 seconds each takes about 42 hours. The table excludes staff time, computing, retries and group naming.

[Back to the demo](../../README.md) · [All 59 embedding comparisons](../../examples/fourth-survey/comparison.csv)
