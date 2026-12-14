# A one-time plan for 500,000 English survey questions

**Start with a pilot across several surveys.** The first decision is what belongs together. “Was your refund approved?” and “Did the money reach your account?” share a topic, but they measure different events. If the goal is to compare answers across surveys, keep them separate.

## What the demo showed

We tested 120 synthetic English questions across six intents. These scores help us choose what to try. We haven’t measured performance on the 2,500 surveys.

| Task | Method | Demo result |
| --- | --- | --- |
| Discover groups | [K-means with six groups](../EMBEDDINGS.md) | Pair F1 rose from 0.583 with MiniLM to 0.879 with OpenAI embeddings |
| Assign known labels | [Hybrid centroid](../EMBEDDINGS.md) with OpenAI embeddings and 10% keyword weight | 113/120 correct (94.2%) |
| Choose a label within a topic | [GPT-5.4 mini](../CLASSIFIERS.md) with the same OpenAI topic routing as Qwen | 119/120 correct (99.2%) vs 64/120 for Qwen |

Pair F1 measures how well the method groups pairs of questions. Accuracy measures whether it picks the correct label. The demo supplied the group count to K-means and labeled examples to the classifiers.

## How we’d run it

1. **Sample about 5,000 questions.** Preserve survey IDs, question IDs, wording and available answer scales. Have reviewers label a smaller sample from separate surveys for evaluation. Keep those labels out of tuning.
2. **Embed each unique wording once.** Use OpenAI’s `text-embedding-3-large` if external processing is approved, or run MiniLM locally. Keep the original rows so identical wording can still be reviewed in context.
3. **Choose the method based on available labels.** If categories are unknown, try MiniBatch K-means at several group counts and have reviewers inspect and name the groups. If categories already exist, start with hybrid centroid using approved examples. Test GPT on uncertain matches and allow unmatched questions to remain unassigned.
4. **Check quality before scaling.** Measure pair precision and recall, label accuracy where applicable, and how many questions need review. Audit a sample of confident matches too. Once the pilot meets the agreed quality target, run in batches and export one row per question with its suggested group, reviewed group and review status.

## Estimated OpenAI API cost for one pass

| Scenario | Standard | Batch |
| --- | ---: | ---: |
| Embed all 500,000 questions | $0.94 | $0.47 |
| Embed all and classify 10% with GPT | $12.02 | $6.01 |
| Embed all and classify 100% with GPT | $111.71 | $55.85 |

These estimates use the demo averages of 14.5 tokens per question for [embeddings](https://developers.openai.com/api/docs/models/text-embedding-3-large) and 271 input plus 4 output tokens per [GPT request](https://developers.openai.com/api/docs/models/gpt-5.4-mini). [Batch pricing](https://developers.openai.com/api/docs/guides/batch) halves the API cost. The 10% scenario is illustrative. Measure actual prompt lengths and review volume during the pilot.

**Budget for review separately.** Reviewing just 1% of the questions at 30 seconds each takes about 42 hours. The table excludes staff time, computing, retries and group naming.

[Back to the demo](../../README.md) · [All 59 embedding comparisons](../../examples/fourth-survey/comparison.csv)
