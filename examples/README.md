# Saved results and interactive examples

CSV files can be viewed directly on GitHub. To use an interactive example, open its HTML file in a local checkout. Keep the surrounding files together so links between examples work.

## Survey four

[MiniLM vs OpenAI report](../docs/EMBEDDINGS.md) · [59 paired configurations](fourth-survey/comparison.csv) · [Changed classifications](fourth-survey/changes.csv)

| Model | All scores | All predictions | Review 18 methods | Decision traces |
| --- | --- | --- | --- | --- |
| MiniLM | [Metrics](fourth-survey/minilm/metrics.csv) | [Predictions](fourth-survey/minilm/predictions.csv) | [Review](fourth-survey/minilm/review.csv) | [Routing](fourth-survey/minilm/routing-scores.csv) · [Qwen](fourth-survey/minilm/hierarchy.json) |
| OpenAI | [Metrics](fourth-survey/openai/metrics.csv) | [Predictions](fourth-survey/openai/predictions.csv) | [Review](fourth-survey/openai/review.csv) | [Routing](fourth-survey/openai/routing-scores.csv) · [Qwen](fourth-survey/openai/hierarchy.json) |

Use `run` to match configurations and `id` to match questions. Filter the comparison or changes CSV to `selected=True` for the README configurations. Cluster numbers are local to each run. Compare which questions share a group.

### Classifier comparison

[Report](../docs/CLASSIFIERS.md) · [Qwen, GPT-5.4 mini and routed centroid](fourth-survey/classifiers/metrics.csv) · [Review by question](fourth-survey/classifiers/review.csv) · [API usage](fourth-survey/classifiers/run.json)

## Earlier studies

| Survey | Saved examples |
| --- | --- |
| [1 · Demo](first-survey/) | [Merge tree](first-survey/merge-explorer.html) · [Seed similarities](first-survey/seed-explorer.html) · [Review exports](first-survey/worked-review/) |
| [2 · Evaluate labels](second-survey/) | [Metrics explorer](second-survey/evaluation-explorer.html) · [Hybrid clustering](second-survey/hybrid-clustering/) |
| 2 · Retrieval and reranking | [Blend scores](second-survey/reranking/hybrid-mechanics.html) · [Reranking](second-survey/reranking/reranking-explorer.html) · [Few-shot comparison](second-survey/few-shot/compare.html) |
| 2 · Hierarchy | [Qwen decisions](second-survey/hierarchy/index.html) · [Hybrid routing](second-survey/hybrid-routing/index.html) |
| [3 · Replay](third-survey/) | [56 configurations](third-survey/index.html) · [Comparison with survey two](comparison/metrics.csv) |
| Surveys 1–3 | [Clustering metrics](unsupervised/metrics.csv) · [Group assignments](unsupervised/assignments.csv) |

[Method diagrams](methods/) illustrate the algorithms. [Worked decisions](comparison/) show real scores from the earlier surveys. See the [experiment guide](../docs/) for explanations.
