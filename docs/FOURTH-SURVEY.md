# Survey four · 120 questions with MiniLM

**Top two matched 104 of 120 reference labels (86.7%).** It compared each question with five examples per intent, averaged the two closest cosine similarities within each intent and chose the highest average. **K-means led the unsupervised methods** with a pair F1 of 0.583. K-means knew the target number of groups, while Top two also had 30 labeled examples.

[Compare 18 methods across surveys](MINILM.md) · [OpenAI replay](EMBEDDINGS.md) · [All 59 configurations](../examples/fourth-survey/minilm/metrics.csv) · [Review questions side by side](../examples/fourth-survey/minilm/review.csv) · [Raw predictions](../examples/fourth-survey/minilm/predictions.csv)

## What was fixed

The [120 questions and reference key](../data/fourth-survey/README.md) were frozen in commit `62fd610` and published before inference. Each of the six intents has 20 questions. The questions and labels are synthetic and AI-authored. An independent human review is still pending.

We replayed the [original 56 configurations](ALL-RESULTS.md) and the three [fixed-count clustering baselines](UNSUPERVISED.md). The [selection rule](ALL-RESULTS.md#selection-rule) uses survey two to choose one configuration per method for the README. Repeated controls remain in the CSV. We kept the existing thresholds, seed IDs, prompts and keyword weights throughout.

Every run used the same question texts. The evaluator saved all 7,080 predictions before opening the reference key for scoring. IDs align the files. Answer scales are included for review. Five-intent classifiers cannot output *Refund processing time*, so they can score at most 100/120. All six labels count toward macro F1.

## How well did the groups match?

Each of the 7,140 pairs is a separate decision about whether two questions belong together. The key puts 1,140 pairs together. Pair precision measures how many of the proposed pairs belong together. Pair recall measures how many of the 1,140 reference pairs were found. Pair F1 is their harmonic mean. Adjusted Rand index (ARI) measures agreement between partitions after correcting for chance.

| Unsupervised method | Groups | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: |
| Complete linkage, app cutoff 0.30 | 90 | 0.583 | 0.018 | 0.036 |
| Complete linkage, k=6 | 6 | 0.456 | 0.572 | 0.507 |
| Average linkage, k=6 | 6 | 0.386 | 0.803 | 0.521 |
| K-means, k=6 | 6 | 0.523 | 0.661 | **0.583** |
| Hybrid clustering, 20% keywords, cutoff 0.61 | 35 | 0.589 | 0.133 | 0.217 |

The app cutoff left 65 questions alone and recovered only 21 of the 1,140 same-intent pairs. Average linkage recovered 915, but also merged 1,457 pairs that belonged apart. K-means recovered 753 and merged 688 incorrectly. Numbered groups have no intrinsic intent names, so we leave their exact accuracy blank.

## What changed for the classifiers?

| Method | Available intents | Correct | Accuracy | Macro F1 | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Top two | 6 | 104 | **86.7%** | 0.864 | 0.751 |
| Hybrid top two, 20% keywords | 6 | 103 | 85.8% | 0.853 | 0.751 |
| Flat centroid | 6 | 101 | 84.2% | 0.840 | 0.711 |
| Hybrid routing only, 20% keywords | 6 | 100 | 83.3% | 0.832 | 0.696 |
| Routed hybrid centroid, 20% keywords | 6 | 98 | 81.7% | 0.814 | 0.680 |
| Nearest seed, one example | 5 | 79 | 65.8% | 0.600 | 0.524 |
| Global reranking, three candidates | 5 | 69 | 57.5% | 0.500 | 0.459 |
| Routed Qwen | 6 | 62 | 51.7% | 0.435 | 0.508 |

The two routing methods that scored 18/18 on survey two and 32/36 on survey three now scored 100/120 and 98/120. The README uses the five-intent Qwen run chosen on survey two (72/120). The six-intent run above shows what happened with all labels available.

**W047** asks “For your on-time delivery, was the shipping carton in one piece when you received it?” The delivery timing sets the scene. The respondent judges the carton. Top two matched *Package condition*, while flat centroid predicted *Arrival by promised date*.

**W027** asks “Has the reimbursement for your missing order cleared at your bank?” Here flat centroid correctly chose *Refund received*. Top two chose *Refund approval*. Top two got all 20 package condition questions right but only 13 of 20 refund receipt questions. Five of those seven misses went to refund approval.

One question is worth 0.83 percentage points. The one-question lead over hybrid top two is small. Keep the settings fixed for the next embedding comparison. Changes inspired by these errors need fresh data for independent validation.

## Reproduce

Use the [project environment](../README.md#set-up-and-run). The first command runs inference. The others rebuild the README and verify saved results.

```sh
python -m experiments.evaluate_fourth_survey
python -m experiments.reports.comparison
python -m unittest discover -v
```

The local CPU run used cached MiniLM (`sentence-transformers/all-MiniLM-L6-v2`), TinyBERT (`cross-encoder/stsb-TinyBERT-L4`) for reranking, and Qwen (`Qwen/Qwen2.5-1.5B-Instruct`) for routed letter selection. The keyword-only control uses TF-IDF. The prediction stage took 58.1 seconds for the whole suite, including shared model work and writing predictions. This is a single run, with no paid API calls. See the [20% routing scores](../examples/fourth-survey/minilm/routing-scores.csv) and [Qwen choices and prompts](../examples/fourth-survey/minilm/hierarchy.json).
