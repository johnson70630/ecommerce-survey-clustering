# Hybrid clustering and seed reranking

Does adding keyword overlap help identify questions that measure the same event? These two command-line experiments use the same 18 questions and provisional [author labels](../data/second-survey/author-key.csv). Both score all 153 unordered pairs, of which 18 should share a group. Each experiment uses the hybrid score for a different decision.

Run either command from the repository root after [setting up the Python environment](../README.md#set-up-and-run).

```sh
python -m experiments.evaluate_hybrid
python -m experiments.evaluate_reranking
```

Both scripts use MiniLM on the CPU and write the CSVs linked below. The second script downloads an additional [TinyBERT cross-encoder](https://huggingface.co/cross-encoder/stsb-TinyBERT-L4) on first use.

## Hybrid clustering

[The clustering script](../experiments/evaluate_hybrid.py) compares questions with one another. It fits TF-IDF on the wording within each survey, removing common English stop words. It combines the two cosine scores for each pair.

```text
similarity = (1 − keyword weight) × MiniLM cosine + keyword weight × TF-IDF cosine
distance   = 1 − similarity
```

Complete-linkage clustering uses the largest distance across two proposed groups. Each keyword weight changes the distance scale, so the script chooses a cutoff separately for each weight. It tries 0.01 through 1.00 in steps of 0.01 on all 66 first-survey pairs. It maximizes pairwise F1, breaking ties by fewer incorrect merges and then the lower cutoff. The resulting cutoffs are fixed before scoring the second survey.

| Keyword weight | Distance cutoff | Correct pairs found | Incorrect merges | Pairwise F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.53 | 6 | 4 | 0.429 |
| 10% | 0.57 | 6 | 4 | 0.429 |
| 20% | 0.61 | 6 | 4 | 0.429 |
| 30% | 0.66 | 6 | 4 | 0.429 |
| 50% | 0.76 | 6 | 8 | 0.375 |
| 100% | 0.59 | 0 | 0 | 0.000 |

Adding up to 30% keyword weight tied the embedding-only F1. The 100% keyword run made zero merges, so precision is undefined and the CSV records zero. The Streamlit demo uses a separate default of 0.30 chosen to limit incorrect merges. [Cluster assignments](../examples/second-survey/hybrid-clustering/assignments.csv) · [Full metrics](../examples/second-survey/hybrid-clustering/metrics.csv)

## How the scores work

Open the [interactive scoring walkthrough](../examples/second-survey/reranking/hybrid-mechanics.html) locally. Start with S07, which asks how many nights the customer waited for the parcel.

1. **Compare** S07 with Q01 and Q04. MiniLM encodes each question separately. Its cosine similarity favors Q04, which asks how many days passed. The only word from S07 that survives the five-seed TF-IDF vocabulary is “did.” Q01 shares that word.
2. **Combine** the scores. Move the keyword slider from 0% to 20%. The extra 0.105 from “did” puts Q01 ahead of Q04, 0.578 to 0.554. The three highest scores advance.
3. **Rerank** the three pairs. TinyBERT reads both texts together and gives Q04 a higher score than Q01, 0.300 to 0.170. This corrects the label. The scores rank the pairs independently of the hybrid scores. No clustering threshold applies here.

![S07 paired with Q04. The reranker shows the two texts, the four attention layers, the raw score and the sigmoid conversion.](../examples/second-survey/reranking/s07-tinybert.png)

The walkthrough stores model outputs for all 90 possible pairs so you can change the shortlist offline. The [recorded evaluation](../examples/second-survey/reranking/candidates.csv) used only the 54 pairs shortlisted at 80% meaning and 20% keywords. The heatmap shows attention from the first token averaged across 12 heads. Attention alone cannot tell us what caused a particular decision.

## Hybrid retrieval and reranking

Open the [interactive walkthrough](../examples/second-survey/reranking/reranking-explorer.html) in a local browser. Select **S03** and **Rerank** to see how a correct deadline match fell from first to third. Switch to **S07** to see the one error TinyBERT fixed. **Check results** shows every assignment.

![S03 rank changes. TinyBERT moved package condition to first place and the correct delivery deadline seed to third.](../examples/second-survey/reranking/s03-ranking.png)

The drop from 12 to 8 correct names came from five losses (S03, S06, S10, S15 and S16) and one recovery (S07). The five remaining errors were already wrong at retrieval, including the three questions with no matching seed category. The recorded scores show the rank changes. They cannot identify which words caused them.

[The retrieval script](../experiments/evaluate_reranking.py) compares each question with five labeled examples from the first survey. It fits TF-IDF on those five seed questions, combines 80% MiniLM cosine with 20% TF-IDF cosine, and keeps the three highest scores. TinyBERT reads each shortlisted question and seed together. The highest cross-encoder score wins.

For example, S09 asks “Did the seller turn down your claim for your money back?” The reference label is *Refund approval*. The table shows the three candidates in retrieval order.

| Seed | Group | Hybrid similarity | Cross-encoder score |
| --- | --- | ---: | ---: |
| Q11 | Refund received | 0.495 | 0.299 |
| Q08 | Refund approval | 0.494 | 0.202 |
| Q01 | Arrival by promised date | 0.406 | 0.136 |

Both stages picked receipt. A seller can decline the claim before any money moves. This example shows how a shortlist can contain the correct group even when the final selection is wrong.

| Method | Correct names | Pairwise precision | Pairwise recall | Pairwise F1 |
| --- | ---: | ---: | ---: | ---: |
| Nearest MiniLM seed | 14/18 | 57.1% | 88.9% | 0.696 |
| Hybrid top choice | 12/18 | 42.9% | 66.7% | 0.522 |
| Hybrid shortlist + TinyBERT | 8/18 | 18.5% | 27.8% | 0.222 |
| Agglomerative clustering at 0.30 | Numbered groups | 100% | 5.6% | 0.105 |

**Recall@3 was 15/15** among questions with a matching seed category. Three questions about refund processing time had no available seed, so they count toward the 18-question naming score and fall outside the Recall@3 denominator. The nearest MiniLM seed had the highest pairwise F1 in this comparison. This exploratory run covers one small survey and one pretrained reranker.

[All 54 candidates](../examples/second-survey/reranking/candidates.csv) · [Predictions by question](../examples/second-survey/reranking/assignments.csv) · [Full metrics](../examples/second-survey/reranking/metrics.csv)
