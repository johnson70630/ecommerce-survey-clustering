# eCommerce survey question clustering

A Python and Streamlit demo for finding survey questions that may measure the same thing. “Did your order arrive on time?” and “Was your delivery late?” both ask about a delivery deadline, even though a **Yes** answer means opposite things. A reviewer can inspect wording and answer scales before naming a group, splitting it, or marking a duplicate.

[Compare both surveys](#survey-comparison) · [See each method](#how-each-method-works) · [Run the demo](#set-up-and-run) · [Repository guide](#repository-guide)

## Agglomerative clustering

The app embeds question wording with `all-MiniLM-L6-v2`, then groups questions using cosine distance and complete-linkage agglomerative clustering. In the 12-question sample, a **0.30 distance cutoff** accepts four merges and leaves **eight groups**, including four singletons. The green branches show those four merges.

![Merge tree for the 12 sample questions, with four merges below the dashed 0.30 cutoff](examples/first-survey/merge-tree.svg)

Complete linkage checks the farthest pair across two groups. The groups can merge only when that distance falls below the cutoff. [Step through the merges](examples/first-survey/merge-explorer.html) · [Compare results](#survey-comparison)

## Set up and run

These commands use Python 3.12 and a macOS or Linux terminal.

```sh
git clone https://github.com/johnson70630/ecommerce-survey-clustering.git
cd ecommerce-survey-clustering
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit. The first run needs internet access to download the embedding model. Subsequent runs reuse the cached model, and question encoding runs locally on the CPU. [Model on Hugging Face](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

The app opens with 12 sample questions. To try your own, upload a CSV with columns `id`, `question`, and `answer_scale`. Use a unique text ID for each question and fill in all three fields. [Sample CSV](data/first-survey/questions.csv)

## Repository guide

| Where | What you can do |
| --- | --- |
| [app.py](app.py) · [pipeline.py](pipeline.py) | Review groups in Streamlit or run the CSV pipeline from a terminal. |
| [data/](data/) | Find [survey one](data/first-survey/), [survey two](data/second-survey/), [survey three](data/third-survey/) and [extra labeled examples](data/seeds/). |
| [docs/](docs/) | Start with [what belongs in a cluster](docs/MILESTONE-1.md), then follow the experiments in order. |
| [experiments/](experiments/) | Reproduce evaluations and build offline pages with the [report templates](experiments/reports/templates/). |
| [examples/](examples/) | Open saved walkthroughs locally or inspect predictions, scores and review exports on GitHub. |
| [tests/](tests/) | Verify saved results and local links with `python -m unittest discover -v`. |

Run commands from the repository root. The sample CSV now lives in `data/first-survey/`. Evaluation scripts use Python module names, for example `python -m experiments.evaluate_hybrid`.

To print the sample assignments without opening Streamlit, run `python pipeline.py data/first-survey/questions.csv`.

## Worked example

1. Leave the distance threshold at **0.30**. The sample produces eight groups. Q01 (“Did your order arrive on time?”) and Q03 (“Did your order arrive by the promised date?”) share group 1. Q04 asks how many days delivery took and appears on its own.
2. Open **Human review**, choose **Start review at this threshold**, and select **Group 1**. Enter **Delivery deadline** and click **Save group name**. The name describes the measurement both questions share.
3. Click **Download human review CSV**. In `human-review.csv`, Q01 and Q03 both have `group_name` set to `Delivery deadline`. The export also records the starting threshold and group, the reviewed group, and any duplicate reference by ID. Download this file to keep decisions beyond the browser session.
4. On **Model suggestions**, choose **Download model suggestions CSV** to save the current threshold and suggested group for each question. Then try **0.40**. Q04 joins Q01 and Q03, and the membership-change table shows the move. The review you started still uses the 0.30 snapshot.

The two files from the verified sample run are available to inspect. [Model suggestions](examples/worked-review/model-suggestions.csv) · [Human review](examples/worked-review/human-review.csv)

## Explore the experiments

The Streamlit app discovers groups from wording. The classification experiments use labeled example questions (seeds) to assign an existing group name. After cloning the repository, open the HTML files in a browser to replay the saved runs offline.

| Question | Walkthrough | Evidence |
| --- | --- | --- |
| Which questions merge when the cutoff changes? | [Step through the merge tree](examples/first-survey/merge-explorer.html) | [Threshold evaluation](docs/MILESTONE-3.md) |
| Which labeled example wins for each new question? | [Inspect all five seed similarities](examples/first-survey/seed-explorer.html) | [Seven held-out assignments](docs/SEED-EXPERIMENT.md) |
| How do both methods perform on a second survey? | [Explore the metric calculations](examples/second-survey/evaluation-explorer.html) | [Second-survey comparison](docs/SECOND-SURVEY.md) |
| Does keyword overlap improve clustering? | [Compare six keyword weights](docs/HYBRID.md#hybrid-clustering) | [Clustering scores](examples/hybrid-clustering/metrics.csv) |
| How do keyword matches and embeddings combine? | [Adjust the weights and inspect TinyBERT](examples/reranking/hybrid-mechanics.html) | [Follow one question through both models](docs/HYBRID.md#how-the-scores-work) |
| When does the reranker change a correct answer? | [Replay retrieval and reranking](examples/reranking/reranking-explorer.html) | [Worked example and results](docs/HYBRID.md#hybrid-retrieval-and-reranking) |
| Do more labeled examples help? | [Compare all five methods with 1, 3 and 5 examples](examples/few-shot/compare.html) | [Five methods and their results](docs/FEW-SHOT.md) |
| Does choosing a topic first help? | [Trace three classification paths](examples/hierarchy/index.html) | [Routing and intent errors](docs/HIERARCHY.md) |
| Where do keywords help in a six-intent classifier? | [Change the keyword weight and trace the route](examples/hybrid-routing/index.html) | [Hybrid routing comparison](docs/HYBRID-ROUTING.md) |
| Did the best methods repeat their scores on fresh questions? | [Inspect the 56 runs](examples/third-survey/index.html) | [Third survey study](docs/THIRD-SURVEY.md) |

## Survey comparison

**The two 20% hybrid routing methods went from 18/18 (100%) to 32/36 (88.9%).** On survey three they chose the correct topic all 36 times, then missed the same four intents. The flat hybrid centroid also got 32/36. [Inspect the four errors](docs/THIRD-SURVEY.md#what-changed)

Where keywords enter the decision matters. At **50% keywords**, using them only to choose a topic still gave 32/36. Using the same blend again to choose a centroid gave 27/36. [Compare the routing steps](#hybrid-routing-only)

### Reading the table

- **S2** has [18 questions](data/second-survey/blind-review.csv) and 153 pairs. **S3** has [36 fresh questions](data/third-survey/blind-review.csv) and 630 pairs. Both are synthetic. We had studied S2 when we added the sixth intent. We froze S3 and its labels before scoring.
- **Intents × seeds** gives the number of available labels and examples per label. Five-intent methods lack *Refund processing time*, so their ceilings are 15/18 and 30/36. All six reference labels count toward macro F1.
- **Accuracy** counts exact intent names. **Δ pp** is the change from S2 to S3 in percentage points. **Macro F1** weights each intent equally. **Pair F1** balances precision and recall for questions placed together. Clustering produces numbered groups, so only pair F1 applies.
- **Setting** gives the keyword weight and, for clustering, the distance cutoff chosen on survey one. The app uses its own 0.30 cutoff. The remaining weight goes to MiniLM. The 0% and 100% rows show each signal on its own.
- **Select a method** to see a worked example. The 56 rows include repeated controls from separate experiments. For example, with one seed per intent, nearest seed, centroid and top two use the same single example. The few-shot runs use fixed seeds. [Alternate seed sets](examples/few-shot/seed-choices.csv)

[Download all metrics including pair precision and recall](examples/comparison/metrics.csv) · [S2 study](docs/SECOND-SURVEY.md) · [S3 predictions](examples/third-survey/assignments.csv) · [Interactive comparison after cloning](examples/third-survey/index.html)

<!-- comparison:start -->

| Method | Intents × seeds | Setting | S2 accuracy | S3 accuracy | Δ pp | Macro F1 · S2 → S3 | Pair F1 · S2 → S3 |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [Agglomerative clustering](#agglomerative-clustering) | — | App · 0.30 | — | — | — | — | 0.105 → 0.043 |
| [Hybrid clustering](#hybrid-clustering) | — | 0% · 0.53 | — | — | — | — | 0.429 → 0.321 |
| [Hybrid clustering](#hybrid-clustering) | — | 10% · 0.57 | — | — | — | — | 0.429 → 0.394 |
| [Hybrid clustering](#hybrid-clustering) | — | 20% · 0.61 | — | — | — | — | 0.429 → 0.369 |
| [Hybrid clustering](#hybrid-clustering) | — | 30% · 0.66 | — | — | — | — | 0.429 → 0.208 |
| [Hybrid clustering](#hybrid-clustering) | — | 50% · 0.76 | — | — | — | — | 0.375 → 0.207 |
| [Hybrid clustering](#hybrid-clustering) | — | 100% · 0.59 | — | — | — | — | 0.000 → 0.000 |
| [Nearest seed](#nearest-seed) | 5 × 1 | Original | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Hybrid retrieval](#hybrid-retrieval) | 5 × 1 | 20% · original | 12/18 (66.7%) | 24/36 (66.7%) | +0.0 | 0.610 → 0.613 | 0.522 → 0.512 |
| [Global reranking](#global-reranking) | 5 × 1 | 20% · top 3 | 8/18 (44.4%) | 21/36 (58.3%) | +13.9 | 0.425 → 0.536 | 0.222 → 0.425 |
| [Flat centroid](#flat-centroid) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Nearest seed](#nearest-seed) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Top two](#top-two) | 5 × 1 | Few-shot | 14/18 (77.8%) | 25/36 (69.4%) | -8.3 | 0.721 → 0.635 | 0.696 → 0.537 |
| [Hybrid top two](#hybrid-top-two) | 5 × 1 | 20% · few-shot | 12/18 (66.7%) | 24/36 (66.7%) | +0.0 | 0.610 → 0.613 | 0.522 → 0.512 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 1 | 20% · few-shot | 6/18 (33.3%) | 21/36 (58.3%) | +25.0 | 0.319 → 0.534 | 0.172 → 0.423 |
| [Flat centroid](#flat-centroid) | 5 × 3 | Few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.660 | 0.696 → 0.563 |
| [Nearest seed](#nearest-seed) | 5 × 3 | Few-shot | 13/18 (72.2%) | 27/36 (75.0%) | +2.8 | 0.663 → 0.684 | 0.596 → 0.624 |
| [Top two](#top-two) | 5 × 3 | Few-shot | 13/18 (72.2%) | 26/36 (72.2%) | +0.0 | 0.663 → 0.660 | 0.596 → 0.563 |
| [Hybrid top two](#hybrid-top-two) | 5 × 3 | 20% · few-shot | 11/18 (61.1%) | 27/36 (75.0%) | +13.9 | 0.574 → 0.684 | 0.444 → 0.612 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 3 | 20% · few-shot | 11/18 (61.1%) | 25/36 (69.4%) | +8.3 | 0.554 → 0.640 | 0.391 → 0.554 |
| [Flat centroid](#flat-centroid) | 5 × 5 | Few-shot | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.778 → 0.686 | 0.800 → 0.612 |
| [Nearest seed](#nearest-seed) | 5 × 5 | Few-shot | 13/18 (72.2%) | 27/36 (75.0%) | +2.8 | 0.663 → 0.691 | 0.596 → 0.618 |
| [Top two](#top-two) | 5 × 5 | Few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.661 | 0.696 → 0.566 |
| [Hybrid top two](#hybrid-top-two) | 5 × 5 | 20% · few-shot | 14/18 (77.8%) | 26/36 (72.2%) | -5.6 | 0.721 → 0.663 | 0.696 → 0.570 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 5 | 20% · few-shot | 12/18 (66.7%) | 28/36 (77.8%) | +11.1 | 0.600 → 0.713 | 0.500 → 0.689 |
| [Flat centroid](#flat-centroid) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed centroid](#routed-centroid) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Top two](#top-two) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed top two](#routed-top-two) | 6 × 5 | 0% keywords | 16/18 (88.9%) | 30/36 (83.3%) | -5.6 | 0.886 → 0.834 | 0.737 → 0.659 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 0% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 10% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 10% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 10% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 20% keywords | 16/18 (88.9%) | 32/36 (88.9%) | +0.0 | 0.875 → 0.890 | 0.800 → 0.761 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 20% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 20% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 20% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.707 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 20% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 30% keywords | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.864 | 0.865 → 0.705 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 30% keywords | **18/18 (100.0%)** | 31/36 (86.1%) | -13.9 | 1.000 → 0.864 | 1.000 → 0.705 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 30% keywords | 15/18 (83.3%) | 30/36 (83.3%) | +0.0 | 0.835 → 0.837 | 0.600 → 0.660 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 30% keywords | 16/18 (88.9%) | 30/36 (83.3%) | -5.6 | 0.886 → 0.837 | 0.737 → 0.660 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 30% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 50% keywords | 16/18 (88.9%) | 27/36 (75.0%) | -13.9 | 0.892 → 0.751 | 0.718 → 0.543 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 50% keywords | 17/18 (94.4%) | 27/36 (75.0%) | -19.4 | 0.943 → 0.751 | 0.865 → 0.543 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 50% keywords | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.835 → 0.746 | 0.600 → 0.539 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 50% keywords | 16/18 (88.9%) | 27/36 (75.0%) | -13.9 | 0.886 → 0.746 | 0.737 → 0.539 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 50% keywords | **18/18 (100.0%)** | 32/36 (88.9%) | -11.1 | 1.000 → 0.890 | 1.000 → 0.761 |
| [Flat centroid](#flat-centroid) | 5 × 5 | Hierarchy study | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.778 → 0.686 | 0.800 → 0.612 |
| [Routed centroid](#routed-centroid) | 5 × 5 | Hierarchy study | 15/18 (83.3%) | 27/36 (75.0%) | -8.3 | 0.762 → 0.686 | 0.714 → 0.612 |
| [Routed Qwen](#routed-qwen) | 5 × 5 | Hierarchy study | 12/18 (66.7%) | 28/36 (77.8%) | +11.1 | 0.558 → 0.717 | 0.582 → 0.685 |
| [Flat centroid](#flat-centroid) | 6 × 5 | Hierarchy study | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed centroid](#routed-centroid) | 6 × 5 | Hierarchy study | 17/18 (94.4%) | 31/36 (86.1%) | -8.3 | 0.943 → 0.859 | 0.865 → 0.714 |
| [Routed Qwen](#routed-qwen) | 6 × 5 | Hierarchy study | 11/18 (61.1%) | 24/36 (66.7%) | +5.6 | 0.511 → 0.612 | 0.483 → 0.545 |

## How each method works

The [opening merge tree](#agglomerative-clustering) shows the app’s default method. Each chart below follows a recorded decision. S IDs come from survey two and V IDs from survey three. Compare scores within a chart. Each model uses its own scale.

### Hybrid clustering

![Blend the two similarities before clustering. At 20% keywords S02 and S17 merge. With keywords alone, their distance exceeds the cutoff.](examples/comparison/hybrid-clustering.svg)

Blend the two similarities before clustering. At 20% keywords S02 and S17 merge. With keywords alone, their distance exceeds the cutoff. [Back to results](#survey-comparison)

### Nearest seed

![Compare the question with each seed and copy the closest seed’s label. Q04 asks how many days delivery took.](examples/comparison/nearest-seed.svg)

Compare the question with each seed and copy the closest seed’s label. Q04 asks how many days delivery took. [Back to results](#survey-comparison)

### Hybrid retrieval

![Rank seeds by a weighted sum. On S07 the word “did” helps Q01 overtake Q04, changing a correct answer to a miss.](examples/comparison/hybrid-retrieval.svg)

Rank seeds by a weighted sum. On S07 the word “did” helps Q01 overtake Q04, changing a correct answer to a miss. [Back to results](#survey-comparison)

### Global reranking

![TinyBERT reads the question alongside each of the three best hybrid matches. On S03 it moves package condition above the correct deadline question.](examples/comparison/global-reranking.svg)

TinyBERT reads the question alongside each of the three best hybrid matches. On S03 it moves package condition above the correct deadline question. [Back to results](#survey-comparison)

### Flat centroid

![Average the five normalized seed vectors in each intent, then compare S14 with each center. Refund received wins.](examples/comparison/flat-centroid.svg)

Average the five normalized seed vectors in each intent, then compare S14 with each center. Refund received wins. [Back to results](#survey-comparison)

### Top two

![Average the two closest seed scores in each intent. On the same S14 question, refund approval wins by just 0.007.](examples/comparison/top-two.svg)

Average the two closest seed scores in each intent. On the same S14 question, refund approval wins by just 0.007. [Back to results](#survey-comparison)

### Hybrid top two

![Blend cosine and keyword scores for each seed before picking two per intent. S14 has no keyword overlap with these seeds.](examples/comparison/hybrid-top-two.svg)

Blend cosine and keyword scores for each seed before picking two per intent. S14 has no keyword overlap with these seeds. [Back to results](#survey-comparison)

### Per-intent reranking

![Keep two hybrid matches per intent and average their TinyBERT scores. Rescoring the same shortlist recovers S14.](examples/comparison/per-intent-reranking.svg)

Keep two hybrid matches per intent and average their TinyBERT scores. Rescoring the same shortlist recovers S14. [Back to results](#survey-comparison)

### Hybrid centroid

![Build a semantic center and a keyword center for each intent. Comparing all six blended scores gives delivery time a narrow lead.](examples/comparison/hybrid-centroid.svg)

Build a semantic center and a keyword center for each intent. Comparing all six blended scores gives delivery time a narrow lead. [Back to results](#survey-comparison)

### Routed centroid

![Pick the closest topic center first. On S11 the wrong topic excludes the correct intent before the second step.](examples/comparison/routed-centroid.svg)

Pick the closest topic center first. On S11 the wrong topic excludes the correct intent before the second step. [Back to results](#survey-comparison)

### Routed top two

![Within the selected topic, average the two best semantic matches per intent. S14 reaches Refund but still misses the specific event.](examples/comparison/routed-top-two.svg)

Within the selected topic, average the two best semantic matches per intent. S14 reaches Refund but still misses the specific event. [Back to results](#survey-comparison)

### Routed Qwen

![Give Qwen the three definitions and examples in the chosen topic. It favors receipt even though S02 asks how long the wait was.](examples/comparison/routed-qwen.svg)

Give Qwen the three definitions and examples in the chosen topic. It favors receipt even though S02 asks how long the wait was. [Back to results](#survey-comparison)

### Routed hybrid centroid

![Use the blend twice. V35 reaches Refund, then approval outscores processing time despite the 48-hour interval.](examples/comparison/routed-hybrid-centroid.svg)

Use the blend twice. V35 reaches Refund, then approval outscores processing time despite the 48-hour interval. [Back to results](#survey-comparison)

### Routed hybrid top two

![Choose the topic with the blended score. Inside Refund, the two strongest hybrid examples per intent put processing time first.](examples/comparison/routed-hybrid-top-two.svg)

Choose the topic with the blended score. Inside Refund, the two strongest hybrid examples per intent put processing time first. [Back to results](#survey-comparison)

### Hybrid routing only

![Use keywords only at the topic stage. On V28 they change the route from Delivery to Refund, then MiniLM selects processing time.](examples/comparison/hybrid-routing-only.svg)

Use keywords only at the topic stage. On V28 they change the route from Delivery to Refund, then MiniLM selects processing time. [Back to results](#survey-comparison)

<!-- comparison:end -->

## Reproduce the comparisons

To refresh just the README table, downloadable CSV and diagrams from saved results, run `python -m experiments.reports.comparison`. This step uses the Python standard library and needs no model downloads.

From the activated Python environment, run the scripts below to regenerate the reports. The first runs download MiniLM, TinyBERT and about 3 GB of Qwen weights. To check the saved results without downloading model weights, run only the final command.

```sh
python -m experiments.evaluate_hybrid
python -m experiments.evaluate_reranking
python -m experiments.evaluate_few_shot
python -m experiments.evaluate_hierarchy
python -m experiments.evaluate_hybrid_routing
python -m experiments.evaluate_third_survey
python -m experiments.reports.comparison
python -m unittest discover -v
```
