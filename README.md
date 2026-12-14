# eCommerce survey question clustering

A Python and Streamlit demo for finding survey questions that may measure the same thing. “Did your order arrive on time?” and “Was your delivery late?” both ask about a delivery deadline, even though a **Yes** answer means opposite things. A reviewer can inspect wording and answer scales before naming a group, splitting it, or marking a duplicate.

[Full experiment walkthrough](docs/WALKTHROUGH.md) · [Compare surveys](#survey-comparison) · [See each method](#how-each-method-works) · [Run the demo](#set-up-and-run) · [Repository guide](#repository-guide)

## Unsupervised clustering

Start with the same MiniLM vectors and no labeled examples. The app discovers how many groups to keep. For a controlled comparison we also gave three algorithms the same target count, five groups for survey one and six for surveys two and three.

### Agglomerative clustering

The app embeds question wording with `all-MiniLM-L6-v2`, then groups questions using cosine distance and complete-linkage agglomerative clustering. In the 12-question sample, a **0.30 distance cutoff** accepts four merges and leaves **eight groups**, including four singletons. The green branches show those four merges.

![Merge tree for the 12 sample questions, with four merges below the dashed 0.30 cutoff](examples/first-survey/merge-tree.svg)

Complete linkage checks the farthest pair across two groups. The groups can merge only when that distance falls below the cutoff. [Step through the merges](examples/first-survey/merge-explorer.html) · [Compare results](#survey-comparison)

### Average linkage

Complete linkage uses the **largest** distance between members of two groups. Average linkage uses the **mean** of all those distances. In this example the two rules disagree about which question should join A and B next.

![Complete linkage picks D while average linkage picks C for the same candidate distances](examples/methods/average-linkage.svg)

### K-means

Start with K centers, assign each question to its nearest center, then move each center to the mean of its members. Repeat until stable. The diagram uses two centers for clarity. K-means learns its centers from the questions being grouped.

![K-means assigns questions to centers and moves each center to the mean of its group](examples/methods/k-means.svg)

**Which method worked best?** K-means led on survey one. Both linkage rules tied on survey two. Complete linkage led on survey three. [Compare all four settings on the three surveys](docs/UNSUPERVISED.md) · [Inspect individual assignments](examples/unsupervised/assignments.csv)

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
| [data/](data/) | Find [survey one](data/first-survey/), [survey two](data/second-survey/), [survey three](data/third-survey/), [frozen survey four](data/fourth-survey/) and [extra labeled examples](data/seeds/). |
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
| What changes when we specify the number of groups? | [Compare linkage rules and K-means](docs/UNSUPERVISED.md) | [All clustering metrics](examples/unsupervised/metrics.csv) |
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
| How do the same methods handle 120 questions? | [Survey four benchmark](docs/FOURTH-SURVEY.md) | [Review predictions](examples/fourth-survey/review.csv) · [All 59 runs](examples/fourth-survey/metrics.csv) |

## Survey comparison

**[MiniLM vs OpenAI on the same 120 questions](docs/EMBEDDINGS.md)** · [All 59 paired results](examples/fourth-survey-openai/comparison.csv) · [Changed answers](examples/fourth-survey-openai/changes.csv)

With OpenAI embeddings, K-means pair F1 rose from 0.583 to 0.879 and hybrid centroid accuracy rose from 97/120 to 113/120. The table below keeps the original MiniLM results across surveys.

[Clustering benchmarks](docs/UNSUPERVISED.md) · [Original 56 runs](docs/ALL-RESULTS.md) · [Original metrics CSV](examples/comparison/metrics.csv) · [Inspect errors locally](examples/third-survey/index.html)

**One configuration per method.** We selected the highest accuracy on survey two (S2, 18 questions) and kept that configuration for survey three (S3, 36 questions) and [survey four](docs/FOURTH-SURVEY.md) (S4, 120 questions). All surveys are synthetic. For clustering, which produces numbered groups, we used pair F1. [How we resolved ties](docs/ALL-RESULTS.md#selection-rule)

Select a method to see how it groups questions. **Intents × seeds** means labels × examples per label. Five-label methods lack *Refund processing time*, so their accuracy ceiling is 83.3%. Keyword weight is the share of TF-IDF wherever a method blends it with MiniLM. Clustering stops at a distance cutoff or a target group count (k). The agglomerative row uses complete linkage. The app still defaults to 0.30.

<!-- comparison:start -->

| Method | Intents × seeds | Keywords / stopping rule | S2 accuracy | S3 accuracy | S4 accuracy | Pair F1 · S2 → S3 → S4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Agglomerative clustering](#agglomerative-clustering) | — | 0% / k=6 | — | — | — | 0.522 → 0.532 → 0.507 |
| [Average linkage](#average-linkage) | — | 0% / k=6 | — | — | — | 0.522 → 0.452 → 0.521 |
| [K-means](#k-means) | — | 0% / k=6 | — | — | — | 0.486 → 0.450 → 0.583 |
| [Hybrid clustering](#hybrid-clustering) | — | 20% / 0.61 | — | — | — | 0.429 → 0.369 → 0.217 |
| [Nearest seed](#nearest-seed) | 5 × 1 | 0% | 14/18 (77.8%) | 25/36 (69.4%) | 79/120 (65.8%) | 0.696 → 0.537 → 0.524 |
| [Hybrid retrieval](#hybrid-retrieval) | 5 × 1 | 20% | 12/18 (66.7%) | 24/36 (66.7%) | 74/120 (61.7%) | 0.522 → 0.512 → 0.481 |
| [Global reranking](#global-reranking) | 5 × 1 | 20% | 8/18 (44.4%) | 21/36 (58.3%) | 69/120 (57.5%) | 0.222 → 0.425 → 0.459 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 5 | 20% | 12/18 (66.7%) | 28/36 (77.8%) | 79/120 (65.8%) | 0.500 → 0.689 → 0.529 |
| [Flat centroid](#flat-centroid) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 101/120 (84.2%) | 0.865 → 0.714 → 0.711 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 | 10% | 17/18 (94.4%) | 31/36 (86.1%) | 97/120 (80.8%) | 0.865 → 0.714 → 0.663 |
| [Top two](#top-two) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 104/120 (86.7%) | 0.865 → 0.707 → 0.751 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 | 20% | 17/18 (94.4%) | 31/36 (86.1%) | 103/120 (85.8%) | 0.865 → 0.707 → 0.751 |
| [Routed centroid](#routed-centroid) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 100/120 (83.3%) | 0.865 → 0.714 → 0.696 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 | 20% | **18/18 (100.0%)** | 32/36 (88.9%) | 98/120 (81.7%) | 1.000 → 0.761 → 0.680 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 | 20% | **18/18 (100.0%)** | 32/36 (88.9%) | 100/120 (83.3%) | 1.000 → 0.761 → 0.696 |
| [Routed top two](#routed-top-two) | 6 × 5 | 0% | 16/18 (88.9%) | 30/36 (83.3%) | 103/120 (85.8%) | 0.737 → 0.659 → 0.740 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 | 20% | 17/18 (94.4%) | 31/36 (86.1%) | 100/120 (83.3%) | 0.865 → 0.707 → 0.704 |
| [Routed Qwen](#routed-qwen) | 5 × 5 | 0% | 12/18 (66.7%) | 28/36 (77.8%) | 72/120 (60.0%) | 0.582 → 0.685 → 0.562 |

## How each method works

The [opening comparison](#unsupervised-clustering) and hybrid clustering diagram show how groups form. The other methods assign a new question to an existing intent. Follow **“Was the carton torn?”** through each diagram. Green marks the example path. The diagrams are schematic and show a subset of intents for clarity.

### Hybrid clustering

![Blend MiniLM and TF-IDF similarities for each pair, then subtract the blend from one. Complete linkage merges groups only while every distance across them stays below the cutoff.](examples/methods/hybrid-clustering.svg)

Blend MiniLM and TF-IDF similarities for each pair, then subtract the blend from one. Complete linkage merges groups only while every distance across them stays below the cutoff. [Back to results](#survey-comparison)

### Nearest seed

![Embed the new question and every labeled example. The single closest example supplies its intent.](examples/methods/nearest-seed.svg)

Embed the new question and every labeled example. The single closest example supplies its intent. [Back to results](#survey-comparison)

### Hybrid retrieval

![For every seed, blend semantic similarity with keyword overlap. Copy the label of the best match across all intents.](examples/methods/hybrid-retrieval.svg)

For every seed, blend semantic similarity with keyword overlap. Copy the label of the best match across all intents. [Back to results](#survey-comparison)

### Global reranking

![Rank all seeds by the hybrid blend. TinyBERT reads the question with each of the three shortlisted seeds. The highest rescored pair supplies the label.](examples/methods/global-reranking.svg)

Rank all seeds by the hybrid blend. TinyBERT reads the question with each of the three shortlisted seeds. The highest rescored pair supplies the label. [Back to results](#survey-comparison)

### Per-intent reranking

![Keep the two best hybrid matches from each intent. TinyBERT rescores each question–seed pair. Compare the average of the two new scores for each intent.](examples/methods/per-intent-reranking.svg)

Keep the two best hybrid matches from each intent. TinyBERT rescores each question–seed pair. Compare the average of the two new scores for each intent. [Back to results](#survey-comparison)

### Flat centroid

![Each dot is a seed. Average the normalized seed vectors in each intent to get its center, shown as a diamond. Pick the center with the highest cosine similarity to the question.](examples/methods/flat-centroid.svg)

Each dot is a seed. Average the normalized seed vectors in each intent to get its center, shown as a diamond. Pick the center with the highest cosine similarity to the question. [Back to results](#survey-comparison)

### Hybrid centroid

![Build two centers per intent, one from embeddings and one from TF-IDF vectors. Blend the question’s similarities to those centers, then choose the best intent.](examples/methods/hybrid-centroid.svg)

Build two centers per intent, one from embeddings and one from TF-IDF vectors. Blend the question’s similarities to those centers, then choose the best intent. [Back to results](#survey-comparison)

### Top two

![Compare the question with every seed. In each intent, average only the two highest cosine similarities.](examples/methods/top-two.svg)

Compare the question with every seed. In each intent, average only the two highest cosine similarities. [Back to results](#survey-comparison)

### Hybrid top two

![Blend semantic and keyword similarities for each seed first. Average the two highest blends in each intent.](examples/methods/hybrid-top-two.svg)

Blend semantic and keyword similarities for each seed first. Average the two highest blends in each intent. [Back to results](#survey-comparison)

### Routed centroid

![Use MiniLM to find the closest topic center. Compare only the intent centers inside that topic.](examples/methods/routed-centroid.svg)

Use MiniLM to find the closest topic center. Compare only the intent centers inside that topic. [Back to results](#survey-comparison)

### Routed hybrid centroid

![Blend semantic and keyword similarities between the question and each topic’s centers. Repeat the blend for the intent centers in the chosen topic.](examples/methods/routed-hybrid-centroid.svg)

Blend semantic and keyword similarities between the question and each topic’s centers. Repeat the blend for the intent centers in the chosen topic. [Back to results](#survey-comparison)

### Hybrid routing only

![Use keywords alongside MiniLM to choose the topic. Within that topic, compare only MiniLM intent centers.](examples/methods/hybrid-routing-only.svg)

Use keywords alongside MiniLM to choose the topic. Within that topic, compare only MiniLM intent centers. [Back to results](#survey-comparison)

### Routed top two

![Choose a topic by its MiniLM center. Within it, average the two closest seed similarities per intent.](examples/methods/routed-top-two.svg)

Choose a topic by its MiniLM center. Within it, average the two closest seed similarities per intent. [Back to results](#survey-comparison)

### Routed hybrid top two

![Choose a topic with a blend of semantic and keyword similarities. Within it, average the two best blended seed scores per intent.](examples/methods/routed-hybrid-top-two.svg)

Choose a topic with a blend of semantic and keyword similarities. Within it, average the two best blended seed scores per intent. [Back to results](#survey-comparison)

### Routed Qwen

![Select a topic using MiniLM. Give Qwen the question, definitions and examples for the remaining intents. Pick the label whose answer letter Qwen favors.](examples/methods/routed-qwen.svg)

Select a topic using MiniLM. Give Qwen the question, definitions and examples for the remaining intents. Pick the label whose answer letter Qwen favors. [Back to results](#survey-comparison)

<!-- comparison:end -->

## Reproduce the comparisons

To rebuild the README summary, full results, CSV and diagrams from saved results, run `python -m experiments.reports.comparison`. This step uses the Python standard library and needs no model downloads.

From the activated Python environment, run the scripts below to regenerate the reports. The first runs download MiniLM, TinyBERT and about 3 GB of Qwen weights. To check the saved results without downloading model weights, run only the final command.

```sh
python -m experiments.evaluate_unsupervised
python -m experiments.evaluate_hybrid
python -m experiments.evaluate_reranking
python -m experiments.evaluate_few_shot
python -m experiments.evaluate_hierarchy
python -m experiments.evaluate_hybrid_routing
python -m experiments.evaluate_third_survey
python -m experiments.evaluate_fourth_survey
python -m experiments.reports.comparison
python -m unittest discover -v
```

## To do

- [ ] **Test intent definitions in hybrid centroid classification.** Embed each intent’s definition and combine its similarity to the question with the existing seed and keyword scores. Compare against the current baseline on fresh questions, especially those that distinguish refund approval, receipt and processing time.
- [ ] **Add hard negative examples for each intent.** Choose questions that sound similar but measure different events. For example, “Was your refund approved?” is a hard negative for *Refund received*. Test whether these examples reduce confusion between related intents.
- [x] **Freeze [survey four](data/fourth-survey/) before scoring.** The 120 questions and separate reference key are frozen, with 20 questions per intent. Keep this set out of example selection and tuning.
- [x] **Run the [MiniLM benchmark](docs/FOURTH-SURVEY.md).** All 59 configurations used the same 120 questions.
- [x] **[Compare embedding models](docs/EMBEDDINGS.md).** Replay survey four with OpenAI embeddings and fixed settings.
- [ ] **Compare classifiers.** Hold retrieval fixed for local and OpenAI classifiers. Record quality, latency and cost.
