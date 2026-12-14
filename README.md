# eCommerce survey question clustering

Which survey questions measure the same thing? “Did your order arrive on time?” and “Was your delivery late?” share a deadline, even though **Yes** means the opposite in each. This Python demo groups questions, shows how the groups form and lets a reviewer name or split groups and flag duplicate questions in Streamlit.

[Run the demo](#set-up-and-run) · [Compare embeddings](#survey-comparison) · [Method diagrams](#how-each-method-works) · [Experiment walkthrough](docs/WALKTHROUGH.md) · [Repository guide](#repository-guide)

## Survey comparison

We ran **MiniLM** (`all-MiniLM-L6-v2`) and **OpenAI** (`text-embedding-3-large`) on the same [120 frozen questions](data/fourth-survey/). We kept the [configuration chosen on survey two](docs/ALL-RESULTS.md#selection-rule) for each of the 18 methods. These synthetic questions and their reference labels await independent human review.

- **Discovering groups** — K-means with six groups improved from **0.583 to 0.879 pair F1**. At the app’s fixed 0.30 cutoff, complete linkage dropped from 0.036 to 0.017 and left 96 questions on their own with OpenAI.
- **Assigning names** — Hybrid centroid improved from **97 to 113 correct out of 120**. Changing the embedding model fixed 17 labels and introduced one new error. [See two worked examples](docs/EMBEDDINGS.md#two-questions-that-changed)

**Pair F1** measures which questions belong together. **Accuracy** measures correct intent names, so it is blank for numbered clusters. Δ pp is the change in accuracy in percentage points before rounding. Select a method for its diagram.

<!-- comparison:start -->

| Method | Setup | MiniLM accuracy | OpenAI accuracy | Δ pp | MiniLM pair F1 | OpenAI pair F1 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| [Agglomerative clustering](#agglomerative-clustering) | k=6 | — | — | — | 0.507 | 0.755 |
| [Average linkage](#average-linkage) | k=6 | — | — | — | 0.521 | 0.570 |
| [K-means](#k-means) | k=6 | — | — | — | 0.583 | 0.879 |
| [Hybrid clustering](#hybrid-clustering) | 20% · 0.61 | — | — | — | 0.217 | 0.262 |
| [Nearest seed](#nearest-seed) | 5 × 1 | 65.8% | 74.2% | +8.3 | 0.524 | 0.651 |
| [Hybrid retrieval](#hybrid-retrieval) | 5 × 1 · 20% | 61.7% | 64.2% | +2.5 | 0.481 | 0.531 |
| [Global reranking](#global-reranking) | 5 × 1 · 20% | 57.5% | 59.2% | +1.7 | 0.459 | 0.473 |
| [Per-intent reranking](#per-intent-reranking) | 5 × 5 · 20% | 65.8% | 65.0% | -0.8 | 0.529 | 0.522 |
| [Flat centroid](#flat-centroid) | 6 × 5 | 84.2% | 93.3% | +9.2 | 0.711 | 0.874 |
| [Hybrid centroid](#hybrid-centroid) | 6 × 5 · 10% | 80.8% | 94.2% | +13.3 | 0.663 | 0.895 |
| [Top two](#top-two) | 6 × 5 | 86.7% | 93.3% | +6.7 | 0.751 | 0.870 |
| [Hybrid top two](#hybrid-top-two) | 6 × 5 · 20% | 85.8% | 90.0% | +4.2 | 0.751 | 0.812 |
| [Routed centroid](#routed-centroid) | 6 × 5 | 83.3% | 93.3% | +10.0 | 0.696 | 0.874 |
| [Routed hybrid centroid](#routed-hybrid-centroid) | 6 × 5 · 20% | 81.7% | 91.7% | +10.0 | 0.680 | 0.850 |
| [Hybrid routing only](#hybrid-routing-only) | 6 × 5 · 20% | 83.3% | 92.5% | +9.2 | 0.696 | 0.858 |
| [Routed top two](#routed-top-two) | 6 × 5 | 85.8% | 93.3% | +7.5 | 0.740 | 0.870 |
| [Routed hybrid top two](#routed-hybrid-top-two) | 6 × 5 · 20% | 83.3% | 90.8% | +7.5 | 0.704 | 0.829 |
| [Routed Qwen](#routed-qwen) | 5 × 5 | 60.0% | 61.7% | +1.7 | 0.562 | 0.600 |

<!-- comparison:end -->

For classifiers, setup shows **intents × examples per intent**. A percentage gives the TF-IDF weight. Hybrid clustering uses 20% keywords and a distance cutoff of 0.61. Five-intent methods lack *Refund processing time*, limiting accuracy to 83.3%. TinyBERT and Qwen stayed fixed during the embedding comparison.

[All 59 paired results](examples/fourth-survey/comparison.csv) · [Changed predictions](examples/fourth-survey/changes.csv) · [Embedding study](docs/EMBEDDINGS.md) · [MiniLM across surveys](docs/MINILM.md) · [Original 56 runs](docs/ALL-RESULTS.md)

**Separate classifier comparison.** With the OpenAI topic routes fixed and all six intents available, GPT-5.4 mini matched 119/120 labels, Qwen matched 64/120 and routed centroid matched 112/120. The table above keeps the original five-intent Qwen setting for the embedding comparison. [Compare both classifier settings](docs/CLASSIFIERS.md)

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

The app uses MiniLM locally and needs no API key. For a terminal run, use `python pipeline.py data/first-survey/questions.csv`.

## Worked example

1. Leave the distance threshold at **0.30**. The sample produces eight groups. Q01 (“Did your order arrive on time?”) and Q03 (“Did your order arrive by the promised date?”) share group 1. Q04 asks how many days delivery took and appears on its own.
2. Open **Human review**, choose **Start review at this threshold**, and select **Group 1**. Enter **Delivery deadline** and click **Save group name**. The name describes the measurement both questions share.
3. Click **Download human review CSV**. In `human-review.csv`, Q01 and Q03 both have `group_name` set to `Delivery deadline`. The export also records the starting threshold and group, the reviewed group, and any duplicate reference by ID. Download this file to keep decisions beyond the browser session.
4. On **Model suggestions**, choose **Download model suggestions CSV** to save the current threshold and suggested group for each question. Then try **0.40**. Q04 joins Q01 and Q03, and the membership-change table shows the move. The review you started still uses the 0.30 snapshot.

The two files from the verified sample run are available to inspect. [Model suggestions](examples/first-survey/worked-review/model-suggestions.csv) · [Human review](examples/first-survey/worked-review/human-review.csv)

## Repository guide

| Location | What you’ll find |
| --- | --- |
| [app.py](app.py) · [pipeline.py](pipeline.py) | Streamlit review and the standalone CSV pipeline |
| [data/](data/) | Four surveys, reference keys, freeze manifests and labeled examples |
| [examples/](examples/) | Saved results by survey, offline walkthroughs and method diagrams |
| [docs/](docs/) | Experiment guide, [full walkthrough](docs/WALKTHROUGH.md) and evaluation reports |
| [experiments/](experiments/) | Evaluation commands and [report generators](experiments/reports/) |
| [tests/](tests/) | Data integrity, metrics, links and reproducibility checks |

## Reproduce the comparisons

Run these commands from the repository root after setup. They use saved predictions and require no model downloads or API calls.

```sh
python -m experiments.reports.embedding_comparison
python -m experiments.reports.comparison
python -m unittest discover -v
```

[Reproduce model runs](experiments/README.md) · [OpenAI setup and costs](docs/EMBEDDINGS.md#reproduce-the-comparison) · [Browse offline examples](examples/README.md)

## How each method works

The first four diagrams show how groups form. The remaining diagrams follow a question such as “Was the carton torn?” as a classifier chooses among named intents. MiniLM illustrates the embedding step. The OpenAI replay replaces that step and keeps each method’s other settings fixed.

### Unsupervised clustering

The app discovers the number of groups using a distance cutoff. In the fixed-count experiments, we supplied five groups for survey one and six for surveys two through four. [Compare the first three surveys](docs/UNSUPERVISED.md)

### Agglomerative clustering

Agglomerative clustering is bottom-up hierarchical clustering. Each question starts alone. Each merge joins two groups, forming a tree that can be cut at a distance or a desired group count.

The app embeds question wording with `all-MiniLM-L6-v2`, then groups questions using cosine distance and complete-linkage agglomerative clustering. In the 12-question sample, a **0.30 distance cutoff** accepts four merges and leaves **eight groups**, including four singletons. The green branches show those four merges.

![Merge tree for the 12 sample questions, with four merges below the dashed 0.30 cutoff](examples/first-survey/merge-tree.svg)

Complete linkage checks the farthest pair across two groups. The groups can merge only when that distance falls below the cutoff. [Step through the merges](examples/first-survey/merge-explorer.html) · [Compare results](#survey-comparison)

### Average linkage

Complete linkage uses the **largest** distance between members of two groups. Average linkage uses the **mean** of all those distances. In this example the two rules disagree about which question should join A and B next.

![Complete linkage picks D while average linkage picks C for the same candidate distances](examples/methods/average-linkage.svg)

### K-means

Start with K centers, assign each question to its nearest center, then move each center to the mean of its members. Repeat until stable. The diagram uses two centers for clarity. K-means learns its centers from the questions being grouped.

![K-means assigns questions to centers and moves each center to the mean of its group](examples/methods/k-means.svg)

<!-- diagrams:start -->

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

<!-- diagrams:end -->

## To do

- [ ] **Test intent definitions in hybrid centroid classification.** Embed each intent’s definition and combine its similarity to the question with the existing seed and keyword scores. Compare against the current baseline on fresh questions, especially those that distinguish refund approval, receipt and processing time.
- [ ] **Add hard negative examples for each intent.** Choose questions that sound similar but measure different events. For example, “Was your refund approved?” is a hard negative for *Refund received*. Test whether these examples reduce confusion between related intents.
- [x] **Freeze [survey four](data/fourth-survey/) before scoring.** The 120 questions and separate reference key are frozen, with 20 questions per intent. Keep this set out of example selection and tuning.
- [x] **Run the [MiniLM benchmark](docs/FOURTH-SURVEY.md).** All 59 configurations used the same 120 questions.
- [x] **[Compare embedding models](docs/EMBEDDINGS.md).** Replay survey four with OpenAI embeddings and fixed settings.
- [x] **[Compare classifiers](docs/CLASSIFIERS.md).** Keep the OpenAI topic routes and prompts fixed for Qwen and GPT-5.4 mini.
