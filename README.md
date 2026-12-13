# eCommerce survey question clustering

A Python and Streamlit demo for finding survey questions that may measure the same thing. “Did your order arrive on time?” and “Was your delivery late?” both ask about a delivery deadline, even though a **Yes** answer means opposite things. A reviewer can inspect wording and answer scales before naming a group, splitting it, or marking a duplicate.

The app embeds question wording with `all-MiniLM-L6-v2`, then groups questions using cosine distance and complete-linkage agglomerative clustering. In the 12-question sample, a **0.30 distance cutoff** accepts four merges and leaves **eight groups**, including four singletons. The green branches show those four merges.

![Merge tree for the 12 sample questions, with four merges below the dashed 0.30 cutoff](examples/first-survey/merge-tree.svg)

[Repository guide](#repository-guide) · [Third survey results](#third-survey-results) · [Second survey results](#second-survey-results) · [Explore the experiments](#explore-the-experiments)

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

To contribute an independent judgment, fill in a copy of the [blind review sheet](data/second-survey/blind-review.csv) before opening the second-survey results.

## Third survey results

**Both methods that scored 18/18 on survey two scored 32/36 (88.9%) on fresh questions.** Each chose the correct topic for every question. They missed the same four specific intents. The flat hybrid centroid matched both on this survey.

The [third survey comparison](docs/THIRD-SURVEY.md) covers 56 fixed configurations. [Expand each run locally](examples/third-survey/index.html) to inspect its mistakes, or view the [metrics](examples/third-survey/metrics.csv) and [assignments](examples/third-survey/assignments.csv). The questions and reference labels were frozen before the run. Both surveys are synthetic.

## Second survey results

**Hybrid topic routing corrected one more question, taking the centroid method from 17/18 to 18/18.** On S11, adding 20% keyword similarity moved the question from Delivery to Refund. MiniLM then selected *Refund processing time*. Applying the same blend directly to all six intent centroids gave 16/18.

The available labels also mattered. With the original five intents, flat and routed MiniLM centroids each matched 15/18. Adding five synthetic examples for *Refund processing time* fixed S02 and S17 for both methods.

All rows use the same [18 questions](data/second-survey/blind-review.csv) and [author labels](data/second-survey/author-key.csv). The earlier [7/7 nearest-seed result](docs/SEED-EXPERIMENT.md) used a different test set from survey one. We had already studied survey two before writing the extra examples, so we tested the same settings on [fresh questions](docs/THIRD-SURVEY.md).

- **Exact accuracy** counts correct intent names. **Macro F1** gives each of the six reference intents equal weight. With five available intents, three questions have no matching label and the accuracy ceiling is 15/18.
- **Pair precision, recall and F1** measure which questions belong together across all 153 pairs. The reference groups contain 18 matching pairs. At the default cutoff of 0.30, clustering found just one of those pairs and made no incorrect merges.
- **Dashes** mark inapplicable or undefined values. Clustering produces numbered groups. The keywords-only run grouped no pairs, so precision is undefined.
- **Hybrid classifiers** use 80% MiniLM and 20% TF-IDF wherever they blend scores. [See all 25 routing runs](docs/HYBRID-ROUTING.md#what-changed) for the effect of changing the keyword weight.

| Method | Intents | Seeds per intent | Exact accuracy | Macro F1 | Pair precision | Pair recall | Pair F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Agglomerative · 0.30 default | — | — | — | — | 1.000 | 0.056 | 0.105 |
| Agglomerative · 0% keywords · 0.53 | — | — | — | — | 0.600 | 0.333 | 0.429 |
| Agglomerative · 10% keywords · 0.57 | — | — | — | — | 0.600 | 0.333 | 0.429 |
| Agglomerative · 20% keywords · 0.61 | — | — | — | — | 0.600 | 0.333 | 0.429 |
| Agglomerative · 30% keywords · 0.66 | — | — | — | — | 0.600 | 0.333 | 0.429 |
| Agglomerative · 50% keywords · 0.76 | — | — | — | — | 0.429 | 0.333 | 0.375 |
| Agglomerative · 100% keywords · 0.59 | — | — | — | — | — | 0.000 | 0.000 |
| Nearest seed | 5 | 1 | 14/18 (77.8%) | 0.721 | 0.571 | 0.889 | 0.696 |
| Hybrid | 5 | 1 | 12/18 (66.7%) | 0.610 | 0.429 | 0.667 | 0.522 |
| Hybrid + TinyBERT · top 3 overall | 5 | 1 | 8/18 (44.4%) | 0.425 | 0.185 | 0.278 | 0.222 |
| Hybrid + TinyBERT · per intent | 5 | 1 | 6/18 (33.3%) | 0.319 | 0.125 | 0.278 | 0.172 |
| Nearest seed | 5 | 3 | 13/18 (72.2%) | 0.663 | 0.483 | 0.778 | 0.596 |
| Flat centroid | 5 | 3 | 14/18 (77.8%) | 0.721 | 0.571 | 0.889 | 0.696 |
| Top-2 cosine average | 5 | 3 | 13/18 (72.2%) | 0.663 | 0.483 | 0.778 | 0.596 |
| Top-2 hybrid average | 5 | 3 | 11/18 (61.1%) | 0.574 | 0.370 | 0.556 | 0.444 |
| Hybrid + TinyBERT · per intent | 5 | 3 | 11/18 (61.1%) | 0.554 | 0.321 | 0.500 | 0.391 |
| Nearest seed | 5 | 5 | 13/18 (72.2%) | 0.663 | 0.483 | 0.778 | 0.596 |
| Flat centroid | 5 | 5 | 15/18 (83.3%) | 0.778 | 0.667 | 1.000 | 0.800 |
| Top-2 cosine average | 5 | 5 | 14/18 (77.8%) | 0.721 | 0.571 | 0.889 | 0.696 |
| Top-2 hybrid average | 5 | 5 | 14/18 (77.8%) | 0.721 | 0.571 | 0.889 | 0.696 |
| Hybrid + TinyBERT · per intent | 5 | 5 | 12/18 (66.7%) | 0.600 | 0.423 | 0.611 | 0.500 |
| Routed centroid | 5 | 5 | 15/18 (83.3%) | 0.762 | 0.625 | 0.833 | 0.714 |
| Routed Qwen 1.5B | 5 | 5 | 12/18 (66.7%) | 0.558 | 0.432 | 0.889 | 0.582 |
| Flat centroid | 6 | 5 | 17/18 (94.4%) | 0.943 | 0.842 | 0.889 | 0.865 |
| Routed centroid | 6 | 5 | 17/18 (94.4%) | 0.943 | 0.842 | 0.889 | 0.865 |
| Routed Qwen 1.5B | 6 | 5 | 11/18 (61.1%) | 0.511 | 0.350 | 0.778 | 0.483 |
| Top-2 cosine average | 6 | 5 | 17/18 (94.4%) | 0.943 | 0.842 | 0.889 | 0.865 |
| Routed top-2 cosine average | 6 | 5 | 16/18 (88.9%) | 0.886 | 0.700 | 0.778 | 0.737 |
| Flat hybrid centroid | 6 | 5 | 16/18 (88.9%) | 0.875 | 0.727 | 0.889 | 0.800 |
| Routed hybrid centroid | 6 | 5 | 18/18 (100.0%) | 1.000 | 1.000 | 1.000 | 1.000 |
| Top-2 hybrid average | 6 | 5 | 17/18 (94.4%) | 0.943 | 0.842 | 0.889 | 0.865 |
| Routed top-2 hybrid average | 6 | 5 | 17/18 (94.4%) | 0.943 | 0.842 | 0.889 | 0.865 |
| Hybrid route + MiniLM centroid | 6 | 5 | 18/18 (100.0%) | 1.000 | 1.000 | 1.000 | 1.000 |

### How to read the comparison

- **Clustering.** The number after each keyword weight is the distance cutoff selected on survey one. The app keeps its separate 0.30 default. [Clustering metrics](examples/hybrid-clustering/metrics.csv)
- **Retrieval.** Hybrid scores blend 80% MiniLM cosine with 20% TF-IDF cosine. The first TinyBERT run reranked the top three seeds overall. The later runs averaged TinyBERT scores for up to two hybrid matches per intent. With one seed per intent, the later setup scored all five seeds. [Retrieval predictions](examples/reranking/assignments.csv)
- **Few-shot classification.** A centroid averages normalized seed vectors before computing cosine similarity. Top-2 averages the two highest scores within each intent. With one seed, both cosine methods reduce to nearest seed. The table shows fixed seed sets. [Few-shot metrics](examples/few-shot/metrics.csv) · [Alternate seed sets](examples/few-shot/seed-choices.csv)
- **Routing.** A topic centroid chooses Delivery or Refund. Only intents within that topic reach the second stage. With six intents, the router sent S11 to Delivery. Of the 17 correctly routed questions, the centroid matched all 17 labels and Qwen2.5-1.5B-Instruct matched 11. [Routing metrics](examples/hierarchy/metrics.csv) · [Per-question decisions](examples/hierarchy/assignments.csv)
- **Hybrid routing.** The routed hybrid centroid uses keywords to choose both the topic and the intent. The final row uses keywords only for the topic. [Compare weights from 0% to 50%](docs/HYBRID-ROUTING.md) · [All metrics](examples/hybrid-routing/metrics.csv)

## Reproduce the comparisons

From the activated Python environment, run the scripts below to regenerate the reports. The first runs download MiniLM, TinyBERT and about 3 GB of Qwen weights. To check the saved results without downloading model weights, run only the final command.

```sh
python -m experiments.evaluate_hybrid
python -m experiments.evaluate_reranking
python -m experiments.evaluate_few_shot
python -m experiments.evaluate_hierarchy
python -m experiments.evaluate_hybrid_routing
python -m experiments.evaluate_third_survey
python -m unittest discover -v
```
