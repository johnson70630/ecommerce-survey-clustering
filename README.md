# eCommerce survey question clustering

A Python and Streamlit demo for finding survey questions that may measure the same thing. “Did your order arrive on time?” and “Was your delivery late?” both ask about a delivery deadline, even though a **Yes** answer means opposite things. A reviewer can inspect wording and answer scales before naming a group, splitting it, or marking a duplicate.

The app embeds question wording with `all-MiniLM-L6-v2`, then groups questions using cosine distance and complete-linkage agglomerative clustering. In the 12-question sample, a **0.30 distance cutoff** accepts four merges and leaves **eight groups**, including four singletons. The green branches show those four merges.

![Merge tree for the 12 sample questions, with four merges below the dashed 0.30 cutoff](examples/merge-tree.svg)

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

The app opens with 12 sample questions. To try your own, upload a CSV with columns `id`, `question`, and `answer_scale`. Use a unique text ID for each question and fill in all three fields. [Sample CSV](data/questions.csv)

## Worked example

1. Leave the distance threshold at **0.30**. The sample produces eight groups. Q01 (“Did your order arrive on time?”) and Q03 (“Did your order arrive by the promised date?”) share group 1. Q04 asks how many days delivery took and appears on its own.
2. Open **Human review**, choose **Start review at this threshold**, and select **Group 1**. Enter **Delivery deadline** and click **Save group name**. The name describes the measurement both questions share.
3. Click **Download human review CSV**. In `human-review.csv`, Q01 and Q03 both have `group_name` set to `Delivery deadline`. The export also records the starting threshold and group, the reviewed group, and any duplicate reference by ID. Download this file to keep decisions beyond the browser session.
4. On **Model suggestions**, choose **Download model suggestions CSV** to save the current threshold and suggested group for each question. Then try **0.40**. Q04 joins Q01 and Q03, and the membership-change table shows the move. The review you started still uses the 0.30 snapshot.

The two files from the verified sample run are available to inspect. [Model suggestions](examples/worked-review/model-suggestions.csv) · [Human review](examples/worked-review/human-review.csv)

## Explore the experiments

The Streamlit app discovers groups from wording. A separate experiment starts with five named example questions (seeds) and assigns each new question the label of its closest seed. The saved HTML explorers open directly in a browser after cloning the repository.

| Question | Walkthrough | Evidence |
| --- | --- | --- |
| Which questions merge when the cutoff changes? | [Step through the merge tree](examples/merge-explorer.html) | [Threshold evaluation](MILESTONE-3.md) |
| Which labeled example wins for each new question? | [Inspect all five seed similarities](examples/seed-explorer.html) | [Seven held-out assignments](SEED-EXPERIMENT.md) |
| How do both methods perform on a second survey? | [Explore the metric calculations](examples/evaluation-explorer.html) | [Second-survey comparison](SECOND-SURVEY.md) |
| Does keyword overlap improve clustering? | [Compare six keyword weights](HYBRID.md#hybrid-clustering) | [Clustering scores](examples/hybrid-clustering/metrics.csv) |
| How do keyword matches and embeddings combine? | [Adjust the weights and inspect TinyBERT](examples/hybrid-mechanics.html) | [Follow one question through both models](HYBRID.md#how-the-scores-work) |
| When does the reranker change a correct answer? | [Replay retrieval and reranking](examples/reranking-explorer.html) | [Worked example and results](HYBRID.md#hybrid-retrieval-and-reranking) |

To contribute an independent judgment, fill in a copy of the [blind review sheet](data/second-survey/blind-review.csv) before opening the second-survey results.

<details>
<summary>What changed on the second survey?</summary>

Nearest seed assigned the expected group name to **7 of 7** held-out questions in the first survey and **14 of 18** newly worded questions in the second. The second survey included three refund-processing-time questions, a measure with no seed. All three received the label *Elapsed delivery time*. These figures measure exact group-name accuracy on small demo datasets using the author's reference groups. The comparison also reports pairwise precision and recall for both methods.

On the second survey, hybrid retrieval selected **12 of 18** correct names. Its top three candidates included the right label for all 15 questions with a known group. TinyBERT reranking selected **8 of 18** correct names. [Reproduce both experiments](HYBRID.md)

</details>
