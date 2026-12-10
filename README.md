# eCommerce survey question clustering

Run this standalone Streamlit demo to find survey questions that may measure the same thing. It embeds question wording with MiniLM and uses agglomerative clustering with cosine distance and complete linkage. A reviewer can inspect the original questions and answer scales, name or split groups, and mark duplicates.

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

## Explore the results

Read the [threshold evaluation](MILESTONE-3.md) for pairwise precision and recall, or the [labeled-seed experiment](SEED-EXPERIMENT.md) for an alternative that assigns questions to known groups.

For the second-survey test, complete the [blind review sheet](data/second-survey/blind-review.csv) before opening the [frozen-model comparison](SECOND-SURVEY.md).
