# Reproduce the experiments

Use the [project environment](../README.md#set-up-and-run) and run commands from the repository root. The Streamlit app runs independently. Inputs live in [data](../data/) and saved reports in [examples](../examples/).

## Rebuild reports offline

These commands use saved predictions. The first compares the two survey-four runs. The second regenerates the README table, historical tables and method diagrams. The tests check that the saved results agree with the predictions.

```sh
python -m experiments.reports.embedding_comparison
python -m experiments.reports.comparison
python -m unittest discover -v
```

## Run the local models

The following commands regenerate the main experiments in dependency order and overwrite their saved outputs. The first run downloads MiniLM, TinyBERT and about 3 GB of Qwen weights. The survey-three and survey-four replays reuse the earlier settings.

```sh
python -m experiments.evaluate_unsupervised
python -m experiments.evaluate_hybrid
python -m experiments.evaluate_reranking
python -m experiments.evaluate_few_shot
python -m experiments.evaluate_hierarchy
python -m experiments.evaluate_hybrid_routing
python -m experiments.evaluate_third_survey
python -m experiments.evaluate_fourth_survey
```

The introductory studies have their own instructions for [thresholds](../docs/MILESTONE-3.md), [seed selection](../docs/SEED-EXPERIMENT.md) and [survey two](../docs/SECOND-SURVEY.md).

## Optional OpenAI replay

Read the [request scope, cost and setup](../docs/EMBEDDINGS.md#reproduce-the-comparison) before running `python -m experiments.evaluate_openai`. A cache miss sends 150 texts to OpenAI and can incur charges. The [OpenAI results](../examples/fourth-survey/openai/) are separate from the [MiniLM baseline](../examples/fourth-survey/minilm/). After inference, rerun the offline commands above.

[Shared paths](paths.py) · [Reporting code](reports/) · [HTML templates](reports/templates/) · [Experiment walkthrough](../docs/WALKTHROUGH.md)
