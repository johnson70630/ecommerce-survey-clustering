# Experiment guide

[Run the demo](../README.md#set-up-and-run) or follow the studies in order. Run each guide’s commands from the repository root. Open the HTML files in a local checkout to use the interactive controls.

[Full experiment walkthrough](WALKTHROUGH.md) · [MiniLM vs OpenAI](EMBEDDINGS.md) · [MiniLM across surveys](MINILM.md) · [Original 56 configurations](ALL-RESULTS.md)

| Study | Question | Saved walkthrough |
| --- | --- | --- |
| [1. Human expectations](MILESTONE-1.md) | Which questions measure the same event? | [First survey](../data/first-survey/questions.csv) |
| [2a. Unsupervised clustering](UNSUPERVISED.md) | How do complete linkage, average linkage and K-means group the same questions? | [Side-by-side assignments](../examples/unsupervised/assignments.csv) |
| [2b. Thresholds](MILESTONE-3.md) | Which merges should a reviewer accept? | [Merge tree](../examples/first-survey/merge-explorer.html) |
| [3. Nearest seed](SEED-EXPERIMENT.md) | Can one example per intent guide assignment? | [Seed similarities](../examples/first-survey/seed-explorer.html) |
| [4. Second survey](SECOND-SURVEY.md) | How well do the groups transfer to new questions? | [Pair and intent metrics](../examples/second-survey/evaluation-explorer.html) |
| [5. Hybrid search](HYBRID.md) | When do keyword overlap and reranking help? | [Score breakdown](../examples/second-survey/reranking/hybrid-mechanics.html) |
| [6. Few-shot classification](FEW-SHOT.md) | What changes with more examples? | [Compare five methods](../examples/second-survey/few-shot/compare.html) |
| [7. Hierarchy](HIERARCHY.md) | Does choosing a topic first improve accuracy? | [Trace a prediction](../examples/second-survey/hierarchy/index.html) |
| [8. Hybrid routing](HYBRID-ROUTING.md) | Where should the classifier use keywords? | [Compare keyword weights](../examples/second-survey/hybrid-routing/index.html) |
| [9. Third survey](THIRD-SURVEY.md) | Do the same settings work on another 36 questions? | [Compare 56 configurations](../examples/third-survey/index.html) |
| [10. Fourth survey](FOURTH-SURVEY.md) | How do the methods perform on the frozen 120 questions? | [MiniLM predictions](../examples/fourth-survey/minilm/review.csv) |
| [11. Embedding models](EMBEDDINGS.md) | What changes when we swap MiniLM for OpenAI? | [59 paired results](../examples/fourth-survey/comparison.csv) · [Changed labels](../examples/fourth-survey/changes.csv) |
| [12. Classifiers](CLASSIFIERS.md) | What changes when GPT-5.4 mini replaces Qwen on fixed routes? | [Review both decisions](../examples/fourth-survey/classifiers/review.csv) |

[Plan for 500,000 questions](500k-questions/README.md) · [Browse all outputs](../examples/) · [Run the experiments](../experiments/) · [Survey data](../data/)
