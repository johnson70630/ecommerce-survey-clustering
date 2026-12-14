# Does routing help classify survey questions?

[Open the four-step walkthrough locally](../examples/second-survey/hierarchy/index.html) to compare the same 18 questions through three paths. The saved view works offline. Choose **Original 5** or **Expanded 6** at any step.

**Adding the missing intent helped both centroid methods.** They made identical predictions with the expanded set. The LLM missed six questions after receiving the right topic and one after receiving the wrong topic.

## What went into the comparison

Each method sees the original wording. Answer scales and the reference key stay out of the inputs. The [five-example pool](FEW-SHOT.md) has 25 questions. Its three Delivery intents cover deadlines, elapsed time and package condition. Refund covers approval and receipt. The expanded set adds [five synthetic examples](../data/seeds/refund-time-seeds.csv) for refund processing time, changing both the available labels and the Refund topic centroid. Each reference intent belongs to exactly one topic.

1. **Flat centroid** scores all available intent centroids against the question with cosine similarity. We infer its topic from the winning label for evaluation.
2. **Routed centroid** first compares the question to the two topic centroids. Only intent centroids in the winning topic can win. All centroids are means of normalized MiniLM seed embeddings. A topic uses all seeds in that topic.
3. **Routed LLM** uses the same topic choice. Qwen2.5-1.5B-Instruct receives the eligible intent names, definitions and five example questions per intent. We score the next answer letter and choose the largest logit among the allowed letters. Softmax over those letters gives the displayed weights. They rank the options and do not measure the probability that the prediction is correct.

This experiment classifies questions locally. It makes no calls to commerce systems. The test uses a small, previously inspected survey with author labels and synthetic examples. Option order, prompt and model size are fixed. A fresh survey would help check how well these findings generalize.

## What happened

| Available intents | Method | Topic | Exact intent | Macro F1 | Pair precision | Pair recall | Pair F1 |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | Flat centroid | 15/18 | 15/18 | 0.778 | 0.667 | 1.000 | 0.800 |
| 5 | Routed centroid | 17/18 | 15/18 | 0.762 | 0.625 | 0.833 | 0.714 |
| 5 | Routed LLM | 17/18 | 12/18 | 0.558 | 0.432 | 0.889 | 0.582 |
| 6 | Flat centroid | 17/18 | 17/18 | 0.943 | 0.842 | 0.889 | 0.865 |
| 6 | Routed centroid | 17/18 | 17/18 | 0.943 | 0.842 | 0.889 | 0.865 |
| 6 | Routed LLM | 17/18 | 11/18 | 0.511 | 0.350 | 0.778 | 0.483 |

Exact intent accuracy covers the complete path. Macro F1 gives equal weight to each of the six reference intents, including the missing intent in the original run. Pair metrics check same-group decisions across 153 pairs. A pair can be correctly grouped even when the assigned name is wrong.

The evaluation counts each mistake once. First count missing labels, then incorrect topics with an available label, then incorrect intents inside a correct topic. Conditional accuracy uses only cases with an available label and a correct topic. For the expanded run the routed centroid got 17/17 of these right and the LLM got 11/17. The flat model has no routing stage, so its topic is descriptive.

### Three questions to replay

- **S02** measures the time between authorization and credit. With five labels the routed centroid gets the topic right but picks approval. With six, processing time wins at 0.684. Qwen still selects receipt. S17 shows a similar failure.
- **S11** asks about business days before money became available. With six intents Delivery wins the route 0.490 to 0.473. Both routed methods lose access to the correct intent. Flat centroid can still consider it, but elapsed delivery time scores 0.630 against 0.603 for refund processing time.
- **S03** asks whether an order arrived before the promised deadline. Routing chooses Delivery correctly. Qwen picks elapsed time, repeating the same error for S12 and S13. S16 is the remaining within-topic error, confusing approval with receipt.

## Reproduce

Use the Python environment in the [README](../README.md). The recorded run used Transformers 5.27.0 and PyTorch 2.15.0. The first model run downloads MiniLM and about 3 GB of Qwen weights. Qwen runs locally on CPU in float32. The model revision, instructions, prompts and predictions are in the [saved traces](../examples/second-survey/hierarchy/traces.json).

```sh
python -m experiments.evaluate_hierarchy
python -m unittest tests.test_hierarchy tests.test_few_shot
```

To regenerate only the offline page from the recorded data, run `python -c "from experiments.evaluate_hierarchy import OUTPUT, build_report; build_report(OUTPUT)"`.

[Metrics CSV](../examples/second-survey/hierarchy/metrics.csv) · [Predictions CSV](../examples/second-survey/hierarchy/assignments.csv) · [Evaluation code](../experiments/evaluate_hierarchy.py)
