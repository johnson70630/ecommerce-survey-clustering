# From survey questions to intent classification

[Run the demo](../README.md#set-up-and-run) · [Compare embeddings](EMBEDDINGS.md) · [Earlier results](#the-final-comparison) · [Original 56 runs](ALL-RESULTS.md)

“Was your refund approved?” and “Did the money reach your account?” both sound like refund questions. A customer can answer **yes** to the first and **no** to the second. That gap between what sounds related and what measures the same event motivated this project.

We began with **clustering**, where the model discovers groups. Once we supplied labeled examples, we were doing **classification**, where the model chooses an existing label. We first kept MiniLM fixed and changed how we used its vectors, represented each group and selected eligible labels. Finally, we kept the methods fixed and switched encoders.

| Stage | Questions | What we wanted to learn |
| --- | ---: | --- |
| [Survey one](#survey-one) | 12 | Can we discover five groups and review the result? |
| [Survey two](#survey-two) | 18 | What breaks on new wording and a sixth category? |
| [Hybrid search](#hybrid-search) | Same 18 | Do keywords and reranking improve the decisions? |
| [Few-shot classification](#few-shot-classification) | Same 18 | How should we combine several examples per category? |
| [Hierarchical classification](#hierarchical-classification) | Same 18 | Does choosing a topic first help? |
| [Survey three](#survey-three) | 36 | Do the two perfect 20% hybrid routing runs repeat? |
| [Survey four](FOURTH-SURVEY.md) | 120 · frozen | How do all 59 MiniLM configurations compare on the same questions? |
| [Embedding models](#switching-embedding-models) | Same 120 | What changes when we replace MiniLM with OpenAI embeddings? |

**How to read the evidence.** All surveys are synthetic. The author supplied the reference labels. The tables report saved runs. The method diagrams use “Was the carton torn?” to illustrate the structure and show only a subset of the competing intents. Open linked HTML files in a local checkout for interactive controls. The diagrams and CSVs are readable directly on GitHub.

## Survey one

### 1. Define a good cluster

We started with a rule a person could apply before seeing any model output. Each group should have a name that describes one specific event or attribute measured by every question in it.

| Expected measurement | Question IDs | Example |
| --- | --- | --- |
| Arrival by promised date | Q01, Q02, Q03 | Did your order arrive on time? |
| Elapsed delivery time | Q04 | How many days passed between placing your order and receiving it? |
| Package condition | Q05, Q06, Q07 | Was the outer packaging damaged when it arrived? |
| Refund approval | Q08, Q09 | Was your refund approved? |
| Refund received | Q10, Q11, Q12 | Did the money reach your account? |

**Same measurement, opposite answers.** Q01 asks whether the order arrived on time. Q02 asks “Was your delivery late?” A delivery one day late gives **no** to Q01 and **yes** to Q02. Group the questions together and flag the answer direction before combining responses.

**One topic, different events.** Q08 concerns the merchant’s decision. Q10 concerns the customer’s balance. Approval can happen days before receipt. Keep them separate even when both use Yes / No scales.

[Original questions and answer scales](../data/first-survey/questions.csv) · [Initial design and expected groups](MILESTONE-1.md)

### 2. Discover groups with agglomerative clustering

The [Python pipeline](../pipeline.py) reads the CSV with pandas, preserves IDs, wording and answer scales, and encodes only the question wording. The sentence transformer `all-MiniLM-L6-v2` produces a 384-dimensional vector for each question.

```mermaid
flowchart LR
    A[Question wording] --> B[MiniLM vectors]
    B --> C[Cosine distances]
    C --> D[Complete linkage]
    D --> E[Numbered groups]
    E --> F[Human review]
```

We used scikit-learn’s agglomerative clustering. Each question starts alone. At each step, the closest two groups merge if their distance falls below the cutoff. We let the cutoff determine the group count and allowed singletons.

**Cosine distance** is one minus cosine similarity. Q01 and Q02 have similarity 0.722, giving distance 0.278. Why did they still end up apart at cutoff 0.30?

**Complete linkage** checks the farthest pair across the two proposed groups. Imagine A and B have distance 0.20 and merge first. If C is 0.25 from B and 0.45 from A, the distance to the combined group is the larger value, 0.45. C stays separate at 0.30. In our run Q01 joined Q03 first, so Q02 had to be close enough to both.

![Merge tree with the four accepted joins and the dashed cutoff at 0.30](../examples/first-survey/merge-tree.svg)

We initially tried [0.40](../examples/first-survey/suggestions-threshold-0.40.csv). It produced six groups and put the day-count question Q04 with deadline questions Q01 and Q03. The eventual app default, [0.30](../examples/first-survey/worked-review/model-suggestions.csv), produced **eight groups** against our five expected measurements.

| Group | Members | Group | Members |
| ---: | --- | ---: | --- |
| 1 | Q01, Q03 | 5 | Q07 |
| 2 | Q02 | 6 | Q08, Q09 |
| 3 | Q04 | 7 | Q10 |
| 4 | Q05, Q06 | 8 | Q11, Q12 |

The numbers identify membership. A reviewer supplies the name. [Step through the merges](../examples/first-survey/merge-explorer.html).

#### What if we specify the group count?

We added this comparison later and place it here because all three methods work without labeled seeds. We used the same normalized MiniLM vectors for each method within each survey. We supplied K = 5 for survey one and K = 6 for surveys two and three, based on the survey designs. The app’s original cutoff remains a separate baseline.

**Complete linkage** can stop when K groups remain. **Average linkage** changes how we choose each merge. It averages every distance across the two proposed groups. A single distant pair therefore has less influence.

![Complete and average linkage choose different neighbors for the same group](../examples/methods/average-linkage.svg)

**K-means** starts with K centers, assigns each question to its nearest center and updates each center to the mean of its members. It can reassign a question on the next pass. An agglomerative merge is permanent.

![Points move into groups as K-means updates the centers](../examples/methods/k-means.svg)

On survey one, K-means grouped Q01, Q02 and Q03 together, recovering the opposite wording of “Was your delivery late?” It also pulled in Q04, which measures elapsed days. Getting five groups did not guarantee five correct measurements.

| Pair F1 on all pairs | Survey one | Survey two | Survey three |
| --- | ---: | ---: | ---: |
| Complete linkage with the app cutoff | 0.571 | 0.105 | 0.043 |
| Complete linkage at K | 0.545 | **0.522** | **0.532** |
| Average linkage at K | 0.545 | **0.522** | 0.452 |
| K-means | **0.762** | 0.486 | 0.450 |

[Inspect the group memberships and trade-offs](UNSUPERVISED.md). If we do not know K, we still need a way to decide where to stop merging. That was the question behind the original threshold study.

### 3. Choose a cutoff and measure the trade-off

We labeled [19 question pairs](../data/first-survey/labeled_pairs.csv) within the three subject areas. Ten should be together and nine separate. We tried 51 cutoffs from 0.30 to 0.80 in steps of 0.01.

| Human judgment | Model groups the pair | Model separates the pair |
| --- | --- | --- |
| Together | True positive (TP) | False negative (FN) |
| Separate | False positive (FP) | True negative (TN) |

- **Precision** asks how many of the predicted matches were correct. Use `TP / (TP + FP)`.
- **Recall** asks how many expected matches the model recovered. Use `TP / (TP + FN)`.
- **F1** balances the two. Use `2 × TP / (2 × TP + FP + FN)`.

| Cutoff | Incorrect merges | Missed matches | Precision | Recall | Pair F1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.30 | 0 | 6 | 100% | 40% | 0.571 |
| 0.40 | 2 | 4 | 75% | 60% | 0.667 |
| 0.50 | 6 | 4 | 50% | 60% | 0.545 |
| 0.51 | 7 | 2 | 53.3% | 80% | 0.640 |
| 0.53 | 9 | 0 | 52.6% | 100% | 0.690 |

At 0.53 the model put every labeled pair together, including all nine pairs we wanted separate. For the review app we minimized total errors, then incorrect merges, then the cutoff. Both 0.30 and 0.40 got 13 of 19 right. **We chose 0.30** because it avoided both incorrect merges involving Q04. The cost was missing two additional packaging matches.

[All 51 thresholds](../examples/first-survey/threshold-metrics.csv) · [Pair-by-pair decisions](../examples/first-survey/threshold-evaluation.csv) · [Threshold study](MILESTONE-3.md)

### 4. Give the classifier one labeled example per intent

Could a person label a few questions and let the model suggest names for the rest? We chose one example, called a **seed**, for each category.

| Seed | Original wording | Label |
| --- | --- | --- |
| Q01 | Did your order arrive on time? | Arrival by promised date |
| Q04 | How many days passed between placing your order and receiving it? | Elapsed delivery time |
| Q05 | Was the outer packaging damaged when it arrived? | Package condition |
| Q08 | Was your refund approved? | Refund approval |
| Q11 | Has the refund appeared in your account? | Refund received |

![Nearest seed copies the label of the closest individual example](../examples/methods/nearest-seed.svg)

For each new question we computed its cosine similarity to all five seeds and copied the closest seed’s label. The label text itself did not enter the calculation. There was no 0.30 cutoff. A question always received a label, even when all matches were weak.

| Held-out question | Closest seed | Cosine | Assigned intent |
| --- | --- | ---: | --- |
| Q02 | Q01 | 0.722 | Arrival by promised date |
| Q03 | Q01 | 0.783 | Arrival by promised date |
| Q06 | Q05 | 0.702 | Package condition |
| Q07 | Q05 | 0.631 | Package condition |
| Q09 | Q08 | 0.838 | Refund approval |
| Q10 | Q11 | 0.696 | Refund received |
| Q12 | Q11 | 0.793 | Refund received |

**All seven labels were correct.** Q02 could now match Q01 directly. It no longer had to satisfy a distance rule against every member of Q01’s cluster. Seven questions from the same sample gave us a reason to try a fresh survey.

[Seed assignments](../examples/first-survey/seed-assignments.csv) · [Compare the two evaluation scopes](SEED-EXPERIMENT.md) · [Explore each seed match](../examples/first-survey/seed-explorer.html)

### 5. Let a person review the suggestions

We built a Streamlit interface around the original clustering pipeline. The classification experiments run separately.

```mermaid
flowchart LR
    A[CSV] --> B[Suggested groups]
    B --> C[Adjust cutoff]
    C --> D[Start review]
    D --> E[Name or split groups]
    E --> F[Mark duplicates]
    B --> G[Suggestions CSV]
    F --> H[Human review CSV]
```

Try the [worked example](../README.md#worked-example). Start a review at 0.30, name the Q01/Q03 group *Delivery deadline*, then move the model cutoff to 0.40. Q04 joins the model group while the review keeps its original membership. We verified IDs, visible singletons, renaming, splitting, duplicate decisions and the two exports.

[Model export](../examples/first-survey/worked-review/model-suggestions.csv) · [Human review export](../examples/first-survey/worked-review/human-review.csv)

## Survey two

### 6. Test the original methods on fresh wording

We froze [18 questions](../data/second-survey/blind-review.csv) and their [reference labels](../data/second-survey/author-key.csv) before inference. There were three questions per intent. The sixth intent, **Refund processing time**, had no seed.

> **S02** — How long did you wait from the moment the shop authorized repayment until the credit posted?

The model picked Q04, the delivery-duration seed. Both ask about waiting. Only one asks about a refund. The five-label classifier could score at most 15/18.

| Method | Exact names | Pair precision | Pair recall | Pair F1 | Adjusted Rand index |
| --- | ---: | ---: | ---: | ---: | ---: |
| Agglomerative at 0.30 | — | 100% | 5.6% | 0.105 | 0.094 |
| Nearest seed | 14/18 | 57.1% | 88.9% | 0.696 | 0.645 |

Clustering formed one pair, S02 and S17, and left 16 singletons. That single correct pair explains its perfect precision. The adjusted Rand index measures agreement between partitions after accounting for chance. Both it and pair F1 ignore group names.

#### Where did the 28 predicted pairs come from?

A group with *n* questions contains *n × (n − 1) / 2* unordered pairs. The 18 questions make 153 pairs. The six reference groups of three give us 18 expected matches.

| Nearest-seed group | Members | Predicted pairs | Correct pairs |
| --- | --- | ---: | ---: |
| Package condition | S01, S10, S18 | 3 | 3 |
| Elapsed delivery time | S02, S05, S07, S11, S15, S17 | 15 | 6 |
| Arrival by promised date | S03, S12, S13 | 3 | 3 |
| Refund approval | S04, S16 | 1 | 1 |
| Refund received | S06, S08, S09, S14 | 6 | 3 |
| **Total** | | **28** | **16** |

The six-question duration group mixed three delivery waits with three refund waits. The three pairs within each trio were correct, including the refund trio with the wrong group name. The 3 × 3 cross-links created nine false positives. S09, an approval question placed with three receipt questions, added three more.

That gives **16 TP, 12 FP, 2 FN and 123 TN**. Precision was 16/28 = 57.1%, recall was 16/18 = 88.9%, and F1 was 32/46 = 0.696. The two missed pairs were S09 with S04 and S16.

#### How sensitive was the result?

- **Naming.** Nearest seed correctly labeled 14 of the 15 questions with a known intent. It missed all three questions about the new intent. Macro F1, the average of the six intent F1 scores with equal weight, was 0.721.
- **Seed choice.** All 54 possible choices of one seed per known group from survey one gave 11 to 14 correct names. The median was 13.
- **Review coverage.** We simulated automatically accepting a prediction only if its best similarity reached a minimum. This rule controls review workload. It is separate from the clustering cutoff.

| Minimum similarity | Auto-accepted | Correct among accepted | Sent to review | Errors sent to review |
| ---: | ---: | ---: | ---: | ---: |
| 0.00 | 18 | 14 | 0 | 0 |
| 0.50 | 13 | 10 | 5 | 1 |
| 0.60 | 5 | 4 | 13 | 3 |
| 0.70 | 0 | 0 | 18 | 4 |

At 0.60, a reviewer would see 13 questions and catch three of the four errors if they corrected every flagged mistake. One mistake would still pass automatically.

[Assignments](../examples/second-survey/assignments.csv) · [All 153 pairs](../examples/second-survey/pairs.csv) · [Interactive evaluation](../examples/second-survey/evaluation-explorer.html) · [Study protocol](SECOND-SURVEY.md)

## Hybrid search

### 7. Blend keywords and embeddings before clustering

We tried two ways of measuring similarity. MiniLM represents meaning. TF-IDF gives words a weight based on how often they appear in a text and how rare they are in the fitted collection. Both produce vectors we can compare with cosine similarity.

```text
hybrid similarity = (1 − w) × MiniLM cosine + w × TF-IDF cosine
distance          = 1 − hybrid similarity
```

Here *w* is the keyword weight. At 20%, the semantic part contributes 80% of the blend.

![The two similarities feed a distance calculation and a complete-linkage merge tree](../examples/methods/hybrid-clustering.svg)

For clustering, we compared every pair of questions, fitting TF-IDF within each survey. Changing the blend changes the distance scale. We calibrated a cutoff for each weight on **all 66 pairs from survey one**, maximizing pair F1 and breaking ties by fewer false positives and then a lower cutoff. This is a different calibration exercise from the earlier 19-pair review study.

| Keyword weight | Cutoff from survey one | Correct pairs on survey two | Extra pairs | Pair F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0% | 0.53 | 6 | 4 | 0.429 |
| 10% | 0.57 | 6 | 4 | 0.429 |
| 20% | 0.61 | 6 | 4 | 0.429 |
| 30% | 0.66 | 6 | 4 | 0.429 |
| 50% | 0.76 | 6 | 8 | 0.375 |
| 100% | 0.59 | 0 | 0 | 0.000 |

Changing the semantic cutoff alone raised pair F1 from 0.105 to 0.429. Keyword weights up to 30% tied that result. The keywords-only run made no merges, so its precision is undefined.

[Clustering results](../examples/second-survey/hybrid-clustering/metrics.csv) · [Inspect the pair similarities](../examples/second-survey/hybrid-clustering/pair-scores.csv)

### 8. Use the blend to retrieve a labeled seed

Now each incoming question competed against the original five seeds. We fitted TF-IDF on the seeds alone and transferred the label of the highest blended match.

![MiniLM and TF-IDF compare each seed with the new question before ranking](../examples/methods/hybrid-retrieval.svg)

> **S07** — For how many nights after submitting the purchase did you still have to wait for the parcel?

| Candidate | MiniLM | TF-IDF | 80/20 blend |
| --- | ---: | ---: | ---: |
| Q01 · Delivery deadline | 0.592 | 0.523 | **0.578** |
| Q04 · Delivery duration | **0.692** | 0.000 | 0.554 |

The question asks about duration. MiniLM favored Q04. The only word in S07 that survived the five-seed vocabulary was **“did”**. Q01 shared it. That keyword contribution of about 0.105 flipped the winner. Across survey two the number of correct names fell from 14 to 12.

### 9. Rerank the global shortlist

Could a model that reads both texts together repair those mistakes? MiniLM encodes each text separately. The cross-encoder `cross-encoder/stsb-TinyBERT-L4` reads a question and a candidate seed together.

```mermaid
flowchart LR
    A[Question] --> B[MiniLM vector]
    C[Seed] --> D[MiniLM vector]
    B --> E[Cosine similarity]
    D --> E
    F[Question and seed together] --> G[TinyBERT] --> H[Pair score]
```

We kept the three best hybrid matches across all labels, rescored those three pairs with TinyBERT and used the highest new score. A seed outside the shortlist could no longer win.

![The global reranker reads three shortlisted question and seed pairs](../examples/methods/global-reranking.svg)

TinyBERT recovered S07. It also lost five correct answers. Consider **S03**.

> By the end of the delivery window shown at checkout, was the parcel already in your hands?

| Candidate | Hybrid score | TinyBERT score |
| --- | ---: | ---: |
| Arrival by promised date | **0.435** | 0.191 |
| Package condition | 0.401 | **0.343** |
| Elapsed delivery time | 0.395 | 0.257 |

The correct deadline seed fell from first to third. Compare ranks within each column because the scores use different scales.

| Five-label method | Correct | Accuracy | Pair F1 |
| --- | ---: | ---: | ---: |
| Nearest seed | 14/18 | 77.8% | 0.696 |
| Hybrid retrieval | 12/18 | 66.7% | 0.522 |
| Hybrid retrieval + global TinyBERT | 8/18 | 44.4% | 0.222 |

A general sentence similarity model can favor a related sentence that asks about a different measurement. The observed rank changes tell us which decisions changed. They cannot establish which words caused TinyBERT to change them.

[Trace S07 through both models](../examples/second-survey/reranking/hybrid-mechanics.html) · [Replay the S03 ranking](../examples/second-survey/reranking/reranking-explorer.html) · [All candidates](../examples/second-survey/reranking/candidates.csv) · [Hybrid study](HYBRID.md)

## Few-shot classification

### 10. Represent each category with several examples

Perhaps one example was too narrow. We expanded the original five categories to five seeds each. *Refund approval* now included approval, denial, acceptance of a claim and agreement to return money. We evaluated fixed sets of one, three and five examples per category on the same 18 questions.

**Nearest seed with multiple examples.** Search all examples together. The single strongest match decides the label. A particularly good paraphrase can help, and one misleading example can outweigh the rest.

**Flat centroid.** Normalize each MiniLM vector, average the vectors within each intent, then compare the question with each mean vector using cosine similarity. Every seed contributes to its intent’s center.

![Five seeds form a single centroid per intent](../examples/methods/flat-centroid.svg)

**Top two.** Compare individual examples first. Take the two highest cosine scores in each intent and average them. With a single example, use its score.

![Only the two closest examples in each intent contribute to the average](../examples/methods/top-two.svg)

**Hybrid top two.** Blend semantic and keyword similarities for each seed before selecting the two strongest matches per intent.

![The hybrid ranking determines which two examples to keep in each group](../examples/methods/hybrid-top-two.svg)

**Per-intent reranking.** Take up to two hybrid candidates from *every* intent, rescore with TinyBERT and average those new scores per intent. Every category gets a chance to compete. With one seed per intent TinyBERT sees all five candidates here, compared with three in the global reranking study.

![Each intent contributes its own shortlist before TinyBERT scores are averaged](../examples/methods/per-intent-reranking.svg)

| Method | One seed | Three seeds | Five seeds | Pair F1 at five |
| --- | ---: | ---: | ---: | ---: |
| Nearest seed | 14/18 | 13/18 | 13/18 | 0.596 |
| Flat centroid | 14/18 | 14/18 | **15/18** | 0.800 |
| Top two | 14/18 | 13/18 | 14/18 | 0.696 |
| Hybrid top two | 12/18 | 11/18 | 14/18 | 0.696 |
| Per-intent reranking | 6/18 | 11/18 | 12/18 | 0.500 |

#### Why did centroid and top two disagree on S14?

> Is the reimbursement transaction listed as posted by your payment provider?

The transaction’s appearance measures receipt. These are the two leading intents with five examples each.

| Intent | Two closest seed cosines | Mean of the two | Cosine to centroid |
| --- | --- | ---: | ---: |
| Refund approval | Q09 0.5405 and F11 0.5235 | **0.5320** | 0.5426 |
| Refund received | Q11 0.5271 and F12 0.5238 | 0.5254 | **0.5708** |

The two strongest approval examples won by about 0.007. When all five normalized vectors contributed to each center, receipt won by about 0.028. **Averaging vectors before measuring similarity is a different operation from averaging two similarities.** Try S14 with five examples in the [interactive comparison](../examples/second-survey/few-shot/compare.html).

More examples also helped S09, “Did the seller turn down your claim for your money back?” Denial is a decision. With one seed, receipt beat approval by about 0.001. With five, the approval centroid won 0.715 to 0.633.

Across 25 alternate seed selections per smaller set size, centroid accuracy averaged 12.12 correct with one seed and 14.48 with three. A separate review rule accepted predictions with a lead of at least 0.05 over the runner-up. For the five-example centroid it accepted all three mistakes and flagged only S14, a correct answer. A large lead cannot compensate for a missing category.

[Seed pool](../data/seeds/few-shot-extra.csv) · [Score calculations](../examples/second-survey/few-shot/scores.csv) · [Few-shot study](FEW-SHOT.md)

### 11. Add the missing sixth intent

The five-example centroid reached **15/18**, the maximum possible with five labels. The remaining questions concerned the time between refund approval and receipt. We added [five examples of refund processing time](../data/seeds/refund-time-seeds.csv), bringing the pool to 30 seeds.

| Flat centroid | Correct | Accuracy |
| --- | ---: | ---: |
| Five intents | 15/18 | 83.3% |
| Six intents | 17/18 | 94.4% |

The extra category fixed S02 and S17 with the same MiniLM encoder. S11 was still wrong. Because we had already seen survey two, this was development evidence. We needed another dataset to test the change on fresh wording.

## Hierarchical classification

### 12. Decide the topic first

Flat classification lets all six labels compete. Routing first chooses a broad topic. Only labels under that topic can win.

```mermaid
flowchart TD
    Q[New question] --> T{Topic}
    T --> D[Delivery]
    T --> R[Refund]
    D --> A[Arrival deadline]
    D --> B[Elapsed delivery time]
    D --> C[Package condition]
    R --> E[Refund approval]
    R --> F[Refund received]
    R --> G[Refund processing time]
```

**Flat centroid** was our control. **Routed centroid** first compared the query with two topic centers. In the six-intent version each topic center used 15 examples. The winning branch contained three intent centers, each built from five examples.

![A topic selection restricts the intent centers that may win](../examples/methods/routed-centroid.svg)

**Routed Qwen** used the same MiniLM topic selection. We gave `Qwen2.5-1.5B-Instruct` the question, the eligible labels, their short definitions and five examples each. We selected the most likely answer letter among the allowed choices.

![MiniLM picks a branch and Qwen chooses an intent from the remaining definitions and examples](../examples/methods/routed-qwen.svg)

| Method | Five intents | Six intents |
| --- | ---: | ---: |
| Flat centroid | 15/18 | 17/18 |
| Routed centroid | 15/18 | 17/18 |
| Routed Qwen | 12/18 | 11/18 |

With six intents the router chose the right topic 17 times. On those 17 questions the centroid got all 17 labels right and Qwen got 11. On S11 the router selected Delivery, which excluded the correct Refund label for either method.

[Trace each classification path](../examples/second-survey/hierarchy/index.html) · [Inspect the prompts](../examples/second-survey/hierarchy/traces.json) · [Hierarchy study](HIERARCHY.md)

### 13. Decide where keywords belong

We held the 30 seeds fixed and fitted TF-IDF using only the seed wording. At each keyword weight we compared five ways of combining the signals.

**Flat hybrid centroid.** Build a MiniLM center and a TF-IDF center for every intent. Compare the query with each center in its own vector space, then blend the two cosine similarities. All six intents compete.

![Two centers per intent contribute to a blended comparison across all intents](../examples/methods/hybrid-centroid.svg)

**Routed hybrid centroid.** Blend the similarities to select a topic, then use the same weighting on intent centers within that branch.

![Hybrid comparisons at both the topic and intent stages](../examples/methods/routed-hybrid-centroid.svg)

**Flat hybrid top two.** Use the earlier [hybrid top-two rule](../examples/methods/hybrid-top-two.svg) with all six categories. Select the two strongest blended matches per intent, average them and compare the six averages.

**Routed hybrid top two.** Restrict the eligible intents using the hybrid topic decision before choosing the best two-example average. With zero keyword weight, this becomes **routed semantic top two**.

![Routed top two uses MiniLM at both stages](../examples/methods/routed-top-two.svg)

![Routed hybrid top two blends the topic scores and the individual seed scores](../examples/methods/routed-hybrid-top-two.svg)

**Hybrid routing only.** Use the blend for the broad decision. Once the branch is chosen, use MiniLM alone to compare the remaining intent centers.

![Keywords influence only the topic choice, followed by a semantic centroid comparison](../examples/methods/hybrid-routing-only.svg)

#### How S11 went from a miss to a match

> After the seller gave the go-ahead, how many business days elapsed before the money was available to spend?

**First, choose the topic.** MiniLM alone favored Delivery. TF-IDF retained “days” and “money.” Their combined overlap favored Refund enough to change the route.

| Topic | MiniLM | TF-IDF | 80/20 blend |
| --- | ---: | ---: | ---: |
| Delivery | **0.490** | 0.113 | 0.414 |
| Refund | 0.473 | **0.307** | **0.440** |

**Then, choose the intent.** The Refund branch contained three semantic centers.

| Eligible intent | MiniLM cosine |
| --- | ---: |
| Refund approval | 0.332 |
| Refund received | 0.362 |
| Refund processing time | **0.603** |

The strongest semantic competitor, *Elapsed delivery time* at 0.630, was outside the branch. Even a flat 80/20 hybrid comparison would have picked delivery duration, 0.552 versus 0.547. Routing changed which labels could win.

#### All 25 routing configurations

Each cell counts correct names out of 18 on survey two. At 0% the hybrid methods reduce to their semantic controls.

| Decision rule | 0% keywords | 10% | 20% | 30% | 50% |
| --- | ---: | ---: | ---: | ---: | ---: |
| Flat centroid | 17 | 17 | 16 | 17 | 16 |
| Routed centroid | 17 | **18** | **18** | **18** | 17 |
| Flat top two | 17 | 17 | 17 | 15 | 15 |
| Routed top two | 16 | 17 | 17 | 16 | 16 |
| Hybrid routing only | 17 | **18** | **18** | **18** | **18** |

At 20% keywords both routed centroid methods got **18/18**. The gain over semantic routing was one question, S11. That made a fresh survey especially important.

[Change the keyword weight and replay S11](../examples/second-survey/hybrid-routing/index.html) · [Recorded scores](../examples/second-survey/hybrid-routing/scores.csv) · [Hybrid routing study](HYBRID-ROUTING.md)

## Survey three

### 14. Test the same methods on 36 fresh questions

We committed the [questions](../data/third-survey/blind-review.csv), [reference key](../data/third-survey/author-key.csv) and [test plan](../data/third-survey/frozen.json) before scoring. The test had six questions per intent. We reused the existing seeds, models, prompts, cutoffs and keyword weights. The evaluator produced all predictions before opening the key.

Our two primary methods were **routed hybrid centroid** and **hybrid routing only**, each with 20% keywords and five seeds per intent. Both went from 18/18 to **32/36 (88.9%)**. No saved classifier scored higher on survey three.

### The final comparison

We replayed 56 configurations, including repeated controls. This summary also includes the [later fixed-count comparison](UNSUPERVISED.md). It shows one configuration per method using the [README selection rule](ALL-RESULTS.md#selection-rule). We picked by survey-two accuracy, using pair F1 to break ties. Clustering uses pair F1 alone. A dash marks a method that assigns group numbers without names. Every row uses the same settings across both surveys.

| Method | Survey two accuracy | Survey three accuracy | Pair F1 on survey two | Pair F1 on survey three |
| --- | ---: | ---: | ---: | ---: |
| [Complete linkage at K](../README.md#agglomerative-clustering) | — | — | 0.522 | 0.532 |
| [Average linkage at K](../README.md#average-linkage) | — | — | 0.522 | 0.452 |
| [K-means](../README.md#k-means) | — | — | 0.486 | 0.450 |
| [Hybrid clustering](../README.md#hybrid-clustering) | — | — | 0.429 | 0.369 |
| [Nearest seed](../README.md#nearest-seed) | 14/18 (77.8%) | 25/36 (69.4%) | 0.696 | 0.537 |
| [Hybrid retrieval](../README.md#hybrid-retrieval) | 12/18 (66.7%) | 24/36 (66.7%) | 0.522 | 0.512 |
| [Global reranking](../README.md#global-reranking) | 8/18 (44.4%) | 21/36 (58.3%) | 0.222 | 0.425 |
| [Per-intent reranking](../README.md#per-intent-reranking) | 12/18 (66.7%) | 28/36 (77.8%) | 0.500 | 0.689 |
| [Flat centroid](../README.md#flat-centroid) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.714 |
| [Hybrid centroid](../README.md#hybrid-centroid) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.714 |
| [Top two](../README.md#top-two) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.707 |
| [Hybrid top two](../README.md#hybrid-top-two) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.707 |
| [Routed centroid](../README.md#routed-centroid) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.714 |
| [Routed hybrid centroid](../README.md#routed-hybrid-centroid) | **18/18 (100.0%)** | 32/36 (88.9%) | 1.000 | 0.761 |
| [Hybrid routing only](../README.md#hybrid-routing-only) | **18/18 (100.0%)** | 32/36 (88.9%) | 1.000 | 0.761 |
| [Routed top two](../README.md#routed-top-two) | 16/18 (88.9%) | 30/36 (83.3%) | 0.737 | 0.659 |
| [Routed hybrid top two](../README.md#routed-hybrid-top-two) | 17/18 (94.4%) | 31/36 (86.1%) | 0.865 | 0.707 |
| [Routed Qwen](../README.md#routed-qwen) | 12/18 (66.7%) | 28/36 (77.8%) | 0.582 | 0.685 |

**Why some numbers differ from the individual studies.** The selected flat hybrid centroid used 10% keywords. With the original 20% blend it got 16/18 on survey two and 32/36 on survey three, matching the two routed methods on every survey-three prediction. The selected Qwen run used five labels. Its six-label version got 11/18 and 24/36. The [full table](ALL-RESULTS.md) keeps every configuration and its settings.

### 15. Trace the remaining errors

Both primary routers chose the correct **topic on all 36 questions**. Their four mistakes came from selecting the specific intent inside that topic.

| ID | Question | Reference | Both methods chose |
| --- | --- | --- | --- |
| V17 | Did you get your purchase on the same day you placed the order? | Elapsed delivery time | Arrival by promised date |
| V18 | Did the returns team authorize a payment back to your original card? | Refund approval | Refund received |
| V24 | Was the wrapping around your order free of rips when it reached you? | Package condition | Arrival by promised date |
| V35 | Was the refund in your account within 48 hours of the shop approving it? | Refund processing time | Refund approval |

V17 measures elapsed time from ordering. The wording gives no promised deadline. V18 asks whether the team authorized a payment. V24 asks about rips. V35 contains three events, but “within 48 hours” makes the interval the measurement.

For **V35**, the hybrid router favored Refund (0.793) over Delivery (0.441). The hybrid intent centers then ranked approval (0.7210), receipt (0.6998) and processing time (0.6975). The correct topic left three plausible choices and a narrow margin between them.

For **V28**, keywords helped. “What was the delay between the store releasing the money and your bank making it available?” leaned toward Delivery on MiniLM alone, 0.552 to 0.544. The blend moved Refund ahead, 0.489 to 0.450. The semantic centroid then selected refund processing time.

#### Why did 88.9% accuracy give only 76.1% pair F1?

Each misplaced question can break several links with its original group and create new links in its predicted group. There were 630 possible pairs and 90 expected matches. Both primary methods predicted 94 matches, with 70 correct, 24 extra and 20 missed.

| Metric | Calculation | Result |
| --- | --- | ---: |
| Exact accuracy | 32 correct labels / 36 questions | 88.9% |
| Macro F1 | Mean of the six intent F1 values | 89.0% |
| Pair precision | 70 correct matches / 94 predicted matches | 74.5% |
| Pair recall | 70 correct matches / 90 expected matches | 77.8% |
| Pair F1 | 140 / (140 + 24 + 20) | 76.1% |

[Explore all predictions](../examples/third-survey/index.html) · [Scores at 20%](../examples/third-survey/routing-scores.csv) · [Survey-three study](THIRD-SURVEY.md) · [Download the comparison CSV](../examples/comparison/metrics.csv)

## What the experiments taught us

One of the strongest configurations used the following decision path. The 30 labeled seeds supply the topic and intent centers ahead of time. A new question only needs to be encoded and compared with them.

```mermaid
flowchart TD
    A[30 labeled examples] --> B[MiniLM vectors]
    A --> C[TF-IDF vectors]
    B --> D[Semantic topic centers]
    C --> E[Keyword topic centers]
    B --> F[Semantic intent centers]
    G[New survey question] --> H[Encode both ways]
    H --> I[Blend topic similarities]
    D --> I
    E --> I
    I --> J{Chosen topic}
    J --> K[Delivery intents]
    J --> L[Refund intents]
    K --> M[Compare eligible intent centers]
    L --> M
    F --> M
    H --> M
    M --> N[Highest cosine wins]
```

| Decision | What the saved runs taught us |
| --- | --- |
| Discover groups or classify into known ones? | Clustering lets a reviewer explore unnamed groups. A seed classifier always picks from the available labels, even when the correct intent is missing. |
| How strict should merging be? | At 0.30 the first survey had no false merges on the labeled pairs. On survey two the same cutoff recovered just one of 18 true pairs. |
| How many examples should represent an intent? | With five labels, the five-seed centroid got 15/18. Nearest seed fell from 14 to 13 as examples increased. |
| When should keywords matter? | They hurt S07 and rescued S11. At 50% keywords, hybrid routing only got 32/36 on survey three. Reusing that weight for the intent centers gave 27/36. |
| Do larger or more complex models help? | The tested TinyBERT and Qwen configurations trailed simpler alternatives. Survey four later compared embedding models and classifiers separately. |
| How much can we trust a perfect result? | The original 7/7 and later 18/18 came from small samples. New wording exposed errors in both cases. |

The main change was how we used the same embeddings. We moved from comparing every question with other questions to representing known categories with examples, then controlling which categories could compete. **The remaining uncertainty is how these choices transfer to real surveys with independent human labels.**

## Survey four

We replayed the 56 existing configurations plus three fixed-count clustering baselines. K-means led unsupervised clustering with pair F1 of 0.583. With five examples per intent, Top two matched 104 of 120 reference labels. The two hybrid routing configurations that got 18/18 on survey two matched 98 and 100 labels. [See the benchmark and two questions where Top two and centroid disagreed](FOURTH-SURVEY.md).

### Switching embedding models

[Replaying all 59 configurations with OpenAI embeddings](EMBEDDINGS.md) raised K-means pair F1 from 0.583 to 0.879. Hybrid centroid corrected 17 classifications and introduced one new error. That error, W077, shows how the keyword score can reverse the semantic decision.

### Switching classifiers

With all six labels available, the saved OpenAI topic router was correct for every question. Changing the classifier from Qwen to GPT-5.4 mini raised exact matches from 64 to 119. [Follow W105 and inspect the remaining error](CLASSIFIERS.md#follow-two-decisions).

## Next experiments

### 16. Test whether definitions clarify the boundaries

These items are planned and remain on hold. They have no reported scores.

1. **Embed intent definitions.** Describe the measurement explicitly. For example, refund processing time measures the interval from authorization or issuance to the customer receiving the money. Compare the question with that definition and combine the signal with the existing centroid and keyword scores. Qwen already saw short definitions in its prompt. Here the definitions would become vectors in the centroid classifier.
2. **Add hard negatives.** For *Refund processing time*, “How many days did the refund take?” is a positive example. “Was your refund approved?” and “Did the money reach your account?” are related questions that belong elsewhere. Test whether using these exclusions reduces confusion.
3. **Validate on [survey four](../data/fourth-survey/README.md).** The 120 questions and reference labels are frozen. Keep the sample out of tuning and example selection. Compare the baseline, the baseline with definitions and the version with both definitions and hard negatives. Measure accuracy, macro F1 and pair F1. Independent review would strengthen the reference labels.

[Track the TODOs](../README.md#to-do) · [Reproduce the experiments](../README.md#reproduce-the-comparisons) · [Return to the project](../README.md)
