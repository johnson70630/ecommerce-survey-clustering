# What changes when we know the number of groups?

[Walkthrough](WALKTHROUGH.md#survey-one) · [Assignments for all 66 questions](../examples/unsupervised/assignments.csv) · [Metrics for all 12 runs](../examples/unsupervised/metrics.csv)

Before providing a single labeled example, we can give the algorithm one piece of information about a survey. How many groups should it find? We tested this after the original studies and present it alongside the first clustering experiment to make the comparison easier to follow.

## Same questions, different rules

We encoded each survey separately with `all-MiniLM-L6-v2`. All four runs on a survey shared the same L2-normalized question vectors in the same order. The models received no reference assignments, answer scales or labeled seeds. We supplied the group counts from the survey design before fitting. We opened the reference keys after clustering.

| Method | How it groups questions | When it stops |
| --- | --- | --- |
| App baseline | Merge groups with the smallest maximum cross-group cosine distance | Next merge reaches or exceeds 0.30 |
| Complete linkage | Use the same maximum-distance rule | K groups remain |
| Average linkage | Merge groups with the smallest mean cross-group cosine distance | K groups remain |
| K-means | Assign points to the closest center and update each center to its members’ mean | Centers stabilize or the iteration limit is reached |

The last three methods use K = 5 on survey one and K = 6 on surveys two and three. Compare them directly. The app has to discover a group count, so its results also reflect the stopping rule.

![The maximum and mean distances lead to different next merges](../examples/methods/average-linkage.svg)

A and B are together already. Candidate C is close to A but farther from B. Complete linkage takes the larger distance, 0.40, so it prefers D at 0.34. Average linkage takes the mean, 0.30, so it prefers C. These distances illustrate the rules.

![K-means initializes centers, assigns points, then updates centers](../examples/methods/k-means.svg)

K-means uses squared Euclidean distance with K-means++ initialization. We set `n_init=20` and `random_state=42`. Scikit-learn keeps the solution with the lowest within-cluster sum of squares across starts. The initial points have unit length, and the updated centers are ordinary means. The supervised centroid classifier later in the walkthrough builds its centers from labeled seeds.

## Results

**Pair F1** measures agreement about which questions belong together, regardless of group numbers. Every unordered pair counts here, including all 66 pairs on survey one. The original [threshold exercise](MILESTONE-3.md) considered 19 selected pairs.

| Method | Survey one · 12 questions | Survey two · 18 questions | Survey three · 36 questions |
| --- | ---: | ---: | ---: |
| App cutoff 0.30 | 0.571 | 0.105 | 0.043 |
| Complete linkage at K | 0.545 | **0.522** | **0.532** |
| Average linkage at K | 0.545 | **0.522** | 0.452 |
| K-means | **0.762** | 0.486 | 0.450 |

The [metrics CSV](../examples/unsupervised/metrics.csv) includes group and singleton counts, pair precision, recall, F1 and adjusted Rand index. Group numbers in the [assignments CSV](../examples/unsupervised/assignments.csv) follow first appearance within each column and survey. Compare which IDs share a number within a column.

### Survey one: why five groups can still be wrong

| Reference measurement | Questions | App | Complete at K | Average at K | K-means |
| --- | --- | --- | --- | --- | --- |
| Arrival by promised date | Q01, Q02, Q03 | 1, 2, 1 | 1, 2, 1 | 1, 2, 1 | 1, 1, 1 |
| Elapsed delivery time | Q04 | 3 | 1 | 1 | 1 |
| Package condition | Q05, Q06, Q07 | 4, 4, 5 | 3, 3, 3 | 3, 3, 3 | 2, 2, 2 |
| Refund approval | Q08, Q09 | 6, 6 | 4, 4 | 4, 4 | 3, 3 |
| Refund received | Q10, Q11, Q12 | 7, 8, 8 | 5, 4, 4 | 5, 4, 4 | 4, 5, 5 |

K-means recovered the three deadline questions, including the opposite wording of Q02. Adding Q04 to that group introduced three false matches. Separating Q10 from Q11 and Q12 missed two true matches. Eight correct matches, three extra and two missed give pair F1 of 16/21, or 0.762.

### Survey two: which trade-off do we prefer?

Complete and average linkage produced identical groups. Both recovered 12 of 18 expected pairs and introduced 16 extra pairs. K-means recovered nine and introduced ten. The app made just one merge. Comparing the app with fixed-count complete linkage isolates the effect of stopping at six groups.

### Survey three: what did average linkage trade away?

Average linkage recovered 66 of 90 expected pairs, seven more than complete linkage. It also created 136 false matches, compared with 73 for complete linkage. One average-linkage group contained 16 questions spanning all three refund measurements. The gain in recall cost more in precision.

These are exploratory results on small synthetic surveys we had already inspected. The original [56 configurations](ALL-RESULTS.md) remain a separate historical record. We will need a fresh survey to compare the methods prospectively.

## Reproduce

From the repository root, use the [project environment](../README.md#set-up-and-run) and run the following commands.

```sh
python -m experiments.evaluate_unsupervised
python -m experiments.reports.comparison
python -m unittest discover -v
```

The first command uses MiniLM and writes the two CSVs. The second refreshes the README summary and diagrams from saved results. No API key is required.
