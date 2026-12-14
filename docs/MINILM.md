# MiniLM across surveys two, three and four

[Compare MiniLM with OpenAI](../README.md#survey-comparison) · [Selection rule](ALL-RESULTS.md#selection-rule) · [Survey four metrics](../examples/fourth-survey/minilm/metrics.csv)

Survey two (18 questions) determined the settings. We kept those settings on survey three (36 questions) and survey four (120 questions). Each method links to its diagram. Pair F1 scores group membership. Accuracy requires named intents.

| Method | Intents × seeds | Keywords / stopping rule | S2 accuracy | S3 accuracy | S4 accuracy | Pair F1 · S2 → S3 → S4 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [Agglomerative clustering](../README.md#agglomerative-clustering) | — | 0% / k=6 | — | — | — | 0.522 → 0.532 → 0.507 |
| [Average linkage](../README.md#average-linkage) | — | 0% / k=6 | — | — | — | 0.522 → 0.452 → 0.521 |
| [K-means](../README.md#k-means) | — | 0% / k=6 | — | — | — | 0.486 → 0.450 → 0.583 |
| [Hybrid clustering](../README.md#hybrid-clustering) | — | 20% / 0.61 | — | — | — | 0.429 → 0.369 → 0.217 |
| [Nearest seed](../README.md#nearest-seed) | 5 × 1 | 0% | 14/18 (77.8%) | 25/36 (69.4%) | 79/120 (65.8%) | 0.696 → 0.537 → 0.524 |
| [Hybrid retrieval](../README.md#hybrid-retrieval) | 5 × 1 | 20% | 12/18 (66.7%) | 24/36 (66.7%) | 74/120 (61.7%) | 0.522 → 0.512 → 0.481 |
| [Global reranking](../README.md#global-reranking) | 5 × 1 | 20% | 8/18 (44.4%) | 21/36 (58.3%) | 69/120 (57.5%) | 0.222 → 0.425 → 0.459 |
| [Per-intent reranking](../README.md#per-intent-reranking) | 5 × 5 | 20% | 12/18 (66.7%) | 28/36 (77.8%) | 79/120 (65.8%) | 0.500 → 0.689 → 0.529 |
| [Flat centroid](../README.md#flat-centroid) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 101/120 (84.2%) | 0.865 → 0.714 → 0.711 |
| [Hybrid centroid](../README.md#hybrid-centroid) | 6 × 5 | 10% | 17/18 (94.4%) | 31/36 (86.1%) | 97/120 (80.8%) | 0.865 → 0.714 → 0.663 |
| [Top two](../README.md#top-two) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 104/120 (86.7%) | 0.865 → 0.707 → 0.751 |
| [Hybrid top two](../README.md#hybrid-top-two) | 6 × 5 | 20% | 17/18 (94.4%) | 31/36 (86.1%) | 103/120 (85.8%) | 0.865 → 0.707 → 0.751 |
| [Routed centroid](../README.md#routed-centroid) | 6 × 5 | 0% | 17/18 (94.4%) | 31/36 (86.1%) | 100/120 (83.3%) | 0.865 → 0.714 → 0.696 |
| [Routed hybrid centroid](../README.md#routed-hybrid-centroid) | 6 × 5 | 20% | **18/18 (100.0%)** | 32/36 (88.9%) | 98/120 (81.7%) | 1.000 → 0.761 → 0.680 |
| [Hybrid routing only](../README.md#hybrid-routing-only) | 6 × 5 | 20% | **18/18 (100.0%)** | 32/36 (88.9%) | 100/120 (83.3%) | 1.000 → 0.761 → 0.696 |
| [Routed top two](../README.md#routed-top-two) | 6 × 5 | 0% | 16/18 (88.9%) | 30/36 (83.3%) | 103/120 (85.8%) | 0.737 → 0.659 → 0.740 |
| [Routed hybrid top two](../README.md#routed-hybrid-top-two) | 6 × 5 | 20% | 17/18 (94.4%) | 31/36 (86.1%) | 100/120 (83.3%) | 0.865 → 0.707 → 0.704 |
| [Routed Qwen](../README.md#routed-qwen) | 5 × 5 | 0% | 12/18 (66.7%) | 28/36 (77.8%) | 72/120 (60.0%) | 0.582 → 0.685 → 0.562 |
