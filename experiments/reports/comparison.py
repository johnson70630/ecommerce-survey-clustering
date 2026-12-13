"""Build the README comparison and its download from the saved predictions."""

import csv
from collections import defaultdict
from itertools import combinations
from math import isclose

from experiments.paths import DATA, EXAMPLES, ROOT
from experiments.reports.method_figures import figures

OUTPUT = EXAMPLES / "comparison"
START = "<!-- comparison:start -->"
END = "<!-- comparison:end -->"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def survey_two():
    """Match the original experiment columns to the replay IDs in survey three."""
    runs = defaultdict(dict)
    for row in read(EXAMPLES / "reranking/assignments.csv"):
        for key, field in [("cluster_default", "clustering_0.30"), ("nearest_seed", "nearest_seed"),
                           ("hybrid_seed", "hybrid"), ("rerank_global3", "reranked")]:
            runs[key][row["id"]] = row[field]
    for cfg in read(EXAMPLES / "hybrid-clustering/metrics.csv"):
        weight = float(cfg["keyword_weight"])
        name = f"cluster_kw{weight:.0%}_cut{cfg['cutoff']}"
        for row in read(EXAMPLES / "hybrid-clustering/assignments.csv"):
            runs[name][row["id"]] = row[f"keyword_{weight:.2f}"]
    for row in read(EXAMPLES / "few-shot/assignments.csv"):
        runs[f"few_{row['shots']}_{row['method']}"][row["id"]] = row["predicted"]
    for row in read(EXAMPLES / "hierarchy/assignments.csv"):
        for field in ("flat", "routed_centroid", "routed_llm"):
            runs[f"hierarchy_{row['intents']}_{field}"][row["id"]] = row[field]
    for row in read(EXAMPLES / "hybrid-routing/assignments.csv"):
        for field in ("flat_centroid", "flat_top_two", "routed_centroid",
                      "routed_top_two", "hybrid_route_only"):
            runs[f"kw{float(row['keyword_weight']):.0%}_{field}"][row["id"]] = row[field]
    return runs


def score(labels, pred, classified):
    if labels.keys() != pred.keys():
        raise ValueError("Question IDs and predictions differ")
    pairs = list(combinations(labels, 2))
    expected = {(a, b) for a, b in pairs if labels[a] == labels[b]}
    assigned = {(a, b) for a, b in pairs if pred[a] == pred[b]}
    tp = len(expected & assigned)
    metrics = dict(questions=len(labels), correct=None, accuracy=None, macro_f1=None,
                   pair_precision=tp / len(assigned) if assigned else None,
                   pair_recall=tp / len(expected), pair_f1=2 * tp / (len(expected) + len(assigned)))
    if classified:
        correct = sum(pred[q] == label for q, label in labels.items())
        per_label = []
        for label in sorted(set(labels.values())):
            actual = {q for q in labels if labels[q] == label}
            guessed = {q for q in pred if pred[q] == label}
            per_label.append(2 * len(actual & guessed) / (len(actual) + len(guessed)))
        metrics.update(correct=correct, accuracy=correct / len(labels),
                       macro_f1=sum(per_label) / len(per_label))
    return metrics


def describe(code):
    """Return the diagram heading, examples per intent and run settings."""
    original = {
        "cluster_default": ("Agglomerative clustering", None, "App · 0.30"),
        "nearest_seed": ("Nearest seed", 1, "Original"),
        "hybrid_seed": ("Hybrid retrieval", 1, "20% · original"),
        "rerank_global3": ("Global reranking", 1, "20% · top 3"),
    }
    if code in original:
        return original[code]
    if code.startswith("cluster_kw"):
        weight, cutoff = code.removeprefix("cluster_kw").split("_cut")
        return "Hybrid clustering", None, f"{weight} · {cutoff}"
    if code.startswith("few_"):
        _, n, rule = code.split("_", 2)
        title = {"nearest": "Nearest seed", "centroid": "Flat centroid",
                 "top_two": "Top two", "hybrid": "Hybrid top two",
                 "reranked": "Per-intent reranking"}[rule]
        return title, int(n), "20% · few-shot" if rule in ("hybrid", "reranked") else "Few-shot"
    if code.startswith("hierarchy_"):
        rule = code.split("_", 2)[2]
        title = {"flat": "Flat centroid", "routed_centroid": "Routed centroid",
                 "routed_llm": "Routed Qwen"}[rule]
        return title, 5, "Hierarchy study"
    weight, rule = code.split("_", 1)
    titles = {
        "flat_centroid": ("Flat centroid", "Hybrid centroid"),
        "routed_centroid": ("Routed centroid", "Routed hybrid centroid"),
        "flat_top_two": ("Top two", "Hybrid top two"),
        "routed_top_two": ("Routed top two", "Routed hybrid top two"),
        "hybrid_route_only": ("Hybrid routing only", "Hybrid routing only"),
    }
    return titles[rule][weight != "kw0%"], 5, weight[2:] + " keywords"


def compare():
    second = survey_two()
    third = read(EXAMPLES / "third-survey/assignments.csv")
    saved = read(EXAMPLES / "third-survey/metrics.csv")
    if set(second) != {r["method"] for r in saved} or len(second) != len(saved):
        raise ValueError("Survey runs differ")
    gold = [{r["id"]: r["reference_group"] for r in read(DATA / folder / "author-key.csv")}
            for folder in ("second-survey", "third-survey")]
    for row in saved:
        code = row["method"]
        n = int(row["intents"])
        a = score(gold[0], second[code], n)
        b = score(gold[1], {r["id"]: r[code] for r in third}, n)
        for metric, value in [("survey2_pair_f1", a["pair_f1"]), ("f1", b["pair_f1"]),
                              ("survey2_correct", a["correct"]), ("correct", b["correct"]),
                              ("macro_f1", b["macro_f1"])]:
            if value is not None and not isclose(value, float(row[metric])):
                raise ValueError(f"Saved {metric} differs for {code}")
        title, seeds, setting = describe(code)
        delta = 100 * (b["accuracy"] - a["accuracy"]) if n else None
        yield dict(run=code, method=title, intents=n or None, seeds=seeds, setting=setting,
                   **{"s2_" + k: v for k, v in a.items()}, **{"s3_" + k: v for k, v in b.items()},
                   change_pp=delta)


def accuracy(row, prefix):
    if not row["intents"]:
        return "—"
    value = row[prefix + "_accuracy"]
    text = f'{row[prefix + "_correct"]}/{row[prefix + "_questions"]} ({value:.1%})'
    return f"**{text}**" if value == 1 else text


def table(rows):
    yield "| Method | Intents × seeds | Setting | S2 accuracy | S3 accuracy | Δ pp | Macro F1 · S2 → S3 | Pair F1 · S2 → S3 |"
    yield "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |"
    for row in rows:
        title = row["method"]
        link = title.lower().replace(" ", "-")
        size = f"{row['intents']} × {row['seeds']}" if row["intents"] else "—"
        change = f"{row['change_pp']:+.1f}" if row["intents"] else "—"
        macro = f"{row['s2_macro_f1']:.3f} → {row['s3_macro_f1']:.3f}" if row["intents"] else "—"
        pair = f"{row['s2_pair_f1']:.3f} → {row['s3_pair_f1']:.3f}"
        yield (f"| [{title}](#{link}) | {size} | {row['setting']} | {accuracy(row,'s2')} | "
               f"{accuracy(row,'s3')} | {change} | {macro} | {pair} |")


def build(output=OUTPUT):
    rows = list(compare())
    images = figures()
    if {r["method"] for r in rows} != set(images) | {"Agglomerative clustering"}:
        raise ValueError("Every method needs a diagram")
    output.mkdir(exist_ok=True, parents=True)
    with (output / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    parts = [START, "", *table(rows), "", "## How each method works", "",
             "The [opening merge tree](#agglomerative-clustering) shows the app’s default method. "
             "Each chart below follows a recorded decision. S IDs come from survey two and V IDs from survey three. "
             "Compare scores within a chart. Each model uses its own scale.", ""]
    for title, (svg, caption) in images.items():
        filename = title.lower().replace(" ", "-") + ".svg"
        (output / filename).write_text(svg, encoding="utf-8")
        parts.extend([f"### {title}", "", f"![{caption}](examples/comparison/{filename})", "",
                      f"{caption} [Back to results](#survey-comparison)", ""])
    return "\n".join([*parts, END])


if __name__ == "__main__":
    readme = ROOT / "README.md"
    before, rest = readme.read_text(encoding="utf-8").split(START)
    _, after = rest.split(END)
    readme.write_text(before + build() + after, encoding="utf-8")
