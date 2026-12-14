"""Build the README comparison and its download from the saved predictions."""

import csv
from collections import defaultdict
from itertools import combinations
from math import isclose

from experiments.paths import DATA, EXAMPLES, FOURTH_RESULTS, ROOT, SECOND_RESULTS
from experiments.reports.method_figures import figures
from experiments.reports.structures import diagrams, kmeans_diagram, linkage_diagram

START = "<!-- comparison:start -->"
END = "<!-- comparison:end -->"
FIGURES_START = "<!-- diagrams:start -->"
FIGURES_END = "<!-- diagrams:end -->"


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def survey_two():
    """Match the original experiment columns to the replay IDs in survey three."""
    runs = defaultdict(dict)
    for row in read(SECOND_RESULTS / "reranking/assignments.csv"):
        for key, field in [("cluster_default", "clustering_0.30"), ("nearest_seed", "nearest_seed"),
                           ("hybrid_seed", "hybrid"), ("rerank_global3", "reranked")]:
            runs[key][row["id"]] = row[field]
    for cfg in read(SECOND_RESULTS / "hybrid-clustering/metrics.csv"):
        weight = float(cfg["keyword_weight"])
        name = f"cluster_kw{weight:.0%}_cut{cfg['cutoff']}"
        for row in read(SECOND_RESULTS / "hybrid-clustering/assignments.csv"):
            runs[name][row["id"]] = row[f"keyword_{weight:.2f}"]
    for row in read(SECOND_RESULTS / "few-shot/assignments.csv"):
        runs[f"few_{row['shots']}_{row['method']}"][row["id"]] = row["predicted"]
    for row in read(SECOND_RESULTS / "hierarchy/assignments.csv"):
        for field in ("flat", "routed_centroid", "routed_llm"):
            runs[f"hierarchy_{row['intents']}_{field}"][row["id"]] = row[field]
    for row in read(SECOND_RESULTS / "hybrid-routing/assignments.csv"):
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


def keyword_weight(row):
    """Percentage of TF-IDF in the blend for one saved configuration."""
    code = row["run"]
    if code.startswith(("kw", "cluster_kw")):
        return int(code.split("kw")[1].split("%")[0])
    if code in ("hybrid_seed", "rerank_global3") or code.endswith(("_hybrid", "_reranked")):
        return 20
    return 0


def selection_key(row):
    """Choose on survey two only. Break ties without consulting survey three."""
    weight = keyword_weight(row)
    return (row["s2_accuracy"] or 0, row["s2_pair_f1"], -abs(weight - 20),
            -weight, -(row["seeds"] or 0))


def best_by_method(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["method"]].append(row)
    return {name: max(group, key=selection_key) for name, group in groups.items()}


def fixed_count_runs():
    """Read the later baselines without changing the original 56-run replay."""
    scores = {(r["survey"], r["method"]): r for r in read(EXAMPLES / "unsupervised/metrics.csv")}
    names = {"complete_k": "Agglomerative clustering", "average_k": "Average linkage", "kmeans": "K-means"}
    for code, title in names.items():
        a, b = scores["S2", code], scores["S3", code]
        if a["setting"] != b["setting"]:
            raise ValueError(f"Different cluster counts for {code}")
        yield dict(run=code, method=title, intents=None, seeds=None, setting=a["setting"],
                   s2_accuracy=None, s2_pair_f1=float(a["f1"]), s3_pair_f1=float(b["f1"]))


def minilm_history(rows):
    fourth = {r["run"]: r for r in read(FOURTH_RESULTS / "minilm/metrics.csv")}
    yield "| Method | Intents × seeds | Keywords / stopping rule | S2 accuracy | S3 accuracy | S4 accuracy | Pair F1 · S2 → S3 → S4 |"
    yield "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"
    for row in rows:
        name = row["method"]
        link = name.lower().replace(" ", "-")
        size = f"{row['intents']} × {row['seeds']}" if row["intents"] else "—"
        setting = f"{keyword_weight(row)}%"
        if not row["intents"]:
            setting += " / " + row["setting"].split()[-1]
        result = fourth[row["run"]]
        exact = "—"
        if row["intents"]:
            exact = f"{result['correct']}/{result['questions']} ({float(result['accuracy']):.1%})"
        pair = f"{row['s2_pair_f1']:.3f} → {row['s3_pair_f1']:.3f} → {float(result['pair_f1']):.3f}"
        yield (f"| [{name}](#{link}) | {size} | {setting} | {accuracy(row, 's2')} | "
               f"{accuracy(row, 's3')} | {exact} | {pair} |")


def overview(rows):
    """Use the same S2-selected configuration for both encoders on survey four."""
    paired = read(FOURTH_RESULTS / "comparison.csv")
    chosen = {r["run"]: r for r in paired if r["selected"] == "True"}
    if (len(paired) != 59 or len({r["run"] for r in paired}) != 59
            or set(chosen) != {row["run"] for row in rows}):
        raise ValueError("Unexpected survey-four runs or selection")
    yield ("| Method | Setup | MiniLM accuracy | OpenAI accuracy | Δ pp | "
           "MiniLM pair F1 | OpenAI pair F1 |")
    yield "| --- | --- | ---: | ---: | ---: | ---: | ---: |"
    for row in rows:
        result = chosen[row["run"]]
        name = row["method"]
        if result["method"] != name or int(result["questions"]) != 120:
            raise ValueError(f"Unexpected comparison row for {name}")
        link = name.lower().replace(" ", "-")
        setting = row["setting"]
        exact = "— | — | —"
        if row["intents"]:
            setting = f"{row['intents']} × {row['seeds']}"
            weight = keyword_weight(row)
            if weight:
                setting += f" · {weight}%"
            exact = (f"{float(result['minilm_accuracy']):.1%} | {float(result['openai_accuracy']):.1%} | "
                     f"{float(result['accuracy_delta_pp']):+.1f}")
        yield (f"| [{name}](#{link}) | {setting} | {exact} | "
               f"{float(result['minilm_pair_f1']):.3f} | {float(result['openai_pair_f1']):.3f} |")


def diagram_sections():
    """Keep the diagram gallery separate from the headline results."""
    parts = [FIGURES_START, ""]
    for title, (_, caption) in diagrams().items():
        filename = title.lower().replace(" ", "-") + ".svg"
        parts.extend([f"### {title}", "", f"![{caption}](examples/methods/{filename})", "",
                      f"{caption} [Back to results](#survey-comparison)", ""])
    return "\n".join([*parts, FIGURES_END])


def build(root=ROOT):
    rows = list(compare())
    selected = best_by_method([*rows, *fixed_count_runs()])
    structures = diagrams()
    charts = figures()
    baselines = {"Average linkage": linkage_diagram(), "K-means": kmeans_diagram()}
    methods = ["Agglomerative clustering", *baselines, *structures]
    if set(selected) != set(methods) or set(charts) != set(structures):
        raise ValueError("Every method needs a diagram")
    directory = root / "examples/comparison"
    directory.mkdir(exist_ok=True, parents=True)
    with (directory / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    full = ["# Surveys two and three · all 56 configurations", "",
            "[MiniLM across surveys](MINILM.md) · "
            "[CSV with pair precision and recall](../examples/comparison/metrics.csv) · "
            "[Inspect individual errors locally](../examples/third-survey/index.html)", "",
            "This is the original replay. The [fixed-count clustering comparison](UNSUPERVISED.md) "
            "was added later and is included in the main README summary.", "",
            "Each row uses the same configuration on [survey two](SECOND-SURVEY.md) and "
            "[survey three](THIRD-SURVEY.md). Accuracy counts correct intent names. "
            "Δ pp is the change in accuracy in percentage points. Macro F1 weights each of the six "
            "reference intents equally. Pair F1 compares which questions belong together.", "",
            "The first seven runs cluster questions without assigning intent names. The app uses a "
            "0.30 cutoff. Other clustering rows give keyword weight and cutoff calibrated on survey one. "
            "For classifiers, the setting identifies the study or keyword weight. "
            "Intents × seeds gives the number of labels and examples per label.", "",
            "## Selection rule", "",
            "The README ranks configurations for each method by S2 accuracy, then S2 pair F1. "
            "Clustering uses S2 pair F1 alone. For ties we prefer the keyword weight closest to "
            "the demo’s original 20%, then the lower weight, then fewer seeds, then the first recorded run. "
            "Scores on surveys three and four play no part in selection. The full table retains every run.", "",
            "## All runs", "",
            "Some studies repeat controls. With one seed per intent, centroid and top two both "
            "reduce to nearest seed. [Alternate seed sets](../examples/second-survey/few-shot/seed-choices.csv) "
            "are evaluated separately. The diagrams below show one decision per method.", "",
            *[line.replace("(#agglomerative-clustering)", "(../README.md#agglomerative-clustering)")
              for line in table(rows)], "", "## Worked decisions", ""]
    ordered = [selected[name] for name in methods]
    history = ["# MiniLM across surveys two, three and four", "",
               "[Compare MiniLM with OpenAI](../README.md#survey-comparison) · "
               "[Selection rule](ALL-RESULTS.md#selection-rule) · "
               "[Survey four metrics](../examples/fourth-survey/minilm/metrics.csv)", "",
               "Survey two (18 questions) determined the settings. We kept those settings on "
               "survey three (36 questions) and survey four (120 questions). Each method links to its diagram. "
               "Pair F1 scores group membership. Accuracy requires named intents.", "",
               *[line.replace("](#", "](../README.md#") for line in minilm_history(ordered)], ""]
    drawings = root / "examples/methods"
    drawings.mkdir(exist_ok=True, parents=True)
    for title, (svg, _) in baselines.items():
        filename = title.lower().replace(" ", "-") + ".svg"
        (drawings / filename).write_text(svg, encoding="utf-8")
    for title, (svg, _) in structures.items():
        filename = title.lower().replace(" ", "-") + ".svg"
        (drawings / filename).write_text(svg, encoding="utf-8")
        chart, example = charts[title]
        (directory / filename).write_text(chart, encoding="utf-8")
        full.extend([f"### {title}", "", f"![{example}](../examples/comparison/{filename})", "",
                     f"{example} [All runs](#all-runs)", ""])
    (root / "docs").mkdir(exist_ok=True, parents=True)
    (root / "docs/ALL-RESULTS.md").write_text("\n".join(full), encoding="utf-8")
    (root / "docs/MINILM.md").write_text("\n".join(history), encoding="utf-8")
    return "\n".join([START, "", *overview(ordered), "", END])


if __name__ == "__main__":
    readme = ROOT / "README.md"
    text = readme.read_text(encoding="utf-8")
    for start, end, content in ((START, END, build()), (FIGURES_START, FIGURES_END, diagram_sections())):
        before, rest = text.split(start)
        _, after = rest.split(end)
        text = before + content + after
    readme.write_text(text, encoding="utf-8")
