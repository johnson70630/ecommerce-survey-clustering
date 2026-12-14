"""Small, self-contained SVG charts for GitHub, using the recorded decision traces."""

import csv
import json
import textwrap
from collections import defaultdict
from html import escape

from experiments.paths import EXAMPLES, FIRST, SECOND_RESULTS, SEEDS

INK, MUTED, LINE = "#193940", "#46636c", "#dae5e6"
TEAL, ORANGE, BLUE = "#087666", "#ae481d", "#416da1"


def rows(file):
    with (EXAMPLES / file).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class Chart:
    def __init__(self, tag, question, height):
        self.height = height
        self.parts = []
        self.box(0, 0, 1000, height, "#ffffff", 12)
        self.box(0, 0, 8, 94, TEAL)
        self.text(30, 26, tag, 15, TEAL, bold=True)
        for i, line in enumerate(textwrap.wrap(question, 81)):
            self.text(30, 55 + i * 25, line, 21, INK, bold=True)
        self.line(26, 96, 974, 96)

    def text(self, x, y, label, size=17, color=INK, anchor="start", bold=False):
        weight = 700 if bold else 400
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{escape(label)}</text>')

    def box(self, x, y, width, height, color, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{width:.2f}" height="{height}" '
                          f'fill="{color}" rx="{radius}"/>')

    def line(self, x, y, end_x, end_y, color=LINE, width=1, dash="none"):
        self.parts.append(f'<path d="M{x} {y} L{end_x} {end_y}" stroke="{color}" '
                          f'stroke-width="{width}" stroke-dasharray="{dash}"/>')

    def bar(self, x, y, width, value, color):
        self.box(x, y - 13, width, 13, "#e9eff0", 3)
        self.box(x, y - 13, width * value, 13, color, 3)

    def finish(self, title, caption, footer, color=TEAL):
        y = self.height - 48
        self.box(15, y, 970, 38, "#fff2e9" if color == ORANGE else "#e6f4ee", 6)
        self.text(30, y + 25, footer, 17, color, bold=True)
        lines = ['<svg xmlns="http://www.w3.org/2000/svg" role="img" '
                 f'viewBox="0 0 1000 {self.height}" width="1000" height="{self.height}" '
                 'font-family="Arial, Helvetica, sans-serif">',
                 f'<title>{escape(title)}</title><desc>{escape(caption)}</desc>',
                 *self.parts, '</svg>', '']
        return "\n".join(lines), caption


def decision(q, predicted):
    expected = q["reference_group"]
    if predicted == expected:
        return f"Match   ·   {predicted} agrees with the reference label.", TEAL
    return f"Miss   ·   Selected {predicted}   /   Reference label   ·   {expected}", ORANGE


def ranking(q, tag, title, heading, values, caption):
    """One marked bar per intent, with the inputs to that score shown alongside it."""
    chart = Chart(f"{q['id']}    /    {tag}", q["question"], 206 + 37 * len(values))
    values.sort(key=lambda v: -v[2])
    footer, accent = decision(q, values[0][0])
    for x, label in [(30, "Intent"), (286, heading), (673, "Final score"), (914, "Value")]:
        chart.text(x, 126, label, 16, MUTED, bold=True)
    for i, (label, explanation, value) in enumerate(values):
        y = 160 + 37 * i
        color = accent if i == 0 else MUTED
        if i == 0:
            chart.box(18, y - 24, 960, 34, "#f1f6f6", 5)
        chart.text(30, y, label, 18, color, bold=i == 0)
        chart.text(286, y, explanation, 17, INK)
        chart.bar(673, y + 1, 208, value, accent if i == 0 else "#88a4ad")
        chart.text(959, y, f"{value:.3f}", 18, color, "end", True)
    return chart.finish(title, caption, footer, accent)


def cluster_chart():
    pair = next(r for r in rows("second-survey/hybrid-clustering/pair-scores.csv")
                if (r["left_id"], r["right_id"]) == ("S02", "S17"))
    semantic, keyword = float(pair["semantic"]), float(pair["keyword"])
    chart = Chart("S02 + S17    /    COMPLETE LINKAGE", "Two refund timing questions. At what cutoff do they join?", 377)
    chart.text(30, 82, f"MiniLM cosine  {semantic:.3f}     ·     TF-IDF cosine  {keyword:.3f}     ·     Distance = 1 − blended similarity", 17, MUTED)
    for x, label in [(30, "Keyword weight"), (235, "Distance from 0 to 1"), (650, "Distance"), (756, "Cutoff"), (865, "Outcome")]:
        chart.text(x, 125, label, 16, MUTED, bold=True)
    configs = rows("second-survey/hybrid-clustering/metrics.csv")
    pairs = {r["id"]: r for r in rows("second-survey/hybrid-clustering/assignments.csv")}
    for i, row in enumerate(configs[j] for j in (0, 2, 4, 5)):
        weight, cutoff = float(row["keyword_weight"]), float(row["cutoff"])
        dist = 1 - (1 - weight) * semantic - weight * keyword
        field = f"keyword_{weight:.2f}"
        joined = pairs["S02"][field] == pairs["S17"][field]
        y, color = 163 + i * 44, TEAL if joined else ORANGE
        chart.text(30, y, f"{weight:.0%}", 19, bold=True)
        chart.bar(235, y, 375, dist, color)
        x = 235 + 375 * cutoff
        chart.line(x, y - 23, x, y + 8, INK, 2, "5 3")
        chart.text(650, y, f"{dist:.3f}")
        chart.text(756, y, f"{cutoff:.2f}")
        chart.text(865, y, "Joined" if joined else "Apart", 18, color, bold=True)
    return chart.finish("Hybrid clustering",
                        "Blend the two similarities before clustering. At 20% keywords S02 and S17 merge. "
                        "With keywords alone, their distance exceeds the cutoff.",
                        "Dashed marks show cutoffs chosen on survey one. Every cross-group distance must be below the cutoff.")


def rerank_chart(q):
    shortlist = [r for r in rows("second-survey/reranking/candidates.csv") if r["id"] == q["id"]]
    ranked = sorted(shortlist, key=lambda r: -float(r["reranker"]))
    chart = Chart("S03    /    ONE SEED PER INTENT", q["question"], 340)
    chart.text(30, 128, "Step 1   ·   Hybrid shortlist", 18, MUTED, bold=True)
    chart.text(604, 128, "Step 2   ·   TinyBERT scores each pair", 18, MUTED, bold=True)
    for i, r in enumerate(shortlist):
        j = ranked.index(r)
        y1, y2 = 167 + i * 46, 167 + j * 46
        color = ORANGE if j == 0 else TEAL if i == 0 else MUTED
        text = f"{r['seed_id']}   {r['group']}"
        chart.text(30, y1, text, 17, color, bold=True)
        chart.text(376, y1, f"{float(r['hybrid']):.3f}", 18, color, "end")
        chart.line(392, y1 - 6, 580, y2 - 6, color, 3)
        chart.text(604, y2, text, 17, color, bold=True)
        chart.text(966, y2, f"{float(r['reranker']):.3f}", 18, color, "end")
    return chart.finish("Global reranking",
                        "TinyBERT reads the question alongside each of the three best hybrid matches. "
                        "On S03 it moves package condition above the correct deadline question.",
                        *decision(q, ranked[0]["group"]))


def route_chart(q, title, weight, field, stage, caption):
    """Show the topic gate, then the three eligible labels for one six-intent run."""
    qid = q["id"]
    if qid.startswith("S"):
        data = [r for r in rows("second-survey/hybrid-routing/scores.csv")
                if r["id"] == qid and float(r["keyword_weight"]) == weight]
        data = [dict(r, label=r["name"], hybrid=r["blended"]) for r in data]
    else:
        data = [r for r in rows("third-survey/routing-scores.csv") if r["id"] == qid]
    topics = {r["label"]: float(r["hybrid"]) for r in data if r["level"] == "topic"}
    route = max(topics, key=topics.get)
    if field == "choices":
        choices = json.loads((SECOND_RESULTS / "hierarchy/traces.json").read_text())["runs"]["6"]
        scores = next(r["choices"] for r in choices if r["id"] == qid)
    else:
        scores = {r["label"]: float(r[field]) for r in data if r["level"] == "centroid"
                  and r["label"].startswith("Refund") == (route == "Refund")}
    winner = max(scores, key=scores.get)
    footer, accent = decision(q, winner)
    chart = Chart(f"{qid}    /    SIX INTENTS    /    FIVE SEEDS EACH", q["question"], 365)
    topic_rule = "80% MiniLM + 20% TF-IDF" if weight else "MiniLM cosine"
    for x, number, label in [(30, "1", "Topic by " + topic_rule), (472, "2", stage)]:
        chart.box(x, 108, 28, 28, BLUE, 14)
        chart.text(x + 14, 128, number, 17, "#fff", "middle", True)
        chart.text(x + 38, 128, label, 18, MUTED, bold=True)
    for i, (topic, value) in enumerate(topics.items()):
        y = 186 + 75 * i
        color = BLUE if topic == route else MUTED
        chart.text(30, y, topic, 18, color, bold=topic == route)
        chart.bar(127, y + 1, 162, value, color if topic == route else "#a5b7bc")
        chart.text(356, y, f"{value:.3f}", 18, color, "end", True)
        if topic == route:
            chart.line(372, y - 6, 416, y - 6, BLUE, 3)
            chart.line(416, 162, 416, 262, BLUE, 2)
    for i, (label, value) in enumerate(sorted(scores.items(), key=lambda r: -r[1])):
        y = 168 + 50 * i
        color = accent if i == 0 else MUTED
        chart.line(416, y - 6, 451, y - 6, BLUE, 2)
        chart.box(447, y - 10, 8, 8, BLUE, 4)
        chart.text(472, y, label, 17, color, bold=i == 0)
        chart.bar(713, y + 1, 174, value, color if i == 0 else "#90a9b0")
        chart.text(966, y, f"{value:.3f}", 18, color, "end", True)
    chart.text(472, 299, f"Only the three {route} intents remain eligible.", 16, MUTED)
    return chart.finish(title, caption, footer, accent)


def figures():
    questions = {r["id"]: r for folder in ("second-survey/reranking", "third-survey")
                 for r in rows(f"{folder}/assignments.csv")}
    charts = {"Hybrid clustering": cluster_chart()}
    seeds = rows("second-survey/few-shot/scores.csv")
    single = [r for r in seeds if r["shots"] == "1" and r["id"] == "S07"]
    with (FIRST / "questions.csv").open(encoding="utf-8", newline="") as stream:
        wording = {r["id"]: r["question"] for r in csv.DictReader(stream)}
    charts["Nearest seed"] = ranking(
        questions["S07"], "ONE SEED PER INTENT", "Nearest seed", "Seed wording  ·  MiniLM cosine",
        [(r["group"], r["semantic_ids"] + "   " + textwrap.shorten(wording[r["semantic_ids"]], 36, placeholder="…"), float(r["nearest"])) for r in single],
        "Compare the question with each seed and copy the closest seed’s label. Q04 asks how many days delivery took.")
    candidates = [r for r in rows("second-survey/reranking/candidates.csv") if r["id"] == "S07"]
    charts["Hybrid retrieval"] = ranking(
        questions["S07"], "TOP THREE OF FIVE SEEDS", "Hybrid retrieval", "80% MiniLM + 20% TF-IDF",
        [(r["group"], f"{r['seed_id']}   ·   0.8 × {float(r['embedding']):.3f}  +  0.2 × {float(r['keyword']):.3f}",
          float(r["hybrid"])) for r in candidates],
        "Rank seeds by a weighted sum. On S07 the word “did” helps Q01 overtake Q04, changing a correct answer to a miss.")
    charts["Global reranking"] = rerank_chart(questions["S03"])

    many = [r for r in seeds if r["shots"] == "5" and r["id"] == "S14"]
    settings = [
        ("Flat centroid", "centroid", "Average five unit vectors",
         "Average the five normalized seed vectors in each intent, then compare S14 with each center. Refund received wins."),
        ("Top two", "top_two", "Mean of two best cosines",
         "Average the two closest seed scores in each intent. On the same S14 question, refund approval wins by just 0.007."),
        ("Hybrid top two", "hybrid", "Mean of two best hybrid scores",
         "Blend cosine and keyword scores for each seed before picking two per intent. S14 has no keyword overlap with these seeds."),
        ("Per-intent reranking", "reranked", "Mean of two TinyBERT scores",
         "Keep two hybrid matches per intent and average their TinyBERT scores. Rescoring the same shortlist recovers S14."),
    ]
    seed_ids = defaultdict(list)
    for folder, name in [(FIRST, "seed-experiment.csv"), (SEEDS, "few-shot-extra.csv")]:
        with (folder / name).open(encoding="utf-8", newline="") as stream:
            for r in csv.DictReader(stream):
                seed_ids[r["group"]].append(r["id"])
    for title, rule, heading, caption in settings:
        values = []
        for r in many:
            if rule == "centroid":
                detail = "  ".join(seed_ids[r["group"]]) + "   →   center"
            else:
                ids = r["semantic_ids" if rule == "top_two" else "hybrid_ids"].split()
                field = {"top_two": "semantic_values", "hybrid": "hybrid_values", "reranked": "tinybert_values"}[rule]
                scores = [float(v) for v in r[field].split()]
                detail = f"({ids[0]}  {scores[0]:.3f}  +  {ids[1]}  {scores[1]:.3f})  ÷ 2"
            values.append((r["group"], detail, float(r[rule])))
        charts[title] = ranking(questions["S14"], "FIVE SEEDS PER INTENT", title, heading, values, caption)

    charts["Hybrid centroid"] = ranking(
        questions["S11"], "ALL SIX INTENTS", "Hybrid centroid", "80% MiniLM center + 20% TF-IDF center",
        [(r["name"], f"0.8 × {float(r['semantic']):.3f}   +   0.2 × {float(r['keyword']):.3f}",
          float(r["blended"])) for r in rows("second-survey/hybrid-routing/scores.csv")
         if r["id"] == "S11" and r["level"] == "centroid" and float(r["keyword_weight"]) == 0.2],
        "Build a semantic center and a keyword center for each intent. Comparing all six blended scores gives delivery time a narrow lead.")
    routes = [
        ("Routed centroid", "S11", 0, "semantic", "MiniLM intent centroids",
         "Pick the closest topic center first. On S11 the wrong topic excludes the correct intent before the second step."),
        ("Routed top two", "S14", 0, "top_two", "Mean of the two best cosines",
         "Within the selected topic, average the two best semantic matches per intent. S14 reaches Refund but still misses the specific event."),
        ("Routed Qwen", "S02", 0, "choices", "Qwen weights for the three answer letters",
         "Give Qwen the three definitions and examples in the chosen topic. It favors receipt even though S02 asks how long the wait was."),
        ("Routed hybrid centroid", "V35", 0.2, "hybrid", "80% MiniLM + 20% TF-IDF centers",
         "Use the blend twice. V35 reaches Refund, then approval outscores processing time despite the 48-hour interval."),
        ("Routed hybrid top two", "S11", 0.2, "top_two", "Mean of two best hybrid seed scores",
         "Choose the topic with the blended score. Inside Refund, the two strongest hybrid examples per intent put processing time first."),
        ("Hybrid routing only", "V28", 0.2, "semantic", "MiniLM intent centroids",
         "Use keywords only at the topic stage. On V28 they change the route from Delivery to Refund, then MiniLM selects processing time."),
    ]
    for title, qid, weight, field, stage, caption in routes:
        charts[title] = route_chart(questions[qid], title, weight, field, stage, caption)
    return charts
