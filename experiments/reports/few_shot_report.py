"""Build an offline, inspectable report from the fixed few-shot runs."""

import json
from html import escape
from pathlib import Path

import pandas as pd

from experiments.paths import TEMPLATES

METHODS = {
    "centroid": ("Centroid", "Average the normalized seed vectors, then compare the question with that mean using cosine similarity."),
    "nearest": ("Nearest seed", "Use the largest cosine similarity within each group."),
    "top_two": ("Top two", "Average the two highest cosine similarities in each group."),
    "hybrid": ("Hybrid", "Blend 80% MiniLM cosine with 20% TF-IDF cosine per seed, then average the best two per group."),
    "reranked": ("TinyBERT", "Select the best two hybrid matches per group, then average their TinyBERT scores."),
}

HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>How many examples does a group need?</title>
<style>
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;color:#14323a;background:#f4f6f3;margin:auto;max-width:1150px;padding:20px}
h1,h2,h3,p{margin:0 0 .6rem}h1{line-height:1.1;font-size:clamp(2rem,4vw,3rem);letter-spacing:-.04em}
p,small{color:#415e64}a,summary{color:#006756;cursor:pointer}a{font-weight:600}
nav,.grid,.row{display:flex;gap:10px;flex-wrap:wrap}nav{margin:14px 0}nav a{padding:6px 10px;background:white;border:1px solid #b6cdc9;border-radius:6px;text-decoration:none}
a:hover,a:focus,nav a[aria-current]{background:#11453e;color:white}
.grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));margin:13px 0 28px}
article{border:1px solid #cbd9d6;border-radius:10px;background:white;padding:15px;font-variant-numeric:tabular-nums}
.row{justify-content:space-between;gap:3px;font-size:.91rem}small{display:block;margin:4px 0}
.good,.bad{font-weight:650;color:#006756}.bad{color:#943c15}
.track{height:8px;background:#eff1f1;margin:4px 0 11px;border-radius:2px;overflow:hidden}
.track span{display:block;height:100%;background:#93adae}.track .good{background:#0b806a}.track .bad{background:#bb5422}
details{margin-top:10px;border-top:1px solid #d4dedc;padding-top:8px;font-size:.9rem}
summary{font-weight:600}section{scroll-margin-top:10px}section:target h2{border-left:4px solid #0b806a;padding-left:10px}
@media(max-width:850px){.grid{grid-template-columns:1fr}body{padding:12px}}
</style></head><body><main id="top"><h1>How many examples does a group need?</h1>
<p>Survey two · 18 questions · Five possible groups · 1, 3 or 5 examples per group</p>
<p>Start with S09 and compare the two refund scores. Try S03 for a reversal and S02 for a missing category.</p>"""


def card(method, result, scores, seeds, summary) -> str:
    correct = result.predicted == result.reference_group
    tone = "good" if correct else "bad"
    verdict = "Match" if correct else "Mismatch"
    action = "Review" if result.review else "Auto-accept"
    html = [f"""<article><h3>{result.shots} {'example' if result.shots == 1 else 'examples'} per group</h3>
        <small>Survey total · {summary.correct}/18 correct · Pair F1 {summary.f1:.3f}</small>
        <p class="{tone}">{verdict} · {escape(result.predicted)}</p>"""]
    evidence = []
    for row in scores.sort_values(method, ascending=False, kind="stable").itertuples():
        value = getattr(row, method)
        color = tone if row.group == result.predicted else ""
        html.append(f"""<div class="row"><span>{escape(row.group)}</span><b>{value:.4f}</b></div>
            <div class="track"><span class="{color}" style="width:{max(0,value)*100:.3f}%"></span></div>""")
        if method == "centroid":
            ids = [i for i in summary.seed_ids.split() if seeds.at[i, "group"] == row.group]
            values = [""] * len(ids)
        elif method in ("nearest", "top_two"):
            k = 1 if method == "nearest" else 2
            ids, values = row.semantic_ids.split()[:k], row.semantic_values.split()[:k]
        else:
            ids = row.hybrid_ids.split()
            values = (row.hybrid_values if method == "hybrid" else row.tinybert_values).split()
        evidence.append(f"<b>{escape(row.group)}</b>")
        for seed_id, score in zip(ids, values, strict=True):
            evidence.append(f"<p>{escape(seed_id)} · {escape(seeds.at[seed_id, 'question'])} {score}</p>")
    html.append(f"<small>{action} · Gap {result.margin:.4f}</small>")
    html.append("<details><summary>Show contributing seeds</summary>" + "".join(evidence) + "</details></article>")
    return "".join(html)


def build_report(output: Path, pool: pd.DataFrame, evidence: list[dict]) -> None:
    assignments = pd.read_csv(output / "assignments.csv")
    metrics = pd.read_csv(output / "metrics.csv").set_index(["method", "shots"])
    scores = pd.read_csv(output / "scores.csv")
    data = {
        "rows": [
            {**record, **detail}
            for record, detail in zip(scores.to_dict("records"), evidence, strict=True)
        ],
        "seeds": pool.question.to_dict(),
        "questions": assignments.drop_duplicates("id").set_index("id")[
            ["question", "reference_group"]
        ].to_dict("index"),
        "totals": metrics.reset_index()[["shots", "method", "correct"]].to_dict("records"),
    }
    template = (TEMPLATES / "few_shot_template.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    report = template.replace("{{DATA}}", payload.replace("<", r"\u003c"))
    (output / "compare.html").write_text(report, encoding="utf-8")
    scores = scores.set_index(["id", "shots"]).sort_index()
    ids = list(assignments.id.unique())
    ids.insert(0, ids.pop(ids.index("S09")))
    for method, (_, explanation) in METHODS.items():
        parts = [HEADER, '<nav aria-label="Methods"><a href="compare.html">Compare all five methods</a>']
        for name, (title, _) in METHODS.items():
            current = ' aria-current="page"' if name == method else ""
            parts.append(f'<a href="{name}.html"{current}>{title}</a>')
        parts.append(f'</nav><p>{explanation} With one seed, use its score alone.</p>')
        parts.append('<nav aria-label="Questions">' + "".join(f'<a href="#{i}">{i}</a>' for i in ids) + "</nav>")
        parts.append('<p>Review if the top two groups differ by less than 0.05. This experimental rule can miss errors. '
                     'Q IDs come from survey one. F IDs are synthetic. The reference is the demo author’s label.</p>')
        subset = assignments.loc[assignments.method == method]
        for qid in ids:
            rows = subset.loc[subset.id == qid]
            first = rows.iloc[0]
            note = "" if first.reference_group in pool.group.values else " · No seed represents this group"
            parts.append(f'<section id="{qid}"><h2>{qid} · {escape(first.question)}</h2>'
                         f'<p>Reference · <b>{escape(first.reference_group)}</b>{note} · <a href="#top">Back to methods</a></p><div class="grid">')
            for row in rows.itertuples():
                parts.append(card(method, row, scores.loc[(qid, row.shots)], pool, metrics.loc[(method, row.shots)]))
            parts.append("</div></section>")
        (output / f"{method}.html").write_text("\n".join(parts) + "</main></body></html>", encoding="utf-8")
