"""Render the saved comparison without loading any models."""

import csv
from html import escape
from pathlib import Path

DEFAULT = Path(__file__).parent / "examples/third-survey"
PRIMARY = ("kw20%_routed_centroid", "kw20%_hybrid_route_only")
LABELS = {
    "nearest_seed": "Nearest seed", "hybrid_seed": "Hybrid, one seed",
    "rerank_global3": "TinyBERT, top three overall", "cluster_default": "App cutoff 0.30",
    "centroid": "Centroid", "nearest": "Nearest seed", "top_two": "Top-2 cosine",
    "hybrid": "Top-2 hybrid", "reranked": "TinyBERT per intent",
    "flat": "Flat centroid", "routed_llm": "Routed Qwen",
    "flat_centroid": "Flat centroid", "routed_centroid": "Routed centroid",
    "flat_top_two": "Flat top-2", "routed_top_two": "Routed top-2",
    "hybrid_route_only": "Route then MiniLM centroid",
}


def describe(code):
    if code in LABELS:
        return LABELS[code]
    if code.startswith("cluster_kw"):
        return code.removeprefix("cluster_kw").replace("_cut", " keywords · cutoff ")
    if code.startswith("kw"):
        weight, rule = code.split("_", 1)
        return f"{LABELS[rule]} · {weight[2:]} keywords"
    family, n, rule = code.split("_", 2)
    count = f"{n} seeds per intent" if family == "few" else f"{n} intents"
    return f"{LABELS[rule]} · {count}"


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def result(m, questions, scores):
    code = m["method"]
    labels = int(m["intents"])
    if labels:
        old, new = [f'{int(float(m[k]))}/{n} · {float(m[k])/n:.1%}'
                    for k, n in [("survey2_correct", 18), ("correct", 36)]]
        change = f'{float(m["delta_pp"]):+.1f} pp'
        cases = [q for q in questions if q["reference_group"] != q[code]]
    else:
        old = new = change = "—"
        cases = sorted(questions, key=lambda q: int(q[code]))
    note = ""
    if code in PRIMARY:
        column = "hybrid" if code == PRIMARY[0] else "semantic"
        kind = "80% MiniLM + 20% TF-IDF" if column == "hybrid" else "MiniLM cosine"
        note = (f'<p>Topic correct on {int(float(m["topic_correct"]))}/36. '
                f'Numbers under each label show {kind} similarity within the chosen topic. '
                'The highest score wins.</p>')

    def cell(q, label):
        text = escape(label)
        if code in PRIMARY:
            score = float(scores[q["id"], label][column])
            text += f"<small>{score:.4f}</small>"
        return text

    precision = f"{float(m['precision']):.3f}" if int(m["tp"]) + int(m["fp"]) else "— (no predicted pairs)"
    details = "".join(
        f'<tr><td>{q["id"]}</td><td>{escape(q["question"])}<small>{escape(q["answer_scale"])}</small></td>'
        f'<td>{cell(q, q["reference_group"])}</td><td>{cell(q, q[code])}</td></tr>' for q in cases)
    opened = " open" if code == PRIMARY[0] else ""
    metric = "Errors" if labels else "All cluster assignments"
    return f"""<details{opened}><summary><span class="row"><b>{describe(code)}</b>
    <span>{old}</span><span>{new}</span><span>{change}</span>
    <span>{float(m['survey2_pair_f1']):.3f} → {float(m['f1']):.3f}</span></span></summary>
    <p>Survey 3 · {m['tp']} correct pairs, {m['fp']} extra pairs, {m['fn']} missed pairs ·
    Pair precision {precision} · Recall {float(m['recall']):.3f}</p>
    {note}<div class="scroll"><table><thead><tr><th>ID</th><th>{metric}</th><th>Reference</th><th>Prediction</th></tr></thead>
    <tbody>{details}</tbody></table></div></details>"""


def build_report(output=DEFAULT):
    questions = read(output / "assignments.csv")
    metrics = read(output / "metrics.csv")
    scores = {(r["id"], r["label"]): r for r in read(output / "routing-scores.csv")
              if r["level"] == "centroid"}
    groups = [
        ("The two methods that scored 18/18", lambda k: k in PRIMARY),
        ("Six intents · centroid and top-2 by keyword weight", lambda k: k.startswith("kw")),
        ("Five and six intents · topic routing and Qwen", lambda k: k.startswith("hierarchy")),
        ("Five intents · one, three or five examples", lambda k: k.startswith("few")),
        ("Five intents · original retrieval and reranking", lambda k: k in LABELS and k != "cluster_default"),
        ("Clustering · no predefined intent names", lambda k: k.startswith("cluster")),
    ]
    page = ["""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Survey 3 · Can the best methods repeat 100%?</title>
<style>
*{box-sizing:border-box}body{font:16px/1.48 system-ui,sans-serif;color:#15333a;background:#f5f6f2;max-width:1140px;margin:auto;padding:24px}
h1{font-size:clamp(1.85rem,4vw,2.7rem);letter-spacing:-.045em;line-height:1.12;margin:8px 0}
h2{font-size:1.2rem;margin:24px 0 9px}p,small,.head{color:#45616a}small{display:block}
p{font-size:.94rem;margin:8px 0}a{color:#076653}section{overflow-x:auto}
details{border:1px solid #d8e1dd;border-radius:8px;background:white;margin:5px 0;padding:0 13px}
summary{cursor:pointer;list-style:none}summary::-webkit-details-marker{display:none}
.row{display:grid;grid-template-columns:minmax(245px,2fr) 1fr 1fr .75fr 1fr;gap:8px;align-items:center;padding:12px 0;font-size:.92rem;font-variant-numeric:tabular-nums}
.row span{text-align:right}.head{font-weight:600;padding:4px 14px;font-size:.82rem}
summary b:before{content:'+ ';color:#067363}details[open] summary b:before{content:'− '}
details[open]{border-color:#68a49b}summary:hover,details[open] summary{color:#076653}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;font-size:.9rem;margin:5px 0 14px;text-align:left;min-width:660px}
td,th{padding:9px 10px;border-bottom:1px solid #d8e1dd}th{background:#e6f1ec}td:nth-child(2){width:49%}td:last-child{color:#823f1c}
@media(max-width:840px){body{padding:12px}.row{grid-template-columns:1fr 1fr;gap:6px}.head{display:none}.row b{grid-column:1/-1}.row span{text-align:left;font-size:.83rem}.row span:nth-child(2):before{content:"S2 "}.row span:nth-child(3):before{content:"S3 "}.row span:last-child:before{content:"Pair F1 "}}
</style><main>
<small>ECOMMERCE SURVEYS · FROZEN COMPARISON</small>
<h1>Did 100% hold on fresh questions?</h1>
<p><strong>Both previous winners scored 32/36 (88.9%). They chose the correct topic every time and missed the same four intents.</strong></p>
<p>Survey 2 had 18 questions. Survey 3 has 36, six per intent. Compare percentages across surveys. Expand any run to inspect its errors. The reference labels are synthetic and were frozen before scoring.</p>
<p>Change is in percentage points (pp). Pair F1 compares grouping on 153 pairs and 630 pairs respectively. Five-intent methods cannot name the six refund processing time questions. The accuracy ceiling for those methods is 30/36. Clustering assigns numbers only.</p>
<p><a href="metrics.csv">Full metrics</a> · <a href="assignments.csv">Predictions</a> · <a href="routing-scores.csv">20% score breakdown</a> · <a href="hierarchy.json">Qwen prompts and weights</a></p>"""]
    remaining = {m["method"]: m for m in metrics}
    for title, match in groups:
        page.append(f'<h2>{title}</h2><div class="row head"><b>Method</b><span>Survey 2</span>'
                    '<span>Survey 3</span><span>Change</span><span>Pair F1 · S2 → S3</span></div>')
        for code in list(remaining):
            if match(code):
                page.append(result(remaining.pop(code), questions, scores))
    if remaining:
        raise ValueError(f"Ungrouped methods: {list(remaining)}")
    (output / "index.html").write_text("\n".join(page) + "</main></html>", encoding="utf-8")


if __name__ == "__main__":
    build_report()
