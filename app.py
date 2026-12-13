"""Run with streamlit run app.py from the demo directory."""

from hashlib import sha256
from html import escape
from io import BytesIO
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline import DEFAULT_THRESHOLD, cluster_embeddings, embed_questions, load_questions

SAMPLE = Path(__file__).parent / "data/first-survey/questions.csv"
DISPLAY = {
    "suggested_group": "Model group",
    "id": "Question ID",
    "question": "Original question",
    "answer_scale": "Answer scale",
    "review_group": "Review group",
    "group_name": "Group name",
    "duplicate_of_id": "Duplicate of",
}


@st.cache_data(show_spinner="Encoding question wording…")
def cached_embeddings(wording: tuple[str, ...]):
    return embed_questions(wording)


def membership_changes(before: pd.Series, after: pd.Series) -> pd.DataFrame:
    """Compare peer sets so renumbering an otherwise identical group is invisible."""
    old = before.groupby(before).groups
    new = after.groupby(after).groups
    transitions = pd.DataFrame({"old": before, "new": after})
    rows = []
    for (old_group, new_group), ids in transitions.groupby(["old", "new"], sort=False).groups.items():
        old_ids, new_ids = old[old_group], new[new_group]
        if not old_ids.equals(new_ids):
            rows.append({
                "Affected IDs": ", ".join(ids),
                "Previous members": ", ".join(old_ids),
                "Current members": ", ".join(new_ids),
            })
    return pd.DataFrame(rows)


def download(label: str, frame: pd.DataFrame, filename: str) -> None:
    st.download_button(label, frame.to_csv(index=False), file_name=filename,
                       mime="text/csv", on_click="ignore")


def show_group_map(labels: pd.Series) -> None:
    cards = []
    for number, members in labels.groupby(labels, sort=True).groups.items():
        chips = "".join(f"<li>{escape(qid)}</li>" for qid in members)
        cards.append(f"<div><strong>Group {number}</strong><ul>{chips}</ul></div>")
    st.html("""
        <style>
        .survey-groups {display:grid; grid-template-columns:repeat(auto-fit,minmax(9rem,1fr)); gap:.55rem}
        .survey-groups > div {border:1px solid #829993; border-radius:.5rem; padding:.55rem .75rem}
        .survey-groups strong {font-size:.85rem}
        .survey-groups ul {display:flex; flex-wrap:wrap; gap:.3rem; list-style:none; margin:.3rem 0 0; padding:0}
        .survey-groups li {padding:.05rem .4rem; margin:0; border-radius:.3rem; background:#dfefe9;
                           color:#153d34; font-size:.85rem; overflow-wrap:anywhere}
        </style>
        """ + '<div class="survey-groups">' + "".join(cards) + "</div>")


def review_panel(model: pd.DataFrame, threshold: float, key: str, state: dict) -> None:
    if "review" not in state:
        st.caption(f"Start with the model groups at {threshold:.2f}. Your review keeps its own groups as you explore other thresholds.")
        if st.button("Start review at this threshold", key=f"start-{key}"):
            state["review"] = model.rename(columns={"threshold": "starting_threshold",
                                                    "suggested_group": "starting_model_group"}).assign(
                review_group=model["suggested_group"], group_name="", duplicate_of_id=""
            ).set_index("id")
            st.rerun()
        return
    review = state["review"]
    st.caption(f"Review started at {review['starting_threshold'].iloc[0]:.2f}. Decisions stay in this browser session. Download the CSV to keep a copy.")
    groups = sorted(review.review_group.unique())

    group = st.selectbox("Review group", groups, format_func=lambda number: f"Group {number}",
                         key=f"group-{key}")
    members = review.index[review.review_group == group]
    group_key = f"{key}-{group}"
    st.dataframe(review.loc[members, ["question", "answer_scale", "group_name", "duplicate_of_id"]]
                 .reset_index().rename(columns=DISPLAY), hide_index=True, width="stretch")

    with st.form(f"name-{group_key}"):
        name = st.text_input("Group name", value=review.loc[members[0], "group_name"])
        if st.form_submit_button("Save group name"):
            review.loc[members, "group_name"] = name.strip()
            st.rerun()

    def question_label(qid: str) -> str:
        return f"{qid} · {review.at[qid, 'question']}"

    if len(members) > 1:
        with st.form(f"split-{group_key}", clear_on_submit=True):
            subset = st.multiselect("Questions to move into a new group", members.tolist(),
                                    format_func=question_label)
            if st.form_submit_button("Split group"):
                if 0 < len(subset) < len(members):
                    review.loc[subset, "review_group"] = max(groups) + 1
                    review.loc[subset, "group_name"] = ""
                    st.rerun()
                st.warning("Select at least one question and leave at least one in this group.")
    st.subheader("Duplicate questions")
    source = st.selectbox("Question to mark", members.tolist(), format_func=question_label,
                          key=f"source-{group_key}")
    canonical = review.index[(review.duplicate_of_id == "") & (review.index != source)]
    options = [None, *canonical]
    current = review.at[source, "duplicate_of_id"] or None
    with st.form(f"duplicate-{key}-{source}"):
        target = st.selectbox("Duplicate of", options, index=options.index(current),
                              format_func=lambda q: "No duplicate" if q is None else question_label(q))
        if st.form_submit_button("Save duplicate decision"):
            if target and review.duplicate_of_id.eq(source).any():
                st.warning("Other questions point to this original. Reassign them before marking it as a duplicate.")
            else:
                review.at[source, "duplicate_of_id"] = target or ""
                st.rerun()
    download("Download human review CSV", review.reset_index(), "human-review.csv")


def main() -> None:
    st.set_page_config(page_title="Survey question review", layout="wide")
    st.title("Survey question review")
    upload = st.sidebar.file_uploader("Survey CSV", type="csv",
                                      help="Columns: id, question, answer_scale. Leave empty to use the sample.")
    payload = upload.getvalue() if upload is not None else SAMPLE.read_bytes()
    st.sidebar.caption(upload.name if upload is not None else "Using the 12-question sample.")
    try:
        questions = load_questions(BytesIO(payload))
    except (ValueError, UnicodeError) as error:
        st.error(f"Could not load survey questions. {error}")
        return
    key = sha256(payload).hexdigest()
    state = st.session_state.setdefault("datasets", {}).setdefault(key, {})
    threshold = st.slider("Cosine distance threshold", 0.0, 2.0, DEFAULT_THRESHOLD, 0.01,
                          help="Higher values allow more distant groups to merge.", key=f"threshold-{key}")
    vectors = cached_embeddings(tuple(questions.question))
    model = questions.assign(suggested_group=cluster_embeddings(vectors, threshold), threshold=threshold)
    labels = model.set_index("id").suggested_group
    if state.get("threshold") != threshold:
        state["previous"] = state.get("threshold")
        state["changes"] = membership_changes(state["labels"], labels) if "labels" in state else None
        state.update(threshold=threshold, labels=labels)

    suggestions, human = st.tabs(["Model suggestions", "Human review"])
    with suggestions:
        sizes = labels.value_counts()
        st.subheader(f"{len(sizes)} suggested groups")
        st.caption(f"{len(model)} questions · {int(sizes.eq(1).sum())} singletons · complete linkage")
        show_group_map(labels)
        if state["previous"] is not None:
            st.markdown(f"**Membership changes from {state['previous']:.2f} to {threshold:.2f}**")
            if state["changes"].empty:
                st.caption("Every question has the same group members at both thresholds.")
            else:
                st.dataframe(state["changes"], hide_index=True, width="stretch")
        columns = ["suggested_group", "id", "question", "answer_scale"]
        st.dataframe(model.sort_values("suggested_group", kind="stable")[columns].rename(columns=DISPLAY),
                     hide_index=True, width="stretch")
        download("Download model suggestions CSV", model, "model-suggestions.csv")
    with human:
        review_panel(model, threshold, key, state)


if __name__ == "__main__":
    main()
