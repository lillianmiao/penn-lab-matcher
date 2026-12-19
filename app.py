"""Penn CIS research matcher: Streamlit UI.

Run from the repo root:
    streamlit run app.py
"""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from src.app_logic import RESULTS_SHOWN, is_weak_match, load_undergrad, ranked_results, snapshot_dates
from src.matchers.base import Profile, load_faculty
from src.matchers.embedding import EmbeddingMatcher
from src.matchers.rerank import RerankMatcher, load_courses
from src.matchers.tfidf import TfidfMatcher

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
REPO_URL = "https://github.com/lillianmiao/penn-lab-matcher"

MATCHERS = {
    "embedding": "Embedding similarity (default)",
    "rerank": "Embedding + course re-rank",
    "tfidf": "TF-IDF keywords (baseline)",
}
PLACEHOLDER = (
    "e.g. I'm curious how robots can learn to pick up new objects by watching people, "
    "and how computer vision helps them understand a scene."
)


@st.cache_resource(show_spinner="Loading the matching model (first run only)…")
def load_matchers():
    faculty = load_faculty(DATA / "faculty.json")
    embedding = EmbeddingMatcher(faculty, cache_dir=DATA / "embeddings")
    return {
        "faculty": {f.id: f for f in faculty},
        "embedding": embedding,
        "rerank": RerankMatcher(embedding, load_courses(DATA / "courses.json")),
        "tfidf": TfidfMatcher(faculty),
    }


@st.cache_data
def load_static():
    return {
        "courses": load_courses(DATA / "courses.json"),
        "undergrad": load_undergrad(DATA / "undergrad_status.json"),
        "dates": snapshot_dates(DATA / "faculty.json", DATA / "courses.json"),
    }


def md(text: str) -> str:
    """Escape characters Streamlit markdown would otherwise interpret ($ starts LaTeX)."""
    return text.replace("$", "\\$")


def render_card(rank: int, match, faculty, status, weak: bool) -> None:
    with st.container(border=True):
        st.markdown(f"### {rank}. {md(faculty.name)}")
        st.caption(md(faculty.title or "Faculty, Computer and Information Science"))
        left, right = st.columns([3, 2])
        with left:
            st.badge(status.label, color=status.color)
        with right:
            weak_note = (" <span style='opacity:0.6' title='Lower similarity than most results for typical "
                         "student interests. Check the matched sentence before reaching out.'>· weaker match</span>"
                         if weak else "")
            st.markdown(f"<div style='text-align:right'>Match score <b>{match.score:.2f}</b>{weak_note}</div>",
                        unsafe_allow_html=True)
        st.markdown(f"**Why this matched:** {md(match.explanation)}")

        with st.expander("Undergrad info: where this comes from"):
            if status.value == "yes":
                st.markdown("Checked by hand on their group or personal website:")
                for ev in status.evidence:
                    quote = md(ev["quote"]).replace("\n", " · ")
                    st.markdown(f"> {quote}\n\n[Source]({ev['url']})")
            elif status.value == "no":
                for ev in status.evidence:
                    st.markdown(f"> {md(ev['quote'])}\n\n[Source]({ev['url']})")
            elif status.value == "no_undergrads_listed":
                page = f"[their group page]({status.group_page_url})" if status.group_page_url else "their group page"
                st.markdown(f"No current undergraduates are listed on {page}. That doesn't mean they won't take one: "
                            "it's worth asking.")
            else:
                st.markdown("We couldn't find a group page or any mention of undergrads on their website.")

        links = [f"[CIS profile]({faculty.profile_url})"]
        if faculty.personal_site_url:
            links.append(f"[Personal site]({faculty.personal_site_url})")
        st.markdown(" · ".join(links))


def main() -> None:
    st.set_page_config(page_title="Penn CIS Research Matcher", page_icon="🔬", layout="centered")
    st.title("Penn CIS Research Matcher")
    st.write("Find Penn CIS faculty whose research fits what you're curious about.")

    static = load_static()
    courses = static["courses"]
    undergrad = static["undergrad"]

    interests = st.text_area(
        "Your research interests",
        placeholder=PLACEHOLDER,
        height=110,
    )
    st.caption("Describe 1–2 topics you're curious about — more detail gives better matches.")

    only_undergrads = st.toggle(
        "Show only faculty who take undergrads",
        value=False,
        help="Faculty whose websites list current undergraduate researchers or invite undergrads, checked by hand.",
    )

    with st.expander("Advanced"):
        matcher_name = st.radio(
            "Matching method",
            options=list(MATCHERS),
            index=0,
            format_func=MATCHERS.get,
            help="Embedding similarity tied the course re-rank on our 15-profile benchmark and is simpler, "
            "so it's the default. TF-IDF is the keyword baseline.",
        )
        selected_courses = st.multiselect(
            "CIS courses you've taken (optional)",
            options=sorted(courses),
            format_func=lambda c: f"{c} — {courses[c]['title']}",
            help="Only the course re-rank method uses these: it nudges up faculty whose research is close to "
            "your courses.",
        )
        if matcher_name == "rerank" and not selected_courses:
            st.caption("Add courses for the re-rank to have any effect.")
        elif matcher_name != "rerank" and selected_courses:
            st.caption("Courses only affect the course re-rank method.")

    if st.button("Find matches", type="primary", key="find"):
        if not interests.strip():
            st.warning("Describe at least one research interest first.")
            return
        st.session_state["query"] = (interests.strip(), tuple(selected_courses), matcher_name, only_undergrads)

    query = st.session_state.get("query")
    if query:
        text, chosen_courses, name, filtered = query
        resources = load_matchers()
        results = ranked_results(
            resources[name],
            Profile(interests=text, courses=chosen_courses),
            n_faculty=len(resources["faculty"]),
            undergrad=undergrad,
            only_undergrads=filtered,
        )
        st.subheader(f"Top {len(results)} matches" if results else "No matches")
        if filtered and len(results) < RESULTS_SHOWN:
            st.info(f"Only {len(results)} matching faculty are confirmed to take undergrads. "
                    "Turn off the filter to see everyone.")
        for rank, match in enumerate(results, 1):
            render_card(rank, match, resources["faculty"][match.faculty_id], undergrad[match.faculty_id],
                        weak=is_weak_match(name, match.score))

    dates = static["dates"]
    st.divider()
    st.caption(
        f"Faculty research text from cis.upenn.edu, scraped {dates['faculty']}. "
        f"Courses from the {dates['catalog_year']} Penn catalog, saved {dates['courses']}. "
        f"Undergrad info checked by hand on faculty websites. [Source code on GitHub]({REPO_URL})"
    )


main()
