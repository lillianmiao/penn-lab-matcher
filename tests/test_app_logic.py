"""Tests for the app's Streamlit-free logic. The full app is exercised by a slow AppTest."""

from pathlib import Path

import pytest

from src.app_logic import is_weak_match, load_undergrad, ranked_results, snapshot_dates, undergrad_status
from src.matchers.base import Match, Profile

ROOT = Path(__file__).resolve().parent.parent


class FixedMatcher:
    name = "fixed"

    def __init__(self, ranking):
        self.ranking = ranking
        self.asked_k = None

    def match(self, profile, k=5):
        self.asked_k = k
        return [Match(fid, 1.0 - i / 100, "why") for i, fid in enumerate(self.ranking[:k])]


STATUS = {
    "a": undergrad_status({"accepts_undergrads": "no_undergrads_listed", "evidence": [], "verified": True}),
    "b": undergrad_status({"accepts_undergrads": "yes", "evidence": [{"quote": "q", "url": "u"}], "verified": True}),
    "c": undergrad_status({"accepts_undergrads": "yes", "evidence": [], "verified": False}),  # unverified
    "d": undergrad_status({"accepts_undergrads": "yes", "evidence": [], "verified": True}),
}


def test_unverified_or_missing_shows_unknown():
    assert STATUS["c"].value == "unknown" and STATUS["c"].label == "Unknown"
    assert undergrad_status(None).value == "unknown"
    assert undergrad_status({"accepts_undergrads": "maybe", "verified": True}).value == "unknown"


def test_badge_labels():
    assert STATUS["b"].label == "Takes undergrads" and STATUS["b"].color == "green"
    assert STATUS["a"].label == "No undergrads listed"
    assert undergrad_status({"accepts_undergrads": "no", "evidence": [{"quote": "q", "url": "u"}],
                             "verified": True}).label == "Not taking undergrads"


def test_results_without_filter_are_top_k():
    m = FixedMatcher(list("abcdefg"))
    assert [r.faculty_id for r in ranked_results(m, Profile("x"), 7, STATUS)] == list("abcde")


def test_filter_applies_before_top_k():
    # Only b and d take undergrads (c is unverified). They must surface even though they rank 2nd and 4th.
    m = FixedMatcher(list("abcdefg"))
    out = ranked_results(m, Profile("x"), 7, STATUS, only_undergrads=True)
    assert [r.faculty_id for r in out] == ["b", "d"]
    assert m.asked_k == 7  # asked for the full ranking, not just the top 5


def test_filter_reaches_past_rank_five():
    m = FixedMatcher(["a", "c", "e", "f", "g", "h", "d"])  # d is 7th
    out = ranked_results(m, Profile("x"), 7, STATUS, only_undergrads=True)
    assert [r.faculty_id for r in out] == ["d"]


def test_weak_match_threshold_is_per_matcher():
    assert is_weak_match("embedding", 0.33) and not is_weak_match("embedding", 0.45)
    assert is_weak_match("rerank", 0.39) and not is_weak_match("rerank", 0.40)
    assert is_weak_match("tfidf", 0.0) and not is_weak_match("tfidf", 0.06)
    assert not is_weak_match("unknown-matcher", 0.0)


def test_real_data_loads():
    status = load_undergrad(ROOT / "data/undergrad_status.json")
    assert len(status) == 57
    assert sum(s.value == "yes" for s in status.values()) == 10
    dates = snapshot_dates(ROOT / "data/faculty.json", ROOT / "data/courses.json")
    assert dates == {"faculty": "2026-11-22", "courses": "2026-11-22", "catalog_year": "2026-27"}


@pytest.mark.slow
def test_app_runs_end_to_end():
    """Runs app.py with the real model: enter interests, check 5 result cards render."""
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    assert not at.exception
    at.text_area[0].input("robots that learn to grasp objects").run()
    at.button(key="find").click().run()
    assert not at.exception
    assert len([m for m in at.markdown if m.value.startswith("### ")]) == 5


@pytest.mark.slow
def test_app_flags_weak_matches_and_nests_courses_in_advanced():
    from streamlit.testing.v1 import AppTest

    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
    at.run()
    advanced = at.expander[0]
    assert advanced.label == "Advanced" and len(advanced.multiselect) == 1  # course picker lives in Advanced
    at.text_area[0].input("medieval French poetry")  # off-topic: all 5 score < 0.2.run()
    at.button(key="find").click().run()
    assert not at.exception
    assert sum("weaker match" in m.value for m in at.markdown) == 5


def test_undergrad_evidence_has_no_student_names_or_emails():
    """Evidence quotes are cut to the section heading: one line, no emails. Lists of student names must not be
    committed (re-running src.scraper.undergrad produces full quotes; cut them before committing)."""
    import json
    import re

    data = json.loads((ROOT / "data/undergrad_status.json").read_text(encoding="utf-8"))
    quotes = [ev["quote"] for entry in data.values() for ev in entry.get("evidence") or []]
    assert quotes
    for q in quotes:
        assert "\n" not in q, q
        assert not re.search(r"[\w.+-]+@[\w-]+\.[\w.]+", q), q
        assert len(q) <= 80, q
