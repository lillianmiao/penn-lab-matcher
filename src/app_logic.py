"""Streamlit-free logic for app.py: loading app data, the undergrad filter and badge text.

Kept separate from app.py so it can be unit-tested without Streamlit or the embedding model.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .matchers.base import Match, Matcher, Profile

RESULTS_SHOWN = 5

BADGES = {
    "yes": ("Takes undergrads", "green"),
    "no_undergrads_listed": ("No undergrads listed", "gray"),
    "no": ("Not taking undergrads", "red"),
    "unknown": ("Unknown", "gray"),
}


# Scores below these get a subtle "weaker match" note on the card. Display only: never used by the matchers
# or the eval. Picked from the top-5 score distribution on the 15 benchmark profiles (see docs/matching.md):
# embedding and re-rank scores there split into <= 0.344 (one vague profile) and >= 0.428, so 0.40 sits in
# the gap. TF-IDF scores have no gap; 0.035 is roughly their 10th percentile.
WEAK_MATCH_THRESHOLDS = {"embedding": 0.40, "rerank": 0.40, "tfidf": 0.035}


def is_weak_match(matcher_name: str, score: float) -> bool:
    threshold = WEAK_MATCH_THRESHOLDS.get(matcher_name)
    return threshold is not None and score < threshold


@dataclass(frozen=True)
class UndergradStatus:
    value: str  # yes / no_undergrads_listed / no / unknown, after applying `verified`
    evidence: tuple[dict, ...]
    group_page_url: str | None

    @property
    def label(self) -> str:
        return BADGES[self.value][0]

    @property
    def color(self) -> str:
        return BADGES[self.value][1]


def undergrad_status(entry: dict | None) -> UndergradStatus:
    """Only verified entries count; anything unverified or missing shows as unknown."""
    if not entry or not entry.get("verified") or entry.get("accepts_undergrads") not in BADGES:
        return UndergradStatus("unknown", (), None)
    return UndergradStatus(entry["accepts_undergrads"], tuple(entry.get("evidence", ())), entry.get("group_page_url"))


def load_undergrad(path: Path | str = "data/undergrad_status.json") -> dict[str, UndergradStatus]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {fid: undergrad_status(entry) for fid, entry in raw.items()}


def ranked_results(
    matcher: Matcher,
    profile: Profile,
    n_faculty: int,
    undergrad: dict[str, UndergradStatus],
    only_undergrads: bool = False,
    k: int = RESULTS_SHOWN,
) -> list[Match]:
    """Top k matches. With only_undergrads, the filter is applied to the full ranking *before* taking k.

    The re-rank matcher only re-scores its top-20 pool, so with the filter on it can return fewer than k.
    """
    matches = matcher.match(profile, k=n_faculty)
    if only_undergrads:
        matches = [m for m in matches if undergrad.get(m.faculty_id, undergrad_status(None)).value == "yes"]
    return matches[:k]


def snapshot_dates(
    faculty_path: Path | str = "data/faculty.json", courses_path: Path | str = "data/courses.json"
) -> dict[str, str]:
    faculty = json.loads(Path(faculty_path).read_text(encoding="utf-8"))
    courses = json.loads(Path(courses_path).read_text(encoding="utf-8"))
    return {
        "faculty": faculty.get("scraped_at", "?"),
        "courses": courses.get("snapshot_date", "?"),
        "catalog_year": courses.get("catalog_year") or "?",
    }
