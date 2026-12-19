"""Shared types for all matchers: Faculty, Profile, Match, and the Matcher interface."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

DEFAULT_K = 5


@dataclass(frozen=True)
class Faculty:
    id: str
    name: str
    research_text: str
    title: str = ""
    profile_url: str = ""
    personal_site_url: str | None = None


@dataclass(frozen=True)
class Profile:
    interests: str
    courses: tuple[str, ...] = ()
    id: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "Profile":
        return cls(interests=d.get("interests", ""), courses=tuple(d.get("courses", ())), id=d.get("id", ""))


@dataclass(frozen=True)
class Match:
    faculty_id: str
    score: float
    explanation: str  # one human-readable line: why this faculty member matched
    evidence: dict = field(default_factory=dict, compare=False)  # structured details (terms, sentence, ...)


class Matcher(Protocol):
    name: str

    def match(self, profile: Profile, k: int = DEFAULT_K) -> list[Match]: ...


def top_k(scored: list[tuple[str, float]], k: int) -> list[tuple[str, float]]:
    """Highest scores first; ties broken by faculty id so results are deterministic."""
    return sorted(scored, key=lambda x: (-x[1], x[0]))[:k]


def load_faculty(path: Path | str = "data/faculty.json") -> list[Faculty]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [
        Faculty(
            id=f["id"],
            name=f["name"],
            research_text=f["research_text"],
            title=f.get("title", ""),
            profile_url=f.get("profile_url", ""),
            personal_site_url=f.get("personal_site_url"),
        )
        for f in data["faculty"]
    ]


def load_profiles(path: Path | str = "data/profiles.json") -> list[Profile]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [Profile.from_dict(p) for p in data["profiles"]]
