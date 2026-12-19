"""Faculty matchers behind one interface: match(profile, k=5) -> list[Match]."""

from .base import Faculty, Match, Matcher, Profile, load_faculty, load_profiles

__all__ = ["Faculty", "Match", "Matcher", "Profile", "load_faculty", "load_profiles"]
