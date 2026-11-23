"""Validate data/profiles.json against the labeling rubric (docs/benchmark.md).

Usage:
    python -m src.eval.validate_profiles                 # strict: every profile must be complete
    python -m src.eval.validate_profiles --allow-empty   # skip untouched templates (while labeling)

Checks:
  - exactly 15 profiles with unique ids
  - interests is non-empty text
  - 2-6 courses, each a real undergrad CIS code from data/courses.json ("CIS 1210" form), no repeats
  - 3-6 relevant_faculty_ids, each a real id from data/faculty.json, no repeats
Exits 1 and lists every problem if anything fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

EXPECTED_PROFILES = 15
COURSES_RANGE = (2, 6)
LABELS_RANGE = (3, 6)
FIELDS = {"id", "interests", "courses", "relevant_faculty_ids", "notes"}


def is_empty_template(p: dict) -> bool:
    return not p.get("interests") and not p.get("courses") and not p.get("relevant_faculty_ids")


def validate(profiles: list[dict], faculty_ids: set[str], course_codes: set[str], allow_empty: bool = False) -> list[str]:
    errors: list[str] = []
    if len(profiles) != EXPECTED_PROFILES:
        errors.append(f"expected {EXPECTED_PROFILES} profiles, found {len(profiles)}")

    seen: set[str] = set()
    for n, p in enumerate(profiles, 1):
        pid = p.get("id") or f"#{n}"
        where = f"{pid}:"
        if pid in seen:
            errors.append(f"{where} duplicate id")
        seen.add(pid)

        missing = FIELDS - set(p)
        extra = set(p) - FIELDS
        if missing:
            errors.append(f"{where} missing fields {sorted(missing)}")
        if extra:
            errors.append(f"{where} unexpected fields {sorted(extra)}")

        if allow_empty and is_empty_template(p):
            continue

        interests = p.get("interests", "")
        if not isinstance(interests, str) or not interests.strip():
            errors.append(f"{where} interests is empty")

        courses = p.get("courses", [])
        lo, hi = COURSES_RANGE
        if not lo <= len(courses) <= hi:
            errors.append(f"{where} has {len(courses)} courses (need {lo}-{hi})")
        for c in courses:
            if c not in course_codes:
                errors.append(f"{where} unknown course {c!r} (use undergrad CIS codes like 'CIS 1210')")
        if len(set(courses)) != len(courses):
            errors.append(f"{where} repeated courses")

        labels = p.get("relevant_faculty_ids", [])
        lo, hi = LABELS_RANGE
        if not lo <= len(labels) <= hi:
            errors.append(f"{where} has {len(labels)} relevant faculty (need {lo}-{hi})")
        for fid in labels:
            if fid not in faculty_ids:
                errors.append(f"{where} unknown faculty id {fid!r}")
        if len(set(labels)) != len(labels):
            errors.append(f"{where} repeated faculty ids")

        if not isinstance(p.get("notes", ""), str):
            errors.append(f"{where} notes must be a string")
    return errors


def load_ids(faculty_path: Path, courses_path: Path) -> tuple[set[str], set[str]]:
    faculty = json.loads(faculty_path.read_text(encoding="utf-8"))["faculty"]
    courses = json.loads(courses_path.read_text(encoding="utf-8"))["courses"]
    return {f["id"] for f in faculty}, {c["code"] for c in courses}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profiles", type=Path, default=Path("data/profiles.json"))
    parser.add_argument("--faculty", type=Path, default=Path("data/faculty.json"))
    parser.add_argument("--courses", type=Path, default=Path("data/courses.json"))
    parser.add_argument("--allow-empty", action="store_true", help="skip profiles that are still empty templates")
    args = parser.parse_args(argv)

    profiles = json.loads(args.profiles.read_text(encoding="utf-8"))["profiles"]
    faculty_ids, course_codes = load_ids(args.faculty, args.courses)
    errors = validate(profiles, faculty_ids, course_codes, allow_empty=args.allow_empty)

    filled = sum(not is_empty_template(p) for p in profiles)
    if errors:
        print(f"{len(errors)} problem(s) in {args.profiles} ({filled}/{len(profiles)} profiles filled):")
        for e in errors:
            print(f"  - {e}")
        return 1
    print(f"OK: {args.profiles} ({filled}/{len(profiles)} profiles filled)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
