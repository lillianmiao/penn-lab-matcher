import json
from pathlib import Path

from src.eval.cheatsheet import badge, summary
from src.eval.validate_profiles import is_empty_template, load_ids, validate

ROOT = Path(__file__).resolve().parent.parent
FACULTY = {"rajeev-alur", "shivani-agarwal", "andrew-head", "eric-wong"}
COURSES = {"CIS 1200", "CIS 1210", "CIS 3200", "CIS 4190"}


def profile(pid="p01", **kw):
    p = {
        "id": pid,
        "interests": "Machine learning theory.",
        "courses": ["CIS 1210", "CIS 4190"],
        "relevant_faculty_ids": ["shivani-agarwal", "eric-wong", "rajeev-alur"],
        "notes": "",
    }
    p.update(kw)
    return p


def fifteen(**kw):
    return [profile(f"p{i:02d}", **kw) for i in range(1, 16)]


def check(profiles, allow_empty=False):
    return validate(profiles, FACULTY, COURSES, allow_empty=allow_empty)


# --- validator -------------------------------------------------------------------


def test_valid_profiles_pass():
    assert check(fifteen()) == []


def test_wrong_profile_count():
    assert any("expected 15" in e for e in check(fifteen()[:14]))


def test_duplicate_ids():
    ps = fifteen()
    ps[1]["id"] = "p01"
    assert any("duplicate id" in e for e in check(ps))


def test_unknown_faculty_and_course():
    ps = fifteen()
    ps[0]["relevant_faculty_ids"] = ["shivani-agarwal", "eric-wong", "not-a-person"]
    ps[0]["courses"] = ["CIS 1210", "CIS 5200"]  # grad course is not in courses.json
    errors = check(ps)
    assert any("unknown faculty id 'not-a-person'" in e for e in errors)
    assert any("unknown course 'CIS 5200'" in e for e in errors)


def test_label_count_bounds():
    too_few = fifteen(relevant_faculty_ids=["eric-wong", "rajeev-alur"])
    too_many = fifteen(relevant_faculty_ids=sorted(FACULTY) + ["extra-1", "extra-2", "extra-3"])
    assert any("2 relevant faculty (need 3-6)" in e for e in check(too_few))
    assert any("7 relevant faculty (need 3-6)" in e for e in check(too_many))


def test_course_count_and_repeats():
    errors = check(fifteen(courses=["CIS 1210", "CIS 1210"]))
    assert any("repeated courses" in e for e in errors)
    assert check(fifteen(courses=["CIS 1210"])) == []  # 1 course is allowed
    assert any("has 0 courses (need 1-6)" in e for e in check(fifteen(courses=[])))
    seven = ["CIS 1200", "CIS 1210", "CIS 3200", "CIS 4190", "CIS 4500", "CIS 4550", "CIS 4600"]
    assert any("has 7 courses (need 1-6)" in e for e in validate(fifteen(courses=seven), FACULTY, set(seven)))


def test_empty_interests():
    assert any("interests is empty" in e for e in check(fifteen(interests="  ")))


def test_missing_and_extra_fields():
    ps = fifteen()
    del ps[0]["notes"]
    ps[1]["label"] = "x"
    errors = check(ps)
    assert any("missing fields ['notes']" in e for e in errors)
    assert any("unexpected fields ['label']" in e for e in errors)


def test_empty_templates_fail_strict_but_pass_with_allow_empty():
    templates = [
        {"id": f"p{i:02d}", "interests": "", "courses": [], "relevant_faculty_ids": [], "notes": ""}
        for i in range(1, 16)
    ]
    assert all(is_empty_template(p) for p in templates)
    assert check(templates) != []
    assert check(templates, allow_empty=True) == []


def test_committed_templates_are_well_formed():
    """data/profiles.json always has 15 profiles with the right fields (filled or not)."""
    profiles = json.loads((ROOT / "data/profiles.json").read_text())["profiles"]
    faculty_ids, course_codes = load_ids(ROOT / "data/faculty.json", ROOT / "data/courses.json")
    assert validate(profiles, faculty_ids, course_codes, allow_empty=True) == []


# --- cheat sheet -----------------------------------------------------------------


def test_summary_skips_scene_setting_and_initials():
    text = (
        "As AI shapes daily life, fairness matters. "
        "Benjamin C. Lee's research studies energy-efficient computer systems. More text."
    )
    assert summary(text, "Benjamin C. Lee") == "Benjamin C. Lee's research studies energy-efficient computer systems."


def test_summary_falls_back_to_first_sentence():
    assert summary("Robots learn from video. They also plan.", "Jane Doe") == "Robots learn from video."


def test_badge_shows_unknown_for_unverified():
    assert badge({"accepts_undergrads": "yes", "verified": True}) == "Takes undergrads"
    assert badge({"accepts_undergrads": "yes", "verified": False}) == "Unknown"
    assert badge({"accepts_undergrads": "no_undergrads_listed", "verified": True}) == "No undergrads listed"
    assert badge(None) == "Unknown"
