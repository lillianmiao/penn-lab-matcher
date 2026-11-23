from pathlib import Path

import pytest

from src.scraper.catalog import build, catalog_year, parse_catalog, undergrad_only

FIXTURE = Path(__file__).parent / "fixtures" / "catalog_cis.html"


@pytest.fixture(scope="module")
def html():
    return FIXTURE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def courses(html):
    return undergrad_only(parse_catalog(html))


def test_parses_every_course_block(html):
    assert len(parse_catalog(html)) == 143


def test_undergrad_range_only(courses):
    numbers = [int(c.code.split()[1]) for c in courses]
    assert len(courses) == 62
    assert all(1000 <= n <= 4999 for n in numbers)
    assert "CIS 0099" not in {c.code for c in courses}
    assert len({c.code for c in courses}) == len(courses)


def test_course_fields(courses):
    by_code = {c.code: c for c in courses}
    c = by_code["CIS 1050"]
    assert c.title == "Computational Data Exploration"
    assert c.description.startswith("The primary goal of this course is to introduce computational methods")
    assert all(c.title and c.description for c in courses)


def test_known_core_courses_present(courses):
    codes = {c.code for c in courses}
    for code in ["CIS 1200", "CIS 1210", "CIS 1600", "CIS 2400", "CIS 3200"]:
        assert code in codes


def test_text_is_clean(courses):
    for c in courses:
        assert "\xa0" not in c.title + c.description
        assert "  " not in c.title + c.description
        assert "&amp;" not in c.description


def test_inline_prerequisite_is_stripped():
    html = """<div class="courseblock">
    <p class="courseblocktitle"><strong>CIS 4999  Test Course</strong></p>
    <p class="courseblockextra">Learn things. Prerequisite: <a>CIS 1210</a></p>
    <p class="courseblockextra">1 Course Unit</p></div>"""
    [c] = parse_catalog(html)
    assert c.code == "CIS 4999"
    assert c.description == "Learn things."


def test_build_records_snapshot(html):
    data = build(html, "2026-11-22")
    assert data["snapshot_date"] == "2026-11-22"
    assert data["catalog_year"] == catalog_year(html) == "2026-27"
    assert data["count"] == len(data["courses"]) == 62
    assert set(data["courses"][0]) == {"code", "title", "description"}
