from pathlib import Path

import pytest

from src.scraper.fetch import PoliteFetcher, RobotsDisallowed
from src.scraper.parse import is_cis_profile_url, parse_directory, parse_profile, slug_from_url

FIXTURES = Path(__file__).parent / "fixtures"
BASE = "https://www.cis.upenn.edu/faculty/"


def read(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


# --- directory -------------------------------------------------------------


@pytest.fixture(scope="module")
def directory():
    return parse_directory(read("directory.html"), BASE)


def test_directory_counts(directory):
    entries, skipped = directory
    assert len(entries) == 57
    assert len(skipped) == 11
    assert len({e.profile_url for e in entries}) == 57


def test_directory_only_primary_faculty(directory):
    entries, _ = directory
    names = {e.name for e in entries}
    assert "Rajeev Alur" in names
    assert "Ryan Baker" not in names  # Secondary Faculty
    assert "Ruzena Bajcsy" not in names  # Emeritus


def test_directory_skips_offsite_and_missing_links(directory):
    _, skipped = directory
    assert "Brandon Krakowsky" in skipped  # LinkedIn link
    assert "Arvind Bhusnurmath" in skipped  # personal home page
    assert "Kyrie Dowling" in skipped  # no link
    assert "Travis McGaha" in skipped  # ~user home page, not a profile


def test_directory_entry_fields(directory):
    entries, _ = directory
    alur = next(e for e in entries if e.name == "Rajeev Alur")
    assert alur.profile_url == "https://www.cis.upenn.edu/rajeev-alur/"
    assert alur.titles[0] == "Zisman Family Professor"


@pytest.mark.parametrize(
    "url,expected",
    [
        ("https://www.cis.upenn.edu/rajeev-alur/", True),
        ("https://www.cis.upenn.edu/~alur/", False),
        ("https://www.cis.upenn.edu/", False),
        ("https://www.cis.upenn.edu/a/b/", False),
        ("https://www.linkedin.com/in/someone", False),
    ],
)
def test_is_cis_profile_url(url, expected):
    assert is_cis_profile_url(url) is expected


# --- profiles --------------------------------------------------------------


def test_profile_with_extra_title():
    p = parse_profile(read("profile_rajeev-alur.html"), "https://www.cis.upenn.edu/rajeev-alur/")
    assert p.name == "Rajeev Alur"
    assert p.title == "Zisman Family Professor"
    assert p.extra_titles == ["Founding Director, ASSET Center"]
    assert p.personal_site_url == "https://www.cis.upenn.edu/~alur/"
    assert p.research_text.startswith("Rajeev Alur’s research is in formal methods")
    assert "Personal Site" not in p.research_text
    assert "\xa0" not in p.research_text


def test_profile_without_extra_title():
    p = parse_profile(read("profile_shivani-agarwal.html"), "https://www.cis.upenn.edu/shivani-agarwal/")
    assert p.name == "Shivani Agarwal"
    assert p.title == "Associate Professor"
    assert p.extra_titles == []
    assert p.personal_site_url == "https://shivaniagarwal.net/"
    assert "machine learning" in p.research_text
    assert len(p.research_text.split()) > 100


def test_profile_without_personal_site_or_body():
    html = """
    <div class="content-col">
      <h2 class="h4 headline">Jane Doe</h2>
      <h3 class="h5 sub-headline">Assistant Professor</h3>
    </div>"""
    p = parse_profile(html, "https://www.cis.upenn.edu/jane-doe/")
    assert p.personal_site_url is None
    assert p.research_text == ""


def test_profile_missing_header_raises():
    with pytest.raises(ValueError):
        parse_profile("<html><body>nothing</body></html>", BASE)


def test_slug_from_url():
    assert slug_from_url("https://www.cis.upenn.edu/rajeev-alur/") == "rajeev-alur"


# --- fetcher (no network) ---------------------------------------------------


class FakeResponse:
    def __init__(self, text: str, status_code: int = 200, url: str = ""):
        self.text = text
        self.status_code = status_code
        self.url = url
        self.headers = {"Content-Type": "text/html; charset=utf-8"}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.status_code)


class FakeSession:
    def __init__(self, robots: str):
        self.robots = robots
        self.requested: list[str] = []

    def get(self, url, timeout=None):
        self.requested.append(url)
        if url.endswith("/robots.txt"):
            return FakeResponse(self.robots, url=url)
        return FakeResponse("<html></html>", url=url)


def test_fetcher_respects_robots():
    session = FakeSession("User-agent: *\nDisallow: /private/\n")
    fetcher = PoliteFetcher(delay_seconds=0, session=session)
    fetcher.get("https://example.edu/faculty/")
    with pytest.raises(RobotsDisallowed):
        fetcher.get("https://example.edu/private/page")
    assert session.requested.count("https://example.edu/robots.txt") == 1
    assert "https://example.edu/private/page" not in session.requested
