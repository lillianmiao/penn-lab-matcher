"""Parse a manually saved Penn catalog page into data/courses.json.

catalog.upenn.edu blocks automated requests (AWS WAF bot challenge), so the page is saved
by hand from a browser instead of fetched:

    1. Open https://catalog.upenn.edu/courses/cis/ and save it as "Webpage, HTML only"
       to tests/fixtures/catalog_cis.html
    2. python -m src.scraper.catalog --snapshot-date YYYY-MM-DD

Only undergrad courses (CIS 1000-4999) are kept.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from bs4 import BeautifulSoup

SOURCE_URL = "https://catalog.upenn.edu/courses/cis/"
DEFAULT_HTML = Path("tests/fixtures/catalog_cis.html")
DEFAULT_OUT = Path("data/courses.json")
UNDERGRAD_RANGE = (1000, 4999)

TITLE_RE = re.compile(r"^([A-Z]{2,4})\s+(\d{4})\s+(.+)$")
# Trailing prerequisite note inside a description paragraph, e.g. "... Prerequisite: CIS 1200".
INLINE_PREREQ_RE = re.compile(r"\s*Prerequisites?:.*$", re.S)


@dataclass
class Course:
    code: str
    title: str
    description: str


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def parse_catalog(html: str) -> list[Course]:
    """All courses on a catalog subject page, in page order."""
    soup = BeautifulSoup(html, "html.parser")
    courses = []
    for block in soup.select("div.courseblock"):
        title_el = block.select_one(".courseblocktitle")
        if title_el is None:
            continue
        m = TITLE_RE.match(clean(title_el.get_text(" ")))
        if not m:
            continue
        subject, number, title = m.groups()
        extras = [clean(p.get_text(" ")) for p in block.select(".courseblockextra")]
        description = INLINE_PREREQ_RE.sub("", extras[0]).strip() if extras else ""
        courses.append(Course(code=f"{subject} {number}", title=title, description=description))
    return courses


def course_number(course: Course) -> int:
    return int(course.code.split()[-1])


def undergrad_only(courses: list[Course]) -> list[Course]:
    lo, hi = UNDERGRAD_RANGE
    return [c for c in courses if lo <= course_number(c) <= hi]


def catalog_year(html: str) -> str | None:
    m = re.search(r"(20\d\d-\d\d) Catalog", html)
    return m.group(1) if m else None


def build(html: str, snapshot_date: str) -> dict:
    courses = undergrad_only(parse_catalog(html))
    return {
        "source": SOURCE_URL,
        "catalog_year": catalog_year(html),
        "snapshot_date": snapshot_date,
        "snapshot_method": "saved manually from a browser (site blocks automated requests)",
        "range": f"CIS {UNDERGRAD_RANGE[0]}-{UNDERGRAD_RANGE[1]}",
        "count": len(courses),
        "courses": [asdict(c) for c in courses],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument(
        "--snapshot-date",
        default=None,
        help="date the page was saved (YYYY-MM-DD); defaults to the HTML file's modified date",
    )
    args = parser.parse_args(argv)

    snapshot = args.snapshot_date or date.fromtimestamp(args.html.stat().st_mtime).isoformat()
    date.fromisoformat(snapshot)  # validate
    data = build(args.html.read_text(encoding="utf-8"), snapshot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {data['count']} courses ({data['catalog_year']} catalog, saved {snapshot}) to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
