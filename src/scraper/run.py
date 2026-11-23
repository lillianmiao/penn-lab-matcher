"""CLI: scrape CIS primary faculty into data/faculty.json.

Usage:
    python -m src.scraper.run [--out data/faculty.json] [--limit N]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .fetch import PoliteFetcher
from .parse import parse_directory, parse_profile, slug_from_url

DIRECTORY_URL = "https://www.cis.upenn.edu/faculty/"
DEFAULT_OUT = Path("data/faculty.json")


def scrape(fetcher: PoliteFetcher, limit: int | None = None) -> dict:
    resp = fetcher.get(DIRECTORY_URL)
    entries, skipped = parse_directory(resp.text, resp.url)
    print(f"Directory: {len(entries)} primary faculty with CIS profiles, {len(skipped)} skipped", file=sys.stderr)
    if limit:
        entries = entries[:limit]

    faculty = []
    for i, entry in enumerate(entries, 1):
        page = fetcher.get(entry.profile_url)
        profile = parse_profile(page.text, page.url)
        if not profile.research_text:
            print(f"  warning: no research text for {entry.name}", file=sys.stderr)
        faculty.append(
            {
                "id": slug_from_url(entry.profile_url),
                "name": profile.name or entry.name,
                "title": profile.title or (entry.titles[0] if entry.titles else ""),
                "extra_titles": profile.extra_titles,
                "profile_url": entry.profile_url,
                "personal_site_url": profile.personal_site_url,
                "research_text": profile.research_text,
            }
        )
        print(f"  [{i}/{len(entries)}] {entry.name}", file=sys.stderr)

    return {
        "source": DIRECTORY_URL,
        "scraped_at": date.today().isoformat(),
        "section": "Primary Faculty",
        "skipped_no_cis_profile": skipped,
        "count": len(faculty),
        "faculty": faculty,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None, help="only scrape the first N profiles")
    args = parser.parse_args(argv)

    data = scrape(PoliteFetcher(), limit=args.limit)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {data['count']} faculty to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
