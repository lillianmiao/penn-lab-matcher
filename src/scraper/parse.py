"""Parse the CIS faculty directory and profile pages. Pure functions: HTML in, data out."""

from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse

from bs4 import BeautifulSoup, Tag

CIS_HOST = "www.cis.upenn.edu"
PRIMARY_SECTION = "Primary Faculty"


@dataclass
class DirectoryEntry:
    name: str
    titles: list[str]
    profile_url: str


@dataclass
class Profile:
    name: str
    title: str
    extra_titles: list[str]
    personal_site_url: str | None
    research_text: str


def clean(text: str) -> str:
    """Collapse whitespace (including non-breaking spaces) to single spaces."""
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def _section_cards(soup: BeautifulSoup, section: str) -> list[Tag]:
    """Return the `.col-item` cards between the section's <h2> and the next <h2>."""
    heading = next((h for h in soup.find_all("h2") if clean(h.get_text()) == section), None)
    if heading is None:
        raise ValueError(f"Section {section!r} not found in directory page")
    cards = []
    for el in heading.find_all_next():
        if el.name == "h2":
            break
        if "col-item" in (el.get("class") or []):
            cards.append(el)
    return cards


def is_cis_profile_url(url: str) -> bool:
    """A CIS profile URL looks like https://www.cis.upenn.edu/<slug>/ (not ~user home pages)."""
    parts = urlparse(url)
    path = parts.path.strip("/")
    return parts.netloc == CIS_HOST and bool(path) and "/" not in path and not path.startswith("~")


def parse_directory(html: str, base_url: str) -> tuple[list[DirectoryEntry], list[str]]:
    """Parse Primary Faculty cards.

    Returns (entries with a CIS profile page, names of skipped cards with no CIS profile link).
    """
    soup = BeautifulSoup(html, "html.parser")
    entries: list[DirectoryEntry] = []
    skipped: list[str] = []
    for card in _section_cards(soup, PRIMARY_SECTION):
        name_el = card.select_one(".card-headline")
        if name_el is None:
            continue
        name = clean(name_el.get_text())
        body = card.select_one(".body-copy")
        titles = [clean(d.get_text()) for d in body.find_all(["strong", "em"])] if body else []
        link = card.select_one("a.arrow")
        url = urljoin(base_url, link["href"]) if link and link.get("href") else None
        if url and is_cis_profile_url(url):
            entries.append(DirectoryEntry(name=name, titles=titles, profile_url=url))
        else:
            skipped.append(name)
    return entries, skipped


def parse_profile(html: str, base_url: str) -> Profile:
    soup = BeautifulSoup(html, "html.parser")
    header = soup.select_one(".content-col")
    if header is None:
        raise ValueError("Profile header (.content-col) not found")

    name_el = header.select_one("h2.headline")
    title_el = header.select_one("h3.sub-headline")
    extra_titles = [clean(em.get_text()) for em in header.select(".StaffListSpecialTitle em")]

    personal_site_url = None
    for a in header.select("a.btn"):
        if clean(a.get_text()).lower() == "personal site" and a.get("href"):
            personal_site_url = urljoin(base_url, a["href"])
            break

    body = soup.select_one(".wysiwyg-content")
    paragraphs = []
    if body is not None:
        for p in body.find_all(["p", "li"]):
            text = clean(p.get_text(" "))
            if text:
                paragraphs.append(text)
        if not paragraphs:
            text = clean(body.get_text(" "))
            if text:
                paragraphs.append(text)

    return Profile(
        name=clean(name_el.get_text()) if name_el else "",
        title=clean(title_el.get_text()) if title_el else "",
        extra_titles=extra_titles,
        personal_site_url=personal_site_url,
        research_text="\n\n".join(paragraphs),
    )


def slug_from_url(url: str) -> str:
    return urlparse(url).path.strip("/")
