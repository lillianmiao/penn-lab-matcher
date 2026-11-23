"""Propose accepts_undergrads for each faculty member from their personal / group site.

Usage:
    python -m src.scraper.undergrad [--faculty data/faculty.json] [--out data/undergrad_status.json] [--only ID ...]

Rules (see CLAUDE.md):
  yes                   a group page lists current undergrads, or a page explicitly invites undergrads
  no_undergrads_listed  a group page was found but lists no current undergrads
  no                    a page explicitly says they don't take undergrads
  unknown               no group page found, or the site failed to load

Entries already marked verified: true in the output file are kept as they are.
Every proposal is written with verified: false.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urldefrag, urljoin, urlparse

from bs4 import BeautifulSoup

from .fetch import PoliteFetcher

MAX_PAGES = 5
MAX_QUOTE_LINES = 4
MAX_LINE_CHARS = 160

# --- link discovery ----------------------------------------------------------

# Higher score = visited first.
LINK_KEYWORDS: list[tuple[re.Pattern, int]] = [
    (re.compile(r"undergrad", re.I), 10),
    (re.compile(r"prospective|join|opportunit|openings|positions", re.I), 8),
    (re.compile(r"\b(people|members|team|students|group|advisees)\b", re.I), 6),
    (re.compile(r"\blab\b", re.I), 4),
]

# Off-site links are followed only when they look like this faculty member's own lab site.
# These institutional or third-party hosts are never followed.
EXCLUDED_HOSTS = re.compile(
    r"^((www\.)?(seas|cis|engineering|grasp)\.upenn\.edu|(www\.)?upenn\.edu)$"
    r"|(^|\.)(github\.com|about\.google|google\.com|scholar\.google\.\w+|twitter\.com|x\.com|linkedin\.com|youtube\.com|facebook\.com|"
    r"dblp\.org|arxiv\.org|acm\.org|ieee\.org|wikipedia\.org|bsky\.app|instagram\.com)$",
    re.I,
)
SKIP_EXTENSIONS = re.compile(r"\.(pdf|png|jpe?g|gif|svg|zip|gz|pptx?|docx?|mp4|bib|tex)$", re.I)


def site_scope(start_url: str) -> tuple[str, str]:
    """(host, path prefix) that counts as 'the same site' as the start URL.

    For per-user pages like /~alur/ or sites.google.com/view/name, the scope is that prefix,
    so we don't wander into the department's or Google's other pages.
    """
    parts = urlparse(start_url)
    segments = [s for s in parts.path.split("/") if s]
    prefix = "/"
    if segments and segments[0].startswith("~"):
        prefix = f"/{segments[0]}/"
    elif parts.netloc == "sites.google.com" and len(segments) >= 2:
        prefix = f"/{segments[0]}/{segments[1]}"
    return parts.netloc.lower(), prefix


def in_scope(url: str, scope: tuple[str, str]) -> bool:
    parts = urlparse(url)
    host, prefix = scope
    return parts.netloc.lower() == host and (parts.path or "/").startswith(prefix.rstrip("/") or "/")


def score_link(text: str, href: str) -> int:
    best = 0
    for pattern, score in LINK_KEYWORDS:
        if pattern.search(text):
            best = max(best, score)
        elif pattern.search(urlparse(href).path):
            best = max(best, score - 1)
    return best


def candidate_links(html: str, page_url: str, scope: tuple[str, str]) -> list[tuple[int, str]]:
    """Group-ish links on a page, as (score, absolute url), best first."""
    soup = BeautifulSoup(html, "html.parser")
    found: dict[str, int] = {}
    for a in soup.find_all("a", href=True):
        href = a["href"].strip()
        if href.startswith(("mailto:", "tel:", "javascript:", "#")):
            continue
        url = urldefrag(urljoin(page_url, href))[0]
        parts = urlparse(url)
        if parts.scheme not in ("http", "https") or SKIP_EXTENSIONS.search(parts.path):
            continue
        text = clean(a.get_text(" "))
        score = score_link(text, url)
        if not score or ALUMNI.search(text) or ALUMNI_PAGE.search(parts.path):
            continue
        if not in_scope(url, scope):
            # Off-site: only a link that names a lab / group, on a non-institutional host.
            if EXCLUDED_HOSTS.search(parts.netloc) or not re.search(r"\b(lab|group)\b", text, re.I):
                continue
        found[url] = max(found.get(url, 0), score)
    return sorted(((s, u) for u, s in found.items()), key=lambda x: (-x[0], x[1]))


# --- page classification -----------------------------------------------------

HEADING_TAGS = ["h1", "h2", "h3", "h4", "h5", "h6"]
ALUMNI = re.compile(r"\b(alumni|alums?|former|past|previous|graduated|emeriti)\b", re.I)
ALUMNI_PAGE = re.compile(r"alumni|former|past[-_]?(members|students)", re.I)
# Headings that mention undergrads but are not a list of group members.
HEADING_EXCLUDE = re.compile(r"\b(course|courses|class|teaching|award\w*|prize|paper|best)\b", re.I)
PEOPLE_HEADING = re.compile(
    r"\b(people|members|team|students|group|advisees|phd|ph\.d\.|postdocs?|researchers|"
    r"graduate|undergrad\w*|masters?)\b",
    re.I,
)
UNDERGRAD_HEADING = re.compile(r"\bundergrad\w*\b|\breu\b", re.I)
UNDERGRAD_LABEL = re.compile(
    r"\bundergrad(uate)?s?\b(?!\s+(degree|studies|at|from|in))"
    r"|\b(BSE|BAS|B\.S\.E\.|B\.A\.S\.)\s+(student|candidate)s?\b"
    r"|\bREU\b",
    re.I,
)
# Lines where "undergraduate" describes something other than a current member.
LABEL_EXCLUDE = re.compile(
    r"\b(teach\w*|course|class|curriculum|degree|received|graduated|earned|alum\w*|former\w*|"
    r"previously|was an?|chair|director|advis(ing|or) for|program|committee|admissions|"
    r"research opportunit\w*|positions?|award\w*|prize|paper|thes[ie]s|did research|worked with|full list)\b"
    r"|\bCIS\s?\d{3,4}\b",
    re.I,
)
INVITE = re.compile(
    r"undergrad\w*[^.!?\n]{0,120}\b(interested|welcome|encourage\w*|reach out|e-?mail me|"
    r"contact me|apply|get involved|join|looking for|opportunit\w*|openings|positions)\b"
    r"|\b(interested|welcome|encourage\w*|looking for|openings|positions)\b[^.!?\n]{0,80}undergrad\w*",
    re.I,
)
NEGATIVE = re.compile(
    r"\b(not|no longer|unable to|cannot|can't|can not|don't|do not|am not|are not|isn't|aren't)\s+"
    r"(currently\s+|able to\s+|in a position to\s+)?"
    r"(take|taking|accept|accepting|supervis\w*|advis\w*|work with|working with|hire|hiring|recruit\w*|"
    r"have (the )?(capacity|space|openings|bandwidth|time)|looking for)\b"
    r"[^.!?\n]{0,80}\bundergrad\w*"
    r"|\bno\s+(undergrad\w*\s+)(positions|openings|projects|students)\b[^.!?\n]{0,40}(available|at this time|currently)?",
    re.I,
)


def clean(text: str) -> str:
    return re.sub(r"\s+", " ", text.replace("\xa0", " ")).strip()


def short(text: str) -> str:
    return text if len(text) <= MAX_LINE_CHARS else text[: MAX_LINE_CHARS - 1] + "…"


@dataclass
class Line:
    text: str
    level: int  # 1-6 for <hN>, 7 for a short bold/standalone label, 0 for body text


def page_lines(html: str) -> list[Line]:
    """Flatten a page into heading / label / text lines, in document order."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "nav", "footer", "svg", "form"]):
        tag.decompose()
    # Link texts (menus etc.) must never be promoted to section labels.
    link_texts = {clean(a.get_text(" ")).rstrip(":") for a in soup.find_all("a")}
    for h in soup.find_all(HEADING_TAGS):
        if h.find_parent("a") or (h.find("a") and clean(h.get_text(" ")) == clean(h.find("a").get_text(" "))):
            continue  # a heading that is just a link is navigation, not a section
        h.insert_before(f"\n\x00H{h.name[1]}\x00")
        h.insert_after("\n")
    for b in soup.find_all(["strong", "b", "dt", "th"]):
        text = clean(b.get_text(" "))
        if b.find_parent("a") or text.rstrip(":") in link_texts:
            continue
        if 0 < len(text.split()) <= 5 and PEOPLE_HEADING.search(text) or (text and ALUMNI.search(text) and len(text.split()) <= 5):
            b.insert_before("\n\x00H7\x00")
            b.insert_after("\n")
    for br in soup.find_all(["br", "p", "li", "div", "tr", "dd", "td"]):
        br.insert_after("\n")
    lines: list[Line] = []
    for raw in soup.get_text().split("\n"):
        m = re.match(r"\x00H(\d)\x00(.*)", raw)
        if m:
            text, level = clean(m.group(2)), int(m.group(1))
        else:
            text, level = clean(raw.replace("\x00", "")), 0
        if text:
            lines.append(Line(text, level))
    # A body line that is only a short people/alumni label (e.g. "Undergraduates:") acts as a label.
    for ln in lines:
        if ln.level == 0 and len(ln.text.split()) <= 4 and ln.text.rstrip(":").strip():
            label = ln.text.rstrip(":")
            if label in link_texts:
                continue
            if re.fullmatch(
                r"(current\s+)?(phd|ph\.d\.|graduate|masters?|postdoc\w*|undergrad\w*|reu)"
                r"(\s*/\s*\w+)?\s*(students|researchers|members|interns)?"
                r"|(alumni|alums|former (members|students|group members)|past (members|students))",
                label,
                re.I,
            ):
                ln.level = 7
    return lines


@dataclass
class PageResult:
    url: str
    is_group_page: bool = False
    yes_evidence: list[str] = field(default_factory=list)
    no_evidence: list[str] = field(default_factory=list)


def analyze_page(html: str, url: str, via_group_link: bool) -> PageResult:
    lines = page_lines(html)
    result = PageResult(url=url)

    # Section context: stack of (level, text) headings currently open.
    stack: list[tuple[int, str]] = []
    alumni_page = bool(ALUMNI_PAGE.search(urlparse(url).path))
    in_alumni = alumni_page
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.level:
            while stack and stack[-1][0] >= ln.level:
                stack.pop()
            stack.append((ln.level, ln.text))
            in_alumni = alumni_page or any(ALUMNI.search(t) for _, t in stack)
            if PEOPLE_HEADING.search(ln.text) and not in_alumni:
                result.is_group_page = True
            if UNDERGRAD_HEADING.search(ln.text) and not in_alumni and not HEADING_EXCLUDE.search(ln.text):
                members = []
                j = i + 1
                while j < len(lines) and (lines[j].level == 0 or lines[j].level > ln.level) and len(members) < MAX_QUOTE_LINES - 1:
                    if lines[j].level and (ALUMNI.search(lines[j].text) or lines[j].level <= ln.level):
                        break
                    if lines[j].level == 0:
                        members.append(short(lines[j].text))
                    j += 1
                if members and not INVITE.search(ln.text):
                    result.yes_evidence.append("\n".join([ln.text] + members))
            i += 1
            continue

        text = ln.text
        if NEGATIVE.search(text):
            result.no_evidence.append(short(sentence_around(text, NEGATIVE)))
        elif INVITE.search(text) and not in_alumni:
            result.yes_evidence.append(short(sentence_around(text, INVITE)))
        elif (
            not in_alumni
            # Inline labels count only inside a people section (e.g. "Members"), not under
            # "Awards", "Theses", "Teaching", etc.
            and stack
            and PEOPLE_HEADING.search(stack[-1][1])
            and len(text.split()) <= 20
            and UNDERGRAD_LABEL.search(text)
            and not LABEL_EXCLUDE.search(text)
        ):
            context = [t for _, t in stack[-1:]]
            result.yes_evidence.append("\n".join(context + [short(text)]))
        i += 1

    if via_group_link and lines:
        result.is_group_page = True
    # De-duplicate while keeping order.
    result.yes_evidence = list(dict.fromkeys(result.yes_evidence))
    result.no_evidence = list(dict.fromkeys(result.no_evidence))
    return result


def sentence_around(text: str, pattern: re.Pattern) -> str:
    m = pattern.search(text)
    if not m:
        return text
    start = max(text.rfind(".", 0, m.start()), text.rfind("!", 0, m.start()), text.rfind("?", 0, m.start())) + 1
    ends = [p for p in (text.find(".", m.end()), text.find("!", m.end()), text.find("?", m.end())) if p != -1]
    end = min(ends) + 1 if ends else len(text)
    return text[start:end].strip()


def decide(pages: list[PageResult], error: str | None) -> tuple[str, list[dict], str | None]:
    """Combine page results into (value, evidence, group_page_url)."""
    group_pages = [p for p in pages if p.is_group_page]
    group_url = group_pages[0].url if group_pages else None
    no_ev = dedupe([{"quote": q, "url": p.url} for p in pages for q in p.no_evidence])
    yes_ev = dedupe([{"quote": q, "url": p.url} for p in pages for q in p.yes_evidence])
    if no_ev:
        return "no", no_ev + yes_ev, group_url
    if yes_ev:
        # The page that lists undergrads is the most useful "group page" to show.
        return "yes", yes_ev[:5], yes_ev[0]["url"]
    if group_pages:
        return "no_undergrads_listed", [], group_url
    return "unknown", [], None


def dedupe(evidence: list[dict]) -> list[dict]:
    """Drop exact repeats and quotes contained in a longer quote from the same page."""
    kept: list[dict] = []
    for ev in sorted(evidence, key=lambda e: -len(e["quote"])):
        lines = set(ev["quote"].split("\n"))
        if not any(
            ev["url"] == k["url"] and (ev["quote"] in k["quote"] or lines <= set(k["quote"].split("\n")))
            for k in kept
        ):
            kept.append(ev)
    order = {id(e): i for i, e in enumerate(evidence)}
    return sorted(kept, key=lambda e: order[id(e)])


# --- crawl -------------------------------------------------------------------


def is_html(resp) -> bool:
    ctype = resp.headers.get("Content-Type", "") if hasattr(resp, "headers") else "text/html"
    return "html" in ctype.lower() or not ctype


def check_faculty(fetcher: PoliteFetcher, start_url: str) -> dict:
    scope = site_scope(start_url)
    queue: list[tuple[int, str]] = [(100, start_url)]
    seen: set[str] = set()
    pages: list[PageResult] = []
    checked: list[str] = []
    errors: list[str] = []

    while queue and len(checked) < MAX_PAGES:
        score, url = queue.pop(0)
        if url in seen:
            continue
        seen.add(url)
        checked.append(url)
        try:
            resp = fetcher.get(url)
        except Exception as exc:  # network error, 4xx/5xx, robots disallow
            errors.append(f"{url}: {type(exc).__name__}: {exc}"[:200])
            continue
        seen.add(urldefrag(resp.url)[0])
        if not is_html(resp):
            continue
        html = resp.text
        pages.append(analyze_page(html, resp.url, via_group_link=score < 100 and score >= 6))
        if score == 100:
            # The start page may redirect (e.g. http → https); keep the scope on the final URL.
            scope = site_scope(resp.url)
        for s, link in candidate_links(html, resp.url, scope):
            if link not in seen and all(link != u for _, u in queue):
                queue.append((s, link))
        queue.sort(key=lambda x: -x[0])

    error = None
    if not pages:
        error = "; ".join(errors) or "no HTML pages loaded"
    value, evidence, group_url = decide(pages, error)
    entry = {
        "accepts_undergrads": value,
        "evidence": evidence,
        "group_page_url": group_url,
        "pages_checked": checked,
        "verified": False,
    }
    if error:
        entry["error"] = error
    elif errors:
        entry["page_errors"] = errors
    return entry


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--faculty", type=Path, default=Path("data/faculty.json"))
    parser.add_argument("--out", type=Path, default=Path("data/undergrad_status.json"))
    parser.add_argument("--only", nargs="*", help="only re-check these faculty IDs")
    args = parser.parse_args(argv)

    faculty = json.loads(args.faculty.read_text(encoding="utf-8"))["faculty"]
    existing = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {}
    fetcher = PoliteFetcher()

    out: dict[str, dict] = dict(existing)
    for i, f in enumerate(faculty, 1):
        fid = f["id"]
        if args.only and fid not in args.only:
            continue
        if existing.get(fid, {}).get("verified"):
            print(f"[{i}/{len(faculty)}] {fid}: verified, kept", file=sys.stderr)
            continue
        if not f.get("personal_site_url"):
            out[fid] = {"accepts_undergrads": "unknown", "evidence": [], "group_page_url": None,
                        "pages_checked": [], "verified": False, "error": "no personal_site_url"}
            continue
        entry = check_faculty(fetcher, f["personal_site_url"])
        out[fid] = entry
        print(f"[{i}/{len(faculty)}] {fid}: {entry['accepts_undergrads']} ({len(entry['pages_checked'])} pages)", file=sys.stderr)

    ordered = {f["id"]: out[f["id"]] for f in faculty if f["id"] in out}
    args.out.write_text(json.dumps(ordered, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(ordered)} entries to {args.out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
