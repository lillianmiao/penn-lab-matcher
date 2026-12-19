"""Small text helpers shared by matchers."""

from __future__ import annotations

import re

# Words ending in "." that don't end a sentence: abbreviations and single-letter initials ("Benjamin C.").
_NON_TERMINAL = re.compile(r"(\b(e\.g|i\.e|Ph\.D|Dr|Prof|vs|etc|U\.S|St|Inc|al)|(?<![A-Za-z])[A-Z])\.$", re.I)
_BOUNDARY = re.compile(r"[.!?](?=\s+[A-Z\"“(])")


def normalize_space(text: str) -> str:
    return " ".join(text.split())


def split_sentences(text: str) -> list[str]:
    """Split prose into sentences, keeping abbreviations and middle initials intact."""
    text = normalize_space(text)
    out, start = [], 0
    for m in _BOUNDARY.finditer(text):
        candidate = text[start : m.end()]
        if _NON_TERMINAL.search(candidate):
            continue
        out.append(candidate.strip())
        start = m.end()
    if text[start:].strip():
        out.append(text[start:].strip())
    return out


def truncate(text: str, limit: int) -> str:
    text = normalize_space(text)
    if len(text) <= limit:
        return text
    return text[: limit - 1].rsplit(" ", 1)[0] + "…"
