"""Side-by-side demo of the TF-IDF and embedding matchers on profiles from data/profiles.json.

Usage:
    python -m src.matchers.demo p01 p12 [--k 5] [--width 120]

Shows only the rankings and explanations, never the labels: comparing against labels is the
eval's job (src/eval/run_eval.py).
"""

from __future__ import annotations

import argparse
import sys
import textwrap

from .base import load_faculty, load_profiles
from .embedding import EmbeddingMatcher
from .tfidf import TfidfMatcher


def cell(rank: int, name: str, score: float, explanation: str, width: int) -> list[str]:
    head = f"{rank}. {name} ({score:.3f})"
    body = textwrap.wrap(explanation, width - 3) or [""]
    return textwrap.wrap(head, width) + ["   " + line for line in body]


def side_by_side(left: list[str], right: list[str], width: int, gap: str = " │ ") -> list[str]:
    rows = max(len(left), len(right))
    left = left + [""] * (rows - len(left))
    right = right + [""] * (rows - len(right))
    return [f"{a:<{width}}{gap}{b}".rstrip() for a, b in zip(left, right)]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("profile_ids", nargs="+")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--width", type=int, default=120, help="total output width")
    args = parser.parse_args(argv)

    faculty = load_faculty()
    names = {f.id: f.name for f in faculty}
    profiles = {p.id: p for p in load_profiles()}
    missing = [pid for pid in args.profile_ids if pid not in profiles]
    if missing:
        print(f"unknown profile id(s): {', '.join(missing)}", file=sys.stderr)
        return 1

    tfidf = TfidfMatcher(faculty)
    embedding = EmbeddingMatcher(faculty)
    col = (args.width - 3) // 2

    for pid in args.profile_ids:
        p = profiles[pid]
        print("=" * args.width)
        print(f"{pid}: {p.interests}")
        print(f"courses: {', '.join(p.courses) or '(none)'}   (neither matcher uses courses)")
        print("-" * args.width)
        print(side_by_side([f"TF-IDF baseline"], [f"Embedding ({embedding.encoder.model_name})"], col)[0])
        print(side_by_side(["-" * col], ["-" * col], col)[0])
        for rank, (a, b) in enumerate(zip(tfidf.match(p, args.k), embedding.match(p, args.k)), 1):
            left = cell(rank, names[a.faculty_id], a.score, a.explanation, col)
            right = cell(rank, names[b.faculty_id], b.score, b.explanation, col)
            print("\n".join(side_by_side(left, right, col)))
            print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
