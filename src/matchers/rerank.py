"""Matcher 3: embedding similarity re-ranked by course overlap.

Takes the embedding matcher's top N (20) and re-scores each faculty member as

    alpha * embedding_score + (1 - alpha) * course_overlap,   alpha = 0.8 (fixed a priori)

course_overlap = mean over the student's *topical* courses of the best cosine similarity between
the course (catalog title + description) and any of the faculty member's research sentences.
Non-topical courses (mini-courses, special topics, projects, theses) are excluded by a rule decided
before the eval (see docs/matching.md). With no topical courses, the embedding order is kept.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import numpy as np

from ..text import truncate
from .base import DEFAULT_K, Match, Profile
from .embedding import EXPLANATION_CHARS, EmbeddingMatcher

DEFAULT_ALPHA = 0.8
DEFAULT_TOP_N = 20
MAX_COURSES_SHOWN = 2

# Mini-courses (CIS 1900-1999, includes 1990 Special Topics) plus these specific codes.
NON_TOPICAL_CODES = {
    "CIS 3990",  # Special Topics
    "CIS 4000", "CIS 4010",  # Senior Project
    "CIS 4100", "CIS 4110",  # Senior Thesis
    "CIS 4970",  # DMD Senior Project
    "CIS 4980",  # Senior Capstone Project
}


def is_topical(code: str) -> bool:
    m = re.fullmatch(r"CIS (\d{4})", code)
    if not m:
        return False
    n = int(m.group(1))
    return not (1900 <= n <= 1999) and code not in NON_TOPICAL_CODES


def load_courses(path: Path | str = "data/courses.json") -> dict[str, dict]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {c["code"]: c for c in data["courses"]}


class RerankMatcher:
    name = "rerank"

    def __init__(
        self,
        embedding: EmbeddingMatcher,
        courses: dict[str, dict],
        alpha: float | None = None,
        top_n: int = DEFAULT_TOP_N,
    ):
        if alpha is None:
            alpha = float(os.getenv("RERANK_ALPHA", DEFAULT_ALPHA))
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be between 0 and 1")
        self.embedding = embedding
        self.alpha = alpha
        self.top_n = top_n

        self.course_codes = sorted(c for c in courses if is_topical(c))
        self.excluded_codes = sorted(c for c in courses if not is_topical(c))
        texts = [f"{courses[c]['title']}. {courses[c]['description']}" for c in self.course_codes]
        course_vectors = embedding.encoder.encode(texts) if texts else np.zeros((0, embedding.chunk_vectors.shape[1]))
        # course x faculty: best similarity between the course and any of the faculty member's sentences.
        sims = course_vectors @ embedding.chunk_vectors.T  # course x chunk
        n_faculty = len(embedding.faculty)
        self.course_faculty = np.full((len(self.course_codes), n_faculty), -np.inf, dtype=np.float32)
        for ci, fi in enumerate(embedding.chunk_owner):
            self.course_faculty[:, fi] = np.maximum(self.course_faculty[:, fi], sims[:, ci])
        self._course_row = {c: i for i, c in enumerate(self.course_codes)}

    def topical_courses(self, profile: Profile) -> list[str]:
        return [c for c in profile.courses if c in self._course_row]

    def match(self, profile: Profile, k: int = DEFAULT_K) -> list[Match]:
        best, best_chunk = self.embedding.faculty_scores(profile.interests)
        faculty = self.embedding.faculty
        candidates = sorted(range(len(faculty)), key=lambda i: (-float(best[i]), faculty[i].id))[: self.top_n]
        courses = self.topical_courses(profile)
        rows = [self._course_row[c] for c in courses]

        scored = []
        for fi in candidates:
            emb = float(best[fi])
            if rows:
                per_course = self.course_faculty[rows, fi]
                overlap = float(per_course.mean())
                score = self.alpha * emb + (1 - self.alpha) * overlap
            else:
                per_course, overlap, score = np.array([]), None, emb
            scored.append((fi, score, emb, overlap, per_course))
        scored.sort(key=lambda x: (-x[1], faculty[x[0]].id))

        matches = []
        for fi, score, emb, overlap, per_course in scored[:k]:
            sentence = self.embedding.chunks[best_chunk[fi]]
            explanation = f'Closest research sentence: "{truncate(sentence, EXPLANATION_CHARS)}"'
            related = []
            if rows:
                order = np.argsort(-per_course)[:MAX_COURSES_SHOWN]
                related = [(courses[i], float(per_course[i])) for i in order]
                explanation += " · Related courses: " + ", ".join(f"{c} ({s:.2f})" for c, s in related)
            else:
                explanation += " · No topical courses to compare; ranked by research similarity only"
            matches.append(
                Match(
                    faculty_id=faculty[fi].id,
                    score=score,
                    explanation=explanation,
                    evidence={
                        "sentence": sentence,
                        "embedding_score": emb,
                        "course_overlap": overlap,
                        "related_courses": related,
                    },
                )
            )
        return matches
