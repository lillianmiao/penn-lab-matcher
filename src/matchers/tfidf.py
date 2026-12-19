"""Matcher 1: TF-IDF keyword baseline.

Fits TF-IDF (unigrams + bigrams, English stop words, sublinear tf) on faculty research text,
then ranks faculty by cosine similarity to the student's interests text. Courses are ignored.

Explanation: the shared terms that contribute most to the similarity
(query weight × document weight).
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import DEFAULT_K, Faculty, Match, Profile, top_k

MAX_TERMS = 5


class TfidfMatcher:
    name = "tfidf"

    def __init__(self, faculty: list[Faculty]):
        if not faculty:
            raise ValueError("no faculty to match against")
        self.faculty = faculty
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )
        # Rows are L2-normalized, so a dot product is cosine similarity.
        self.doc_matrix = self.vectorizer.fit_transform([f.research_text for f in faculty])
        self.terms = self.vectorizer.get_feature_names_out()

    def match(self, profile: Profile, k: int = DEFAULT_K) -> list[Match]:
        query = self.vectorizer.transform([profile.interests])
        scores = (self.doc_matrix @ query.T).toarray().ravel()
        ranked = top_k([(f.id, float(s)) for f, s in zip(self.faculty, scores)], k)
        index = {f.id: i for i, f in enumerate(self.faculty)}
        return [self._explain(fid, score, index[fid], query) for fid, score in ranked]

    def _explain(self, faculty_id: str, score: float, row: int, query) -> Match:
        doc = self.doc_matrix[row]
        contrib = doc.multiply(query).toarray().ravel()
        order = np.argsort(-contrib)
        shared = [str(self.terms[i]) for i in order if contrib[i] > 0]
        # Drop a unigram already covered by a shared bigram ("language" when "language models" is listed).
        bigram_words = {w for t in shared if " " in t for w in t.split()}
        terms = [t for t in shared if " " in t or t not in bigram_words][:MAX_TERMS]
        if terms:
            explanation = "Shared keywords: " + ", ".join(terms)
        else:
            explanation = "No shared keywords with your interests"
        return Match(faculty_id=faculty_id, score=score, explanation=explanation, evidence={"terms": terms})
