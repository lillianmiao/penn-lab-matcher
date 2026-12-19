"""Matcher tests on a tiny synthetic corpus. No network: the embedding tests use a stub encoder.

The one test that loads the real all-MiniLM-L6-v2 model is marked slow and skipped by default
(run it with `pytest -m slow`).
"""

import hashlib
import re

import numpy as np
import pytest

from src.matchers.base import Faculty, Match, Profile, load_faculty, load_profiles, top_k
from src.matchers.embedding import EmbeddingMatcher, cache_key
from src.matchers.tfidf import TfidfMatcher
from src.text import split_sentences

CORPUS = [
    Faculty(
        id="nlp",
        name="Ada NLP",
        research_text=(
            "Ada studies natural language processing. "
            "Her group builds language models that answer questions and reason step by step. "
            "She also works on machine translation."
        ),
    ),
    Faculty(
        id="vision",
        name="Ben Vision",
        research_text=(
            "Ben works on computer vision. "
            "His lab teaches robots to recognize objects in images and video. "
            "He reconstructs 3D scenes from photos."
        ),
    ),
    Faculty(
        id="security",
        name="Cy Security",
        research_text=(
            "Cy researches software security. "
            "Her team finds vulnerabilities in operating systems and network protocols. "
            "She designs cryptography for secure messaging."
        ),
    ),
    Faculty(
        id="theory",
        name="Dee Theory",
        research_text=(
            "Dee works on algorithms and complexity theory. "
            "She proves lower bounds for graph problems and studies randomized algorithms."
        ),
    ),
]


class HashEncoder:
    """Deterministic bag-of-words encoder: each word hashes to one of 512 dimensions."""

    model_name = "stub-hash-512"

    def __init__(self):
        self.calls = 0

    def encode(self, texts):
        self.calls += 1
        out = np.zeros((len(texts), 512), dtype=np.float32)
        for row, text in enumerate(texts):
            for word in re.findall(r"[a-z]+", text.lower()):
                if len(word) > 2:
                    out[row, int(hashlib.md5(word.encode()).hexdigest(), 16) % 512] += 1.0
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


def ids(matches):
    return [m.faculty_id for m in matches]


# --- shared interface -------------------------------------------------------------------


def test_top_k_breaks_ties_by_id():
    assert top_k([("b", 0.5), ("a", 0.5), ("c", 0.9)], 2) == [("c", 0.9), ("a", 0.5)]


def test_profile_from_dict():
    p = Profile.from_dict({"id": "p01", "interests": "NLP", "courses": ["CIS 1200"], "relevant_faculty_ids": ["x"]})
    assert p == Profile(interests="NLP", courses=("CIS 1200",), id="p01")


def test_real_data_loads():
    faculty = load_faculty()
    assert len(faculty) == 57 and all(f.research_text for f in faculty)
    assert len(load_profiles()) == 15


def test_split_sentences_keeps_initials():
    text = "Benjamin C. Lee studies systems. He builds chips, e.g. accelerators. Done."
    assert split_sentences(text) == ["Benjamin C. Lee studies systems.", "He builds chips, e.g. accelerators.", "Done."]


# --- TF-IDF ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tfidf():
    return TfidfMatcher(CORPUS)


@pytest.mark.parametrize(
    "interests,expected",
    [
        ("language models that answer questions", "nlp"),
        ("recognize objects in video", "vision"),
        ("finding vulnerabilities and cryptography", "security"),
        ("randomized algorithms for graph problems", "theory"),
    ],
)
def test_tfidf_ranks_matching_faculty_first(tfidf, interests, expected):
    assert tfidf.match(Profile(interests), k=4)[0].faculty_id == expected


def test_tfidf_returns_k_sorted_matches(tfidf):
    matches = tfidf.match(Profile("language models"), k=3)
    assert len(matches) == 3
    assert all(isinstance(m, Match) for m in matches)
    assert [m.score for m in matches] == sorted((m.score for m in matches), reverse=True)


def test_tfidf_explanation_lists_shared_terms(tfidf):
    top = tfidf.match(Profile("language models for machine translation"), k=1)[0]
    assert top.explanation.startswith("Shared keywords: ")
    assert "language models" in top.evidence["terms"]
    assert "machine translation" in top.evidence["terms"]
    assert "language" not in top.evidence["terms"]  # covered by the bigram


def test_tfidf_no_overlap_explains_itself(tfidf):
    matches = tfidf.match(Profile("quantum chemistry"), k=4)
    assert all(m.score == 0 for m in matches)
    assert matches[0].explanation == "No shared keywords with your interests"
    assert ids(matches) == sorted(ids(matches))  # all tied, so ordered by id


def test_tfidf_ignores_courses(tfidf):
    a = tfidf.match(Profile("computer vision"), k=4)
    b = tfidf.match(Profile("computer vision", courses=("CIS 1210", "CIS 3200")), k=4)
    assert [(m.faculty_id, m.score) for m in a] == [(m.faculty_id, m.score) for m in b]


# --- embedding --------------------------------------------------------------------------


@pytest.fixture
def embedding(tmp_path):
    return EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)


@pytest.mark.parametrize(
    "interests,expected",
    [
        ("language models that reason", "nlp"),
        ("robots that recognize objects", "vision"),
        ("vulnerabilities in operating systems", "security"),
        ("lower bounds for graph problems", "theory"),
    ],
)
def test_embedding_ranks_matching_faculty_first(embedding, interests, expected):
    assert embedding.match(Profile(interests), k=4)[0].faculty_id == expected


def test_embedding_explanation_is_best_sentence(embedding):
    top = embedding.match(Profile("machine translation"), k=1)[0]
    assert top.faculty_id == "nlp"
    assert top.evidence["sentence"] == "She also works on machine translation."
    assert top.explanation == 'Closest research sentence: "She also works on machine translation."'


def test_embedding_score_is_max_over_sentences(embedding):
    # Matching one sentence well beats matching nothing, regardless of the other sentences.
    matches = embedding.match(Profile("cryptography for secure messaging"), k=4)
    assert matches[0].faculty_id == "security"
    assert matches[0].score > 0.5
    assert all(-1.0 <= m.score <= 1.0 + 1e-6 for m in matches)


def test_embedding_cache_is_reused(tmp_path):
    first_encoder = HashEncoder()
    first = EmbeddingMatcher(CORPUS, encoder=first_encoder, cache_dir=tmp_path)
    assert first.cache_hit is False
    assert list(tmp_path.glob("faculty_stub-hash-512.npz"))

    second_encoder = HashEncoder()
    second = EmbeddingMatcher(CORPUS, encoder=second_encoder, cache_dir=tmp_path)
    assert second.cache_hit is True
    assert second_encoder.calls == 0  # faculty were not re-encoded
    np.testing.assert_array_equal(first.chunk_vectors, second.chunk_vectors)


def test_embedding_cache_invalidated_when_text_changes(tmp_path):
    EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    changed = CORPUS[:-1] + [Faculty(id="theory", name="Dee Theory", research_text="Dee studies game theory.")]
    assert cache_key("stub-hash-512", changed) != cache_key("stub-hash-512", CORPUS)
    rebuilt = EmbeddingMatcher(changed, encoder=HashEncoder(), cache_dir=tmp_path)
    assert rebuilt.cache_hit is False
    assert rebuilt.match(Profile("game theory"), k=1)[0].faculty_id == "theory"


def test_embedding_without_cache_dir(tmp_path):
    m = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=None)
    assert m.cache_hit is False
    assert len(m.match(Profile("computer vision"))) == 4  # k=5 but only 4 faculty


def test_empty_corpus_rejected():
    with pytest.raises(ValueError):
        TfidfMatcher([])
    with pytest.raises(ValueError):
        EmbeddingMatcher([], encoder=HashEncoder(), cache_dir=None)


# --- real model (slow, needs a one-time model download) --------------------------------------


@pytest.mark.slow
def test_real_model_ranks_paraphrase(tmp_path):
    """The real model should match a paraphrase that shares no keywords with the right faculty."""
    m = EmbeddingMatcher(CORPUS, cache_dir=tmp_path)
    assert m.match(Profile("chatbots and text generation"), k=1)[0].faculty_id == "nlp"
    assert m.match(Profile("keeping hackers out of computers"), k=1)[0].faculty_id == "security"


# --- course-overlap re-ranker ---------------------------------------------------------------

from src.matchers.rerank import RerankMatcher, is_topical  # noqa: E402

COURSES = {
    "CIS 1200": {"code": "CIS 1200", "title": "Programming", "description": "Intro programming in Java."},
    "CIS 4300": {"code": "CIS 4300", "title": "Language", "description": "Natural language processing and machine translation."},
    "CIS 5810": {"code": "CIS 5810", "title": "Vision", "description": "Computer vision: recognize objects in images and video."},
    "CIS 4500": {"code": "CIS 4500", "title": "Crypto", "description": "Cryptography for secure messaging."},
    "CIS 1912": {"code": "CIS 1912", "title": "DevOps", "description": "Cryptography vulnerabilities operating systems."},
    "CIS 4000": {"code": "CIS 4000", "title": "Senior Project", "description": "Cryptography vulnerabilities protocols."},
}


@pytest.fixture
def rerank(tmp_path):
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    return RerankMatcher(emb, COURSES, alpha=0.8, top_n=4)


@pytest.mark.parametrize(
    "code,expected",
    [("CIS 1200", True), ("CIS 3980", True), ("CIS 4190", True), ("CIS 1901", False), ("CIS 1990", False),
     ("CIS 3990", False), ("CIS 4000", False), ("CIS 4010", False), ("CIS 4100", False), ("CIS 4110", False),
     ("CIS 4970", False), ("CIS 4980", False), ("MATH 1400", False)],
)
def test_is_topical(code, expected):
    assert is_topical(code) is expected


def test_rerank_excludes_non_topical_courses(rerank):
    assert "CIS 1912" in rerank.excluded_codes and "CIS 4000" in rerank.excluded_codes
    p = Profile("algorithms", courses=("CIS 1912", "CIS 4000", "CIS 4500"))
    assert rerank.topical_courses(p) == ["CIS 4500"]


def test_rerank_score_formula(rerank):
    p = Profile("objects in images", courses=("CIS 4500",))
    for m in rerank.match(p, k=4):
        e = m.evidence
        assert m.score == pytest.approx(0.8 * e["embedding_score"] + 0.2 * e["course_overlap"], abs=1e-6)


def test_courses_can_reorder_close_calls(tmp_path):
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    p_crypto = Profile("research", courses=("CIS 4500",))  # interests match nobody well: near-tie
    courses_only = RerankMatcher(emb, COURSES, alpha=0.0, top_n=4)
    assert courses_only.match(p_crypto, k=1)[0].faculty_id == "security"


def test_rerank_alpha_one_equals_embedding_order(tmp_path):
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    p = Profile("language models", courses=("CIS 4500", "CIS 5810"))
    assert ids(RerankMatcher(emb, COURSES, alpha=1.0, top_n=4).match(p, k=4)) == ids(emb.match(p, k=4))


def test_rerank_without_topical_courses_keeps_embedding_order(rerank):
    p = Profile("language models", courses=("CIS 1912",))
    matches = rerank.match(p, k=4)
    assert ids(matches) == ids(rerank.embedding.match(p, k=4))
    assert "No topical courses" in matches[0].explanation
    assert matches[0].evidence["course_overlap"] is None


def test_rerank_only_reorders_top_n(tmp_path):
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    p = Profile("language models", courses=("CIS 4500",))
    top2 = set(ids(emb.match(p, k=2)))
    assert set(ids(RerankMatcher(emb, COURSES, alpha=0.0, top_n=2).match(p, k=5))) == top2


def test_rerank_explanation_names_related_courses(rerank):
    top = rerank.match(Profile("machine translation", courses=("CIS 4300", "CIS 4500")), k=1)[0]
    assert top.faculty_id == "nlp"
    assert "Related courses: CIS 4300" in top.explanation
    assert top.evidence["related_courses"][0][0] == "CIS 4300"


def test_rerank_rejects_bad_alpha(tmp_path):
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    with pytest.raises(ValueError):
        RerankMatcher(emb, COURSES, alpha=1.5)


def test_rerank_default_alpha_is_point_eight(tmp_path, monkeypatch):
    monkeypatch.delenv("RERANK_ALPHA", raising=False)
    emb = EmbeddingMatcher(CORPUS, encoder=HashEncoder(), cache_dir=tmp_path)
    assert RerankMatcher(emb, COURSES).alpha == 0.8
