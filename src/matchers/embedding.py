"""Matcher 2: embedding cosine similarity.

Each faculty member's research text is split into sentences ("chunks"), and each sentence is
embedded. A faculty member's score is the max cosine similarity between the student's interests
and any of their sentences (max-pooling). Courses are ignored here; the re-ranker adds them.

Explanation: the faculty sentence most similar to the student's interests.

Faculty embeddings are cached to data/embeddings/ and reused while the model name, the faculty
texts and the chunking are unchanged.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol

import numpy as np

from ..text import split_sentences, truncate
from .base import DEFAULT_K, Faculty, Match, Profile, top_k

DEFAULT_MODEL = "all-MiniLM-L6-v2"
DEFAULT_CACHE_DIR = Path("data/embeddings")
CHUNKING_VERSION = "sentences-v1"
EXPLANATION_CHARS = 220


class Encoder(Protocol):
    model_name: str

    def encode(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalized float32 row per text."""


class SentenceTransformerEncoder:
    def __init__(self, model_name: str | None = None):
        from sentence_transformers import SentenceTransformer  # heavy import, only when used

        self.model_name = model_name or os.getenv("EMBEDDING_MODEL", DEFAULT_MODEL)
        self._model = SentenceTransformer(self.model_name, device="cpu")

    def encode(self, texts: list[str]) -> np.ndarray:
        vectors = self._model.encode(
            texts, batch_size=64, normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False
        )
        return vectors.astype(np.float32)


def chunk(faculty: Faculty) -> list[str]:
    return split_sentences(faculty.research_text) or [faculty.research_text]


def cache_key(model_name: str, faculty: list[Faculty]) -> str:
    payload = json.dumps(
        {"model": model_name, "chunking": CHUNKING_VERSION, "faculty": [[f.id, f.research_text] for f in faculty]},
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class EmbeddingMatcher:
    name = "embedding"

    def __init__(self, faculty: list[Faculty], encoder: Encoder | None = None, cache_dir: Path | str | None = DEFAULT_CACHE_DIR):
        if not faculty:
            raise ValueError("no faculty to match against")
        self.faculty = faculty
        self.encoder = encoder or SentenceTransformerEncoder()
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.chunks: list[str] = []
        self.chunk_owner: np.ndarray  # chunk index -> faculty index
        self.chunk_vectors: np.ndarray
        self._build_index()

    # -- index ------------------------------------------------------------------

    def _cache_path(self) -> Path | None:
        if self.cache_dir is None:
            return None
        safe_model = self.encoder.model_name.replace("/", "__")
        return self.cache_dir / f"faculty_{safe_model}.npz"

    def _build_index(self) -> None:
        chunks, owner = [], []
        for i, f in enumerate(self.faculty):
            for c in chunk(f):
                chunks.append(c)
                owner.append(i)
        self.chunks = chunks
        self.chunk_owner = np.array(owner, dtype=np.int32)

        key = cache_key(self.encoder.model_name, self.faculty)
        path = self._cache_path()
        if path is not None and path.exists():
            cached = np.load(path, allow_pickle=False)
            if str(cached["key"]) == key and cached["vectors"].shape[0] == len(chunks):
                self.chunk_vectors = cached["vectors"]
                self.cache_hit = True
                return
        self.chunk_vectors = self.encoder.encode(chunks).astype(np.float32)
        self.cache_hit = False
        if path is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, key=np.array(key), vectors=self.chunk_vectors)

    # -- matching ------------------------------------------------------------------

    def faculty_scores(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """(max similarity per faculty, index of the best chunk per faculty) for a query text."""
        query = self.encoder.encode([text])[0]
        sims = self.chunk_vectors @ query
        n = len(self.faculty)
        best = np.full(n, -np.inf, dtype=np.float32)
        best_chunk = np.zeros(n, dtype=np.int64)
        for ci, (fi, s) in enumerate(zip(self.chunk_owner, sims)):
            if s > best[fi]:
                best[fi] = s
                best_chunk[fi] = ci
        return best, best_chunk

    def match(self, profile: Profile, k: int = DEFAULT_K) -> list[Match]:
        best, best_chunk = self.faculty_scores(profile.interests)
        ranked = top_k([(f.id, float(best[i])) for i, f in enumerate(self.faculty)], k)
        index = {f.id: i for i, f in enumerate(self.faculty)}
        matches = []
        for fid, score in ranked:
            sentence = self.chunks[best_chunk[index[fid]]]
            matches.append(
                Match(
                    faculty_id=fid,
                    score=score,
                    explanation=f'Closest research sentence: "{truncate(sentence, EXPLANATION_CHARS)}"',
                    evidence={"sentence": sentence},
                )
            )
        return matches
