# How matching works

Three matchers share one interface, `match(profile, k=5) -> list[Match]`
([`src/matchers/base.py`](../src/matchers/base.py)). Each `Match` has a faculty id, a score and a one-line
"why this matched" explanation. Ties are broken by faculty id, so results are deterministic.

All three match against the same text: each faculty member's CIS profile `research_text` from
[`data/faculty.json`](../data/faculty.json). V1 does not use personal-site text.

## 1. TF-IDF keyword baseline

[`src/matchers/tfidf.py`](../src/matchers/tfidf.py)

- TF-IDF is fit on the 57 research texts, using unigrams and bigrams with sublinear term frequency.
  The student's `interests` text is compared to each faculty member by cosine similarity. Courses are ignored.
- **Explanation:** the shared terms that contribute most to the score (query weight × document weight),
  up to 5. A single word is dropped when a shared two-word phrase already contains it.

### Stop words: decided before the eval, not tuned

The matcher uses **scikit-learn's built-in English stop-word list** (`stop_words="english"`, 318 words),
unmodified.

- This was set when the matcher was written (commit `9b55e61`), **before any eval run**.
- It was **not tuned on the profiles.** The Day 3 demo on p01 and p12 showed generic words such as "work",
  "especially" and "make" among the shared keywords. These are not on the built-in list, and they were
  deliberately left in. Adding them after seeing test profiles would be tuning on the eval set.
- Any custom stop-word list would be a separate, documented variant, reported next to this one.

## 2. Embedding cosine similarity

[`src/matchers/embedding.py`](../src/matchers/embedding.py)

- Model: `all-MiniLM-L6-v2` (sentence-transformers, CPU). Configurable with `EMBEDDING_MODEL`.
- Each research text is split into sentences (646 in total). A faculty member's score is the
  **maximum** cosine similarity between the student's interests and any one of their sentences.
- **Explanation:** that best-matching sentence, quoted.
- Faculty sentence embeddings are cached in `data/embeddings/`. The cache is rebuilt automatically when the
  model, the faculty texts or the sentence splitting changes.

## 3. Embeddings + course-overlap re-rank

[`src/matchers/rerank.py`](../src/matchers/rerank.py)

- Take the embedding matcher's top 20, then re-score each as
  `0.8 · embedding_score + 0.2 · course_overlap`.
- **α = 0.8 is fixed a priori.** It was chosen before any matcher ran and was not tuned on the profiles
  (see [benchmark.md](benchmark.md)).
- **Course linking is by embedding similarity**, not by who teaches what. Each course's catalog title and
  description is embedded with the same model. `course_overlap` for a faculty member is the mean, over the
  student's topical courses, of the best similarity between that course and any of the faculty member's
  research sentences.
- **Non-topical courses are excluded** from `course_overlap`, by a rule decided before the eval:
  - mini-courses and Special Topics: CIS 1900–1999 (e.g. 1901 C++ Programming, 1912 DevOps, 1990 Special Topics)
  - CIS 3990 Special Topics
  - projects and theses: 4000/4010 Senior Project, 4100/4110 Senior Thesis, 4970 DMD Senior Project,
    4980 Senior Capstone Project

  CIS 3980 (Quantum Computer and Information Science) is a real topic course and is **kept**.
- If a student has no topical courses, the re-ranker keeps the embedding order.
- **Explanation:** the embedding sentence, plus the student's courses closest to that faculty member's research.

## Limitations

- **Scores are driven by each faculty member's single best sentence.** The embedding and re-rank matchers
  max-pool over sentences, so one sentence that mentions a topic in passing can outrank someone whose whole
  research is about it. For example, in the Day 3 demo, one sentence about language models in robotics put a
  formal-methods researcher first for an NLP profile.
- **Course overlap measures topical closeness, not teaching.** Intro and core courses (CIS 1200, 1210, 1600)
  are moderately close to many research areas, so they add little signal. A course with a short or vague
  description links weakly even when it's relevant.
- **CIS profile text only.** Research described only on personal sites is invisible to all three matchers.

## Later experiments

Each would be measured by the eval and reported next to the V1 numbers, never swapped in silently.

- **Personal-site text:** add each faculty member's personal-site research text to their CIS profile text.
- **Mean of top-3 sentences:** score a faculty member by the mean of their 3 best-matching sentences instead
  of the single best, to reduce the single-sentence effect above.
