# Penn CIS Research Matcher

Describe what you're curious about, and get the 5 Penn CIS faculty whose research fits best, each with the sentence
that matched and whether they take undergrads.

[![CI](https://github.com/lillianmiao/penn-lab-matcher/actions/workflows/ci.yml/badge.svg)](https://github.com/lillianmiao/penn-lab-matcher/actions/workflows/ci.yml)

**Stack:** Python 3.13 · requests + BeautifulSoup · scikit-learn · sentence-transformers (`all-MiniLM-L6-v2`) ·
Streamlit · pytest + ruff · GitHub Actions

**Live demo:** _coming soon_ <!-- TODO: replace with the Streamlit Community Cloud URL -->

| Search | Results |
|---|---|
| ![Search page with an example query](docs/images/search.png) | ![Result cards with "why this matched" quotes and undergrad badges](docs/images/results.png) |

## Results

Three matchers, scored on 15 hand-labeled student profiles. Precision@5 is the share of the top 5 that are labeled
relevant; hit rate@5 is the share of profiles with at least one relevant faculty member in the top 5.

| Matcher | Precision@5 (95% CI) | Hit rate@5 (95% CI) |
|---|---|---|
| TF-IDF baseline | 0.400 (0.293 to 0.507) | 93% (80% to 100%) |
| Embedding cosine | **0.480** (0.373 to 0.587) | **100%** (100% to 100%) |
| Embedding + course re-rank | **0.480** (0.360 to 0.600) | **100%** (100% to 100%) |

_Only 15 hand-labeled profiles, so the confidence intervals are wide and overlap: treat differences as suggestive,
not settled._ Full results, per-profile breakdowns and the labeling rubric are in [docs/benchmark.md](docs/benchmark.md).

## How matching works

```mermaid
flowchart LR
    scrape["cis.upenn.edu<br/>faculty profiles"] -->|polite scraper| faculty[("faculty.json<br/>57 faculty")]
    faculty -->|"sentences → MiniLM<br/>(cached)"| emb[("sentence<br/>embeddings")]
    faculty --> tfidf["TF-IDF<br/>baseline"]
    emb --> embm["Embedding<br/>cosine"]
    embm -->|top 20| rerank["Course re-rank<br/>0.8·emb + 0.2·courses"]
    courses[("courses.json")] --> rerank
    tfidf & embm & rerank --> app["Streamlit app<br/>(default: embedding)"]
    tfidf & embm & rerank --> eval["Eval on 15<br/>labeled profiles"]
    undergrad[("undergrad_status.json<br/>hand-verified")] --> app
```

- **TF-IDF baseline:** keyword overlap between your interests and each faculty member's CIS research statement.
  The explanation lists the shared terms.
- **Embedding cosine (app default):** each research statement is split into sentences and embedded. A faculty
  member's score is their single closest sentence to your interests, and that sentence is shown as "why this
  matched".
- **Course re-rank:** re-scores the embedding top 20 as `0.8 · embedding + 0.2 · course overlap`, where course
  overlap is the similarity between your courses' catalog descriptions and the faculty member's research.
  α = 0.8 was fixed before any eval run.

Details, including what was deliberately *not* tuned, are in [docs/matching.md](docs/matching.md). Module layout
and data flow are in [docs/architecture.md](docs/architecture.md).

## Features

- Free-text interests, plus optional undergrad CIS courses (used by the re-rank matcher, under **Advanced**).
- 5 result cards: name, title, score, the quoted "why this matched" sentence, and links to the CIS profile and
  personal site.
- **Undergrad badge** on every card ("Takes undergrads" / "No undergrads listed" / "Not taking undergrads" /
  "Unknown"), with the evidence quote and source link. Entries were proposed by a crawler and verified by hand:
  every "Takes undergrads" entry and doubtful case individually, the rest in bulk with spot checks.
- **"Show only faculty who take undergrads"** filter, applied to the full ranking *before* taking the top 5.
- A subtle **"weaker match"** note on low-similarity results (display only; see [docs/matching.md](docs/matching.md)).
- Choice of matcher under **Advanced**. The model loads once per server (`st.cache_resource`) and faculty
  embeddings are cached on disk.
- Data snapshot dates in the footer. Nothing is scraped at runtime.

## Quick start

Requires Python 3.13.

```bash
git clone https://github.com/lillianmiao/penn-lab-matcher.git
cd penn-lab-matcher
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Then open http://localhost:8501. The first search downloads the embedding model (about 90 MB) and takes a few
seconds; later searches are fast.

**Optional settings.** No API keys or secrets are needed. [.env.example](.env.example) lists the optional settings
and their defaults. Nothing loads `.env` automatically, so export any you want to change:

```bash
export EMBEDDING_MODEL=all-MiniLM-L6-v2   # changing it rebuilds the embedding cache and changes eval results
export RERANK_ALPHA=0.8                   # other values are sensitivity checks, not the headline result
```

## Re-scraping data and re-running the eval

The app and the eval read committed snapshots in `data/`. Re-scraping is only needed to refresh them.

```bash
# Faculty profiles → data/faculty.json (respects robots.txt, 1 request/second)
python -m src.scraper.run

# Undergrad status: propose from personal/group sites, then verify every entry by hand
python -m src.scraper.undergrad
python -m src.scraper.verify_undergrad review
```

**The course catalog is saved manually.** catalog.upenn.edu answers automated requests with a bot challenge
(AWS WAF), so it isn't scraped. To refresh `data/courses.json`:

1. In a browser, open https://catalog.upenn.edu/courses/cis/ and save it as "Webpage, HTML only" to
   `tests/fixtures/catalog_cis.html`.
2. Run `python -m src.scraper.catalog --snapshot-date YYYY-MM-DD` with the date you saved it.

The current snapshots: faculty scraped 2026-11-22; courses from the 2026–27 catalog, saved 2026-11-22.

**Re-run the eval** (reproduces the Results table above):

```bash
python -m src.eval.run_eval
```

This writes `docs/benchmark_results.json` and regenerates the results section of `docs/benchmark.md`. It refuses to
run if the labels in `data/profiles.json` differ from the frozen labels, unless you pass `--allow-label-changes`.

## Tests

```bash
pip install -r requirements-dev.txt
ruff check .
pytest -q            # fast tests: no network, no model download
pytest -q -m slow    # real-model tests, including an end-to-end run of the app
```

CI runs ruff and the fast tests on every push and pull request.

## Limitations

- **Snapshot staleness.** Faculty text, undergrad status and courses are snapshots from November 2026. Faculty join,
  leave and change direction, and group pages change.
- **Small eval set.** 15 profiles; the confidence intervals overlap, so the matcher ranking is not settled.
- **Labels.** Relevance labels were drafted with an LLM and then reviewed and edited by me, a single labeler.
  They reflect one person's judgment.
- **CIS only.** Only the 57 primary CIS faculty with a CIS profile page. Secondary-appointment faculty and other
  departments aren't included.
- **No lab names.** CIS profiles don't list lab names or lab pages, so results link to the faculty profile and
  personal site.
- **Single-best-sentence scoring.** The embedding score is the faculty member's single closest sentence, so one
  passing mention of a topic can outrank someone whose whole research is about it.
- **The course re-rank added no signal.** It tied the embedding matcher (difference +0.000, CI −0.067 to +0.067).
  Course descriptions are topically close to many research areas, so courses mostly reshuffle close calls.

## Key findings

- **Embeddings beat keywords, but not decisively.** Embedding cosine averaged +0.08 precision@5 over TF-IDF and
  found a relevant faculty member for every profile (100% vs 93%), but the paired CI (−0.027 to +0.187) includes 0.
- **Courses didn't help.** The re-rank changed the top 5 on most profiles but helped 3 and hurt 3, for no net gain,
  which is why the app defaults to the simpler embedding matcher.
- **Interests text drives everything.** The two course-heavy, interest-light profiles ("Systems stuff.", "Mostly
  interested in what I've liked in class.") were the weakest for all three matchers, at 1/5 or less.

---

**Docs:** [How matching works](docs/matching.md) · [Architecture](docs/architecture.md) ·
[Benchmark and labeling rubric](docs/benchmark.md) · [Benchmark results (JSON)](docs/benchmark_results.json) ·
[Faculty cheat sheet](docs/faculty_cheatsheet.md)
