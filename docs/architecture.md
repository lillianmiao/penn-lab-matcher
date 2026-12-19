# Architecture

Data is collected offline and committed as JSON snapshots. The app and the eval only read those
snapshots: nothing is scraped at runtime, in tests or in CI.

```mermaid
flowchart LR
    subgraph offline["Offline data collection (run by hand)"]
        cis["cis.upenn.edu<br/>faculty pages"] -->|"src.scraper.run<br/>(robots.txt, 1 req/s)"| faculty[("data/faculty.json<br/>57 faculty")]
        sites["Faculty personal /<br/>group sites"] -->|"src.scraper.undergrad<br/>+ hand verification"| undergrad[("data/undergrad_status.json")]
        catalog["Catalog page<br/>(saved by hand)"] -->|src.scraper.catalog| courses[("data/courses.json<br/>62 courses")]
    end

    faculty -->|"split into sentences,<br/>embed (MiniLM)"| emb[("data/embeddings/*.npz<br/>cached")]
    faculty --> tfidf["TF-IDF matcher"]
    emb --> embm["Embedding matcher"]
    embm -->|top 20| rerank["Course re-rank<br/>0.8 · emb + 0.2 · courses"]
    courses --> rerank

    subgraph app["Streamlit app (app.py)"]
        ui["Interests + courses"] --> pick{"Matcher<br/>(default: embedding)"}
        pick --> filter["Undergrad filter<br/>(before top 5)"]
        filter --> cards["5 result cards"]
    end
    tfidf & embm & rerank --> pick
    undergrad --> filter
    undergrad --> cards

    subgraph eval["Evaluation (src.eval.run_eval)"]
        profiles[("data/profiles.json<br/>15 labeled profiles")] --> runeval["Run all 3 matchers<br/>precision@5, hit@5,<br/>bootstrap CIs"]
        runeval --> results[("docs/benchmark_results.json<br/>docs/benchmark.md")]
    end
    tfidf & embm & rerank --> runeval
```

## Modules

| Module | Role | Reads | Writes |
|---|---|---|---|
| `src/scraper/fetch.py` | Polite HTTP: robots.txt, 1 s delay, retries, generic User-Agent | network | – |
| `src/scraper/parse.py`, `run.py` | Parse the CIS directory and profile pages | CIS site | `data/faculty.json` |
| `src/scraper/undergrad.py` | Propose `accepts_undergrads` + evidence from personal/group sites (≤ 5 pages each) | faculty sites | `data/undergrad_status.json` |
| `src/scraper/verify_undergrad.py` | Hand-verification CLI for those proposals | `undergrad_status.json` | `undergrad_status.json` |
| `src/scraper/catalog.py` | Parse the manually saved catalog page | `tests/fixtures/catalog_cis.html` | `data/courses.json` |
| `src/text.py` | Sentence splitting and text helpers shared by matchers and docs | – | – |
| `src/matchers/base.py` | `Faculty`, `Profile`, `Match`, the `Matcher` interface, loaders | data JSON | – |
| `src/matchers/tfidf.py`, `embedding.py`, `rerank.py` | The three matchers (see [matching.md](matching.md)) | `faculty.json`, `courses.json` | `data/embeddings/` cache |
| `src/eval/metrics.py` | precision@5, hit@5, bootstrap CIs, paired differences | – | – |
| `src/eval/run_eval.py` | Runs all matchers on the profiles; checks labels match the freeze commit | `profiles.json` | `docs/benchmark_results.json`, results block in `docs/benchmark.md` |
| `src/eval/validate_profiles.py`, `cheatsheet.py` | Labeling tools | data JSON | `docs/faculty_cheatsheet.md` |
| `src/app_logic.py` | Streamlit-free app logic: undergrad filter, badges, weaker-match thresholds | data JSON | – |
| `app.py` | Streamlit UI; model and matchers loaded once with `st.cache_resource` | all of the above | – |

## Boundaries

- **Fetching vs parsing.** The scraper's parsers take HTML strings, so tests run on saved fixtures in
  `tests/fixtures/` with no network.
- **Matchers know nothing about Streamlit.** The same matcher objects serve the app and the eval, so the app shows
  exactly what was benchmarked. App-only behaviour (undergrad filter, "weaker match" label) lives in
  `src/app_logic.py` and never feeds back into scores or the eval.
- **Hand-verified data is kept apart from scraped data.** `undergrad_status.json` is separate from `faculty.json`,
  so re-scraping can't overwrite verification. They are joined by faculty `id`.
- **The model is injected.** Matchers take an encoder object. Unit tests pass a tiny hash-based stub, and only
  tests marked `slow` load the real model. CI skips those by default (they can be run from a manual workflow run).
- **Labels are frozen.** `run_eval` refuses to run if `data/profiles.json` labels differ from the freeze commit
  recorded in `docs/benchmark.md`, unless `--allow-label-changes` is passed.
