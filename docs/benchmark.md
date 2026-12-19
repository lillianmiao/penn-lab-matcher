# Benchmark

This benchmark compares three matchers on 15 hand-labeled student profiles:

1. TF-IDF keyword baseline
2. Embedding cosine similarity
3. Embeddings re-ranked by course overlap

The profiles and labels are in [`data/profiles.json`](../data/profiles.json). The labeling rubric below was written, and the labels were made, **before any matcher was run**.

## Labeling rubric

### 1. Write all 15 profiles first, then label

Write every profile's `interests` and `courses` before labeling any of them, so a profile's wording isn't shaped to fit faculty you already have in mind.

The set should cover these kinds of student:

| Kind | Count | Example |
|---|---:|---|
| Clear single area | 4 | "I want to work on NLP, especially how language models reason." |
| Interdisciplinary | 3 | "Robot learning: getting robots to pick up skills from demonstrations." |
| Vague / exploratory | 2 | "I like math and coding and want to try research, not sure what area." |
| Course-heavy, interest-light | 2 | Short interests and 4–6 courses that point to an area |
| Niche area | 2 | An area only one or two faculty work in |
| Applied / domain | 2 | "Using ML for mental health or medicine." |

**Writing `interests`**
- 1–3 sentences in a student's own words.
- **Don't copy phrases from any faculty member's research text.** Paraphrase the way a student would. Copied wording would unfairly favor the TF-IDF keyword baseline.

**Writing `courses`**
- 1–6 undergrad CIS courses from [`data/courses.json`](../data/courses.json), in `"CIS 1210"` form.
- The set should be plausible for one student (for example, CIS 1200 → 1210 → 3200 for a junior).
- Skip non-topical courses (CIS 1901–1962 mini-courses, 1990/3990 Special Topics, 3980/4000/4970/4980 projects and theses) unless the profile needs one.

### 2. What counts as relevant

A faculty member is **relevant** if a student with this profile would reasonably want to contact them about doing research. Concretely, the faculty member's main research, as described in their full CIS profile `research_text`, clearly covers at least one of the student's stated interests.

- **Labels are yes/no.** There is no partial credit.
- **Interests decide relevance.** Courses decide it only for course-heavy, interest-light profiles. For those, a faculty member is relevant if their research matches what the courses are about.
- **Undergrad status doesn't affect relevance.** It is a filter in the app, not part of what's being measured.
- **Read the full profile.** Use [`faculty_cheatsheet.md`](faculty_cheatsheet.md) to scan, but read the full `research_text` in [`data/faculty.json`](../data/faculty.json) before adding a label. A one-sentence summary isn't enough to judge.
- **Personal sites are allowed.** You may check a faculty member's personal site, but say so in `notes`. V1 matchers only see the CIS profile text, so this kind of label measures a real gap, which the personal-site experiment later tries to close.

### 3. How many labels

- **3–6 relevant faculty per profile.** The validator enforces this.
- If fewer than 3 are honestly relevant, **change the profile** (broaden the interests) instead of padding the list with weak matches.
- If more than 6 fit, keep the 6 strongest and list the rest in `notes`. Precision@5 can only reach 1.0 when at least 5 labels exist, so 5–6 labels is best.

### 4. Notes

Use `notes` for:
- which kind of profile this is (from the table above)
- borderline faculty you left out, and why
- any label that relied on a personal site rather than the CIS profile

### 5. Freeze before running anything

1. Fill in all 15 profiles, then run:

   ```bash
   python -m src.eval.validate_profiles
   ```

2. Commit `data/profiles.json`. Record that commit hash under **Label freeze** below.
3. Only after that, run the matchers.
4. If a label changes after the first eval run, log the change and the reason under **Label changes**, and report results for both label versions.

### 6. Known limitations

- **Relevance labels drafted with an LLM and reviewed by the author.** The drafts may have shaped the final labels.
- **One labeler.** There's no agreement check between labelers, so the labels reflect one person's judgment.
- **15 profiles.** That's a small set, so results come with bootstrap 95% confidence intervals and should be read as rough.

## Metrics

Each metric is computed per profile, then averaged over the 15 profiles.

- **precision@5** = |top 5 ∩ relevant| / 5
- **hit rate@5** = 1 if at least one of the top 5 is relevant, else 0

## Re-ranker tuning

**Fixed α = 0.8, chosen a priori** (before any matcher was run). The re-ranker scores the embedding top 20 as `0.8 · embedding_sim + 0.2 · course_overlap`. α is not tuned on these profiles, so all 15 are used for reporting. Any other α tried later is reported only as a sensitivity check.

## Label freeze

- Commit: `80e822076c2861b4e22c92f059b2302bb0d58261` (2026-12-19). `data/profiles.json` as of this commit is the label set all results are reported on.

## Label changes

_(none)_

## Results

<!-- results:start (generated by `python -m src.eval.run_eval`; do not edit by hand) -->
Run 2026-12-19 · 15 profiles · k = 5 · model `all-MiniLM-L6-v2` · re-rank α = 0.8, top 20 · 95% CIs from 10,000 bootstrap resamples of profiles (seed 0).

Labels: freeze commit `80e822076c2861b4e22c92f059b2302bb0d58261`, current labels match it.

| Matcher | Precision@5 (95% CI) | Hit rate@5 (95% CI) |
|---|---|---|
| TF-IDF baseline | 0.400 (0.293 to 0.507) | 93% (80% to 100%) |
| Embedding cosine | 0.480 (0.373 to 0.587) | 100% (100% to 100%) |
| Embedding + course re-rank | 0.480 (0.360 to 0.600) | 100% (100% to 100%) |

Highest possible precision@5 with these labels: 0.867. Profiles with 3 or 4 labels cap at 0.6 or 0.8.

### Paired differences

Per-profile difference, averaged, with a paired bootstrap CI. A CI that includes 0 means no clear difference.

| Comparison | Precision@5 | Hit rate@5 (points) |
|---|---|---|
| Embedding cosine − TF-IDF baseline | +0.080 (-0.027 to +0.187) | +7 (+0 to +20) |
| Embedding + course re-rank − TF-IDF baseline | +0.080 (-0.013 to +0.173) | +7 (+0 to +20) |
| Embedding + course re-rank − Embedding cosine | +0.000 (-0.067 to +0.067) | +0 (+0 to +0) |

### Per-profile breakdown

Relevant faculty in the top 5, out of 5. The best matcher on each profile is in bold.

| Profile | Kind | Labels | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---:|---:|---:|---:|
| p01 | single-area | 5 | 2/5 | **4/5** | 3/5 |
| p02 | single-area | 4 | 3/5 | **4/5** | **4/5** |
| p03 | single-area | 5 | **3/5** | 2/5 | **3/5** |
| p04 | single-area | 3 | 1/5 | **3/5** | **3/5** |
| p05 | interdisciplinary | 5 | 3/5 | **4/5** | **4/5** |
| p06 | interdisciplinary | 5 | 1/5 | **2/5** | 1/5 |
| p07 | interdisciplinary | 3 | **2/5** | 1/5 | 1/5 |
| p08 | vague | 5 | 1/5 | **2/5** | 1/5 |
| p09 | vague | 4 | 2/5 | 2/5 | **3/5** |
| p10 | course-heavy | 5 | **1/5** | **1/5** | **1/5** |
| p11 | course-heavy | 5 | 0/5 | **1/5** | **1/5** |
| p12 | niche | 5 | 3/5 | 3/5 | **4/5** |
| p13 | niche | 3 | 1/5 | **2/5** | **2/5** |
| p14 | applied | 3 | **3/5** | 2/5 | 2/5 |
| p15 | applied | 6 | **4/5** | 3/5 | 3/5 |

### Top 5 per profile

✓ = labeled relevant.

<details><summary><b>p01</b> (single-area): I want to work on language models, especially how chatbots reason through multi-step questions and why they sometimes make things up.</summary>

Courses: CIS 1200, CIS 1600. Relevant: Chris Callison-Burch, Eric Wong, Lyle Ungar, Mark Yatskar, Mayur Naik.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Chris Callison-Burch (0.101) | Oleg Sokolsky (0.552) | Oleg Sokolsky (0.514) |
| 2 | ✓ Lyle Ungar (0.077) | ✓ Chris Callison-Burch (0.535) | ✓ Chris Callison-Burch (0.479) |
| 3 | Meena Jagadeesan (0.063) | ✓ Lyle Ungar (0.533) | ✓ Lyle Ungar (0.461) |
| 4 | Pranam Chatterjee (0.060) | ✓ Mark Yatskar (0.494) | ✓ Mayur Naik (0.461) |
| 5 | Jiatao Gu (0.057) | ✓ Mayur Naik (0.481) | Duncan J. Watts (0.457) |

</details>

<details><summary><b>p02</b> (single-area): I'm interested in getting computers to understand images and video, like recognizing objects or reconstructing 3D scenes from photos.</summary>

Courses: CIS 1200, CIS 1210. Relevant: Camillo Jose Taylor, Jianbo Shi, Kostas Daniilidis, Lingjie Liu.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Lingjie Liu (0.160) | ✓ Camillo Jose Taylor (0.549) | ✓ Camillo Jose Taylor (0.475) |
| 2 | Jiatao Gu (0.145) | Jiatao Gu (0.537) | ✓ Jianbo Shi (0.470) |
| 3 | ✓ Jianbo Shi (0.073) | ✓ Jianbo Shi (0.536) | Jiatao Gu (0.462) |
| 4 | Mark Yatskar (0.071) | ✓ Kostas Daniilidis (0.513) | ✓ Lingjie Liu (0.451) |
| 5 | ✓ Camillo Jose Taylor (0.054) | ✓ Lingjie Liu (0.512) | ✓ Kostas Daniilidis (0.443) |

</details>

<details><summary><b>p03</b> (single-area): I care about keeping software and systems secure, finding vulnerabilities before attackers do, and making programs that can't be easily hacked.</summary>

Courses: CIS 1200, CIS 2400. Relevant: Andreas Haeberlen, Michael Hicks, Pratyush Mishra, Sebastian Angel, Stephan A. Zdancewic.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Michael Hicks (0.105) | ✓ Michael Hicks (0.576) | ✓ Michael Hicks (0.537) |
| 2 | ✓ Sebastian Angel (0.074) | Benjamin C. Pierce (0.489) | Benjamin C. Pierce (0.483) |
| 3 | Benjamin C. Pierce (0.065) | ✓ Sebastian Angel (0.486) | Swapneel Sheth (0.472) |
| 4 | ✓ Stephan A. Zdancewic (0.064) | Swapneel Sheth (0.461) | ✓ Sebastian Angel (0.452) |
| 5 | Mayur Naik (0.058) | Oleg Sokolsky (0.449) | ✓ Stephan A. Zdancewic (0.449) |

</details>

<details><summary><b>p04</b> (single-area): I like the math side of CS: designing algorithms and proving how fast they can possibly be.</summary>

Courses: CIS 1600, CIS 2620, CIS 3200. Relevant: Anindya De, Erik Waingarten, Sampath Kannan.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Erik Waingarten (0.077) | Jean Gallier (0.588) | Jean Gallier (0.572) |
| 2 | Andrew Head (0.055) | ✓ Anindya De (0.554) | ✓ Anindya De (0.546) |
| 3 | Danaé Metaxa (0.041) | ✓ Sampath Kannan (0.533) | ✓ Sampath Kannan (0.528) |
| 4 | Mingmin Zhao (0.039) | Swapneel Sheth (0.506) | ✓ Erik Waingarten (0.486) |
| 5 | Lingjie Liu (0.036) | ✓ Erik Waingarten (0.493) | Swapneel Sheth (0.486) |

</details>

<details><summary><b>p05</b> (interdisciplinary): I want to build robots that learn from experience instead of being hand-programmed, like a robot arm that figures out how to pick up new objects.</summary>

Courses: CIS 1200, CIS 3900. Relevant: Dinesh Jayaraman, Eric Eaton, Jiatao Gu, Jiayuan Mao, Kostas Daniilidis.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Dinesh Jayaraman (0.085) | ✓ Eric Eaton (0.669) | ✓ Eric Eaton (0.596) |
| 2 | ✓ Kostas Daniilidis (0.081) | ✓ Dinesh Jayaraman (0.561) | ✓ Dinesh Jayaraman (0.517) |
| 3 | ✓ Eric Eaton (0.071) | ✓ Kostas Daniilidis (0.543) | Stephen Lane (0.512) |
| 4 | Surbhi Goel (0.056) | ✓ Jiayuan Mao (0.541) | ✓ Jiayuan Mao (0.511) |
| 5 | Mingmin Zhao (0.053) | Stephen Lane (0.531) | ✓ Kostas Daniilidis (0.502) |

</details>

<details><summary><b>p06</b> (interdisciplinary): I'm pre-med but love coding. I'd like to use machine learning on medical records or biology data to help doctors make better decisions.</summary>

Courses: CIS 1200. Relevant: Eva Dyer, Jacob Gardner, Kevin B. Johnson, Pranam Chatterjee, Sharath Chandra Guntuku.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | Rajeev Alur (0.094) | Eric Eaton (0.613) | Eric Eaton (0.522) |
| 2 | Josh Fried (0.079) | ✓ Kevin B. Johnson (0.568) | ✓ Kevin B. Johnson (0.496) |
| 3 | Mark Yatskar (0.077) | Shivani Agarwal (0.544) | Shivani Agarwal (0.479) |
| 4 | Kostas Daniilidis (0.072) | Oleg Sokolsky (0.515) | Oleg Sokolsky (0.477) |
| 5 | ✓ Kevin B. Johnson (0.068) | ✓ Jacob Gardner (0.485) | Mayur Naik (0.452) |

</details>

<details><summary><b>p07</b> (interdisciplinary): I'm curious how people think and how computer tools could help them think better, maybe studying how programmers actually use their tools.</summary>

Courses: CIS 1200, CIS 1210. Relevant: Andrew Head, Danaé Metaxa, Swapneel Sheth.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | Benjamin C. Pierce (0.065) | Stephanie Weirich (0.590) | Stephanie Weirich (0.555) |
| 2 | Lyle Ungar (0.062) | ✓ Swapneel Sheth (0.577) | ✓ Swapneel Sheth (0.531) |
| 3 | Mark Yatskar (0.059) | Joseph Devietti (0.553) | Benjamin C. Pierce (0.521) |
| 4 | ✓ Danaé Metaxa (0.059) | Benjamin C. Pierce (0.553) | Joseph Devietti (0.516) |
| 5 | ✓ Andrew Head (0.053) | Thomas Farmer (0.552) | Thomas Farmer (0.507) |

</details>

<details><summary><b>p08</b> (vague): I really like AI and want to get involved in research, but I'm not sure what area yet.</summary>

Courses: CIS 1200. Relevant: Chris Callison-Burch, Eric Eaton, Eric Wong, Mayur Naik, Surbhi Goel.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Eric Wong (0.081) | ✓ Surbhi Goel (0.529) | Danaé Metaxa (0.470) |
| 2 | Lingjie Liu (0.076) | Danaé Metaxa (0.526) | ✓ Surbhi Goel (0.464) |
| 3 | Mingmin Zhao (0.073) | ✓ Chris Callison-Burch (0.509) | Osbert Bastani (0.463) |
| 4 | Danaé Metaxa (0.073) | Jacob Gardner (0.504) | Michael Kearns (0.461) |
| 5 | Jiatao Gu (0.069) | Michael Kearns (0.503) | Jacob Gardner (0.461) |

</details>

<details><summary><b>p09</b> (vague): Something with data and making an impact.</summary>

Courses: CIS 1200, CIS 1600. Relevant: Duncan J. Watts, Ryan Marcus, Susan B. Davidson, Zachary Ives.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | Danaé Metaxa (0.055) | ✓ Zachary Ives (0.562) | ✓ Zachary Ives (0.510) |
| 2 | ✓ Susan B. Davidson (0.032) | Sharath Chandra Guntuku (0.525) | Sharath Chandra Guntuku (0.475) |
| 3 | Shivani Agarwal (0.030) | ✓ Susan B. Davidson (0.499) | Val B. Tannen (0.472) |
| 4 | ✓ Ryan Marcus (0.029) | Val B. Tannen (0.491) | ✓ Susan B. Davidson (0.446) |
| 5 | Kostas Daniilidis (0.027) | Shivani Agarwal (0.470) | ✓ Duncan J. Watts (0.439) |

</details>

<details><summary><b>p10</b> (course-heavy): Systems stuff.</summary>

Courses: CIS 1200, CIS 1210, CIS 2400, CIS 4710, CIS 1912. Relevant: Benjamin C. Lee, Boon Thau Loo, Joseph Devietti, Josh Fried, Vincent Liu.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | Rajeev Alur (0.053) | Andreas Haeberlen (0.519) | Andreas Haeberlen (0.480) |
| 2 | Osbert Bastani (0.049) | Oleg Sokolsky (0.496) | Oleg Sokolsky (0.464) |
| 3 | Ryan Marcus (0.048) | Osbert Bastani (0.457) | ✓ Joseph Devietti (0.444) |
| 4 | Eric Wong (0.048) | ✓ Vincent Liu (0.454) | Ryan Marcus (0.436) |
| 5 | ✓ Boon Thau Loo (0.046) | Ryan Marcus (0.446) | Osbert Bastani (0.435) |

</details>

<details><summary><b>p11</b> (course-heavy): Mostly interested in what I've liked in class.</summary>

Courses: CIS 1200, CIS 1210, CIS 3200, CIS 4190, CIS 4500. Relevant: Michael Kearns, Ryan Marcus, Shivani Agarwal, Surbhi Goel, Zachary Ives.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | Jiatao Gu (0.065) | Swapneel Sheth (0.344) | Swapneel Sheth (0.343) |
| 2 | Aaron Roth (0.000) | Andrew Head (0.332) | Jean Gallier (0.336) |
| 3 | Andreas Haeberlen (0.000) | Thomas Farmer (0.327) | Thomas Farmer (0.328) |
| 4 | Andrew Head (0.000) | Jean Gallier (0.322) | ✓ Shivani Agarwal (0.322) |
| 5 | Anindya De (0.000) | ✓ Shivani Agarwal (0.318) | Andrew Head (0.314) |

</details>

<details><summary><b>p12</b> (niche): I want to work on programming languages and tools that can prove a program is correct before it ever runs.</summary>

Courses: CIS 1200, CIS 1600. Relevant: Benjamin C. Pierce, Michael Hicks, Rajeev Alur, Stephan A. Zdancewic, Stephanie Weirich.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Benjamin C. Pierce (0.122) | Jean Gallier (0.660) | Jean Gallier (0.616) |
| 2 | ✓ Stephan A. Zdancewic (0.096) | ✓ Stephanie Weirich (0.637) | ✓ Stephanie Weirich (0.594) |
| 3 | ✓ Stephanie Weirich (0.095) | ✓ Stephan A. Zdancewic (0.595) | ✓ Stephan A. Zdancewic (0.570) |
| 4 | Osbert Bastani (0.063) | ✓ Michael Hicks (0.590) | ✓ Benjamin C. Pierce (0.559) |
| 5 | Joseph Devietti (0.059) | Sebastian Angel (0.584) | ✓ Michael Hicks (0.555) |

</details>

<details><summary><b>p13</b> (niche): I'm fascinated by quantum computers and new kinds of hardware, and want to help build the compilers and systems software that make them programmable.</summary>

Courses: CIS 1200, CIS 1600. Relevant: Benjamin C. Lee, Gushu Li, Joseph Devietti.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Gushu Li (0.161) | ✓ Gushu Li (0.679) | ✓ Gushu Li (0.608) |
| 2 | Jonathan M. Smith (0.079) | Stephan A. Zdancewic (0.557) | Stephan A. Zdancewic (0.539) |
| 3 | Josh Fried (0.056) | Thomas Farmer (0.472) | Thomas Farmer (0.462) |
| 4 | Benjamin C. Pierce (0.052) | ✓ Joseph Devietti (0.464) | ✓ Joseph Devietti (0.440) |
| 5 | Stephan A. Zdancewic (0.047) | Jonathan M. Smith (0.434) | Jean Gallier (0.428) |

</details>

<details><summary><b>p14</b> (applied): I want to use AI to understand public health from social media, like tracking how people talk about mental health or wellbeing online.</summary>

Courses: CIS 1200. Relevant: Duncan J. Watts, Lyle Ungar, Sharath Chandra Guntuku.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Sharath Chandra Guntuku (0.258) | ✓ Sharath Chandra Guntuku (0.629) | ✓ Sharath Chandra Guntuku (0.554) |
| 2 | Danaé Metaxa (0.113) | Insup Lee (0.556) | Insup Lee (0.505) |
| 3 | ✓ Duncan J. Watts (0.112) | Danaé Metaxa (0.537) | Danaé Metaxa (0.480) |
| 4 | ✓ Lyle Ungar (0.073) | Oleg Sokolsky (0.503) | Oleg Sokolsky (0.468) |
| 5 | Mingmin Zhao (0.059) | ✓ Lyle Ungar (0.503) | ✓ Lyle Ungar (0.441) |

</details>

<details><summary><b>p15</b> (applied): I'm interested in making AI systems more trustworthy, so they're robust, fair, and behave the way we expect even in weird situations.</summary>

Courses: CIS 1200, CIS 4190. Relevant: Aaron Roth, Eric Wong, Mark Yatskar, Michael Kearns, Osbert Bastani, Surbhi Goel.

| # | TF-IDF baseline | Embedding cosine | Embedding + course re-rank |
|---|---|---|---|
| 1 | ✓ Surbhi Goel (0.097) | ✓ Aaron Roth (0.661) | Rajeev Alur (0.610) |
| 2 | ✓ Osbert Bastani (0.075) | Rajeev Alur (0.657) | ✓ Aaron Roth (0.595) |
| 3 | Jiatao Gu (0.073) | Oleg Sokolsky (0.625) | Oleg Sokolsky (0.573) |
| 4 | ✓ Mark Yatskar (0.065) | ✓ Eric Wong (0.602) | ✓ Osbert Bastani (0.544) |
| 5 | ✓ Eric Wong (0.062) | ✓ Mark Yatskar (0.601) | ✓ Mark Yatskar (0.542) |

</details>
<!-- results:end -->
