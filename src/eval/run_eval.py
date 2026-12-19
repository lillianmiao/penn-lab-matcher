"""Run the benchmark: 3 matchers x 15 labeled profiles.

Usage:
    python -m src.eval.run_eval

Writes docs/benchmark_results.json and replaces only the block between the results markers in
docs/benchmark.md (the hand-written rubric above it is left alone). Fails if data/profiles.json
differs from the label-freeze commit recorded in docs/benchmark.md, unless --allow-label-changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from datetime import date
from pathlib import Path

from ..matchers.base import Profile, load_faculty
from ..matchers.embedding import EmbeddingMatcher
from ..matchers.rerank import RerankMatcher, load_courses
from ..matchers.tfidf import TfidfMatcher
from .metrics import DEFAULT_RESAMPLES, DEFAULT_SEED, bootstrap_ci, hit_at_k, paired_bootstrap_diff, precision_at_k

K = 5
PROFILES = Path("data/profiles.json")
BENCHMARK_MD = Path("docs/benchmark.md")
RESULTS_JSON = Path("docs/benchmark_results.json")
START = re.compile(r"<!-- results:start[^>]*-->")
END = "<!-- results:end -->"
LABELS = {"tfidf": "TF-IDF baseline", "embedding": "Embedding cosine", "rerank": "Embedding + course re-rank"}
COMPARISONS = [("embedding", "tfidf"), ("rerank", "tfidf"), ("rerank", "embedding")]


# --- label freeze -------------------------------------------------------------------------


def freeze_commit(benchmark_md: str) -> str | None:
    m = re.search(r"^- Commit: `([0-9a-f]{7,40})`", benchmark_md, re.M)
    return m.group(1) if m else None


def labels_match_freeze(commit: str | None, current: bytes) -> bool | None:
    """True/False if git can show the frozen file, None if it can't be checked."""
    if not commit:
        return None
    try:
        frozen = subprocess.run(
            ["git", "show", f"{commit}:{PROFILES.as_posix()}"], capture_output=True, check=True
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return json.loads(frozen) == json.loads(current)


# --- run ------------------------------------------------------------------------------------


def run(profiles: list[dict], matchers: dict, k: int = K) -> dict:
    per_profile = []
    for p in profiles:
        profile = Profile.from_dict(p)
        relevant = set(p["relevant_faculty_ids"])
        row = {
            "id": p["id"],
            "kind": (p.get("notes") or "").split(":")[0].strip(),
            "interests": p["interests"],
            "courses": p["courses"],
            "relevant": sorted(relevant),
            "max_precision": min(len(relevant), k) / k,
            "matchers": {},
        }
        for name, matcher in matchers.items():
            matches = matcher.match(profile, k)
            ranked = [m.faculty_id for m in matches]
            row["matchers"][name] = {
                "top": [
                    {"id": m.faculty_id, "score": round(m.score, 4), "relevant": m.faculty_id in relevant,
                     "explanation": m.explanation}
                    for m in matches
                ],
                "precision_at_5": precision_at_k(ranked, relevant, k),
                "hit_at_5": hit_at_k(ranked, relevant, k),
            }
        per_profile.append(row)

    summary = {}
    for name in matchers:
        p5 = [r["matchers"][name]["precision_at_5"] for r in per_profile]
        hit = [r["matchers"][name]["hit_at_5"] for r in per_profile]
        summary[name] = {"precision_at_5": bootstrap_ci(p5).as_dict(), "hit_rate_at_5": bootstrap_ci(hit).as_dict()}

    diffs = {}
    for a, b in COMPARISONS:
        if a in matchers and b in matchers:
            diffs[f"{a}_minus_{b}"] = {
                metric: paired_bootstrap_diff(
                    [r["matchers"][a][key] for r in per_profile], [r["matchers"][b][key] for r in per_profile]
                ).as_dict()
                for metric, key in (("precision_at_5", "precision_at_5"), ("hit_rate_at_5", "hit_at_5"))
            }
    return {"summary": summary, "paired_differences": diffs, "per_profile": per_profile}


# --- report ---------------------------------------------------------------------------------


def fmt(e: dict, pct: bool = False, signed: bool = False) -> str:
    f = (lambda x: f"{x * 100:+.0f}" if signed else f"{x * 100:.0f}%") if pct else (
        lambda x: f"{x:+.3f}" if signed else f"{x:.3f}"
    )
    return f"{f(e['mean'])} ({f(e['ci_low'])} to {f(e['ci_high'])})"


def render(results: dict, names: dict[str, str]) -> str:
    cfg = results["config"]
    rows = results["per_profile"]
    mats = list(results["summary"])
    max_p = sum(r["max_precision"] for r in rows) / len(rows)
    out = [
        f"Run {cfg['run_date']} · {len(rows)} profiles · k = {cfg['k']} · model `{cfg['embedding_model']}` · "
        f"re-rank α = {cfg['alpha']}, top {cfg['rerank_top_n']} · 95% CIs from {cfg['bootstrap_resamples']:,} "
        f"bootstrap resamples of profiles (seed {cfg['bootstrap_seed']}).",
        "",
        f"Labels: freeze commit `{cfg['label_freeze_commit']}`, "
        + {True: "current labels match it.", False: "**current labels differ from it.**", None: "not checked."}[
            cfg["labels_match_freeze"]
        ],
        "",
        "| Matcher | Precision@5 (95% CI) | Hit rate@5 (95% CI) |",
        "|---|---|---|",
    ]
    for m in mats:
        s = results["summary"][m]
        out.append(f"| {LABELS[m]} | {fmt(s['precision_at_5'])} | {fmt(s['hit_rate_at_5'], pct=True)} |")
    out += [
        "",
        f"Highest possible precision@5 with these labels: {max_p:.3f}. "
        "Profiles with 3 or 4 labels cap at 0.6 or 0.8.",
        "",
        "### Paired differences",
        "",
        "Per-profile difference, averaged, with a paired bootstrap CI. A CI that includes 0 means no clear difference.",
        "",
        "| Comparison | Precision@5 | Hit rate@5 (points) |",
        "|---|---|---|",
    ]
    for key, d in results["paired_differences"].items():
        a, b = key.split("_minus_")
        out.append(
            f"| {LABELS[a]} − {LABELS[b]} | {fmt(d['precision_at_5'], signed=True)} | "
            f"{fmt(d['hit_rate_at_5'], pct=True, signed=True)} |"
        )
    out += [
        "",
        "### Per-profile breakdown",
        "",
        "Relevant faculty in the top 5, out of 5. The best matcher on each profile is in bold.",
        "",
        "| Profile | Kind | Labels | " + " | ".join(LABELS[m] for m in mats) + " |",
        "|---|---|---:|" + "---:|" * len(mats),
    ]
    for r in rows:
        hits = {m: round(r["matchers"][m]["precision_at_5"] * K) for m in mats}
        best = max(hits.values())
        cells = [f"**{hits[m]}/5**" if hits[m] == best and best > 0 else f"{hits[m]}/5" for m in mats]
        out.append(f"| {r['id']} | {r['kind']} | {len(r['relevant'])} | " + " | ".join(cells) + " |")
    out += ["", "### Top 5 per profile", "", "✓ = labeled relevant.", ""]
    for r in rows:
        out.append(f"<details><summary><b>{r['id']}</b> ({r['kind']}): {r['interests']}</summary>")
        out.append("")
        out.append(f"Courses: {', '.join(r['courses'])}. Relevant: {', '.join(names[i] for i in r['relevant'])}.")
        out.append("")
        out.append("| # | " + " | ".join(LABELS[m] for m in mats) + " |")
        out.append("|---|" + "---|" * len(mats))
        for i in range(K):
            cells = []
            for m in mats:
                top = r["matchers"][m]["top"]
                if i < len(top):
                    t = top[i]
                    cells.append(f"{'✓ ' if t['relevant'] else ''}{names[t['id']]} ({t['score']:.3f})")
                else:
                    cells.append("")
            out.append(f"| {i + 1} | " + " | ".join(cells) + " |")
        out += ["", "</details>", ""]
    return "\n".join(out).rstrip() + "\n"


def replace_results_block(markdown: str, block: str) -> str:
    start = START.search(markdown)
    end = markdown.find(END)
    if not start or end == -1 or end < start.end():
        raise ValueError("results markers not found in docs/benchmark.md")
    return markdown[: start.end()] + "\n" + block + markdown[end:]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--allow-label-changes", action="store_true")
    args = parser.parse_args(argv)

    raw = PROFILES.read_bytes()
    profiles = json.loads(raw)["profiles"]
    md = BENCHMARK_MD.read_text(encoding="utf-8")
    commit = freeze_commit(md)
    matches_freeze = labels_match_freeze(commit, raw)
    if matches_freeze is False and not args.allow_label_changes:
        print(f"data/profiles.json differs from the freeze commit {commit}. Log the change under 'Label changes' "
              "in docs/benchmark.md and rerun with --allow-label-changes.", file=sys.stderr)
        return 1

    faculty = load_faculty()
    names = {f.id: f.name for f in faculty}
    tfidf = TfidfMatcher(faculty)
    embedding = EmbeddingMatcher(faculty)
    rerank = RerankMatcher(embedding, load_courses())
    matchers = {"tfidf": tfidf, "embedding": embedding, "rerank": rerank}

    results = run(profiles, matchers)
    results["config"] = {
        "run_date": date.today().isoformat(),
        "k": K,
        "embedding_model": embedding.encoder.model_name,
        "alpha": rerank.alpha,
        "rerank_top_n": rerank.top_n,
        "excluded_courses": rerank.excluded_codes,
        "tfidf_stop_words": "sklearn built-in english",
        "bootstrap_resamples": DEFAULT_RESAMPLES,
        "bootstrap_seed": DEFAULT_SEED,
        "label_freeze_commit": commit,
        "labels_match_freeze": matches_freeze,
        "profiles_sha256": hashlib.sha256(raw).hexdigest(),
        "faculty_scraped_at": json.loads(Path("data/faculty.json").read_text())["scraped_at"],
        "courses_snapshot_date": json.loads(Path("data/courses.json").read_text())["snapshot_date"],
    }
    results = {"config": results.pop("config"), **results}

    RESULTS_JSON.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    BENCHMARK_MD.write_text(replace_results_block(md, render(results, names)), encoding="utf-8")
    for m, s in results["summary"].items():
        print(f"{LABELS[m]:<28} P@5 {fmt(s['precision_at_5'])}   hit {fmt(s['hit_rate_at_5'], pct=True)}")
    print(f"Wrote {RESULTS_JSON} and the results block in {BENCHMARK_MD}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
