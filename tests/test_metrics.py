import numpy as np
import pytest

from src.eval.metrics import bootstrap_ci, hit_at_k, paired_bootstrap_diff, precision_at_k


def test_precision_at_k():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert precision_at_k(ranked, {"a", "c", "f"}) == pytest.approx(2 / 5)  # f is rank 6, outside top 5
    assert precision_at_k(ranked, set()) == 0.0
    assert precision_at_k(ranked, {"a", "b", "c", "d", "e"}) == 1.0


def test_precision_divides_by_k_even_with_short_lists():
    assert precision_at_k(["a", "b"], {"a", "b"}, k=5) == pytest.approx(0.4)


def test_precision_ignores_duplicate_labels():
    assert precision_at_k(["a", "b"], ["a", "a"], k=5) == pytest.approx(0.2)


def test_hit_at_k():
    ranked = ["a", "b", "c", "d", "e", "f"]
    assert hit_at_k(ranked, {"e"}) == 1.0
    assert hit_at_k(ranked, {"f"}) == 0.0
    assert hit_at_k(ranked, {"f"}, k=6) == 1.0


def test_invalid_k():
    with pytest.raises(ValueError):
        precision_at_k(["a"], {"a"}, k=0)
    with pytest.raises(ValueError):
        hit_at_k(["a"], {"a"}, k=0)


def test_bootstrap_ci_contains_mean_and_is_deterministic():
    values = [0.2, 0.4, 0.4, 0.6, 0.0, 0.8, 0.2, 0.4]
    a = bootstrap_ci(values, seed=1)
    b = bootstrap_ci(values, seed=1)
    assert a == b
    assert a.mean == pytest.approx(np.mean(values))
    assert a.low <= a.mean <= a.high
    assert 0.0 <= a.low and a.high <= 0.8


def test_bootstrap_ci_of_constant_is_a_point():
    e = bootstrap_ci([0.4] * 15)
    assert e.mean == e.low == e.high == pytest.approx(0.4)


def test_bootstrap_ci_narrows_with_more_data():
    rng = np.random.default_rng(0)
    small = bootstrap_ci(rng.integers(0, 2, 15).astype(float))
    large = bootstrap_ci(rng.integers(0, 2, 1500).astype(float))
    assert (large.high - large.low) < (small.high - small.low)


def test_bootstrap_rejects_empty():
    with pytest.raises(ValueError):
        bootstrap_ci([])


def test_paired_diff():
    a = [0.6, 0.4, 0.8, 0.2]
    b = [0.4, 0.4, 0.4, 0.2]
    d = paired_bootstrap_diff(a, b)
    assert d.mean == pytest.approx(0.15)
    assert d.low >= 0.0  # a is never worse than b on any profile
    with pytest.raises(ValueError):
        paired_bootstrap_diff([1.0], [1.0, 0.0])


def test_estimate_as_dict():
    assert bootstrap_ci([1.0, 1.0]).as_dict() == {"mean": 1.0, "ci_low": 1.0, "ci_high": 1.0}


# --- run_eval helpers (no model needed) ------------------------------------------------

from src.eval.run_eval import freeze_commit, replace_results_block, run  # noqa: E402
from src.matchers.base import Match  # noqa: E402


class FixedMatcher:
    def __init__(self, ranking):
        self.ranking = ranking

    def match(self, profile, k=5):
        return [Match(fid, 1.0 - i / 10, "x") for i, fid in enumerate(self.ranking[:k])]


def test_freeze_commit_parsed():
    md = "## Label freeze\n\n- Commit: `80e822076c2861b4e22c92f059b2302bb0d58261` (2026-12-19).\n"
    assert freeze_commit(md) == "80e822076c2861b4e22c92f059b2302bb0d58261"
    assert freeze_commit("- Commit: _(not frozen yet)_") is None


def test_replace_results_block_keeps_rubric():
    md = "# Rubric\nkeep me\n<!-- results:start (generated) -->\nold\n<!-- results:end -->\ntail\n"
    new = replace_results_block(md, "NEW TABLE\n")
    assert new == "# Rubric\nkeep me\n<!-- results:start (generated) -->\nNEW TABLE\n<!-- results:end -->\ntail\n"
    with pytest.raises(ValueError):
        replace_results_block("no markers", "x")


def test_run_computes_metrics_per_profile():
    profiles = [
        {"id": "p01", "interests": "a", "courses": [], "relevant_faculty_ids": ["a", "b", "c"], "notes": "niche: x"},
        {"id": "p02", "interests": "b", "courses": [], "relevant_faculty_ids": ["z", "y", "x"], "notes": ""},
    ]
    good = FixedMatcher(["a", "b", "q", "r", "s", "c"])
    bad = FixedMatcher(["q", "r", "s", "t", "u"])
    res = run(profiles, {"tfidf": bad, "embedding": good})
    p1 = res["per_profile"][0]
    assert p1["kind"] == "niche" and p1["max_precision"] == pytest.approx(0.6)
    assert p1["matchers"]["embedding"]["precision_at_5"] == pytest.approx(0.4)  # c is rank 6
    assert p1["matchers"]["embedding"]["hit_at_5"] == 1.0
    assert res["summary"]["embedding"]["precision_at_5"]["mean"] == pytest.approx(0.2)
    assert res["summary"]["tfidf"]["hit_rate_at_5"]["mean"] == 0.0
    assert res["paired_differences"]["embedding_minus_tfidf"]["precision_at_5"]["mean"] == pytest.approx(0.2)
