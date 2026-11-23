from src.scraper.undergrad import (
    analyze_page,
    candidate_links,
    decide,
    in_scope,
    site_scope,
)

GROUP = "https://example.org/people/"


def classify(html: str, via_group_link: bool = True):
    page = analyze_page(html, GROUP, via_group_link=via_group_link)
    return decide([page], None)


def test_undergrad_section_is_yes():
    html = """
    <h2>PhD Students</h2><ul><li>Ana Lee</li></ul>
    <h2>Undergraduate Students</h2><ul><li>Ben Cho</li><li>Dana Wu</li></ul>
    """
    value, evidence, group = classify(html)
    assert value == "yes"
    assert evidence[0]["quote"] == "Undergraduate Students\nBen Cho\nDana Wu"
    assert evidence[0]["url"] == GROUP
    assert group == GROUP


def test_undergrads_only_under_alumni_are_ignored():
    html = """
    <h2>Current Members</h2><ul><li>Ana Lee (PhD)</li></ul>
    <h2>Alumni</h2><h3>Undergraduates</h3><ul><li>Old Student</li></ul>
    """
    value, evidence, _ = classify(html)
    assert value == "no_undergrads_listed"
    assert evidence == []


def test_former_undergrad_label_ignored():
    html = "<h2>Former Members</h2><ul><li>Sam Park (Undergrad, 2021)</li></ul>"
    assert classify(html)[0] == "no_undergrads_listed"


def test_inline_undergrad_label_is_yes():
    html = "<h2>Members</h2><ul><li>Ana Lee, PhD student</li><li>Ben Cho, BSE student</li></ul>"
    value, evidence, _ = classify(html)
    assert value == "yes"
    assert "Ben Cho, BSE student" in evidence[0]["quote"]


def test_phd_bio_undergrad_degree_is_not_yes():
    html = """<h2>PhD Students</h2>
    <p>Ana Lee received her undergraduate degree from MIT.</p>
    <p>Ben Cho was an undergraduate at Penn.</p>"""
    assert classify(html)[0] == "no_undergrads_listed"


def test_teaching_mentions_are_not_yes():
    html = "<h2>Group</h2><p>I teach the undergraduate course CIS 3200.</p>"
    assert classify(html)[0] == "no_undergrads_listed"


def test_explicit_invitation_is_yes():
    html = "<p>Penn undergraduates interested in research are welcome to email me.</p>"
    value, evidence, _ = classify(html, via_group_link=False)
    assert value == "yes"
    assert evidence[0]["quote"] == "Penn undergraduates interested in research are welcome to email me."


def test_explicit_refusal_is_no():
    html = "<h2>Prospective Students</h2><p>I am not currently taking undergraduate students.</p>"
    value, evidence, _ = classify(html)
    assert value == "no"
    assert "not currently taking undergraduate students" in evidence[0]["quote"]


def test_no_group_page_is_unknown():
    html = "<h2>Publications</h2><p>A paper about verification.</p>"
    assert classify(html, via_group_link=False)[0] == "unknown"


def test_load_failure_is_unknown():
    assert decide([], "ConnectionError")[0] == "unknown"


def test_site_scope_for_user_pages():
    scope = site_scope("https://www.cis.upenn.edu/~alur/")
    assert in_scope("https://www.cis.upenn.edu/~alur/students.html", scope)
    assert not in_scope("https://www.cis.upenn.edu/people/", scope)


def test_candidate_links_rank_and_scope():
    html = """
    <a href="/~alur/pubs.html">Publications</a>
    <a href="/~alur/people.html">People</a>
    <a href="/~alur/join.html">Prospective students</a>
    <a href="https://www.cis.upenn.edu/people/">Department people</a>
    <a href="https://alur-lab.org/">Our lab</a>
    <a href="https://github.com/x">Group code</a>
    """
    base = "https://www.cis.upenn.edu/~alur/"
    links = [u for _, u in candidate_links(html, base, site_scope(base))]
    assert links[0] == "https://www.cis.upenn.edu/~alur/join.html"
    assert "https://www.cis.upenn.edu/~alur/people.html" in links
    assert "https://alur-lab.org/" in links
    assert "https://www.cis.upenn.edu/people/" not in links
    assert "https://github.com/x" not in links
    assert all("pubs" not in u for u in links)


# --- verify script -------------------------------------------------------------

import json

import pytest

from src.scraper import verify_undergrad


def _write(tmp_path, data):
    path = tmp_path / "status.json"
    path.write_text(json.dumps(data))
    return path


def test_mark_verifies_and_changes_value(tmp_path):
    path = _write(tmp_path, {"a": {"accepts_undergrads": "yes", "evidence": [], "verified": False}})
    verify_undergrad.main(["--file", str(path), "mark", "a", "--value", "no_undergrads_listed"])
    entry = json.loads(path.read_text())["a"]
    assert entry == {"accepts_undergrads": "no_undergrads_listed", "evidence": [], "verified": True}


def test_mark_no_requires_evidence(tmp_path):
    path = _write(tmp_path, {"a": {"accepts_undergrads": "unknown", "evidence": [], "verified": False}})
    with pytest.raises(SystemExit):
        verify_undergrad.main(["--file", str(path), "mark", "a", "--value", "no"])
    assert json.loads(path.read_text())["a"]["verified"] is False


# --- false positives seen on real sites --------------------------------------------


def test_own_undergrad_thesis_and_award_are_not_yes():
    html = """<h2>Theses</h2><p>Undergraduate thesis from Harvard University, 2020.</p>
    <h2>Selected awards</h2><p>CRA Outstanding Undergraduate Researcher Award (2020)</p>"""
    assert classify(html, via_group_link=False)[0] == "unknown"


def test_course_heading_is_not_yes():
    html = "<h2>Students</h2><p>Ana Lee</p><h3>Penn undergraduate course</h3><p>Networked Life (NETS 112)</p>"
    assert classify(html)[0] == "no_undergrads_listed"


def test_past_research_list_is_not_yes():
    html = """<h2>Students &amp; Postdocs</h2>
    <p>Refer to full list of students that did research with me, including undergraduate students.</p>"""
    assert classify(html)[0] == "no_undergrads_listed"


def test_menu_links_are_not_sections():
    html = """<ul><li><a href="/u.html">Undergrad Researchers</a></li><li><a href="/p.html">Publications</a></li></ul>
    <h2>PhD Students</h2><p>Ana Lee</p>"""
    assert classify(html)[0] == "no_undergrads_listed"


def test_alumni_page_is_ignored():
    html = "<h2>Undergrad Researchers</h2><ul><li>Old Student</li></ul>"
    page = analyze_page(html, "https://example.org/alumni.html", via_group_link=True)
    assert page.yes_evidence == []


def test_duplicate_evidence_is_collapsed():
    html = "<h2>Undergraduates</h2><ul><li>Ben Cho, REU'26</li></ul>"
    _, evidence, _ = classify(html)
    assert len(evidence) == 1


def test_dedupe_drops_quotes_whose_lines_are_all_in_a_longer_quote():
    from src.scraper.undergrad import dedupe

    long = {"quote": "Undergrads\nA, REU\nB, REU\nC, REU", "url": "u"}
    part = {"quote": "Undergrads\nB, REU", "url": "u"}
    other_page = {"quote": "Undergrads\nB, REU", "url": "v"}
    assert dedupe([long, part, other_page]) == [long, other_page]
