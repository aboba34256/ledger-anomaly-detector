"""Start the Streamlit app and render every binder page on the sample engagement.

Importing app.py is not enough: Altair's Vega-Lite schema is what crashed
Community Cloud on Python 3.14, and that only happens when charts are built.
"""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT / "app.py"
HARNESS = ROOT / "tests" / "app_page.py"
PAGES = ["A-1", "A-2", "A-3", "X-1", "X-2", "X-3", "X-4", "B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8",
         "B-9", "B-10", "B-11", "C-1", "C-2", "C-3", "C-4", "R-1", "R-2"]


def _ok(at: AppTest) -> AppTest:
    assert not at.exception, getattr(at.exception[0], "stack_trace", at.exception)
    return at


def _page(ref: str, sample: bool = True) -> AppTest:
    at = AppTest.from_file(str(HARNESS), default_timeout=300)
    at.session_state["_test_page"] = ref
    at.session_state["_open_sample"] = sample
    at.run()
    return _ok(at)


def _button(at: AppTest, label: str):
    return next(b for b in at.button if b.label == label)


def _metrics(at: AppTest) -> dict:
    return {m.label: m for m in at.metric}


def test_home_starts_with_three_ways_in():
    at = AppTest.from_file(str(APP), default_timeout=300)
    _ok(at.run())
    labels = [b.label for b in at.button]
    assert "Open the sample" in labels and "Set up an engagement" in labels
    page = " ".join([m.value for m in at.markdown] + [str(h.proto.body) for h in at.get("html")])
    assert "AS 2401" in page
    for emoji in ("🚀", "✨", "🔍", "📊"):
        assert emoji not in page


def test_open_sample_lands_on_the_lead_schedule():
    at = AppTest.from_file(str(APP), default_timeout=300)
    _ok(at.run())
    _ok(at.button(key="home_open_sample").click().run())
    assert at.session_state["kind"] == "sample"
    assert "Flagged lines" in _metrics(at)


@pytest.mark.parametrize("ref", PAGES)
def test_every_page_renders_on_the_sample(ref):
    at = _page(ref)
    errors = [e.value for e in at.error]
    if ref == "A-3":  # the sample trial balance carries one planted break on purpose
        assert any("not shown complete" in e for e in errors)
        errors = [e for e in errors if "not shown complete" not in e]
    assert not errors, errors


def test_pages_ask_for_an_engagement_first():
    at = _page("B-1", sample=False)
    assert any(b.label == "Open the sample" for b in at.button)


def test_lead_shows_kpis_with_prior_period_deltas():
    at = _page("B-1")
    metrics = _metrics(at)
    for label in ("Population lines", "Flagged lines", "Flagged amount", "Flagged $ as % of materiality",
                  "High / Medium", "Open", "Reviewed"):
        assert label in metrics
    assert metrics["Flagged lines"].delta
    assert "Sample file" in " ".join(m.value for m in at.markdown)


def test_review_marks_move_the_open_count():
    at = _page("B-1")
    before = int(str(_metrics(at)["Open"].value).replace(",", ""))
    scored_lines = at.session_state["raw"]["line_id"]
    from views.state import run_tests  # noqa: PLC0415 - cached, so this is the same run the page used
    from dataclasses import asdict

    from ledgerguard import Config
    flagged = run_tests(at.session_state["raw"], asdict(Config()))[2]["line_id"].head(3)
    assert set(flagged) <= set(scored_lines)
    at.session_state["reviews"] = {line: {"status": "cleared", "tickmark": "✓", "reviewer": "A. Reviewer",
                                          "note": "Agreed to support"} for line in flagged}
    _ok(at.run())
    after = int(str(_metrics(at)["Open"].value).replace(",", ""))
    assert after == before - 3


def test_sampling_selects_and_logs_the_seed():
    at = _page("C-1")
    _ok(_button(at, "Select the sample").click().run())
    pick = at.session_state["sample_pick"]
    assert pick and pick["lines"] and pick["seed"] == 2401
    assert (at.session_state["trail"].frame()["action"] == "sample").any()


def test_sign_off_keeps_reviewer_and_preparer_apart():
    at = _page("C-4")
    at.session_state["user"] = "Preparer One"
    _ok(at.run())
    _ok(_button(at, "Sign as preparer").click().run())
    assert at.session_state["signoffs"]["prepared_by"] == "Preparer One"
    at.session_state["role"] = "Reviewer"
    _ok(at.run())
    _ok(_button(at, "Sign as reviewer").click().run())
    assert "reviewed_by" not in at.session_state["signoffs"]
    assert any("cannot be the preparer" in e.value for e in at.error)


def test_binder_builds_from_the_conclusion_page():
    at = _page("C-4")
    _ok(_button(at, "Build the binder").click().run())
    labels = [b.label for b in at.get("download_button")]
    assert "Excel binder" in labels and "PDF binder" in labels


def test_find_shows_matching_lines():
    at = _page("X-1")
    _ok(at.text_input(key="find_box").input("suspense").run())
    assert int(_metrics(at)["Lines"].value.replace(",", "")) > 0


def test_a_logged_misstatement_reaches_the_summary():
    at = _page("C-2")
    at.number_input[0].set_value(0.0)
    _ok(next(b for b in at.button if b.label == "Add to the log").click().run())
    assert len(at.session_state["misstatements"]) == 1
    page = " ".join([m.value for m in at.markdown] + [str(h.proto.body) for h in at.get("html")])
    assert _metrics(at)["Total misstatement"].value != "$0" or "clearly trivial threshold" in page

