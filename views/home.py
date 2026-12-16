"""The front door: open the sample, start an engagement, or pick up a saved one."""
from __future__ import annotations

from dataclasses import asdict

import pandas as pd
import streamlit as st

from ledgerguard import Config, ui
from ledgerguard.detectors import RULE_LABELS

from . import common, state
from .state import S

STEP_PAGE = {"Setup": "A-1", "Import and map": "A-2", "Completeness check": "A-3", "Run tests": "B-1",
             "Review": "B-2", "Conclude and export": "C-4"}


def render() -> None:
    s = S()
    pages = s["_pages"]
    raw, _truth = state.sample_raw(2_000, 11, "standard")
    ledger, _flags, scored, _ = state.run_tests(raw, asdict(Config()))
    st.html(
        '<div class="hero"><div>'
        '<div class="kicker">LedgerGuard &middot; journal entry testing</div>'
        '<h1>Most entries are fine. <em>Find the ones that aren\'t.</em></h1>'
        '<p class="lede">Give it a general ledger export. It runs the checks you would run by hand if you had a week, '
        'scores every line by how many of them it trips, and says why in a sentence. Then you work the list: '
        'tick, note, sample, sign off.</p>'
        '<div class="std">Follows the journal entry testing in AS 2401 and AU-C 240.</div>'
        '<div class="stats">'
        f'<div><b class="lg-count">{len(RULE_LABELS)}</b><span>tests on every line</span></div>'
        f'<div><b class="lg-count">{len(ledger):,}</b><span>lines in this preview</span></div>'
        f'<div><b class="lg-count">{len(scored):,}</b><span>worth a second look</span></div>'
        '</div>'
        f'</div><div>{ui.sheet_mini(ledger, scored)}</div></div>'
    )

    if s.eng is not None:
        ctx = state.context()
        steps = common.steps(ctx)
        st.markdown(ui.section(f"Where you left off: {s.eng.client}", s.eng.period_label), unsafe_allow_html=True)
        st.markdown(ui.stepper(steps), unsafe_allow_html=True)
        current = next((name for name, st_ in steps if st_ == "current"), "Conclude and export")
        st.page_link(pages[STEP_PAGE[current]], label=f"Pick up at {current.lower()}")
        st.markdown(ui.section("Or start over"), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(ui.door("01", "Try the sample",
                            "Hartwell Components, a made-up parts maker, FY2025. Ten thousand lines, and we hid "
                            "some trouble in them. See how much you find."), unsafe_allow_html=True)
        level = st.segmented_control("Difficulty", ["easy", "standard", "hard"], default="standard",
                                     key="home_difficulty", help="Hard hides duplicates under slightly different vendor names, "
                                     "and has one tidy preparer who closes every month on a Saturday.")
        if st.button("Open the sample", type="primary", width="stretch", key="home_open_sample"):
            state.open_sample(level or "standard")
            st.switch_page(pages["B-1"])
    with c2:
        st.markdown(ui.door("02", "Bring your own ledger",
                            "Set the client, year and materiality, then drop in an export from QuickBooks, "
                            "NetSuite, SAP, or any CSV or Excel file."), unsafe_allow_html=True)
        if st.button("Set up an engagement", width="stretch", key="home_new"):
            state.reset_engagement()
            st.session_state["new_engagement"] = True
            st.switch_page(pages["A-1"])
    with c3:
        st.markdown(ui.door("03", "Pick up where you stopped",
                            "Load the review file you saved last time. Your marks, notes, sign-offs and trail "
                            "come back with it."), unsafe_allow_html=True)
        file = st.file_uploader("Engagement file (.json)", type=["json"], key="home_resume",
                                label_visibility="collapsed")
        if file is not None and st.button("Resume", width="stretch", key="home_resume_go"):
            try:
                kind = state.load_review_file(file.getvalue().decode("utf-8"))
            except (ValueError, KeyError) as exc:
                st.error(f"That file didn't open: {exc}")
            else:
                st.switch_page(pages["B-1"] if kind == "sample" else pages["A-2"])

    st.markdown(ui.section("How the binder is laid out", "plan, explore, test, finish"), unsafe_allow_html=True)
    st.markdown(ui.table(
        pd.DataFrame([
            ("A", "Planning", "Set up the job, load the file, make sure it ties to the trial balance."),
            ("X", "Explore", "Find any entry, vendor or amount, open an account line by line, total the file any way."),
            ("B", "Testing", "The summary, the review queue, and a page for each kind of problem: duplicates, "
                             "people, digits, trends, revenue, money flows, year end and aging."),
            ("C", "Completion", "Pull the sample, log what you find, send the request list, clear review notes, "
                                "sign, and export the binder to Excel or PDF."),
            ("R", "Reference", "What each test does, and how often it catches what we planted."),
        ], columns=["Tab", "Stage", "What happens there"])), unsafe_allow_html=True)
