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
             "Review": "B-2", "Conclude and export": "C-2"}


def render() -> None:
    s = S()
    pages = s["_pages"]
    raw, _truth = state.sample_raw(2_000, 11, "standard")
    ledger, _flags, scored, _ = state.run_tests(raw, asdict(Config()))
    st.markdown(
        '<div class="hero"><div>'
        '<div class="kicker">Journal entry testing workpapers</div>'
        '<h1>Find the entries worth a second look<span class="tick"> &#10003;</span></h1>'
        '<p class="lede">LedgerGuard reads a general-ledger export, runs '
        f'{len(RULE_LABELS)} tests an auditor would run by hand, and ranks every line by how many '
        'independent reasons point at it. Each flag says why, in plain words, and lands in a review queue '
        'with tickmarks, notes and sign-off.</p>'
        '<div class="std">Ranks journal entries for testing under AS 2401 / AU-C 240.</div>'
        f'</div><div>{ui.sheet_mini(ledger, scored)}</div></div>',
        unsafe_allow_html=True,
    )

    if s.eng is not None:
        ctx = state.context()
        steps = common.steps(ctx)
        st.markdown(ui.section(f"Open: {s.eng.client}", s.eng.period_label), unsafe_allow_html=True)
        st.markdown(ui.stepper(steps), unsafe_allow_html=True)
        current = next((name for name, st_ in steps if st_ == "current"), "Conclude and export")
        st.page_link(pages[STEP_PAGE[current]], label=f"Carry on: {current}")
        st.markdown(ui.section("Or start something else"), unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.markdown(ui.door("01", "Open sample engagement",
                            "Hartwell Components, a fictional manufacturer, FY2025. 10,000 lines with planted "
                            "problems and an answer key."), unsafe_allow_html=True)
        level = st.segmented_control("Difficulty", ["easy", "standard", "hard"], default="standard",
                                     key="home_difficulty", help="Hard adds re-keyed duplicates under variant vendor "
                                     "names and a clean preparer who closes every month on a Saturday.")
        if st.button("Open the sample", type="primary", width="stretch", key="home_open_sample"):
            state.open_sample(level or "standard")
            st.switch_page(pages["B-1"])
    with c2:
        st.markdown(ui.door("02", "Start new engagement",
                            "Set the client, period and materiality, then upload a GL export from QuickBooks, "
                            "NetSuite, SAP or any CSV or Excel file."), unsafe_allow_html=True)
        if st.button("Set up an engagement", width="stretch", key="home_new"):
            state.reset_engagement()
            st.session_state["new_engagement"] = True
            st.switch_page(pages["A-1"])
    with c3:
        st.markdown(ui.door("03", "Resume from review file",
                            "Load the engagement file you saved. Marks, notes, conclusions, sign-offs and the "
                            "audit trail come back."), unsafe_allow_html=True)
        file = st.file_uploader("Engagement file (.json)", type=["json"], key="home_resume",
                                label_visibility="collapsed")
        if file is not None and st.button("Resume", width="stretch", key="home_resume_go"):
            try:
                kind = state.load_review_file(file.getvalue().decode("utf-8"))
            except (ValueError, KeyError) as exc:
                st.error(f"That file could not be read: {exc}")
            else:
                st.switch_page(pages["B-1"] if kind == "sample" else pages["A-2"])

    st.markdown(ui.section("How a file moves through the binder"), unsafe_allow_html=True)
    st.markdown(ui.table(
        pd.DataFrame([
            ("A", "Planning", "Engagement setup and materiality, import and data quality, TB-to-GL completeness."),
            ("B", "Testing", "Lead summary, review queue, duplicates, people and approvals, digits, analytics, "
                             "revenue and fraud risk."),
            ("C", "Completion", "Sample sizing and selection, conclusions, sign-off, Excel and PDF workpapers."),
            ("R", "Reference", "What every test does, and how accurate it is on planted ledgers."),
        ], columns=["Section", "Stage", "What is in it"])), unsafe_allow_html=True)
