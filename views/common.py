"""Pieces every workpaper page shares: the header block, the start prompt,
the workflow stepper and the sidebar binder controls."""
from __future__ import annotations

from pathlib import Path

import streamlit as st

from ledgerguard import ui

from . import state
from .state import S

CSS = Path(__file__).resolve().parent.parent / "assets" / "style.css"

PAGES = {
    "A-1": ("Engagement setup", "Client, period, materiality and the thresholds every test uses."),
    "A-2": ("Import and data quality", "Map the export, then check the file is fit to test."),
    "A-3": ("Completeness", "Opening balance plus GL activity should agree to the trial balance."),
    "B-1": ("JE testing lead", "Where the risk sits, what changed since last year, and what is still open."),
    "B-2": ("Review queue", "Every flagged line, with a tickmark, a status and a note."),
    "B-3": ("Investigate", "One entry at a time: every line, every reason, the next step."),
    "B-4": ("Duplicates", "Exact and near duplicates, set side by side."),
    "B-5": ("People and patterns", "Who posts what, when, and who approves it."),
    "B-6": ("Digit tests", "First, second, first-two and last-two digit tests."),
    "B-7": ("Analytical procedures", "Account trends against an expectation (AS 2305)."),
    "B-8": ("Revenue and fraud risk", "Revenue-specific checks and the AS 2401 checklist."),
    "C-1": ("Sampling", "Size the sample, choose a method, record the seed."),
    "C-2": ("Conclusion and sign-off", "Procedure and conclusion for each area, sign-off, and the binder."),
    "R-1": ("Test library", "Every test, what it asks, its weight and its source."),
    "R-2": ("Accuracy", "How the tests score on planted ledgers, and what that does not prove."),
}


def css() -> None:
    st.markdown(f"<style>{CSS.read_text()}</style>", unsafe_allow_html=True)


def head(ref: str) -> None:
    s = S()
    title, purpose = PAGES[ref]
    eng = s.eng
    client = eng.client if eng is not None else "No engagement open"
    period = eng.period_label if eng is not None else "Period not set"
    if s.kind == "sample":
        st.markdown(ui.demo_banner(s.difficulty), unsafe_allow_html=True)
    prepared = (s.signoffs.get("prepared_by", ""), s.signoffs.get("prepared_at", "")[:10])
    reviewed = (s.signoffs.get("reviewed_by", ""), s.signoffs.get("reviewed_at", "")[:10])
    st.markdown(ui.wp_head(ref, title, purpose, client, period, prepared, reviewed), unsafe_allow_html=True)


def need_engagement() -> state.Ctx | None:
    """The context, or a short prompt with the ways to start."""
    ctx = state.context()
    if ctx is not None:
        return ctx
    s = S()
    if s.eng is not None and s.raw is None:
        st.info("The engagement is set up. Load the general ledger on A-2 to run the tests.")
        st.page_link(st.session_state["_pages"]["A-2"], label="Go to A-2 Import and data quality")
        return None
    st.info("No engagement is open yet. Open the sample, or start a new one.")
    c1, c2 = st.columns(2)
    if c1.button("Open sample engagement", type="primary", key="need_sample"):
        state.open_sample("standard")
        st.rerun()
    c2.page_link(st.session_state["_pages"]["home"], label="Start from the home page")
    return None


def steps(ctx: state.Ctx | None) -> list[tuple[str, str]]:
    s = S()
    done = [
        s.eng is not None,
        s.raw is not None,
        s.tb_raw is not None or s.get("completeness_skipped", False),
        ctx is not None,
        False,
        bool(s.signoffs.get("prepared_by") and s.signoffs.get("reviewed_by")),
    ]
    if ctx is not None and len(ctx.scored):
        high = ctx.scored.loc[ctx.scored["risk_tier"] == "High"]
        done[4] = len(high) > 0 and bool((high["status"] != "open").all())
    names = ["Setup", "Import and map", "Completeness check", "Run tests", "Review", "Conclude and export"]
    out, current_set = [], False
    for name, ok in zip(names, done):
        if ok:
            out.append((name, "done"))
        elif not current_set:
            out.append((name, "current"))
            current_set = True
        else:
            out.append((name, "pending"))
    return out


def sidebar() -> None:
    s = S()
    with st.sidebar:
        st.markdown("### Binder")
        auth = False
        try:
            auth = "auth" in st.secrets
        except Exception:  # no secrets file at all
            auth = False
        if auth:
            if not getattr(st.user, "is_logged_in", False):
                st.button("Log in", on_click=st.login)
            else:
                s.user = st.user.get("name") or st.user.get("email") or s.user
                st.caption(f"Signed in as {s.user}")
                st.button("Log out", on_click=st.logout)
        if not auth or not s.user:
            s.user = st.text_input("Your name or initials", value=s.user,
                                   help="Goes on review marks, sign-offs and the audit trail.")
        s.role = st.radio("Role", ["Preparer", "Reviewer", "Read-only"], index=["Preparer", "Reviewer", "Read-only"].index(s.role),
                          horizontal=True, help="Read-only locks the review grid. A reviewer cannot sign as preparer.")
        if s.eng is not None:
            st.divider()
            st.caption(f"{s.eng.client}\n\n{s.eng.period_label}")
            st.download_button("Save review file", state.review_file(), file_name="ledgerguard_engagement.json",
                               mime="application/json", width="stretch",
                               help="Engagement, marks, conclusions, sign-offs and the trail. Load it from the home page.")
            if st.button("Close engagement", width="stretch"):
                state.reset_engagement()
                st.rerun()
        st.divider()
        st.caption("A flag is a reason to look, not a finding. Nothing you upload leaves this session unless "
                   "you turn on the optional Claude drafts.")


def read_only() -> bool:
    return S().role == "Read-only"
