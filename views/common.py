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
    "A-1": ("Engagement setup", "Who the client is, which year, and how big a mistake has to be before it matters."),
    "A-2": ("Import and data quality", "Tell us which column is which, then we check the file is clean enough to test."),
    "A-3": ("Completeness", "Opening balance plus the year's activity should land on the trial balance. Does it?"),
    "B-1": ("JE testing lead", "The one-page story: where the risk is, what moved since last year, what is still open."),
    "B-2": ("Review queue", "Every flagged line. Tick it, mark it, leave a note, move on."),
    "B-3": ("Investigate", "Pick one entry and see all of its lines, every reason it came up, and what to ask for."),
    "B-4": ("Duplicates", "Same bill keyed twice, or close enough that it might be. Side by side."),
    "B-5": ("People and patterns", "Who posts, who approves, and when they do it. Weekends and 2 a.m. stand out here."),
    "B-6": ("Digit tests", "Real amounts follow Benford's odds. Made-up ones usually don't."),
    "B-7": ("Analytical procedures", "Each account against what you'd expect it to be, month by month (AS 2305)."),
    "B-8": ("Revenue and fraud risk", "The revenue checks and the AS 2401 list, in one place."),
    "B-9": ("Money flows", "Which accounts feed which, money that passes through suspense, and postings on the wrong side."),
    "B-10": ("Year end", "Cut-off, late entries that lifted profit, and recurring charges that skipped a month."),
    "B-11": ("Payables and receivables aging", "What was still open at year end, and how old it is."),
    "X-1": ("Find", "Type an entry, a vendor, an account, a word or an amount. Click a result to open it."),
    "X-2": ("Account detail", "One account, line by line, with a running total and its busiest parties."),
    "X-3": ("Vendor or customer", "Everything one party billed or paid, the accounts it touched, and names that look like it."),
    "X-4": ("Summarize", "Total the ledger by any column or two, and see which descriptions don't fit."),
    "C-1": ("Sampling", "How many to pull, how to pull them, and the seed so someone can pull the same ones."),
    "C-2": ("Misstatements", "Every error you found, what the sample says about the rest, and how close it all gets to materiality."),
    "C-3": ("Requests and review notes", "What to ask the client for, and the points a reviewer wants cleared."),
    "C-4": ("Conclusion and sign-off", "Write the conclusion, sign it, and print the binder."),
    "R-1": ("Test library", "Every test: what it looks for, how much it counts, and where the idea comes from."),
    "R-2": ("Accuracy", "How often the tests catch what we planted, and what that does and doesn't tell you."),
}


FIELD = CSS.parent / "field.js"


def css() -> None:
    st.markdown(f"<style>{CSS.read_text()}</style>", unsafe_allow_html=True)


def motion() -> None:
    """The dot field, the counters and the card glow (assets/field.js). Runs once per browser tab."""
    script = FIELD.read_text()
    try:
        st.html(f'<div class="lg-boot"></div><script>{script}</script>', unsafe_allow_javascript=True)
    except TypeError:  # Streamlit before unsafe_allow_javascript: same script from a zero-height frame
        import streamlit.components.v1 as components
        components.html(f"<script>window.__lgUseParent = true;\n{script}</script>", height=0)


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
    if eng is not None:
        _note_box(ref)


def _note_box(ref: str) -> None:
    """Every page can carry a review note. Open ones show up on C-3 and in the sidebar."""
    s = S()
    mine = [n for n in s.review_notes if n["page"] == ref and n["status"] == "open"]
    label = f"Review notes ({len(mine)} open)" if mine else "Review note"
    with st.popover(label, icon=":material/rate_review:"):
        for n in mine:
            st.markdown(f"**{ui.esc(n['by'])}** · {ui.esc(n['at'][:16])}  \n{ui.esc(n['note'])}")
        with st.form(f"note_{ref}", clear_on_submit=True, border=False):
            text = st.text_area("Note", placeholder="What needs another look, and why", height=80,
                                label_visibility="collapsed")
            if st.form_submit_button("Leave note", disabled=read_only()) and text.strip():
                state.add_review_note(ref, text)
                st.rerun()


def go(ref: str, **values) -> None:
    """Set a few session values, then open a page."""
    s = S()
    for key, value in values.items():
        s[key] = value
    st.switch_page(s["_pages"][ref])


def need_engagement() -> state.Ctx | None:
    """The context, or a short prompt with the ways to start."""
    ctx = state.context()
    if ctx is not None:
        return ctx
    s = S()
    if s.eng is not None and s.raw is None:
        st.info("The engagement is set up. Next, load the general ledger on A-2 and the tests run on their own.")
        st.page_link(st.session_state["_pages"]["A-2"], label="Load the ledger on A-2")
        return None
    st.info("Nothing is open yet. The sample takes one click, or you can start your own.")
    c1, c2 = st.columns(2)
    if c1.button("Open the sample", type="primary", key="need_sample"):
        state.open_sample("standard")
        st.rerun()
    c2.page_link(st.session_state["_pages"]["home"], label="Back to the start")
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


def _find_submitted() -> None:
    s = S()
    s.find_query = s.get("side_find", "")
    s["_go_find"] = bool(s.find_query.strip())


def next_step() -> tuple[str, str, str] | None:
    """(ref, what to do, why) for the one thing that moves the engagement on."""
    s = S()
    if s.eng is None:
        return None
    if s.raw is None:
        return "A-2", "Load the general ledger", "The tests run as soon as it's in."
    if s.tb_raw is None and not s.get("completeness_skipped"):
        return "A-3", "Tie the ledger to the trial balance", "So you know the file is the whole population."
    ctx = state.context()
    if ctx is None:
        return "A-2", "Check the import", "The tests couldn't run on this file."
    sc = ctx.scored
    open_high = int(((sc["risk_tier"] == "High") & (sc["status"] == "open")).sum()) if len(sc) else 0
    if open_high:
        return "B-2", "Work through the High lines", f"{open_high:,} still open."
    if not s.sample_pick:
        return "C-1", "Pick the sample", "Key items in full, the rest by MUS."
    open_notes = sum(1 for n in s.review_notes if n["status"] == "open")
    if open_notes:
        return "C-3", "Clear the review notes", f"{open_notes} open."
    if not (s.signoffs.get("prepared_by") and s.signoffs.get("reviewed_by")):
        return "C-4", "Conclude and sign", "Everything else is done."
    return "C-4", "Print the binder", "Signed by both. Nothing left open."


def sidebar() -> None:
    s = S()
    with st.sidebar:
        if s.eng is not None and s.raw is not None:
            st.text_input("Find", key="side_find", on_change=_find_submitted, placeholder="Entry, vendor, account, 4999",
                          help="Search the whole ledger. Press Enter.", label_visibility="collapsed",
                          icon=":material/search:")
            if s.pop("_go_find", False):
                st.switch_page(s["_pages"]["X-1"])
        step = next_step()
        if step is not None:
            ref, what, why = step
            st.markdown(f'<div class="nextstep"><span class="k">Next</span><b>{ui.esc(what)}</b>'
                        f'<span class="w">{ui.esc(why)}</span></div>', unsafe_allow_html=True)
            st.page_link(s["_pages"][ref], label=f"Go to {ref}  {PAGES[ref][0]}", icon=":material/arrow_forward:")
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
                                   help="This goes on your review marks, sign-offs and the audit trail.")
        s.role = st.radio("Role", ["Preparer", "Reviewer", "Read-only"], index=["Preparer", "Reviewer", "Read-only"].index(s.role),
                          horizontal=True, help="Read-only locks the review grid. Whoever prepares can't also sign as reviewer.")
        if s.eng is not None:
            st.divider()
            st.caption(f"{s.eng.client}\n\n{s.eng.period_label}")
            open_notes = sum(1 for n in s.review_notes if n["status"] == "open")
            if open_notes or s.misstatements:
                st.caption(f"{open_notes} open review note{'s' if open_notes != 1 else ''} · "
                           f"{len(s.misstatements)} misstatement{'s' if len(s.misstatements) != 1 else ''} logged")
            st.download_button("Save review file", state.review_file(), file_name="ledgerguard_engagement.json",
                               mime="application/json", width="stretch",
                               help="Everything you did: marks, notes, conclusions, sign-offs and the trail. Load it from the home page next time.")
            if st.button("Close engagement", width="stretch"):
                state.reset_engagement()
                st.rerun()
        st.divider()
        st.caption("A flag means look closer. It doesn't mean something is wrong. Your file stays in this session "
                   "unless you switch on the optional Claude drafts.")


def read_only() -> bool:
    return S().role == "Read-only"
