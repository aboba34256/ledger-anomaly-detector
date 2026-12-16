"""Section C, continued: the misstatement log, the request list and review notes."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from ledgerguard import misstatements as ms
from ledgerguard import ui
from ledgerguard.requests import request_list
from ledgerguard.trail import now

from . import common, state
from .explore import MONEY
from .state import S


# ---------------------------------------------------------------- C-2 -------
def misstatements_page() -> None:
    common.head("C-2")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    m = ctx.eng.materiality
    items = ms.frame(s.misstatements)
    picked = s.sample_pick or {}
    sample_lines = set(picked.get("lines") or [])
    key_lines = set(picked.get("key_lines") or [])

    st.markdown(ui.section("Log a misstatement", "book value less what it should be"), unsafe_allow_html=True)
    choices = list(dict.fromkeys([*picked.get("lines", []), *ctx.scored.sort_values("risk_score", ascending=False)
                                  ["line_id"].head(300)]))
    if not choices:
        st.caption("Select a sample on C-1 or flag some lines first.")
        return
    by_line = ctx.ledger.set_index("line_id")
    with st.form("miss_form", clear_on_submit=True):
        c1, c2, c3 = st.columns([1.6, 1, 1])
        line = c1.selectbox("Line", choices, format_func=lambda x: (
            f"{x} · {by_line.at[x, 'entry_id']} · {str(by_line.at[x, 'account'])[:24]} · "
            f"{by_line.at[x, 'abs_amount']:,.2f}" + (" · sample" if x in sample_lines else "")))
        audited = c2.number_input("What it should be ($)", min_value=0.0, step=100.0, format="%.2f",
                                  help="The amount the support shows. The book value comes from the ledger.")
        kind = c3.selectbox("Type", ms.KINDS, help="Factual: no doubt about it. Judgmental: an estimate you disagree "
                                                    "with. Projected: your best estimate of errors you didn't test.")
        note = st.text_input("What was wrong", placeholder="For example: invoice is $4,200, keyed as $4,800")
        if st.form_submit_button("Add to the log", type="primary", disabled=common.read_only()):
            book = float(by_line.at[line, "abs_amount"])
            row = {"id": (max([x["id"] for x in s.misstatements], default=0) + 1), "line_id": line,
                   "entry_id": by_line.at[line, "entry_id"], "account": by_line.at[line, "account"], "book": book,
                   "audited": float(audited), "kind": kind, "from_sample": line in sample_lines and line not in key_lines,
                   "note": note.strip(), "by": state.who(), "at": now()}
            s.misstatements.append(row)
            state.log("misstatement", line, after={k: row[k] for k in ("book", "audited", "kind")})
            st.rerun()

    ev = ms.mus_evaluation(items, picked.get("interval") or 0, picked.get("confidence") or 0.95)
    summ = ms.summary(items, m.overall, m.performance, m.trivial, ev["projected"])
    st.markdown(ui.section("Where it leaves you", "against materiality"), unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total misstatement", ui.money(summ["total"]))
    c2.metric("Overall materiality", ui.money(m.overall))
    c3.metric("Performance materiality", ui.money(m.performance))
    c4.metric("Clearly trivial", ui.money(m.trivial))
    if m.overall:
        st.progress(min(abs(summ["total"]) / m.overall, 1.0),
                    text=f"{summ['share_of_overall']:.0%} of overall materiality")
    st.markdown(ui.findings([("Verdict", summ["verdict"])] +
                            ([("Trivial", f"{summ['below_trivial']} item{'s' if summ['below_trivial'] != 1 else ''} "
                                          "at or under the clearly trivial threshold are listed but not added up.")]
                             if summ["below_trivial"] else [])), unsafe_allow_html=True)

    if len(items):
        st.markdown(ui.section("The log", "uncheck a row's Keep box and save to remove it"), unsafe_allow_html=True)
        grid = items.assign(keep=True)
        edited = st.data_editor(grid, hide_index=True, width="stretch", key="miss_grid",
                                disabled=[c for c in grid.columns if c not in ("keep", "kind", "note")],
                                column_config={"book": MONEY, "audited": MONEY, "misstatement": MONEY,
                                               "kind": st.column_config.SelectboxColumn("kind", options=list(ms.KINDS)),
                                               "from_sample": "Sample", "keep": "Keep"})
        if st.button("Save the log", disabled=common.read_only()):
            kept = edited.loc[edited["keep"]]
            updates = {int(r.id): {"kind": r.kind, "note": r.note} for r in kept.itertuples()}
            before = len(s.misstatements)
            s.misstatements = [{**x, **updates[x["id"]]} for x in s.misstatements if x["id"] in updates]
            state.log("misstatement log", "saved", after={"removed": before - len(s.misstatements)})
            st.rerun()

    st.markdown(ui.section("Projecting the sample", "monetary unit evaluation"), unsafe_allow_html=True)
    if not picked.get("interval") or not str(picked.get("method", "")).startswith("Monetary"):
        st.caption("Projection works on a monetary unit sample. Draw one on C-1 and log what you find in it here.")
    else:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sampling interval", ui.money(ev["interval"]))
        c2.metric("Projected misstatement", ui.money(ev["projected"]))
        c3.metric("Allowance for sampling risk", ui.money(ev["upper_limit"] - max(ev["projected"], 0)))
        c4.metric("Upper misstatement limit", ui.money(ev["upper_limit"]))
        tm = m.performance or 0
        if tm:
            ok = ev["upper_limit"] <= tm
            st.markdown(ui.findings([("Result", (
                f"The upper limit is {'under' if ok else 'over'} tolerable misstatement ({ui.money(tm)}). "
                + ("The sample supports the balance." if ok else
                   "The sample doesn't support the balance yet. Extend testing or ask for a correction."))) ]),
                unsafe_allow_html=True)
        if len(ev["rows"]):
            st.dataframe(ev["rows"], hide_index=True, width="stretch",
                         column_config={"book": MONEY, "misstatement": MONEY, "projected": MONEY,
                                        "tainting": st.column_config.NumberColumn(format="percent")})
        st.caption("Upper limit = basic precision (reliability factor x interval) + each tainting projection times its "
                   "factor increment, largest tainting first + items over the interval at face value.")
    if len(items):
        st.download_button("Download the log (CSV)", items.to_csv(index=False).encode(), "misstatements.csv", "text/csv")


# ---------------------------------------------------------------- C-3 -------
SOURCES = ["Open High lines", "Every High line", "The sample", "Lines I pick"]


def requests_page() -> None:
    common.head("C-3")
    ctx = common.need_engagement()
    if ctx is None:
        return
    s = S()
    st.markdown(ui.section("Request list", "what to ask the client for, entry by entry"), unsafe_allow_html=True)
    c1, c2, c3 = st.columns([1.3, 1, 1])
    default = s.get("req_source") if s.get("req_source") in SOURCES else SOURCES[0]
    source = c1.radio("Build it from", SOURCES, index=SOURCES.index(default), key="req_src", horizontal=True)
    s.req_source = source
    owner = c2.text_input("Client contact", value=s.get("req_owner", ""), placeholder="Controller", key="req_owner_in")
    due = c3.date_input("Due", value=pd.Timestamp(ctx.eng.period_end) + pd.Timedelta(21, unit="D"), key="req_due")
    s.req_owner = owner
    sc = ctx.scored
    if source == "Open High lines":
        lines = sc.loc[(sc["risk_tier"] == "High") & (sc["status"] == "open"), "line_id"]
    elif source == "Every High line":
        lines = sc.loc[sc["risk_tier"] == "High", "line_id"]
    elif source == "The sample":
        lines = pd.Series((s.sample_pick or {}).get("lines") or [], dtype=object)
        if lines.empty:
            st.caption("No sample yet. Draw one on C-1.")
    else:
        options = sc.sort_values("risk_score", ascending=False)["entry_id"].drop_duplicates().tolist()
        chosen = st.multiselect("Entries", options, key="req_pick")
        lines = sc.loc[sc["entry_id"].isin(chosen), "line_id"]
    table = request_list(ctx.ledger, sc, ctx.flags, lines, owner, due.isoformat() if due else "")
    st.caption(f"{len(table):,} entries. Edit the wording before you send it; the client reads this as written.")
    if len(table):
        edited = st.data_editor(table, hide_index=True, width="stretch", height=380, key="req_grid",
                                disabled=["entry_id", "date", "amount", "accounts", "party", "posted_by", "why", "risk"],
                                column_config={"amount": MONEY, "please_provide": st.column_config.TextColumn(
                                    "Please provide", width="large"),
                                    "status": st.column_config.SelectboxColumn(
                                        "Status", options=["Requested", "Received", "Followed up", "Not needed"])})
        c1, c2 = st.columns(2)
        if c1.button("Keep this list with the binder", type="primary", disabled=common.read_only()):
            s.requests = edited.to_dict("records")
            state.log("request list", source, after={"entries": len(edited)})
            st.toast(f"{len(edited)} requests saved with the engagement.")
        c2.download_button("Download for the client (CSV)", edited.to_csv(index=False).encode(), "request_list.csv",
                           "text/csv")
    if s.requests:
        st.caption(f"Saved with the binder: {len(s.requests)} requests, "
                   f"{sum(1 for r in s.requests if r.get('status') == 'Received')} received.")

    st.markdown(ui.section("Review notes", "points to clear before sign-off"), unsafe_allow_html=True)
    notes = s.review_notes
    open_notes = [n for n in notes if n["status"] == "open"]
    st.caption(f"{len(open_notes)} open, {len(notes) - len(open_notes)} cleared. Leave a note from any page with "
               "the Review note button under its title.")
    if not notes:
        return
    frame = pd.DataFrame(notes)[["id", "page", "note", "by", "at", "status", "reply", "cleared_by"]]
    edited = st.data_editor(frame, hide_index=True, width="stretch", key="notes_grid",
                            disabled=["id", "page", "note", "by", "at", "cleared_by"],
                            column_config={"status": st.column_config.SelectboxColumn("Status",
                                                                                      options=["open", "cleared"]),
                                           "reply": st.column_config.TextColumn("Reply", width="large"),
                                           "note": st.column_config.TextColumn("Note", width="large")})
    if st.button("Save the notes", disabled=common.read_only()):
        changes = 0
        for r in edited.itertuples():
            n = next(x for x in s.review_notes if x["id"] == r.id)
            if n["status"] != r.status or (n.get("reply") or "") != (r.reply or ""):
                if r.status == "cleared" and n["status"] != "cleared":
                    n["cleared_by"], n["cleared_at"] = state.who(), now()
                n["status"], n["reply"] = r.status, r.reply or ""
                state.log("review note", str(r.id), after={"status": r.status})
                changes += 1
        st.toast(f"{changes} note{'s' if changes != 1 else ''} updated.")
        st.rerun()
