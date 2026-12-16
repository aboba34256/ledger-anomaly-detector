"""Section R: the test library and the accuracy page."""
from __future__ import annotations

import numpy as np
import pandas as pd
import streamlit as st

from ledgerguard import ui
from ledgerguard.catalog import catalog_rows
from ledgerguard.config import Config
from ledgerguard.evaluation import confusion, evaluate, mean_ci, ranking_metrics, run_many

from . import common
from .state import S

FAMILY_ORDER = ["Controls", "Timing", "Amounts", "Duplicates", "Parties", "Descriptions", "Digits", "Statistics"]


# ---------------------------------------------------------------- R-1 -------
def library() -> None:
    common.head("R-1")
    rows = pd.DataFrame(catalog_rows())
    ctx = None
    if S().eng is not None and S().raw is not None:
        from . import state
        ctx = state.context()
    if ctx is not None:
        fired = ctx.flags.groupby("rule")["line_id"].nunique()
        rows["lines in this file"] = rows["rule"].map(fired).fillna(0).astype(int)
    families = [f for f in FAMILY_ORDER if f in set(rows["family"])] + sorted(set(rows["family"]) - set(FAMILY_ORDER))
    st.caption(f"{len(rows)} tests. A line's score combines the weights of every test it fails: "
               "1 minus the product of (1 minus each weight). Model outliers are capped at 0.30 so they never "
               "outrank a control break on their own.")
    for fam in families:
        part = rows.loc[rows["family"] == fam].sort_values("weight", ascending=False)
        st.markdown(ui.section(fam, f"{len(part)} tests"), unsafe_allow_html=True)
        cols = ["test", "question", "why", "weight", "source"] + (["lines in this file"] if ctx is not None else [])
        show = part[cols].assign(weight=part["weight"].map("{:.2f}".format))
        st.markdown(ui.table(show, numeric=("weight", "lines in this file")), unsafe_allow_html=True)


# ---------------------------------------------------------------- R-2 -------
@st.cache_data(show_spinner="Scoring planted ledgers")
def _many(n: int, seeds: tuple, difficulty: str):
    out = run_many(n, seeds, difficulty)
    return out["files"], out["per_test"]


def _ci(values, pct=True) -> str:
    mean, lo, hi = mean_ci(values)
    if np.isnan(mean):
        return "n/a"
    lo, hi = max(lo, 0.0), min(hi, 1.0) if pct else hi
    if pct:
        return f"{mean:.1%} ({lo:.1%} to {hi:.1%})"
    return f"{mean:.3f} ({lo:.3f} to {hi:.3f})"


def accuracy() -> None:
    common.head("R-2")
    st.markdown(
        '<div class="finding"><span class="ref">Read first</span>These numbers come from synthetic ledgers with '
        "planted problems. They show the tests find what they were built to find. They do not show how the "
        "tests do on a real company's books, where nobody knows the answer in advance.</div>",
        unsafe_allow_html=True)
    ctx = None
    if S().eng is not None and S().raw is not None:
        from . import state
        ctx = state.context()

    st.markdown(ui.section("Across many ledgers", "mean and 95% interval"), unsafe_allow_html=True)
    c1, c2 = st.columns([1, 1])
    difficulty = c1.segmented_control("Difficulty", ["easy", "standard", "hard"], default="standard", key="acc_diff")
    count = c2.select_slider("Ledgers", [5, 10, 20], value=5,
                             help="Each ledger has 4,000 lines and a different random seed.")
    files, per_test = _many(4000, tuple(range(100, 100 + count)), difficulty or "standard")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall, any flag", f"{files['recall'].mean():.1%}")
    c2.metric("Precision, any flag", f"{files['precision'].mean():.1%}")
    c3.metric("False alarm rate", f"{files['fpr'].mean():.2%}")
    c4.metric("PR-AUC", f"{files['pr_auc'].mean():.3f}")
    table = pd.DataFrame([
        {"cut": "Any flag", "recall": _ci(files["recall"]), "precision": _ci(files["precision"])},
        {"cut": "Medium and High", "recall": _ci(files["medium_recall"]), "precision": _ci(files["medium_precision"])},
        {"cut": "High only", "recall": _ci(files["high_recall"]), "precision": _ci(files["high_precision"])},
        {"cut": "Top 50 by score", "recall": "", "precision": _ci(files["precision_at_50"])},
        {"cut": "Top 100 by score", "recall": "", "precision": _ci(files["precision_at_100"])},
    ])
    st.markdown(ui.table(table), unsafe_allow_html=True)
    cm = files[[c for c in files.columns if c.startswith("cm_")]].sum()
    st.caption(f"Confusion over all {count} ledgers: {int(cm.get('cm_tp', 0)):,} planted and flagged, "
               f"{int(cm.get('cm_fp', 0)):,} clean but flagged, {int(cm.get('cm_fn', 0)):,} planted and missed, "
               f"{int(cm.get('cm_tn', 0)):,} clean and passed.")

    st.markdown(ui.section("By test", "recall of planted problems"), unsafe_allow_html=True)
    by = per_test.groupby("label").agg(planted=("planted", "sum"), found=("true_positives", "sum"),
                                       flagged=("flagged", "sum")).reset_index()
    by["recall"] = np.where(by["planted"] > 0, by["found"] / by["planted"].replace(0, np.nan), np.nan)
    by["precision"] = by["found"] / by["flagged"].replace(0, np.nan)
    by = by.sort_values("recall", na_position="last")
    st.markdown(ui.table(by.assign(recall=by["recall"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}"),
                                   precision=by["precision"].map(lambda v: "" if pd.isna(v) else f"{v:.0%}")),
                         numeric=("planted", "found", "flagged", "recall", "precision")), unsafe_allow_html=True)

    st.markdown(ui.section("This file", "one ledger only"), unsafe_allow_html=True)
    if ctx is None or ctx.truth is None:
        st.caption("Open a sample engagement to score this file against its answer key. A ledger you upload has "
                   "no answer key, so only the averages above apply.")
        return
    _per, summary = evaluate(ctx.truth, ctx.flags, ctx.scored)
    rank = ranking_metrics(ctx.truth, ctx.scored)
    cm1 = confusion(ctx.truth, ctx.scored)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Recall", f"{summary['any_flag']['recall']:.1%}",
              f"{(summary['any_flag']['recall'] - files['recall'].mean()) * 100:+.1f} pts vs average", delta_color="off")
    c2.metric("Precision", f"{summary['any_flag']['precision']:.1%}",
              f"{(summary['any_flag']['precision'] - files['precision'].mean()) * 100:+.1f} pts vs average",
              delta_color="off")
    c3.metric("Precision in top 50", f"{rank['precision_at_50']:.0%}")
    c4.metric("Missed", f"{cm1['fn']:,}", f"of {summary['seeded']:,} planted", delta_color="off")
    st.caption("One ledger swings a few points either way. Quote the average across ledgers, not this number.")
