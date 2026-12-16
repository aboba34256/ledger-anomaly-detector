"""Altair charts for the dark binder: light lines on black, amber for what needs a look."""
from __future__ import annotations

import altair as alt
import pandas as pd

INK = "#ECEAE4"
PENCIL = "#FF6B57"
OCHRE = "#F2B035"
SAGE = "#5CCB9A"
AMBER = "#F2B035"
RULE = "#22262C"
SHEET = "#0E1013"
FAINT = "#2C3138"
TIERS = {"High": PENCIL, "Medium": OCHRE, "Low": SAGE}


@alt.theme.register("workpaper", enable=True)
def _theme():
    return alt.theme.ThemeConfig({
        "config": {
            "background": "transparent",
            "font": "Geist",
            "view": {"stroke": None},
            "axis": {"domainColor": "#353B43", "gridColor": "#1A1D22", "labelColor": "#A4A9B0", "titleColor": "#A4A9B0",
                     "labelFont": "Geist Mono", "labelFontSize": 11, "titleFont": "Geist Mono", "titleFontSize": 10,
                     "titleFontWeight": 400, "tickColor": "#353B43"},
            "legend": {"labelColor": "#A4A9B0", "titleColor": "#A4A9B0", "labelFont": "Geist", "titleFont": "Geist Mono"},
            "title": {"font": "Archivo", "color": INK, "fontSize": 13, "fontWeight": 500, "anchor": "start"},
            "range": {"category": [INK, AMBER, PENCIL, SAGE, "#7FA7D9", "#B892D6"]},
            "bar": {"color": INK},
            "line": {"color": INK, "strokeWidth": 2},
        }
    })


ACCOUNT_GROUPS = {"1": "Assets", "2": "Liabilities", "3": "Equity", "4": "Revenue", "5": "Cost of sales",
                  "6": "Operating expense", "7": "Other income and expense", "8": "Other", "9": "Other"}


def account_group(frame: pd.DataFrame) -> pd.Series:
    num = frame.get("account_number")
    if num is None:
        num = frame["account"]
    first = num.astype(str).str.strip().str[:1]
    return first.map(ACCOUNT_GROUPS).fillna("Other")


def heatmap(data: pd.DataFrame, x: str, y: str, value: str, title: str, key_field: str = "key",
            x_title: str = "", y_title: str = ""):
    """A clickable heat map. Selecting a cell filters the table under it."""
    pick = alt.selection_point(name="cell", fields=[x, y], on="click", clear="dblclick")
    base = alt.Chart(data).encode(
        x=alt.X(f"{x}:O", title=x_title or None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y(f"{y}:N", title=y_title or None, sort="-x"),
    )
    rect = base.mark_rect(stroke=SHEET, strokeWidth=2).encode(
        color=alt.Color(f"{value}:Q", scale=alt.Scale(range=["#15181C", "#5A4320", AMBER]), legend=None),
        opacity=alt.condition(pick, alt.value(1), alt.value(0.35)),
        tooltip=[alt.Tooltip(f"{y}:N"), alt.Tooltip(f"{x}:O"), alt.Tooltip(f"{value}:Q", format=",.0f"),
                 alt.Tooltip("amount:Q", format="$,.0f", title="flagged amount")],
    ).add_params(pick)
    text = base.mark_text(font="Geist Mono", fontSize=10).encode(
        text=alt.Text(f"{value}:Q", format=",.0f"),
        color=alt.condition(f"datum.{value} > 8", alt.value("#07080A"), alt.value(INK)),
    )
    return (rect + text).properties(title=title, height=alt.Step(26))


def tier_bars(scored: pd.DataFrame):
    order = ["High", "Medium", "Low"]
    data = scored["risk_tier"].value_counts().reindex(order, fill_value=0).rename_axis("tier").reset_index(name="lines")
    return alt.Chart(data).mark_bar(height=16).encode(
        y=alt.Y("tier:N", sort=order, title=None),
        x=alt.X("lines:Q", title="Flagged lines"),
        color=alt.Color("tier:N", scale=alt.Scale(domain=order, range=[TIERS[t] for t in order]), legend=None),
        tooltip=["tier", "lines"],
    ).properties(height=110)


def monthly(frame: pd.DataFrame):
    """frame: month, lines, flagged."""
    base = alt.Chart(frame).encode(x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)))
    bars = base.mark_bar(color=FAINT).encode(y=alt.Y("lines:Q", title="Lines posted"))
    line = base.mark_line(color=AMBER, point=alt.OverlayMarkDef(color=AMBER)).encode(
        y=alt.Y("flagged:Q", title="Flagged", axis=alt.Axis(titleColor=AMBER)))
    return alt.layer(bars, line).resolve_scale(y="independent").properties(height=230)


def digits(table: pd.DataFrame, title: str, label: str = "digit"):
    data = table.copy()
    data["digit"] = data["digit"].astype(str)
    data["flag"] = data["z"].abs() >= 1.96
    bars = alt.Chart(data).mark_bar(color=FAINT).encode(
        x=alt.X("digit:O", title=label, sort=None),
        y=alt.Y("observed:Q", title="Share", axis=alt.Axis(format="%")),
        color=alt.condition("datum.flag", alt.value(AMBER), alt.value("#3A4048")),
        tooltip=["digit", alt.Tooltip("observed:Q", format=".2%"), alt.Tooltip("expected:Q", format=".2%"),
                 alt.Tooltip("count:Q"), alt.Tooltip("z:Q", format=".2f")])
    line = alt.Chart(data).mark_line(color=INK, point=alt.OverlayMarkDef(color=INK, size=18)).encode(
        x=alt.X("digit:O", sort=None), y="expected:Q")
    return (bars + line).properties(title=title, height=230)


def breakdown(parts: pd.DataFrame):
    """How the score builds: each test's weight in turn. parts: test, weight, before, after."""
    bars = alt.Chart(parts).mark_bar(color=INK, height=14).encode(
        y=alt.Y("test:N", sort=None, title=None),
        x=alt.X("before:Q", title="Score", scale=alt.Scale(domain=[0, 1])),
        x2="after:Q",
        tooltip=["test", alt.Tooltip("weight:Q", format=".2f"), alt.Tooltip("after:Q", format=".2f", title="score after")])
    return bars.properties(height=max(60, 26 * len(parts)))


def pr_curve(points: pd.DataFrame, high: float, medium: float):
    line = alt.Chart(points).mark_line(color=INK).encode(
        x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        y=alt.Y("precision:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("threshold:Q", format=".2f"), alt.Tooltip("precision:Q", format=".1%"),
                 alt.Tooltip("recall:Q", format=".1%")])
    marks = []
    for name, cut, color in (("High", high, PENCIL), ("Medium", medium, OCHRE)):
        at = points.loc[points["threshold"] >= cut].head(1)
        if len(at):
            marks.append(alt.Chart(at.assign(tier=name)).mark_point(size=90, filled=True, color=color).encode(
                x="recall:Q", y="precision:Q", tooltip=["tier", alt.Tooltip("threshold:Q", format=".2f")]))
    return alt.layer(line, *marks).properties(height=260)


def trend(frame: pd.DataFrame, title: str):
    """frame: month, actual, expectation."""
    long = frame.melt(id_vars="month", value_vars=["actual", "expectation"], var_name="series", value_name="amount")
    return alt.Chart(long).mark_line(point=True).encode(
        x=alt.X("month:O", title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("amount:Q", title=None, axis=alt.Axis(format="$,.0f")),
        color=alt.Color("series:N", scale=alt.Scale(domain=["actual", "expectation"], range=[INK, AMBER])),
        strokeDash=alt.condition("datum.series == 'expectation'", alt.value([4, 3]), alt.value([1, 0])),
        tooltip=["month", "series", alt.Tooltip("amount:Q", format="$,.0f")],
    ).properties(title=title, height=230)
