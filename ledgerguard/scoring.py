"""Turn test hits into one score per line.

Score = 1 - product of (1 - weight) over the tests that fired. Extra tests
still raise the score, by less each time, and the score stays below 1.
A single mild test stays in Low. A control break, or two mild tests together,
moves the line up.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .detectors import RULE_LABELS, RULE_WEIGHTS, run_all_detectors
from .ledger import coerce_ledger


def score_entries(ledger: pd.DataFrame, flags: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    extra = ["rules", "rule_labels", "n_rules", "reasons", "breakdown", "risk_score", "risk_tier"]
    if flags.empty:
        return pd.DataFrame(columns=list(ledger.columns) + extra)

    f = flags.drop_duplicates(["line_id", "rule"]).copy()
    f["weight"] = f["rule"].map(RULE_WEIGHTS).fillna(0.25).astype(float)
    f["label"] = f["rule"].map(RULE_LABELS).fillna(f["rule"])
    f = f.sort_values(["line_id", "rule"])
    f["piece"] = (f["label"] + " (" + f["weight"].map(lambda w: f"{w:.2f}") + "): " + f["detail"].astype(str))
    f["keep"] = 1.0 - f["weight"]

    score = 1.0 - f.groupby("line_id")["keep"].prod()
    agg = f.groupby("line_id", sort=False).agg(
        rules=("rule", lambda s: ", ".join(s)),
        rule_labels=("label", lambda s: ", ".join(s)),
        n_rules=("rule", "nunique"),
        reasons=("detail", lambda s: " | ".join(s.astype(str))),
        breakdown=("piece", lambda s: " | ".join(s.astype(str))),
    )
    agg["risk_score"] = score.reindex(agg.index).astype(float)
    agg["risk_tier"] = np.select(
        [agg["risk_score"] >= cfg.high_threshold, agg["risk_score"] >= cfg.medium_threshold],
        ["High", "Medium"],
        default="Low",
    )
    agg = agg.reset_index()
    out = ledger.merge(agg, on="line_id", how="inner")
    return out.sort_values(["risk_score", "abs_amount"], ascending=False).reset_index(drop=True)


def analyze(df: pd.DataFrame, cfg: Config | None = None):
    """Return (ledger, flags, scored lines, notes)."""
    cfg = cfg or Config()
    ledger = coerce_ledger(df)
    notes = list(ledger.attrs.get("load_notes", []))
    flags = run_all_detectors(ledger, cfg, notes)
    scored = score_entries(ledger, flags, cfg)
    return ledger, flags, scored, notes
