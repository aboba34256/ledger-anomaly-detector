"""Precision and recall against the planted lines.

A line can carry more than one label, separated by '|'. A test's true positive
is a line that was planted with that test and flagged by that test. Isolation
forest is not planted. For that row, precision is the share of its hits that
were planted as anything.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config
from .detectors import RULE_LABELS
from .generate import generate_ledger
from .scoring import analyze


def _label_sets(values: pd.Series) -> list[set[str]]:
    found = []
    for value in values:
        parts = [part for part in str(value).split("|") if part and part != "clean"]
        found.append(set(parts))
    return found


def evaluate(truth: pd.DataFrame, flags: pd.DataFrame, scored: pd.DataFrame):
    labels = _label_sets(truth["injected_type"])
    truth = truth.copy()
    truth["labels"] = labels
    injected = set(truth.loc[truth["labels"].map(bool), "line_id"])
    clean = set(truth["line_id"]) - injected
    flagged = set(scored["line_id"]) if len(scored) else set()
    medplus = set(scored.loc[scored["risk_tier"].isin(["High", "Medium"]), "line_id"]) if len(scored) else set()
    high = set(scored.loc[scored["risk_tier"] == "High", "line_id"]) if len(scored) else set()

    rows = []
    planted_names = sorted({name for group in labels for name in group})
    for name in planted_names:
        planted = set(truth.loc[truth["labels"].map(lambda group, name=name: name in group), "line_id"])
        hit = set(flags.loc[flags["rule"] == name, "line_id"]) if len(flags) else set()
        tp = planted & hit
        rows.append({
            "test": name,
            "label": RULE_LABELS.get(name, name),
            "planted": len(planted),
            "flagged": len(hit),
            "true_positives": len(tp),
            "recall": (len(tp) / len(planted)) if planted else np.nan,
            "precision": (len(tp) / len(hit)) if hit else np.nan,
        })
    per_test = pd.DataFrame(rows)

    if len(flags) and (flags["rule"] == "isolation").any():
        hit = set(flags.loc[flags["rule"] == "isolation", "line_id"])
        tp = hit & injected
        per_test = pd.concat([per_test, pd.DataFrame([{
            "test": "isolation",
            "label": RULE_LABELS["isolation"],
            "planted": 0,
            "flagged": len(hit),
            "true_positives": len(tp),
            "recall": np.nan,
            "precision": (len(tp) / len(hit)) if hit else np.nan,
        }])], ignore_index=True)

    def rates(selected: set[str]) -> dict:
        overlap = injected & selected
        return {
            "recall": len(overlap) / len(injected) if injected else float("nan"),
            "false_positive_rate": len(clean & selected) / len(clean) if clean else float("nan"),
            "precision": len(overlap) / len(selected) if selected else float("nan"),
            "flagged": len(selected),
        }

    summary = {
        "entries": len(truth),
        "seeded": len(injected),
        "any_flag": rates(flagged),
        "medium_plus": rates(medplus),
        "high": rates(high),
    }
    return per_test, summary


def _fmt_pct(value, digits=1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}%}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the tests on planted journals")
    parser.add_argument("--n", type=int, default=10_000)
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--fraud-rate", type=float, default=0.03)
    parser.add_argument("--out", default="docs/evaluation_results.md")
    args = parser.parse_args()

    per_runs = []
    summaries = []
    for seed in range(args.seeds):
        ledger, truth = generate_ledger(args.n, seed, args.fraud_rate)
        _, flags, scored, _notes = analyze(ledger, Config())
        per_test, summary = evaluate(truth, flags, scored)
        per_runs.append(per_test.set_index("test"))
        summaries.append(summary)
        print(f"seed {seed}: recall {summary['any_flag']['recall']:.1%}  "
              f"precision {summary['any_flag']['precision']:.1%}  "
              f"fpr {summary['any_flag']['false_positive_rate']:.2%}")

    tests = sorted(set().union(*[frame.index for frame in per_runs]))
    lines = [
        "# Evaluation results",
        "",
        f"Averaged over {args.seeds} synthetic journals of {args.n:,} lines. "
        f"About {summaries[0]['seeded']} lines were planted in each (rate {args.fraud_rate:.0%}). "
        "The journal is a double-entry extract for a fictional manufacturer, Hartwell Components.",
        "",
        "Recall is planted lines of that type which the matching test flagged. "
        "Precision is flags of that test which were actually planted as that type. "
        "A clean line the test also flags counts against precision.",
        "",
        "## By test",
        "",
        "| Test | Planted | Flagged | True positives | Recall | Precision |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for test in tests:
        planted = flagged = tp = 0.0
        recalls, precisions = [], []
        label = RULE_LABELS.get(test, test)
        for frame in per_runs:
            if test not in frame.index:
                continue
            row = frame.loc[test]
            planted += float(row["planted"])
            flagged += float(row["flagged"])
            tp += float(row["true_positives"])
            if pd.notna(row["recall"]):
                recalls.append(float(row["recall"]))
            if pd.notna(row["precision"]):
                precisions.append(float(row["precision"]))
        runs = max(len(recalls), 1)
        lines.append(
            f"| {label} | {planted / len(per_runs):.1f} | {flagged / len(per_runs):.1f} | "
            f"{tp / len(per_runs):.1f} | {_fmt_pct(np.mean(recalls) if recalls else np.nan, 0)} | "
            f"{_fmt_pct(np.mean(precisions) if precisions else np.nan, 0)} |"
        )
        del runs

    def avg(level, key):
        return float(np.mean([item[level][key] for item in summaries]))

    lines += [
        "",
        "## Overall",
        "",
        "A planted line counts as caught if any test flagged it. "
        "The false-positive rate is clean lines that were flagged, divided by clean lines.",
        "",
        "| Alert level | Recall | Precision | False-positive rate | Lines flagged |",
        "|---|---:|---:|---:|---:|",
    ]
    for title, key in (("Any flag", "any_flag"), ("Medium or higher", "medium_plus"), ("High", "high")):
        lines.append(
            f"| {title} | {avg(key, 'recall'):.1%} | {avg(key, 'precision'):.1%} | "
            f"{avg(key, 'false_positive_rate'):.2%} | {avg(key, 'flagged'):.0f} |"
        )
    lines += [
        "",
        "Isolation forest has no planted label. Its precision column is the share of its hits "
        "that were planted as some other irregularity. Recall is left blank.",
        "",
        "These are not field rates. The plants were written to be detectable, and a real ledger "
        "will have more ordinary reasons for a round number, a weekend post, or a manual journal.",
        "",
    ]
    text = "\n".join(lines)
    print(text)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)


if __name__ == "__main__":
    main()
