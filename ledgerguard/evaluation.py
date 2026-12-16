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


def _scores_for_all(truth: pd.DataFrame, scored: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(y_true, score) for every line in the file. Unflagged lines score 0."""
    labels = _label_sets(truth["injected_type"])
    y = np.array([1 if group else 0 for group in labels])
    score_map = dict(zip(scored["line_id"], scored["risk_score"])) if len(scored) else {}
    score = truth["line_id"].map(score_map).fillna(0.0).to_numpy(dtype=float)
    return y, score


def ranking_metrics(truth: pd.DataFrame, scored: pd.DataFrame, ks=(50, 100, 200)) -> dict:
    """Precision at the top k lines, and the area under the precision-recall curve."""
    from sklearn.metrics import average_precision_score

    y, score = _scores_for_all(truth, scored)
    order = np.argsort(-score, kind="stable")
    out = {}
    for k in ks:
        top = order[:k]
        out[f"precision_at_{k}"] = float(y[top].mean()) if len(top) else float("nan")
    out["pr_auc"] = float(average_precision_score(y, score)) if y.any() else float("nan")
    out["base_rate"] = float(y.mean()) if len(y) else float("nan")
    return out


def confusion(truth: pd.DataFrame, scored: pd.DataFrame, tiers=("High", "Medium", "Low")) -> dict:
    """True and false positives and negatives when the tiers given count as a flag."""
    labels = _label_sets(truth["injected_type"])
    planted = set(truth.loc[[bool(g) for g in labels], "line_id"])
    everything = set(truth["line_id"])
    chosen = set(scored.loc[scored["risk_tier"].isin(list(tiers)), "line_id"]) if len(scored) else set()
    tp = len(planted & chosen)
    fp = len(chosen - planted)
    fn = len(planted - chosen)
    tn = len(everything - planted - chosen)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def pr_curve(truth: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Precision and recall at every score cut-off, for choosing the tier lines."""
    from sklearn.metrics import precision_recall_curve

    y, score = _scores_for_all(truth, scored)
    precision, recall, thresholds = precision_recall_curve(y, score)
    frame = pd.DataFrame({"threshold": np.append(thresholds, np.nan), "precision": precision, "recall": recall})
    return frame.dropna().query("threshold > 0").reset_index(drop=True)


def calibrate_cutoffs(curves: list[pd.DataFrame], high_precision: float = 0.99,
                      medium_precision: float = 0.95) -> dict:
    """Lowest score cut-off that keeps pooled precision at the target on held-out files."""
    grid = np.round(np.arange(0.20, 0.96, 0.01), 2)
    rows = []
    for cut in grid:
        precisions, recalls = [], []
        for curve in curves:
            hit = curve.loc[curve["threshold"] >= cut]
            if len(hit):
                precisions.append(float(hit.iloc[0]["precision"]))
                recalls.append(float(hit.iloc[0]["recall"]))
        if precisions:
            rows.append({"cutoff": float(cut), "precision": float(np.mean(precisions)),
                         "recall": float(np.mean(recalls))})
    table = pd.DataFrame(rows)

    def lowest(target):
        ok = table.loc[table["precision"] >= target]
        return float(ok["cutoff"].min()) if len(ok) else None

    return {"table": table, "high": lowest(high_precision), "medium": lowest(medium_precision)}


def mean_ci(values) -> tuple[float, float, float]:
    """Mean and a 95% t-interval. With one value the interval is the value."""
    from scipy import stats

    arr = np.asarray([v for v in values if v is not None and not np.isnan(v)], dtype=float)
    if not len(arr):
        return float("nan"), float("nan"), float("nan")
    mean = float(arr.mean())
    if len(arr) < 2:
        return mean, mean, mean
    half = float(stats.t.ppf(0.975, len(arr) - 1) * arr.std(ddof=1) / np.sqrt(len(arr)))
    return mean, mean - half, mean + half


def run_many(n: int = 4_000, seeds=range(5), difficulty: str = "standard", fraud_rate: float = 0.03,
             cfg: Config | None = None) -> dict:
    """Score several planted journals and return per-file metrics, ready to average."""
    cfg = cfg or Config()
    files = []
    per_runs = []
    curves = []
    for seed in seeds:
        ledger, truth = generate_ledger(n, seed, fraud_rate, difficulty=difficulty)
        _, flags, scored, _notes = analyze(ledger, cfg)
        per_test, summary = evaluate(truth, flags, scored)
        rank = ranking_metrics(truth, scored)
        files.append({"seed": seed, "difficulty": difficulty,
                      "recall": summary["any_flag"]["recall"], "precision": summary["any_flag"]["precision"],
                      "fpr": summary["any_flag"]["false_positive_rate"],
                      "medium_recall": summary["medium_plus"]["recall"],
                      "medium_precision": summary["medium_plus"]["precision"],
                      "high_recall": summary["high"]["recall"], "high_precision": summary["high"]["precision"],
                      "flagged": summary["any_flag"]["flagged"], "planted": summary["seeded"],
                      **rank, **{f"cm_{k}": v for k, v in confusion(truth, scored).items()}})
        per_runs.append(per_test.assign(seed=seed))
        curves.append(pr_curve(truth, scored))
    return {"files": pd.DataFrame(files), "per_test": pd.concat(per_runs, ignore_index=True), "curves": curves}


def _fmt_pct(value, digits=1) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "n/a"
    return f"{value:.{digits}%}"


def _ci_text(values, pct=True, digits=1) -> str:
    mean, lo, hi = mean_ci(values)
    if np.isnan(mean):
        return "n/a"
    if pct:
        lo, hi = max(lo, 0.0), min(hi, 1.0)
        return f"{mean:.{digits}%} ({lo:.{digits}%} to {hi:.{digits}%})"
    return f"{mean:.3f} ({lo:.3f} to {hi:.3f})"


def report_markdown(results: dict[str, dict], n: int, fraud_rate: float, calibration: dict | None = None) -> str:
    """The evaluation write-up. ``results`` maps difficulty to the output of run_many."""
    first = next(iter(results.values()))
    seeds = len(first["files"])
    lines = [
        "# Evaluation results",
        "",
        f"Each figure is the mean over {seeds} synthetic journals of {n:,} lines per difficulty, "
        "with a 95% confidence interval across journals in brackets. "
        f"About {fraud_rate:.0%} of lines are planted. The journals are double-entry extracts for a "
        "fictional manufacturer, Hartwell Components.",
        "",
        "Synthetic is not real. The plants were written by the same person who wrote the tests, so these "
        "rates are an upper bound on what a real ledger will show. Treat them as a regression check, "
        "not as a field accuracy.",
        "",
        "Easy has no protected look-alikes (recurring rent, routine weekend closes). Standard adds them. "
        "Hard adds re-keyed duplicates under variant vendor names, a split purchase near the limit and a "
        "clean preparer who closes every month on a Saturday.",
        "",
        "## Overall, any flag",
        "",
        "| Difficulty | Recall | Precision | False-positive rate | Precision at 100 | PR-AUC |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, res in results.items():
        f = res["files"]
        lines.append(f"| {name.title()} | {_ci_text(f['recall'])} | {_ci_text(f['precision'])} | "
                     f"{_ci_text(f['fpr'], digits=2)} | {_ci_text(f['precision_at_100'], digits=0)} | "
                     f"{_ci_text(f['pr_auc'], pct=False)} |")
    lines += ["", "## By alert level (standard)", "",
              "| Level | Recall | Precision |", "|---|---:|---:|"]
    std = results.get("standard", first)["files"]
    for title, r, p in (("Any flag", "recall", "precision"), ("Medium or higher", "medium_recall", "medium_precision"),
                        ("High", "high_recall", "high_precision")):
        lines.append(f"| {title} | {_ci_text(std[r])} | {_ci_text(std[p])} |")
    lines += ["", "## Confusion matrix (standard, any flag, summed over journals)", "",
              "| | Flagged | Not flagged |", "|---|---:|---:|",
              f"| Planted | {int(std['cm_tp'].sum()):,} | {int(std['cm_fn'].sum()):,} |",
              f"| Clean | {int(std['cm_fp'].sum()):,} | {int(std['cm_tn'].sum()):,} |",
              "", "## Precision at k (standard)", "",
              "The share of planted lines among the k highest-scored lines, which is what a reviewer "
              "working down the queue sees.", "",
              "| k | Precision |", "|---:|---:|"]
    for k in (50, 100, 200):
        lines.append(f"| {k} | {_ci_text(std[f'precision_at_{k}'], digits=0)} |")

    per = results.get("standard", first)["per_test"]
    lines += ["", "## By test (standard)", "",
              "| Test | Planted per file | Flagged per file | Recall | Precision |", "|---|---:|---:|---:|---:|"]
    for test, group in per.groupby("test"):
        label = RULE_LABELS.get(test, test)
        rec = group["recall"].dropna()
        pre = group["precision"].dropna()
        lines.append(f"| {label} | {group['planted'].mean():.1f} | {group['flagged'].mean():.1f} | "
                     f"{_fmt_pct(rec.mean() if len(rec) else np.nan, 0)} | "
                     f"{_fmt_pct(pre.mean() if len(pre) else np.nan, 0)} |")
    if calibration:
        lines += ["", "## Tier cut-offs", "",
                  "Calibrated on held-out journals (different seeds from the ones above). High is the lowest "
                  "score whose pooled precision stays at or above 99%. Medium stays at or above 95%.", "",
                  f"- Suggested High cut-off: {calibration.get('high')}",
                  f"- Suggested Medium cut-off: {calibration.get('medium')}",
                  "- In use: High 0.65, Medium 0.40. The app keeps these until the suggestion is reviewed; "
                  "the cut-offs are adjustable on the engagement setup page."]
    lines += ["", "Model outliers have no planted label. Their precision is the share of their hits that were "
              "planted as something else.", ""]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Score the tests on planted journals")
    parser.add_argument("--n", type=int, default=5_000)
    parser.add_argument("--seeds", type=int, default=20)
    parser.add_argument("--holdout", type=int, default=5, help="extra seeds used only for cut-off calibration")
    parser.add_argument("--difficulty", default="easy,standard,hard")
    parser.add_argument("--fraud-rate", type=float, default=0.03)
    parser.add_argument("--out", default="docs/evaluation_results.md")
    args = parser.parse_args()

    results = {}
    for difficulty in [d.strip() for d in args.difficulty.split(",") if d.strip()]:
        res = run_many(args.n, range(args.seeds), difficulty, args.fraud_rate)
        results[difficulty] = res
        f = res["files"]
        print(f"{difficulty}: recall {f['recall'].mean():.1%}  precision {f['precision'].mean():.1%}  "
              f"pr_auc {f['pr_auc'].mean():.3f}")
    calibration = None
    if args.holdout:
        held = run_many(args.n, range(1000, 1000 + args.holdout), "standard", args.fraud_rate)
        calibration = calibrate_cutoffs(held["curves"])
        print(f"calibration: high {calibration['high']}  medium {calibration['medium']}")
    text = report_markdown(results, args.n, args.fraud_rate, calibration)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
