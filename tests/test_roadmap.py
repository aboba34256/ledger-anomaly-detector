"""Tests for the engagement, completeness, duplicate, sampling, digit,
analytics, trail and workpaper modules."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from ledgerguard import Config, analyze, generate_ledger, normalize_ledger
from ledgerguard.analytics import as2401_checklist, compare_periods, numbering_gaps, sod_matrix
from ledgerguard.completeness import reconcile, sample_trial_balance
from ledgerguard.digits import last_two_table, second_digit_table
from ledgerguard.engagement import Engagement, Materiality, sample_engagement
from ledgerguard.evaluation import calibrate_cutoffs, mean_ci, pr_curve, run_many
from ledgerguard.generate import prior_period_sample
from ledgerguard.matching import duplicate_pairs, is_transposition, norm_invoice, similar_vendor_pairs
from ledgerguard.presets import PRESETS, apply_preset, detect_preset, mapping_from_json, mapping_to_json
from ledgerguard.quality import quality_screen
from ledgerguard.sampling import high_plus_sample, monetary_unit_sample, mus_sample_size, systematic_sample
from ledgerguard.trail import AuditTrail
from ledgerguard.workflow import suppressions_from_reviews
from ledgerguard.workpaper import Binder, pdf, workbook


@pytest.fixture(scope="module")
def sample():
    raw, truth = generate_ledger(3000, 1)
    ledger, flags, scored, notes = analyze(raw, Config())
    return raw, truth, ledger, flags, scored


def test_materiality_arithmetic_and_checks():
    m = Materiality(benchmark="revenue", benchmark_amount=10_000_000, percent=0.01, pm_percent=0.75,
                    trivial_percent=0.05)
    assert m.overall == 100_000
    assert m.performance == 75_000
    assert m.trivial == 5_000
    assert m.checks() == []
    assert Materiality(benchmark_amount=1_000_000, percent=0.01, pm_percent=0.95).checks()


def test_engagement_round_trips_and_drives_the_config():
    eng = sample_engagement()
    eng.authorized_preparers = ["alice", "bob"]
    back = Engagement.from_dict(json.loads(eng.to_json()))
    assert back.client == eng.client and back.materiality.overall == eng.materiality.overall
    cfg = back.to_config(Config())
    assert cfg.authorized_preparers == ("alice", "bob")
    assert cfg.performance_materiality == back.materiality.performance


def test_completeness_finds_the_planted_break(sample):
    _, _, ledger, _, _ = sample
    tb = sample_trial_balance(ledger, seed=1, breaks=1)
    table, summary = reconcile(ledger, tb)
    assert not summary["complete"]
    assert summary["exceptions"] == 2           # the break and its other side
    assert abs(summary["tb_net"]) < 1.0         # the TB itself still balances
    clean, ok = reconcile(ledger, sample_trial_balance(ledger, seed=1, breaks=0))
    assert ok["complete"] and ok["exceptions"] == 0


def test_quality_screen_flags_a_line_outside_the_period(sample):
    raw = sample[0].copy()
    raw.loc[raw.index[0], "timestamp"] = "2019-06-01 10:00:00"
    screen = quality_screen(normalize_ledger(raw), "2025-01-01", "2025-12-31")
    assert set(screen["result"]) <= {"Pass", "Review", "Fail"}
    row = screen.loc[screen["check"].str.contains("period", case=False)]
    assert len(row) and (row["result"] != "Pass").all()


def test_invoice_normalising_and_transpositions():
    assert norm_invoice("INV-00123") == norm_invoice("inv 123")
    assert is_transposition(1234.56, 1243.56)
    assert not is_transposition(1234.56, 1234.57 * 3)


def test_duplicate_pairs_side_by_side():
    rows = [
        {"entry_id": "E1", "timestamp": "2025-03-04 10:00", "account": "Expense", "vendor": "Acme Supply Co",
         "description": "inv", "amount": 4_812.50, "reference": "INV-1001", "posted_by": "a", "approved_by": "b"},
        {"entry_id": "E2", "timestamp": "2025-03-09 10:00", "account": "Expense", "vendor": "ACME Supply Co.",
         "description": "inv", "amount": 4_812.50, "reference": "inv 1001", "posted_by": "a", "approved_by": "b"},
        {"entry_id": "E3", "timestamp": "2025-03-10 10:00", "account": "Expense", "vendor": "Other",
         "description": "x", "amount": 900.0, "reference": "Z1", "posted_by": "a", "approved_by": "b"},
    ]
    pairs = duplicate_pairs(normalize_ledger(pd.DataFrame(rows)), min_amount=500)
    assert len(pairs) == 1
    assert {pairs.iloc[0]["entry_a"], pairs.iloc[0]["entry_b"]} == {"E1", "E2"}


def test_similar_vendor_names():
    sim = similar_vendor_pairs(["Northwind Traders LLC", "Northwind Traders", "Contoso"], 90)
    assert len(sim) == 1 and "Contoso" not in set(sim["vendor_a"]) | set(sim["vendor_b"])


def test_mus_sample_size_formula():
    size = mus_sample_size(1_000_000, 50_000, 10_000, 0.95)
    assert size["n"] == int(np.ceil(1_000_000 * 3.0 / (50_000 - 10_000 * 1.6)))
    assert mus_sample_size(1_000_000, 10_000, 10_000)["n"] == 0


def test_samples_repeat_with_the_same_seed(sample):
    scored = sample[4]
    a = monetary_unit_sample(scored, 20, seed=5)
    b = monetary_unit_sample(scored, 20, seed=5)
    assert list(a["line_id"]) == list(b["line_id"])
    assert len(systematic_sample(scored, 15, seed=2)) == 15
    plus = high_plus_sample(scored, 10, seed=3)
    assert (plus.loc[plus["basis"] == "100% of High", "risk_tier"] == "High").all()
    assert (plus["risk_tier"] == "High").sum() == (scored["risk_tier"] == "High").sum()


def test_second_and_last_two_digits_on_rounded_amounts():
    amounts = pd.Series([1_000.0, 2_500.0, 3_000.0, 7_500.0] * 50 + list(np.random.default_rng(0).uniform(10, 9_999, 200)))
    _, last = last_two_table(amounts)
    assert last["share_00"] > 0.3
    table, stats = second_digit_table(amounts)
    assert len(table) == 10 and stats["n"] > 0


def test_numbering_gaps_and_sod(sample):
    ledger = sample[2]
    gaps = numbering_gaps(ledger)
    assert set(gaps.columns) >= {"source", "after", "before", "missing"}
    sod = sod_matrix(ledger)
    assert sod.values.sum() == ledger.drop_duplicates("entry_id").shape[0] or sod.values.sum() > 0


def test_checklist_covers_as2401_characteristics(sample):
    ck = as2401_checklist(sample[3])
    assert len(ck) >= 6 and (ck["tests_that_fired"] >= 0).all()


def test_prior_period_keeps_weekdays():
    prior, _ = prior_period_sample(2000, 3)
    current, _ = generate_ledger(2000, 3)
    weekend = lambda df: pd.to_datetime(df["posting_date"]).dt.dayofweek.ge(5).mean()  # noqa: E731
    assert abs(weekend(prior) - weekend(current)) < 0.03
    assert pd.to_datetime(prior["posting_date"]).dt.year.max() <= 2024


def test_compare_periods_returns_current_and_prior(sample):
    raw = sample[0]
    prior_raw, _ = prior_period_sample(3000, 1)
    pl, pf, ps, _ = analyze(prior_raw, Config())
    _, _, ledger, flags, scored = sample
    cmp = compare_periods(ledger, scored, flags, pl, ps, pf)
    assert len(cmp["flag_rate"]) == 2 and 0 < cmp["flag_rate"][1] < 0.2


def test_audit_trail_is_append_only():
    trail = AuditTrail()
    trail.log("Client", "alice", "Preparer", "review", "L1", {"status": "open"}, {"status": "cleared"})
    with pytest.raises(sqlite3.DatabaseError):
        trail.conn.execute("UPDATE trail SET user = 'mallory'")
    with pytest.raises(sqlite3.DatabaseError):
        trail.conn.execute("DELETE FROM trail")
    frame = trail.frame()
    assert len(frame) == 1 and frame.iloc[0]["user"] == "alice"


def test_expected_recurring_becomes_a_suppression(sample):
    _, _, ledger, flags, scored = sample
    line = scored.iloc[0]["line_id"]
    sup = suppressions_from_reviews({line: {"status": "expected recurring"}}, scored, flags)
    assert sup and all(s[3] == line for s in sup)
    cfg = Config(suppressions=sup)
    _, _, scored2, _ = analyze(sample[0], cfg)
    assert line in set(scored2["line_id"])   # the marked line keeps its flag


def test_presets_detect_and_round_trip():
    qbo = PRESETS["QuickBooks Online: Journal report"]
    columns = [names[0] for names in qbo.values()]
    assert detect_preset(columns) == "QuickBooks Online: Journal report"
    mapping = apply_preset(columns, "QuickBooks Online: Journal report")
    assert mapping and set(mapping.values()) <= set(columns)
    assert mapping_from_json(mapping_to_json(mapping, "mine")) == mapping


def test_binder_files_are_built(sample):
    raw, _, ledger, flags, scored = sample
    b = Binder(ledger=ledger, flags=flags, scored=scored, cfg=Config(), engagement=sample_engagement(ledger),
               signoffs={"prepared_by": "A", "prepared_at": "2026-01-01 00:00:00 UTC"})
    xlsx = workbook(b)
    assert xlsx[:2] == b"PK"
    names = pd.ExcelFile(__import__("io").BytesIO(xlsx)).sheet_names
    assert names[:2] == ["Cover", "Index"] and any(n.startswith("B-2") for n in names)
    assert pdf(b)[:4] == b"%PDF"


def test_evaluation_helpers():
    mean, lo, hi = mean_ci([0.9, 0.92, 0.94])
    assert lo < mean < hi
    out = run_many(2000, seeds=(11, 12), difficulty="standard")
    files = out["files"]
    assert len(files) == 2 and {"precision_at_50", "pr_auc", "cm_tp"} <= set(files.columns)
    cut = calibrate_cutoffs(out["curves"])
    assert 0 < cut["medium"] <= cut["high"] <= 1


def test_recall_and_precision_floor_on_fresh_ledgers():
    """A regression guard: the tests should keep finding planted problems."""
    out = run_many(3000, seeds=(901, 902, 903), difficulty="standard")
    files = out["files"]
    assert files["recall"].mean() >= 0.85
    assert files["precision"].mean() >= 0.85
