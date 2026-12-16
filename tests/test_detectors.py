import numpy as np
import pandas as pd

from ledgerguard import Config, analyze, benford_table, generate_ledger, normalize_ledger, template_note
from ledgerguard.detectors import (detect_control_breaks, detect_duplicates, detect_off_hours,
                                   detect_outliers, detect_round_numbers, detect_threshold)
from ledgerguard.evaluation import evaluate

CFG = Config()


def make(rows):
    base = {"entry_id": None, "timestamp": "2025-03-04 10:00:00", "account": "Office Supplies",
            "vendor": "Acme", "description": "x", "amount": 123.45,
            "posted_by": "alice", "approved_by": "bob"}
    df = pd.DataFrame([{**base, **r, "entry_id": f"E{i}"} for i, r in enumerate(rows)])
    return normalize_ledger(df)


def test_duplicate_flags_later_entry_only():
    d = make([{"amount": 500.0}, {"amount": 500.0, "timestamp": "2025-03-06 10:00:00"}, {"amount": 501.0}])
    f = detect_duplicates(d, CFG)
    assert list(f.line_id) == ["E1"]
    assert "E0" in f.detail.iloc[0]


def test_duplicate_outside_window_not_flagged():
    d = make([{"amount": 500.0}, {"amount": 500.0, "timestamp": "2025-04-20 10:00:00"}])
    assert detect_duplicates(d, CFG).empty


def test_round_numbers():
    d = make([{"amount": 5000.0}, {"amount": 5000.5}, {"amount": 200.0}])
    assert list(detect_round_numbers(d, CFG).line_id) == ["E0"]


def test_off_hours_weekend_and_night():
    d = make([{"timestamp": "2025-03-08 11:00:00"},   # Saturday
              {"timestamp": "2025-03-04 02:30:00"},   # Tuesday 2:30am
              {"timestamp": "2025-03-04 11:00:00"}])  # normal
    assert list(detect_off_hours(d, CFG).line_id) == ["E0", "E1"]


def test_date_only_data_does_not_flag_midnight():
    d = make([{"timestamp": "2025-03-04"}, {"timestamp": "2025-03-05"}])
    assert detect_off_hours(d, CFG).empty


def test_threshold_band():
    d = make([{"amount": 9800.0}, {"amount": 10000.0}, {"amount": 9400.0}])
    assert list(detect_threshold(d, CFG).line_id) == ["E0"]


def test_outlier_needs_enough_history():
    rows = [{"amount": 100.0 + i} for i in range(30)] + [{"amount": 900_000.0}]
    assert list(detect_outliers(make(rows), CFG).line_id) == ["E30"]
    assert detect_outliers(make(rows[-5:]), CFG).empty


def test_control_breaks():
    d = make([{"posted_by": "alice", "approved_by": "alice"},
              {"amount": 50_000.0, "approved_by": None},
              {"amount": 50_000.0, "approved_by": "bob"}])
    f = detect_control_breaks(d, CFG)
    assert set(zip(f.line_id, f.rule)) == {("E0", "self_approved"), ("E1", "missing_approval")}


def test_benford_conforming_vs_fabricated():
    rng = np.random.default_rng(0)
    conforming = np.exp(rng.uniform(np.log(10), np.log(1e6), 5000))  # log-uniform obeys Benford
    _, ok = benford_table(conforming)
    _, bad = benford_table(rng.uniform(7000, 8999, 500))
    assert not ok["fails"] and ok["conformity"] in {"Close conformity", "Acceptable conformity"}
    assert bad["fails"] and bad["conformity"] == "Nonconformity"


def test_normalize_handles_messy_input():
    raw = pd.DataFrame({"Date": ["2025-01-02", "bad", "2025-01-03"], "Amount": ["$1,234.50", "5", "(oops)"]})
    d = normalize_ledger(raw)
    assert len(d) == 1 and d.amount.iloc[0] == 1234.50 and d.line_id.iloc[0].startswith("L")


def test_repeated_entry_numbers_stay_and_lines_are_unique():
    raw = pd.DataFrame({"entry_id": ["A", "A"], "date": ["2025-01-02"] * 2, "amount": [10, 20]})
    out = normalize_ledger(raw)
    assert list(out.entry_id) == ["A", "A"]
    assert out.line_id.is_unique


def test_scoring_combines_rules_and_tiers():
    d = make([{"amount": 5000.0, "approved_by": "alice", "posted_by": "alice",
               "timestamp": "2025-03-08 03:00:00"}] +
             [{"amount": 100.0 + i} for i in range(5)])
    _, _, scored, _notes = analyze(d, CFG)
    top = scored.iloc[0]
    assert top.n_rules >= 3 and top.risk_tier == "High" and 0 < top.risk_score < 1


def test_clean_ledger_produces_no_flags():
    d = make([{"amount": 100.0 + i * 7.31, "timestamp": f"2025-03-{4 + i % 3:02d} 10:00:00"} for i in range(10)])
    _, flags, scored, _notes = analyze(d, CFG)
    assert flags.empty and scored.empty


def test_template_note_is_cautious_and_complete():
    d = make([{"amount": 9900.0}] + [{"amount": 100.0 + i} for i in range(3)])
    _, _, scored, _notes = analyze(d, CFG)
    note = template_note(scored.iloc[0])
    assert "E0" in note and "not a conclusion that anything is wrong" in note and "fraud" not in note.lower() and "approval" in note


def test_generator_is_deterministic_and_truth_aligned():
    a, ta = generate_ledger(2000, seed=7)
    b, tb = generate_ledger(2000, seed=7)
    assert a.equals(b) and ta.equals(tb)
    assert len(a) == 2000 and a.line_id.is_unique and set(ta.line_id) == set(a.line_id)
    assert (ta.injected_type != "clean").sum() > 0


def test_end_to_end_recall_and_false_positives():
    ledger, truth = generate_ledger(5000, seed=1)
    _, flags, scored, _notes = analyze(ledger, CFG)
    _, s = evaluate(truth, flags, scored)
    assert s["any_flag"]["recall"] > 0.9
    assert s["any_flag"]["false_positive_rate"] < 0.02


def test_generator_handles_small_ledgers_and_zero_fraud():
    small, t1 = generate_ledger(1000, seed=3)
    clean, t2 = generate_ledger(500, seed=3, fraud_rate=0.0)
    assert len(small) == 1000 and len(clean) == 500 and (t2.injected_type == "clean").all()


def test_parentheses_are_negative_and_debit_credit_nets():
    signed = normalize_ledger(pd.DataFrame({
        "date": ["2025-02-04"], "amount": ["(450.25)"], "entry_id": ["JE-10"],
    }))
    assert signed.amount.iloc[0] == -450.25
    journal = normalize_ledger(pd.DataFrame({
        "date": ["2025-02-03", "2025-02-03"],
        "entry_id": ["JE-9", "JE-9"],
        "debit": [1200, 0],
        "credit": [0, 1200],
        "account": ["64100", "21000"],
    }))
    assert journal.attrs["amount_mode"] == "debit_credit"
    assert abs(journal.groupby("entry_id").amount.sum().iloc[0]) < 0.01


def test_recurring_round_amount_is_not_flagged():
    rows = []
    for month in range(1, 6):
        rows.append({"amount": 12000.0, "timestamp": f"2025-{month:02d}-03 09:00:00", "account": "63100  Rent Expense"})
    rows.append({"amount": 8000.0, "timestamp": "2025-06-03 09:00:00", "account": "68100  Marketing"})
    flagged = detect_round_numbers(make(rows), CFG)
    assert list(flagged.line_id) == [f"E{len(rows) - 1}"]


def test_keyword_and_blank_description():
    from ledgerguard.detectors import detect_blank_description, detect_keywords
    d = make([
        {"description": "Plug to balance the accrual per management", "amount": 1500},
        {"description": "Monthly rent, 400 West Hubbard", "amount": 1500},
        {"description": ".", "amount": 900},
    ])
    assert list(detect_keywords(d, CFG).line_id) == ["E0"]
    assert list(detect_blank_description(d, CFG).line_id) == ["E2"]


def test_out_of_balance_flags_the_broken_journal_only():
    from ledgerguard.detectors import detect_out_of_balance
    rows = []
    for i in range(12):
        rows.append({"entry_id": f"J{i}", "amount": 100.0, "account": "Expense"})
        rows.append({"entry_id": f"J{i}", "amount": -100.0, "account": "Payable"})
    rows.append({"entry_id": "BAD", "amount": 500.0, "account": "Expense"})
    rows.append({"entry_id": "BAD", "amount": -200.0, "account": "Payable"})
    raw = pd.DataFrame(rows)
    raw["date"] = "2025-04-10 11:00:00"
    raw["posted_by"] = "j.reid"
    raw["approved_by"] = "l.brooks"
    journal = normalize_ledger(raw)
    flagged = detect_out_of_balance(journal, CFG)
    assert set(flagged.line_id) == set(journal.loc[journal.entry_id == "BAD", "line_id"])
