import pandas as pd

from ledgerguard import Config, analyze, suggest_mapping
from ledgerguard.ledger import validate_mapping
from ledgerguard.report import pdf_bytes, workbook_bytes
from ledgerguard.sampling import monetary_unit_sample


def test_suggest_mapping_recognises_an_export_header():
    columns = ["Effective Date", "Posting Date", "JE Number", "GL Account", "Account Name",
               "Debit", "Credit", "Line Description", "Prepared By", "Approver", "Vendor Name", "Source"]
    mapping = suggest_mapping(columns)
    assert mapping["date"] == "Effective Date"
    assert mapping["post_date"] == "Posting Date"
    assert mapping["entry_id"] == "JE Number"
    assert mapping["account"] == "GL Account"
    assert mapping["debit"] == "Debit" and mapping["credit"] == "Credit"
    assert mapping["posted_by"] == "Prepared By"
    assert validate_mapping(mapping) == []


def test_mapping_errors_are_specific():
    errors = validate_mapping({"date": None, "amount": None, "debit": "Debit", "credit": None})
    text = " ".join(errors)
    assert "date" in text.lower()
    assert "Debit" in text or "credit" in text.lower()


def test_workbook_and_pdf_build():
    raw = pd.DataFrame({
        "date": ["2025-03-04 10:00:00", "2025-03-08 11:00:00"],
        "amount": [120.0, 5000.0],
        "account": ["Office supplies", "Marketing"],
        "posted_by": ["j.reid", "j.reid"],
        "approved_by": ["l.brooks", "l.brooks"],
        "description": ["Inv 100 tape", "Round marketing commitment"],
        "vendor": ["Staples", "Hinge"],
    })
    ledger, flags, scored, notes = analyze(raw, Config())
    book = workbook_bytes(ledger, flags, scored, Config(), notes, "sample.csv")
    pdf = pdf_bytes(ledger, flags, scored, Config(), notes, "sample.csv")
    assert book[:2] == b"PK"
    assert pdf[:4] == b"%PDF"


def test_monetary_unit_sample_respects_the_size():
    frame = pd.DataFrame({
        "line_id": [f"L{i}" for i in range(20)],
        "entry_id": [f"E{i}" for i in range(20)],
        "timestamp": pd.date_range("2025-01-01", periods=20, freq="D"),
        "abs_amount": [100.0] * 19 + [5000.0],
    })
    picked = monetary_unit_sample(frame, 5, seed=1)
    assert 1 <= len(picked) <= 5
    assert picked.selections.sum() >= 5 or len(picked) == 5
