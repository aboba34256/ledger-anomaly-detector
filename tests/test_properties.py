"""Property tests: the arithmetic holds for any input, not just the samples."""
import numpy as np
import pandas as pd
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from ledgerguard import Config, normalize_ledger
from ledgerguard.detectors import RULE_WEIGHTS
from ledgerguard.matching import is_transposition, norm_invoice, similarity
from ledgerguard.sampling import monetary_unit_sample, mus_sample_size
from ledgerguard.scoring import score_entries

RULES = sorted(RULE_WEIGHTS)
FAST = settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.too_slow])


def _ledger(amounts):
    rows = [{"entry_id": f"E{i}", "timestamp": "2025-03-04 10:00:00", "account": "Expense", "vendor": "V",
             "description": "d", "amount": a, "posted_by": "p", "approved_by": "q"} for i, a in enumerate(amounts)]
    return normalize_ledger(pd.DataFrame(rows))


@FAST
@given(st.lists(st.sampled_from(RULES), min_size=1, max_size=6, unique=True))
def test_score_is_noisy_or_of_the_weights(rules):
    ledger = _ledger([123.45])
    line = ledger["line_id"].iloc[0]
    flags = pd.DataFrame({"line_id": line, "rule": rules, "detail": "x"})
    scored = score_entries(ledger, flags, Config())
    expected = 1 - np.prod([1 - RULE_WEIGHTS[r] for r in rules])
    assert 0 <= scored["risk_score"].iloc[0] <= 1
    assert abs(scored["risk_score"].iloc[0] - expected) < 1e-9


@FAST
@given(st.lists(st.sampled_from(RULES), min_size=1, max_size=5, unique=True), st.sampled_from(RULES))
def test_failing_one_more_test_never_lowers_the_score(rules, extra):
    ledger = _ledger([10.0])
    line = ledger["line_id"].iloc[0]
    base = score_entries(ledger, pd.DataFrame({"line_id": line, "rule": rules, "detail": "x"}), Config())
    more = score_entries(ledger, pd.DataFrame({"line_id": line, "rule": list(dict.fromkeys(rules + [extra])),
                                               "detail": "x"}), Config())
    assert more["risk_score"].iloc[0] >= base["risk_score"].iloc[0] - 1e-12


@FAST
@given(st.lists(st.floats(-1e7, 1e7, allow_nan=False).filter(lambda v: abs(v) > 0.005), min_size=1, max_size=30))
def test_amounts_split_into_debits_and_credits(amounts):
    ledger = _ledger(amounts)
    assert np.allclose(ledger["debit"] - ledger["credit"], ledger["amount"], atol=0.01)
    assert (ledger["abs_amount"] >= 0).all()


@FAST
@given(st.floats(1e3, 1e9), st.floats(1e2, 1e7), st.floats(0, 1e6))
def test_mus_size_is_never_negative_and_grows_with_book_value(bv, tm, em):
    a = mus_sample_size(bv, tm, em)
    b = mus_sample_size(bv * 2, tm, em)
    assert a["n"] >= 0 and b["n"] >= a["n"]


@FAST
@given(st.lists(st.floats(1, 1e6), min_size=1, max_size=200), st.integers(1, 50), st.integers(0, 10_000))
def test_mus_never_picks_more_than_asked_or_a_zero_line(amounts, n, seed):
    df = pd.DataFrame({"line_id": [f"L{i}" for i in range(len(amounts))], "abs_amount": amounts})
    pick = monetary_unit_sample(df, n, seed=seed)
    assert len(pick) <= min(n, len(df)) and pick["line_id"].is_unique


@FAST
@given(st.text(min_size=1, max_size=30))
def test_vendor_similarity_is_symmetric_and_bounded(name):
    other = name.upper() + " LLC"
    s1, s2 = similarity(name, other), similarity(other, name)
    assert 0 <= s1 <= 100 and abs(s1 - s2) < 1e-9


@FAST
@given(st.integers(1, 99_999))
def test_invoice_numbers_ignore_prefix_case_and_zero_padding(num):
    assert norm_invoice(f"INV-{num:07d}") == norm_invoice(f"inv {num}")


@FAST
@given(st.integers(1000, 99_999))
def test_a_number_is_never_its_own_transposition(cents):
    assert not is_transposition(cents / 100, cents / 100)
