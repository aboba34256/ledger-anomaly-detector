"""Tests for the explore, flow, year-end, aging, misstatement and request modules."""
import pandas as pd
import pytest

from ledgerguard import Config, analyze, generate_ledger
from ledgerguard import explore, flows, misstatements as ms, yearend
from ledgerguard.accounts import account_kind
from ledgerguard.aging import aging
from ledgerguard.requests import request_list
from ledgerguard.sampling import key_items


@pytest.fixture(scope="module")
def sample():
    raw, _ = generate_ledger(4000, 3)
    ledger, flags, scored, _ = analyze(raw, Config())
    return ledger, flags, scored


def _book(rows):
    """A tiny ledger from (entry, day, account, amount, who, description) rows."""
    out = []
    for i, (entry, day, account, amount, who, text) in enumerate(rows):
        number, _, name = account.partition("  ")
        out.append({"line_id": f"L{i}", "entry_id": entry, "timestamp": pd.Timestamp(day), "account": account,
                    "account_number": number, "account_name": name, "amount": float(amount),
                    "abs_amount": abs(float(amount)), "posted_by": who, "description": text, "vendor": "",
                    "source": "GJ", "date": day, "reference": f"R-{entry}", "approved_by": "", "post_timestamp": pd.Timestamp(day)})
    return pd.DataFrame(out)


def test_accounts_are_sorted_into_kinds():
    assert account_kind("69900", "Suspense") == "suspense"
    assert account_kind("20100", "Accounts Payable") == "liability"
    assert account_kind("40100", "Product Revenue") == "revenue"
    assert account_kind("60500", "Office Supplies Expense") == "expense"
    assert account_kind("10100", "Cash - Operating") == "asset"


@pytest.mark.parametrize("query,hit,miss", [
    ("4999", 4999.40, 5000.0), ("4,999.50", 4999.50, 4999.40), (">10000", 10000.01, 10000.0),
    ("<=500", 500.0, 500.01), ("1,000 to 5,000", 2500.0, 5000.01),
])
def test_amount_queries(query, hit, miss):
    test = explore.parse_amount_query(query)
    assert bool(test(pd.Series([hit])).iloc[0]) and not bool(test(pd.Series([miss])).iloc[0])
    assert explore.parse_amount_query("rent") is None


def test_find_account_and_party_views_agree(sample):
    ledger, _, scored = sample
    vendor = ledger["vendor"].dropna().loc[lambda s: s != ""].value_counts().index[0]
    found = explore.find(ledger, scored, vendor)
    assert found["total"] >= (ledger["vendor"] == vendor).sum()
    party = explore.party_detail(ledger, scored, vendor)
    assert len(party["lines"]) == (ledger["vendor"] == vendor).sum()
    account = ledger["account"].value_counts().index[0]
    detail = explore.account_detail(ledger, scored, account)
    lines = ledger.loc[ledger["account"] == account]
    assert detail["lines"]["running_balance"].iloc[-1] == pytest.approx(lines["amount"].sum())


def test_summaries_add_back_to_the_ledger(sample):
    ledger, _, scored = sample
    table = explore.summarize(ledger, scored, ["month"])
    assert table["share"].sum() == pytest.approx(1.0, abs=0.01)
    groups, singles = explore.description_groups(ledger, scored)
    assert explore.description_pattern("Invoice 10442 March") == explore.description_pattern("Invoice 99 March")
    assert len(groups) and singles is not None


def test_a_path_through_suspense_is_found():
    led = _book([
        ("E1", "2025-06-02", "10100  Cash - Operating", -2500, "ana", "move"),
        ("E1", "2025-06-02", "69900  Suspense", 2500, "ana", "move"),
        ("E2", "2025-06-04", "69900  Suspense", -2500, "ana", "clear"),
        ("E2", "2025-06-04", "60500  Consulting Expense", 2500, "ana", "clear"),
        ("E3", "2025-09-01", "10100  Cash - Operating", -900, "bo", "park"),
        ("E3", "2025-09-01", "69900  Suspense", 900, "bo", "park"),
    ])
    paths = flows.three_account_paths(led, ["69900  Suspense"])
    assert len(paths) == 1 and paths.loc[0, "same_person"]
    assert paths.loc[0, "from"].startswith("10100") and paths.loc[0, "to"].startswith("60500")
    parked = flows.parked_items(led, "2025-12-31", ["69900  Suspense"])
    assert parked["amount"].tolist() == [900.0]


def test_revenue_debits_without_a_reason_are_wrong_side():
    led = _book([
        ("E1", "2025-03-01", "40100  Product Revenue", 800, "cy", "adjust"),
        ("E1", "2025-03-01", "10100  Cash - Operating", -800, "cy", "adjust"),
        ("E2", "2025-03-02", "40100  Product Revenue", 300, "cy", "customer return"),
        ("E2", "2025-03-02", "11000  Accounts Receivable", -300, "cy", "customer return"),
    ])
    assert flows.wrong_side(led)["entry_id"].tolist() == ["E1"]


def test_late_manual_entries_that_lift_profit():
    led = _book([
        ("E1", "2025-12-30", "11000  Accounts Receivable", 50_000, "di", "year end adj"),
        ("E1", "2025-12-30", "40100  Product Revenue", -50_000, "di", "year end adj"),
        ("E2", "2025-11-01", "11000  Accounts Receivable", 7_000, "di", "sale"),
        ("E2", "2025-11-01", "40100  Product Revenue", -7_000, "di", "sale"),
    ])
    led["source"] = ["GJ", "GJ", "AR", "AR"]
    scored = led.assign(risk_score=0.0, risk_tier="Low")
    boosts = yearend.profit_boosts(led, scored, "2025-12-31", days=10)
    assert boosts["entry_id"].tolist() == ["E1"]
    window = yearend.cutoff_window(led, "2025-12-31", days=5)
    assert set(window["entry_id"]) == {"E1"}


def test_aging_applies_payments_oldest_first():
    led = _book([
        ("B1", "2025-01-10", "20100  Accounts Payable", -1000, "ap", "bill"),
        ("B1", "2025-01-10", "60500  Consulting Expense", 1000, "ap", "bill"),
        ("B2", "2025-11-20", "20100  Accounts Payable", -400, "ap", "bill"),
        ("B2", "2025-11-20", "60500  Consulting Expense", 400, "ap", "bill"),
        ("P1", "2025-12-01", "20100  Accounts Payable", 1000, "ap", "payment"),
        ("P1", "2025-12-01", "10100  Cash - Operating", -1000, "ap", "payment"),
    ])
    led["vendor"] = "Acme Supply"
    result = aging(led, "payables", "2025-12-31")
    assert result["open_total"] == pytest.approx(400)
    assert result["open_items"]["bucket"].tolist() == ["31 to 60"]


def test_misstatement_projection_and_verdict():
    items = ms.frame([
        {"id": 1, "line_id": "L1", "book": 50_000, "audited": 45_000, "kind": "Factual", "from_sample": True},
        {"id": 2, "line_id": "L2", "book": 2_000, "audited": 1_500, "kind": "Factual", "from_sample": True},
        {"id": 3, "line_id": "L3", "book": 900, "audited": 880, "kind": "Judgmental", "from_sample": False},
    ])
    result = ms.mus_evaluation(items, interval=20_000, confidence=0.95)
    assert result["known"] == pytest.approx(5_000)
    assert result["projected"] == pytest.approx(5_000 + 0.25 * 20_000)
    assert result["upper_limit"] == pytest.approx(3.0 * 20_000 + 0.25 * 20_000 * 1.75 + 5_000)
    verdict = ms.summary(items, overall=100_000, performance=75_000, trivial=100,
                         projected_from_sample=result["projected"])
    assert verdict["tone"] == "low" and verdict["below_trivial"] == 1
    assert ms.summary(items, 10_000, 7_500, 100, result["projected"])["tone"] == "high"


def test_requests_and_key_items(sample):
    ledger, flags, scored = sample
    high = scored.loc[scored["risk_tier"] == "High", "line_id"].head(5)
    table = request_list(ledger, scored, flags, high, owner="Controller", due="2026-01-20")
    assert len(table) == ledger.loc[ledger["line_id"].isin(high), "entry_id"].nunique()
    assert table["please_provide"].str.len().min() > 0
    big = key_items(ledger, 50_000)
    assert (big["abs_amount"] >= 50_000).all() and key_items(ledger, 0).empty
