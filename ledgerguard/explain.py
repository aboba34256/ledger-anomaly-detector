"""Workpaper notes.

The default note is a template filled from the tests that fired. It does not
call a model, and it does not say anyone committed fraud. If an Anthropic key
is supplied, Claude can draft the same note. Any failure falls back to the template.
"""
from __future__ import annotations

import os

import pandas as pd

FOLLOW_UP = {
    "duplicate": "agree the invoice to the vendor statement and the payment record",
    "round_number": "vouch the support and ask whether the amount is an estimate",
    "off_hours": "ask why it was posted then, and check that the user was on the access log",
    "threshold": "look for a split, or for an invoice written to stay under the approval limit",
    "split": "add the related invoices and see whether they were split to stay under the limit",
    "outlier": "vouch the amount and the account coding to the source document",
    "self_approved": "check whether a second review exists and whether the access rights allow this",
    "missing_approval": "find the approval, or treat the missing approval as a control exception",
    "benford_vendor": "review that party's invoices and confirm the party and the bills are real",
    "period_end": "tie the entry to the period-end support and to the reconciliation",
    "keyword": "read the support behind the description before accepting the entry",
    "reversal": "confirm what the reversal undoes and that the original entry was wrong",
    "out_of_balance": "find the missing line or the typo before the entry is left on the ledger",
    "rare_account": "confirm the account is a real account and that this use of it is expected",
    "unusual_user": "confirm the person normally posts journal entries and was authorised to post this one",
    "new_for_user": "ask why this preparer posted to an account they otherwise do not use",
    "unusual_pairing": "ask what the entry was doing, and whether the debit and credit belong together",
    "backdated": "check the cutoff and whether the entry should have been in the earlier period",
    "manual_cash": "vouch the cash movement to the bank and to the approval",
    "blank_description": "ask for the description and the support. Do not clear a blank line on the amount alone",
    "ending_digit": "scan that preparer's other amounts for estimates and for copied figures",
    "rsf": "vouch the large invoice and compare it with the vendor's normal bills",
    "sequence_gap": "ask accounting for the missing entry numbers and whether any were deleted",
    "isolation": "review the line in context. The score only says it is unlike the rest of the file",
    "cutoff": "agree the sale to shipping documents and confirm which period it belongs in",
    "dormant_party": "confirm the vendor or customer is still active and the amount is supported",
    "near_duplicate": "set the two bills side by side and agree each to its own invoice and payment",
    "new_vendor_large": "review the vendor master change, who set the vendor up, and the support for the first bill",
    "first_weekend": "ask the preparer about the post and check the access log for that login",
    "manual_sensitive": "agree the entry to support and confirm why it was not posted through the subledger",
    "terse_description": "ask for a fuller description and the support behind the amount",
    "unauthorized_preparer": "confirm the person's access and why they posted outside the authorized list",
    "late_approval": "find out why approval came after posting and whether the entry was reviewed",
    "bulk_approval": "ask the approver how the batch was reviewed and pick a few entries to re-perform",
}


def template_note(row: pd.Series) -> str:
    rules = [r.strip() for r in str(row.get("rules", "")).split(",") if r.strip()]
    actions = "; ".join(dict.fromkeys(FOLLOW_UP[r] for r in rules if r in FOLLOW_UP))
    reasons = " ".join(part.strip().rstrip(".") + "." for part in str(row.get("reasons", "")).split(" | ") if part.strip())
    vendor = row.get("vendor")
    who = f" to {vendor}" if isinstance(vendor, str) and vendor else ""
    account = row.get("account")
    acct = account if isinstance(account, str) and account else "no account"
    amount = abs(float(row.get("abs_amount", row.get("amount", 0)) or 0))
    return (
        f"Line {row['line_id']} on entry {row['entry_id']}, dated {row['date']} "
        f"(${amount:,.2f}{who}, {acct}), is rated {row['risk_tier']} "
        f"({float(row['risk_score']):.2f}). {reasons} "
        f"Next step: {actions}. This is a reason to look, not a conclusion that anything is wrong."
    )


def llm_note(row: pd.Series, api_key: str | None = None, model: str | None = None) -> str:
    """Draft the note with Claude. Raises on failure so the caller can fall back."""
    import anthropic

    client = anthropic.Anthropic(api_key=api_key or os.getenv("ANTHROPIC_API_KEY"))
    # Only the flag reasons leave the app: no names, descriptions, vendors or ids.
    keep = ["reasons", "risk_tier", "rules"]
    facts = {}
    for key in keep:
        if key not in row.index:
            continue
        value = row[key]
        facts[key] = None if pd.isna(value) else str(value)
    msg = client.messages.create(
        model=model or os.getenv("ANTHROPIC_MODEL", "claude-sonnet-4-5"),
        max_tokens=300,
        system=(
            "You are an internal auditor writing a short workpaper note about a flagged journal line. "
            "Write 2 to 4 plain sentences: what was flagged, why it is worth a look, and the next step. "
            "Use only the facts provided. Never use the word fraud and never draw a conclusion about intent. "
            "Say the line warrants follow-up."
        ),
        messages=[{"role": "user", "content": f"Flagged line: {facts}"}],
    )
    return "".join(block.text for block in msg.content if getattr(block, "type", "") == "text").strip()


def explain_entry(row: pd.Series, use_llm: bool = False, api_key: str | None = None) -> tuple[str, str]:
    """Return (note, source) where source is 'claude' or 'template'."""
    if use_llm:
        try:
            return llm_note(row, api_key=api_key), "claude"
        except Exception:
            pass
    return template_note(row), "template"
