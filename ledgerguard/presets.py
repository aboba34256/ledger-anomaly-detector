"""Column presets for common general-ledger exports, and saved mappings.

A preset maps our fields to the headers a system writes by default. Headers
vary by version and by how the report was set up, so the mapping screen still
shows every choice for checking.
"""
from __future__ import annotations

import json

PRESETS: dict[str, dict[str, list[str]]] = {
    "QuickBooks Online: Journal report": {
        "date": ["Date", "Transaction date"],
        "entry_id": ["Num", "No.", "Transaction number"],
        "source": ["Transaction Type", "Transaction type"],
        "vendor": ["Name"],
        "description": ["Memo/Description", "Memo", "Description"],
        "account": ["Account #", "Account number", "Account"],
        "account_name": ["Account name", "Account full name"],
        "debit": ["Debit"],
        "credit": ["Credit"],
        "posted_by": ["Created By", "Last modified by"],
        "post_date": ["Create Date", "Created"],
    },
    "NetSuite: saved search (Transaction, Main Line = F)": {
        "date": ["Date"],
        "post_date": ["Date Created"],
        "entry_id": ["Document Number", "Internal ID"],
        "line_id": ["Line ID", "Line Unique Key"],
        "source": ["Type"],
        "vendor": ["Name", "Entity"],
        "description": ["Memo", "Memo (Main)"],
        "account": ["Account: Number", "Account Number", "Account"],
        "account_name": ["Account: Name", "Account Name"],
        "debit": ["Amount (Debit)", "Debit"],
        "credit": ["Amount (Credit)", "Credit"],
        "posted_by": ["Created By", "Created by"],
        "approved_by": ["Approved By", "Next Approver"],
        "reference": ["Reference No.", "Tran ID", "External ID"],
        "currency": ["Currency"],
    },
    "SAP: FBL3N line items": {
        "date": ["Document Date", "Doc. Date"],
        "post_date": ["Entry Date", "Entered on", "Posting Date"],
        "entry_id": ["Document Number", "DocumentNo"],
        "line_id": ["Line item", "Itm"],
        "source": ["Document type", "Type"],
        "vendor": ["Vendor", "Customer", "Account (Vendor/Customer)"],
        "description": ["Text", "Item Text"],
        "account": ["G/L Account", "G/L Acct"],
        "account_name": ["G/L Account Name", "Short Text"],
        "amount": ["Amount in local currency", "Amount in LC", "Amt in loc.cur."],
        "posted_by": ["User Name", "User name", "Entered by"],
        "reference": ["Reference", "Assignment"],
        "currency": ["Local Currency", "LCurr"],
    },
}


def apply_preset(columns, preset: str) -> dict:
    """Mapping for the columns present, using the preset's header names (case-insensitive)."""
    lookup = {str(c).strip().lower(): c for c in columns}
    out = {}
    for field, names in PRESETS.get(preset, {}).items():
        for name in names:
            hit = lookup.get(name.lower())
            if hit is not None and hit not in out.values():
                out[field] = hit
                break
    return out


def detect_preset(columns) -> str | None:
    """The preset whose headers match best, when at least four of them are present."""
    best, best_n = None, 0
    for name in PRESETS:
        n = len(apply_preset(columns, name))
        if n > best_n:
            best, best_n = name, n
    return best if best_n >= 4 else None


def mapping_to_json(mapping: dict, name: str = "") -> str:
    return json.dumps({"name": name, "mapping": {k: v for k, v in mapping.items() if v}}, indent=2)


def mapping_from_json(text: str) -> dict:
    data = json.loads(text)
    return dict(data.get("mapping", data))
