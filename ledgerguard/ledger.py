"""Read a general-ledger export and return one row per line.

Uploads are not written anywhere. Callers pass a DataFrame they already read
from memory. ``coerce_ledger`` accepts either our column names or a raw export
with a mapping from :func:`suggest_mapping`.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Field we store -> headers we recognise, most specific first.
ALIASES: dict[str, tuple[str, ...]] = {
    "date": ("date", "effective_date", "transaction_date", "trans_date", "je_date",
             "doc_date", "document_date", "gl_date", "txn_date", "timestamp"),
    "post_date": ("posting_date", "post_date", "posted_date", "entered_date",
                  "created_date", "create_date"),
    "debit": ("debit", "debit_amount", "dr", "debits"),
    "credit": ("credit", "credit_amount", "cr", "credits"),
    "amount": ("amount", "amt", "net_amount", "line_amount", "signed_amount", "net", "value"),
    "account": ("account_number", "account_no", "account_code", "gl_account", "gl_acct",
                "acct_no", "acct", "account"),
    "account_name": ("account_name", "account_description", "acct_name", "gl_account_name",
                     "account_desc"),
    "entry_id": ("entry_id", "je_number", "journal_number", "document_number", "doc_number",
                 "doc_no", "journal_id", "voucher_number", "transaction_number"),
    "line_id": ("line_id", "line_number", "je_line", "line"),
    "description": ("description", "line_description", "memo", "line_memo", "narration",
                    "explanation", "details"),
    "posted_by": ("posted_by", "prepared_by", "preparer", "created_by", "entered_by",
                  "user_id", "user", "originator"),
    "approved_by": ("approved_by", "approver", "reviewed_by", "authorized_by"),
    "vendor": ("vendor_name", "vendor", "supplier", "payee", "customer_name", "customer",
               "counterparty"),
    "source": ("source", "je_source", "source_code", "journal_type", "entry_type", "origin",
               "module"),
    "reference": ("reference", "invoice_number", "invoice_no", "invoice", "ref", "ext_ref"),
    "approval_date": ("approval_date", "approved_date", "approved_on", "approval_timestamp",
                      "approved_at", "approval_time"),
    "currency": ("currency", "currency_code", "curr", "transaction_currency", "doc_currency"),
}

FIELDS = tuple(ALIASES)
_MISSING = {"", "nan", "none", "nat", "<na>", "null"}


def norm_header(name) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_")


def parse_amount(series: pd.Series) -> pd.Series:
    """Parse 1234.5, '$1,234.50', and '(1,234.50)' (parentheses mean negative)."""
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_numeric(series, errors="coerce")
    s = series.astype(str).str.strip()
    blank = s.str.lower().isin(_MISSING) | series.isna()
    neg = s.str.match(r"^[(].*[)]$").fillna(False)
    cleaned = s.str.replace(r"[$€£,\s]", "", regex=True).str.replace(r"[()]", "", regex=True)
    num = pd.to_numeric(cleaned, errors="coerce")
    num = num.mask(neg, -num.abs())
    return num.mask(blank)


def suggest_mapping(columns) -> dict[str, str | None]:
    """Map each of our fields to a source column, or None."""
    lookup: dict[str, str] = {}
    for col in columns:
        lookup.setdefault(norm_header(col), col)
    mapping = {field: None for field in FIELDS}
    used: set[str] = set()
    for field, aliases in ALIASES.items():
        for alias in aliases:
            src = lookup.get(alias)
            if src and src not in used:
                mapping[field] = src
                used.add(src)
                break
    return mapping


def validate_mapping(mapping: dict) -> list[str]:
    errors = []
    if not mapping.get("date"):
        errors.append("Map a date column. Each line needs an effective date.")
    has_amount = bool(mapping.get("amount"))
    has_debit = bool(mapping.get("debit"))
    has_credit = bool(mapping.get("credit"))
    if has_debit != has_credit:
        errors.append("Debit and credit have to be mapped together. Or map a single amount column instead.")
    if not has_amount and not (has_debit and has_credit):
        errors.append("Map an amount column, or both a debit column and a credit column.")
    used: dict[str, list[str]] = {}
    for field, src in mapping.items():
        if src:
            used.setdefault(src, []).append(field.replace("_", " "))
    for src, fields in used.items():
        if len(fields) > 1:
            errors.append(f"Column '{src}' is mapped to {', '.join(fields)}. Use each column once.")
    return errors


def apply_mapping(df: pd.DataFrame, mapping: dict) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for field, src in mapping.items():
        if src and src in df.columns:
            out[field] = df[src].to_numpy()
    return out


def _text(series: pd.Series) -> pd.Series:
    s = series.astype(str).str.strip()
    return s.mask(s.str.lower().isin(_MISSING) | series.isna())


def _clean_id(series: pd.Series) -> pd.Series:
    """Strip ids. Excel often reads 1042 as 1042.0."""
    s = _text(series)

    def one(v):
        if not isinstance(v, str):
            return v
        if re.fullmatch(r"\d+\.0+", v):
            return v.split(".", 1)[0]
        return v

    return s.map(one)


def normalize_ledger(df: pd.DataFrame) -> pd.DataFrame:
    """Clean a frame that already uses our field names (or the obvious ones)."""
    d = df.copy()
    d.columns = [norm_header(c) for c in d.columns]
    notes: list[str] = []
    rows_in = len(d)

    if "date" not in d.columns and "timestamp" in d.columns:
        d["date"] = d["timestamp"]
    if "date" not in d.columns:
        raise ValueError("No date column found. Map the effective date and run the tests again.")

    timestamps = pd.to_datetime(d["date"], errors="coerce")
    bad_date = timestamps.isna()

    has_dc = "debit" in d.columns and "credit" in d.columns
    has_amount = "amount" in d.columns
    if not has_dc and not has_amount:
        raise ValueError("No amount column found. Map amount, or map both debit and credit.")

    if has_dc:
        debit_raw = parse_amount(d["debit"])
        credit_raw = parse_amount(d["credit"])
        bad_amount = debit_raw.isna() & credit_raw.isna()
        debit = debit_raw.fillna(0.0)
        credit = credit_raw.fillna(0.0)
        amount = debit - credit
        abs_amount = debit.clip(lower=0) + credit.clip(lower=0)
        zero = bad_amount | ((debit == 0) & (credit == 0))
        amount_mode = "debit_credit"
    else:
        amount = parse_amount(d["amount"])
        bad_amount = amount.isna()
        abs_amount = amount.abs()
        # A signed amount still reads as a debit or a credit on the workpapers.
        debit = amount.clip(lower=0)
        credit = (-amount).clip(lower=0)
        zero = bad_amount | (amount == 0)
        amount_mode = "signed"

    keep = ~bad_date & ~bad_amount & ~zero
    dropped_date = int((bad_date & ~bad_amount).sum())
    dropped_amount = int((bad_amount & ~bad_date).sum())
    dropped_both = int((bad_date & bad_amount).sum())
    dropped_zero = int((zero & ~bad_date & ~bad_amount).sum())
    if dropped_date or dropped_amount or dropped_both:
        notes.append(
            f"Dropped {dropped_date + dropped_amount + dropped_both:,} of {rows_in:,} rows "
            f"({dropped_date:,} unreadable dates, {dropped_amount:,} unreadable amounts, "
            f"{dropped_both:,} missing both)."
        )
    if dropped_zero:
        notes.append(f"Dropped {dropped_zero:,} rows with a zero amount.")
    if rows_in and (dropped_date + dropped_amount + dropped_both) / rows_in > 0.25:
        notes.append("More than a quarter of the rows did not parse. Check the date and amount mapping.")
    if not keep.any():
        raise ValueError("No usable rows. Every row was missing a readable date or a readable amount.")

    d = d.loc[keep].reset_index(drop=True)
    timestamps = timestamps.loc[keep].reset_index(drop=True)
    amount = amount.loc[keep].reset_index(drop=True)
    abs_amount = abs_amount.loc[keep].reset_index(drop=True)
    debit = debit.loc[keep].reset_index(drop=True)
    credit = credit.loc[keep].reset_index(drop=True)

    def take(col):
        if col not in d.columns:
            return pd.Series(np.nan, index=d.index, dtype=object)
        return _clean_id(d[col]).reset_index(drop=True)

    had_line_id = "line_id" in d.columns
    fallback_ids = pd.Series([f"L{i + 1:06d}" for i in range(len(d))])
    entry_id = take("entry_id")
    entry_missing = int(entry_id.notna().sum()) == 0
    if entry_missing:
        entry_id = fallback_ids.copy()
    else:
        entry_id = entry_id.where(entry_id.notna(), fallback_ids).astype(str)

    supplied_line = take("line_id") if had_line_id else pd.Series(np.nan, index=d.index)
    if had_line_id and supplied_line.notna().all() and supplied_line.astype(str).is_unique:
        line_id = supplied_line.astype(str)
    elif entry_id.is_unique:
        # A one-line register has nothing else to identify the row by.
        line_id = entry_id.astype(str).copy()
        if had_line_id:
            notes.append("Line numbers were missing or repeated, so the entry number is used as the line id.")
    else:
        line_id = pd.Series([f"L{i + 1:06d}" for i in range(len(d))])
        if had_line_id:
            notes.append("Line numbers were missing or repeated, so new line ids were assigned.")

    if entry_missing:
        notes.append(
            "No entry number was mapped. Each line is its own entry, so the balance test and "
            "the gap test do not apply."
        )

    acct_no = take("account")
    acct_name = take("account_name")
    both = acct_no.notna() & acct_name.notna()
    display = acct_no.copy()
    display = display.mask(both, acct_no.fillna("") + "  " + acct_name.fillna(""))
    display = display.mask(acct_no.isna() & acct_name.notna(), acct_name)

    post_ts = pd.to_datetime(d["post_date"], errors="coerce") if "post_date" in d.columns else pd.Series(pd.NaT, index=d.index)
    approval_ts = (pd.to_datetime(d["approval_date"], errors="coerce") if "approval_date" in d.columns
                   else pd.Series(pd.NaT, index=d.index))
    description = take("description").fillna("").astype(str).replace({"nan": ""})

    out = pd.DataFrame({
        "line_id": line_id.astype(str).to_numpy(),
        "entry_id": entry_id.astype(str).to_numpy(),
        "timestamp": timestamps.to_numpy(),
        "post_timestamp": post_ts.to_numpy(),
        "account": display.to_numpy(),
        "account_number": acct_no.to_numpy(),
        "account_name": acct_name.to_numpy(),
        "vendor": take("vendor").to_numpy(),
        "description": description.to_numpy(),
        "source": take("source").to_numpy(),
        "reference": take("reference").to_numpy(),
        "posted_by": take("posted_by").to_numpy(),
        "approved_by": take("approved_by").to_numpy(),
        "amount": amount.to_numpy(dtype=float),
        "abs_amount": abs_amount.to_numpy(dtype=float),
        "debit": debit.to_numpy(dtype=float),
        "credit": credit.to_numpy(dtype=float),
        "approval_timestamp": approval_ts.to_numpy(),
        "currency": take("currency").to_numpy(),
    })
    out["date"] = out["timestamp"].dt.strftime("%Y-%m-%d")
    out["post_date"] = out["post_timestamp"].dt.strftime("%Y-%m-%d")
    out.loc[out["post_timestamp"].isna(), "post_date"] = np.nan
    out.attrs["load_notes"] = notes
    out.attrs["amount_mode"] = amount_mode
    out.attrs["rows_in"] = rows_in
    out.attrs["rows_out"] = len(out)
    return out


def coerce_ledger(df: pd.DataFrame) -> pd.DataFrame:
    """Normalise a raw export, or pass through a frame we already normalised."""
    headers = {norm_header(c) for c in df.columns}
    if {"abs_amount", "line_id", "timestamp"} <= headers:
        out = df.copy()
        out.attrs = dict(df.attrs)
        return out
    mapping = suggest_mapping(list(df.columns))
    errors = validate_mapping(mapping)
    if errors:
        raise ValueError(" ".join(errors))
    return normalize_ledger(apply_mapping(df, mapping))
