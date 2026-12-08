"""Command line: python -m ledgerguard.cli journal.csv --out flagged.csv"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import Config
from .digits import benford_table
from .report import flagged_frame, workbook_bytes
from .scoring import analyze


def _read(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def main() -> None:
    parser = argparse.ArgumentParser(description="Flag journal lines in a CSV or Excel export")
    parser.add_argument("path")
    parser.add_argument("--out", default="flagged_entries.csv")
    parser.add_argument("--report", default="", help="Also write an Excel workbook to this path")
    parser.add_argument("--approval-limit", type=float, default=10_000)
    args = parser.parse_args()
    source = Path(args.path)
    cfg = Config(approval_limit=args.approval_limit)
    ledger, _flags, scored, notes = analyze(_read(source), cfg)
    frame = flagged_frame(scored)
    frame.to_csv(args.out, index=False)
    if args.report:
        Path(args.report).write_bytes(workbook_bytes(ledger, _flags, scored, cfg, notes, source.name))
    _table, stats = benford_table(ledger["abs_amount"])
    high = int((scored["risk_tier"] == "High").sum()) if len(scored) else 0
    print(f"{len(ledger):,} lines analysed, {len(scored):,} flagged ({high:,} high) -> {args.out}")
    print(f"Benford first digit: {stats['conformity']} (MAD {stats['mad']:.4f})")
    for note in notes:
        print(f"- {note}")


if __name__ == "__main__":
    main()
