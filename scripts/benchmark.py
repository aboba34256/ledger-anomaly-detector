"""Time the full test run at several ledger sizes.

    python scripts/benchmark.py --sizes 10000,50000,100000
"""
from __future__ import annotations

import argparse
import time

from ledgerguard import Config, analyze, generate_ledger


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="10000,50000,100000")
    args = parser.parse_args()
    print("| Lines | Generate (s) | Tests and scoring (s) | Lines per second |")
    print("|---:|---:|---:|---:|")
    for n in (int(x) for x in args.sizes.split(",")):
        t0 = time.perf_counter()
        raw, _ = generate_ledger(n, 1)
        t1 = time.perf_counter()
        ledger, *_ = analyze(raw, Config())
        t2 = time.perf_counter()
        print(f"| {len(ledger):,} | {t1 - t0:.1f} | {t2 - t1:.1f} | {len(ledger) / (t2 - t1):,.0f} |", flush=True)


if __name__ == "__main__":
    main()
