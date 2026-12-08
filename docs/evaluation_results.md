# Evaluation results

Averaged over 5 synthetic journals of 10,000 lines. About 282 lines were planted in each (rate 3%). The journal is a double-entry extract for a fictional manufacturer, Hartwell Components.

Recall is planted lines of that type which the matching test flagged. Precision is flags of that test which were actually planted as that type. A clean line the test also flags counts against precision.

## By test

| Test | Planted | Flagged | True positives | Recall | Precision |
|---|---:|---:|---:|---:|---:|
| Posted after the period | 10.0 | 10.0 | 10.0 | 100% | 100% |
| Vendor digit pattern | 40.0 | 33.6 | 33.6 | 84% | 100% |
| Blank description | 6.0 | 6.0 | 6.0 | 100% | 100% |
| Duplicate amount | 34.0 | 42.8 | 34.0 | 100% | 80% |
| Repeated ending digit | 40.0 | 40.0 | 40.0 | 100% | 100% |
| Statistical outlier | 0.0 | 0.4 | 0.2 | n/a | 50% |
| Description keyword | 10.0 | 10.0 | 10.0 | 100% | 100% |
| Manual entry to cash | 5.0 | 5.0 | 5.0 | 100% | 100% |
| Missing approval | 10.0 | 10.0 | 10.0 | 100% | 100% |
| New account for this preparer | 2.0 | 2.0 | 2.0 | 100% | 100% |
| Off-hours posting | 16.0 | 33.6 | 16.0 | 100% | 48% |
| Entry out of balance | 8.0 | 8.0 | 8.0 | 100% | 100% |
| Unusual amount for account | 11.0 | 11.0 | 11.0 | 100% | 100% |
| Period-end manual entry | 10.0 | 10.0 | 10.0 | 100% | 100% |
| Seldom-used account | 4.0 | 4.0 | 4.0 | 100% | 100% |
| Reversal | 10.0 | 10.0 | 10.0 | 100% | 100% |
| Round amount | 16.0 | 16.4 | 16.0 | 100% | 98% |
| Amount far above the vendor's next invoice | 2.0 | 2.0 | 2.0 | 100% | 100% |
| Preparer approved own entry | 14.0 | 14.0 | 14.0 | 100% | 100% |
| Gap in entry numbers | 2.0 | 2.0 | 2.0 | 100% | 100% |
| Possible split | 6.0 | 6.0 | 6.0 | 100% | 100% |
| Just under approval limit | 14.0 | 14.0 | 14.0 | 100% | 100% |
| Unusual account pairing | 4.0 | 4.0 | 4.0 | 100% | 100% |
| Unusual preparer | 8.0 | 8.0 | 8.0 | 100% | 100% |

## Overall

A planted line counts as caught if any test flagged it. The false-positive rate is clean lines that were flagged, divided by clean lines.

| Alert level | Recall | Precision | False-positive rate | Lines flagged |
|---|---:|---:|---:|---:|
| Any flag | 97.7% | 95.2% | 0.14% | 290 |
| Medium or higher | 56.1% | 98.8% | 0.02% | 160 |
| High | 6.5% | 100.0% | 0.00% | 18 |

Isolation forest has no planted label. Its precision column is the share of its hits that were planted as some other irregularity. Recall is left blank.

These are not field rates. The plants were written to be detectable, and a real ledger will have more ordinary reasons for a round number, a weekend post, or a manual journal.
