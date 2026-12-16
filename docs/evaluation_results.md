# Evaluation results

Each figure is the mean over 20 synthetic journals of 5,000 lines per difficulty, with a 95% confidence interval across journals in brackets. About 3% of lines are planted. The journals are double-entry extracts for a fictional manufacturer, Hartwell Components.

Synthetic is not real. The plants were written by the same person who wrote the tests, so these rates are an upper bound on what a real ledger will show. Treat them as a regression check, not as a field accuracy.

Easy has no protected look-alikes (recurring rent, routine weekend closes). Standard adds them. Hard adds re-keyed duplicates under variant vendor names, a split purchase near the limit and a clean preparer who closes every month on a Saturday.

## Overall, any flag

| Difficulty | Recall | Precision | False-positive rate | Precision at 100 | PR-AUC |
|---|---:|---:|---:|---:|---:|
| Easy | 95.5% (94.2% to 96.8%) | 96.5% (96.1% to 96.9%) | 0.11% (0.09% to 0.12%) | 95% (95% to 96%) | 0.912 (0.899 to 0.925) |
| Standard | 95.9% (94.9% to 96.9%) | 96.7% (96.4% to 96.9%) | 0.10% (0.09% to 0.11%) | 95% (95% to 96%) | 0.943 (0.933 to 0.952) |
| Hard | 96.0% (95.0% to 97.0%) | 96.4% (96.0% to 96.7%) | 0.12% (0.11% to 0.13%) | 95% (94% to 96%) | 0.940 (0.929 to 0.951) |

## By alert level (standard)

| Level | Recall | Precision |
|---|---:|---:|
| Any flag | 95.9% (94.9% to 96.9%) | 96.7% (96.4% to 96.9%) |
| Medium or higher | 50.1% (49.2% to 50.9%) | 98.8% (98.3% to 99.4%) |
| High | 4.7% (4.4% to 5.0%) | 100.0% (100.0% to 100.0%) |

## Confusion matrix (standard, any flag, summed over journals)

| | Flagged | Not flagged |
|---|---:|---:|
| Planted | 2,896 | 124 |
| Clean | 100 | 96,880 |

## Precision at k (standard)

The share of planted lines among the k highest-scored lines, which is what a reviewer working down the queue sees.

| k | Precision |
|---:|---:|
| 50 | 100% (100% to 100%) |
| 100 | 95% (95% to 96%) |
| 200 | 72% (72% to 73%) |

## By test (standard)

| Test | Planted per file | Flagged per file | Recall | Precision |
|---|---:|---:|---:|---:|
| Posted after the period | 4.0 | 4.0 | 100% | 100% |
| Vendor digit pattern | 30.0 | 23.6 | 79% | 100% |
| Blank description | 2.0 | 2.0 | 100% | 100% |
| Duplicate amount | 4.0 | 5.3 | 100% | 80% |
| Repeated ending digit | 40.0 | 40.0 | 100% | 100% |
| Model outlier (ensemble) | 0.0 | 1.0 | n/a | 100% |
| Description keyword | 4.0 | 4.0 | 100% | 100% |
| Manual entry to cash | 4.0 | 4.0 | 100% | 100% |
| Missing approval | 4.0 | 4.0 | 100% | 100% |
| New account for this preparer | 2.0 | 3.0 | 100% | 67% |
| Off-hours posting | 4.0 | 4.8 | 100% | 88% |
| Entry out of balance | 4.0 | 4.0 | 100% | 100% |
| Unusual amount for account | 5.0 | 5.1 | 100% | 99% |
| Period-end manual entry | 4.0 | 4.0 | 100% | 100% |
| Seldom-used account | 4.0 | 4.0 | 100% | 100% |
| Reversal | 4.0 | 4.0 | 100% | 100% |
| Round amount | 4.0 | 4.4 | 100% | 93% |
| Amount far above the vendor's next invoice | 2.0 | 2.0 | 100% | 100% |
| Preparer approved own entry | 6.0 | 6.0 | 100% | 100% |
| Gap in entry numbers | 2.0 | 2.0 | 100% | 100% |
| Possible split | 6.0 | 6.0 | 100% | 100% |
| Just under approval limit | 6.0 | 6.0 | 100% | 100% |
| Unusual account pairing | 2.0 | 2.0 | 100% | 100% |
| Unusual preparer | 4.0 | 4.0 | 100% | 100% |

## Tier cut-offs

Calibrated on held-out journals (different seeds from the ones above). High is the lowest score whose pooled precision stays at or above 99%. Medium stays at or above 95%.

- Suggested High cut-off: 0.42
- Suggested Medium cut-off: 0.2
- In use: High 0.65, Medium 0.40. The app keeps these until the suggestion is reviewed; the cut-offs are adjustable on the engagement setup page.

Model outliers have no planted label. Their precision is the share of their hits that were planted as something else.
