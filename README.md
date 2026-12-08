# LedgerGuard

LedgerGuard reads a general ledger and lists the lines we would want to look at first. It is a screening tool for journal-entry testing: duplicates, round amounts, weekend and period-end entries, approval-limit splits, Benford's Law, segregation of duties, and a short list of other tests that show up on a normal audit program. A flag is a reason to look. It is not a finding, and it is not evidence of fraud.

We built it as a portfolio piece. The rules are the ones we can explain in an interview. The score is a formula, not a model we would have to defend as a black box.

The sample journal is Hartwell Components, a fictional manufacturer. Live demo: [ledgerguard-abdullah.streamlit.app](https://ledgerguard-abdullah.streamlit.app/). That demo stays on the previous version until this branch is merged and the Streamlit app is redeployed.

![Overview: counts, tier chart, tests, and months](docs/overview.png)

## Run it

```bash
git clone https://github.com/aboba34256/ledger-anomaly-detector.git
cd ledger-anomaly-detector
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

streamlit run app.py
python -m ledgerguard.cli data/sample_ledger.csv
python -m ledgerguard.generate --n 10000 --seed 1
python -m ledgerguard.evaluation --seeds 5
pip install -r requirements-dev.txt && pytest -q
```

Python 3.10 or newer. The entry point is still `streamlit run app.py`.

## What the tests look for

| Test | What it is looking at |
|---|---|
| Duplicate amount | Same party, account, amount, and sign inside a window, or the same invoice number |
| Round amount | Multiple of the chosen round number, unless that amount already recurs across months |
| Off-hours posting | Weekend, outside the business-hour band, or a US federal holiday |
| Just under approval limit | Inside the band below the approval limit |
| Possible split | Two to four pieces, each near the limit, that together clear it |
| Unusual amount for account | Median and MAD on the log amount, by account |
| Amount far above the vendor's next invoice | Nigrini's relative size factor, default 10 |
| Preparer approved own entry | Same person on both sides, ignoring case |
| Missing approval | At or above the limit, approver blank, and the file does record approvers elsewhere |
| Vendor digit pattern | First-digit MAD well past Nigrini's nonconformity band, on a party whose amounts span a wide range |
| Repeated ending digit | A preparer whose dollar amounts end in 0 far too often |
| Period-end manual entry | Manual source, last few days of the month, over a dollar floor |
| Posted after the period | Posting date in a later month |
| Description keyword | Plug, write-off, to balance, per management, true-up, and a short list like that |
| Blank description | Empty, or filler such as `n/a` |
| Reversal | Same party and account, opposite sign |
| Entry out of balance | Debits do not equal credits, and only when the file otherwise balances |
| Gap in entry numbers | A short break in the numeric sequence |
| Seldom-used account | An account used only a handful of times |
| Unusual preparer | Someone with very few lines in the file |
| New account for this preparer | One posting to an account that person otherwise does not use |
| Unusual account pairing | Two common accounts that almost never share an entry |
| Manual entry to cash | Manual source, cash account, over $1,000 |
| Statistical outlier | Isolation forest, kept only when the amount, the hour, or the account frequency is far from the rest of the file |

Weights and the other cutoffs are in `ledgerguard/detectors.py` and `ledgerguard/config.py`. The sidebar covers the ones you would change on an engagement: approval limit, duplicate window, unusual-amount cutoff, business hours, period-end window, round multiple, holidays, and whether the forest is on.

## The score

```
score = 1 - product of (1 - weight) for each test that fired
```

High starts at 0.65. Medium starts at 0.40. One mild test stays Low. An out-of-balance journal is High on its own. The line detail lists every test, its weight, and the sentence that says why that line fired.

![Flagged lines, review status, and the workpaper note](docs/flagged.png)

## Your own file

Upload a CSV or Excel export. The next screen maps the columns: effective date, posting date, amount or debit and credit, account, entry number, preparer, approver, description, source, and the rest. Unreadable dates and amounts are counted and dropped, and the message says how many.

The template is `data/gl_template.csv`, and the same file downloads from the upload screen. It is a few lines from a normal journal: an AP bill, a cash receipt, a payroll accrual, and the March rent.

The file stays in the browser session. We do not write it to disk, and we do not send it anywhere. The optional Claude draft is the exception: that call happens only if you paste an API key, and the key is not stored. If the call fails, the template note is what you see.

`data/sample_ledger.csv` is the older single-amount file. It still loads.

## Review, lookup, digits, export

Each flagged line has a status: open, reviewed, cleared, or escalated. The reviewer and the note sit on the same row. Those marks live in the session. Download the CSV or the workbook if you need them after you close the tab. A saved review file can be loaded back.

Investigate opens one entry, one account, or one preparer, including the lines that were not flagged.

The digits page is first-digit Benford with Nigrini's MAD bands, the first-two digits that sit furthest from the expected share, and the ones digit of the dollar. Chi-square is shown and not used as the pass/fail. On a large file it rejects almost everything.

![First-digit chart and the ones-digit chart](docs/digits.png)

Export writes the flagged lines to CSV, a workbook (flagged lines, by test, by account, by preparer, the digit tables, and the thresholds), and a two-page PDF summary. There is also a systematic monetary-unit sample. A line larger than the interval can be hit more than once. The selections column counts that.

## Results

Averaged over five synthetic journals of 10,000 lines, about 282 planted lines each. Reproduce with `python -m ledgerguard.evaluation`.

| Alert level | Recall | Precision | False-positive rate | Lines flagged |
|---|---:|---:|---:|---:|
| Any flag | 97.7% | 95.2% | 0.14% | 290 |
| Medium or higher | 56.1% | 98.8% | 0.02% | 160 |
| High | 6.5% | 100% | 0.00% | 18 |

Most individual tests caught every planted line of their own type, at or near 100% precision. Three results are lower, and they are supposed to be:

- Vendor digit pattern recall is 84%. We flag the invoices that carry the over-used leading digit, not every invoice from that vendor.
- Off-hours precision is 48%. The sample includes the controller's Saturday close as ordinary work, and that posts on a weekend.
- Duplicate precision is 80%. The same vendor, account, and amount sometimes repeats inside a week for an ordinary reason.

High is uncommon because most plants are a single test, and a single mild test is not High. The full per-test table is [docs/evaluation_results.md](docs/evaluation_results.md). The background, including AU-C 240 and AS 2401, is [docs/RESEARCH_AND_ROADMAP.md](docs/RESEARCH_AND_ROADMAP.md).

An earlier version of this project reported 98.9% recall. That number was real, and the plants were the same shapes as the seven rules. This file is a harder one. We would not quote 98.9% for the current tool.

On a 100,000-line journal built in the same shape as an upload, `analyze` finished in about 8 seconds on the machine we used for development. That is one data point, not a guarantee.

## Layout

```
app.py                  Streamlit entry point
ledgerguard/config.py   thresholds
ledgerguard/ledger.py   reading, mapping, cleaning
ledgerguard/detectors.py  the tests
ledgerguard/digits.py   Benford and the ones digit
ledgerguard/scoring.py  the score
ledgerguard/explain.py  the workpaper note
ledgerguard/generate.py Hartwell sample
ledgerguard/evaluation.py
ledgerguard/report.py   workbook and PDF
ledgerguard/sampling.py monetary-unit sample
```

## Limits

The tests are rules and one isolation forest that has to name the feature it is reacting to. They will not catch a scheme designed around them. Benford does not belong on payroll, rent, or any other tight range, and we skip parties whose amounts do not span a wide range. A filtered export will have gaps that are not missing entries, so the gap test turns itself off when too many numbers are missing. The holiday list is the US federal calendar. False positives are part of the job: recurring rent is suppressed, and a Saturday close is not.

This is not audit evidence. It does not replace the inquiry, the sample, or vouching the support.

## Redeploying the Streamlit app

The app entry point did not change. After this branch is merged to `main`:

1. Open the existing Streamlit Community Cloud app for this repo.
2. Reboot it, or let the next push to `main` rebuild. The first build will be slower. The new requirements add scikit-learn, openpyxl, fpdf2, and pyarrow, and NumPy is pinned to 2.1.3.
3. Confirm the app comes up on the sample journal. No secrets are required. An Anthropic key, if you want drafted notes, is typed into the session and is not a `secrets.toml` value.

Until that reboot, the public demo still serves the previous version.
