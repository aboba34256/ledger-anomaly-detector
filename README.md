# LedgerGuard

LedgerGuard reads a general ledger and ranks the journal entries we would test first under AS 2401 and AU-C 240. It is laid out like an audit binder: plan the engagement, import and check the file, run the tests, review and mark each line, sample, conclude, sign off, and download the binder as Excel and PDF. A flag is a reason to look. It is not a finding, and it is not evidence of fraud.

We built it as a portfolio piece. The rules are the ones we can explain in an interview. The score is a formula, not a model we would have to defend as a black box.

The sample journal is Hartwell Components, a fictional manufacturer. Live demo: [ledgerguard-abdullah.streamlit.app](https://ledgerguard-abdullah.streamlit.app/). That demo stays on the previous version until this branch is merged and the Streamlit app is redeployed.

## The binder

| Ref | Page | What is on it |
|---|---|---|
| | Home | Open the sample (easy, standard or hard), start a new engagement, or pick up a saved review file |
| A-1 | Engagement setup | Client, period, framework (PCAOB or AICPA), materiality calculator, approval limit, authorized preparers, tier cut-offs with a live precision and recall preview |
| A-2 | Import and data quality | Column mapping with QuickBooks, NetSuite and SAP FBL3N presets, saved mappings, a prior-period file, and a data-quality screen |
| A-3 | Completeness | Opening balance plus GL activity agreed to the trial balance, account by account |
| X-1 | Find | One box for an entry number, vendor, account, preparer, word or amount. `4999` finds $4,999.00 to $4,999.99, and `>10000` or `1000-5000` work too |
| X-2 | Account | Every line in one account with a running balance, monthly closing balances, who it trades with and which lines are flagged |
| X-3 | Vendor or customer | Everything with one party: totals by account and month, reused invoice numbers, who posts it, and names that look like it |
| X-4 | Summarize | Totals by month, weekday, source, preparer, account type or risk tier, and descriptions grouped by pattern so the odd one stands out |
| B-1 | JE testing lead | KPIs with deltas against last year, the workflow stepper, a clickable risk heat map, and the top 20 open High lines |
| B-2 | Review queue | Every flagged line with a tickmark, status, reviewer and note. "Expected recurring" stops the same test firing again |
| B-3 | Investigate | One entry, every line, the score built up test by test, and the next step. An optional Claude draft, off by default |
| B-4 | Duplicates | Exact, near, transposed and same-invoice pairs side by side, and vendor names that look like one vendor |
| B-5 | People and patterns | Preparer by approver matrix, manual share by month, posting hours, vendors, numbering gaps |
| B-6 | Digit tests | First, second, first-two and last-two digits with z-scores and Nigrini's MAD bands |
| B-7 | Analytical procedures | Account by month against last year or a three-month average, ratios, DSO, and the change in each test since last year |
| B-8 | Revenue and fraud risk | Revenue checks and the AS 2401 characteristics with the tests that cover each |
| B-9 | Money flows | Which accounts feed which, flows that almost never happen, money that goes in and straight out of a clearing account, items parked in suspense, and debits to revenue or credits to expense with no reason given |
| B-10 | Year end | The cut-off window, late manual entries that raised profit, and recurring entries that skipped a month or jumped |
| B-11 | Payables and receivables aging | Open bills and invoices by party in 30, 60, 90 and 180-day buckets, with payments applied oldest first and balances on the wrong side |
| C-1 | Sampling | Key items over a threshold tested in full, then stratification, MUS sample size, and MUS, random, systematic or 100% of High plus Medium, with the seed logged |
| C-2 | Misstatements | A log of what was found, factual, judgmental or projected, the MUS projection and upper limit, and the total against overall, performance and trivial |
| C-3 | Requests and review notes | A client request list built from the lines you pick, and the review notes left from any page with who raised them and who cleared them |
| C-4 | Conclusion and sign-off | Procedure and conclusion per workpaper, preparer and reviewer sign-off (never the same person), the append-only audit trail, and the binder |
| R-1 | Test library | Every test, the question it asks, its weight and its source |
| R-2 | Accuracy | Averages with 95% intervals over many planted ledgers, and this file's score against its answer key |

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
python -m ledgerguard.evaluation --seeds 20
pip install -r requirements-dev.txt && pytest -q

# optional HTTP API: POST /analyze, GET /sample, POST /export
pip install -r requirements-api.txt && uvicorn api.main:app
```

Python 3.10 or newer. The entry point is still `streamlit run app.py`. The API has its own requirements file so the Streamlit deploy does not change.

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
| Model outlier (ensemble) | Isolation forest, local outlier factor and a small autoencoder, rank-averaged. Kept only when the amount or the hour is far from the rest of the file. Weight capped at 0.30 |
| Near duplicate | Same party within 1.5% and a near-identical invoice, or two adjacent digits swapped |
| Cutoff | Posted just after year end with an effective date before it, or the reverse |
| New vendor, large first invoice | A party's first bill is large against the file |
| First weekend ever | A preparer who has never posted on a weekend does so near the close |
| Manual entry to a sensitive account | Manual source to revenue, suspense or reserves |
| Short description on a large entry | A word or two on a manual entry over the floor |
| Preparer not on the authorized list | Only when the engagement lists the authorized preparers |
| Approved after posting | Approval recorded days after the entry posted |
| Bulk approval | Dozens of approvals by one person inside a few minutes |
| Dormant party | A vendor or customer silent for months, then active |

Weights and the other cutoffs are in `ledgerguard/detectors.py` and `ledgerguard/config.py`. The engagement setup page covers the ones you would change on an engagement, and every weight is logged on the B-1 sheet of the binder. Lines under the clearly trivial threshold are scaled down unless a control test fired, and known recurring items (rent, payroll) are halved on the timing tests.

## The score

```
score = 1 - product of (1 - weight) for each test that fired
```

High starts at 0.65. Medium starts at 0.40. One mild test stays Low. An out-of-balance journal is High on its own. The line detail lists every test, its weight, and the sentence that says why that line fired.

![Flagged lines, review status, and the workpaper note](docs/flagged.png)

## Your own file

Upload a CSV, tab-delimited text, Excel or Parquet export, up to 1 GB. Large CSV files are read with the Arrow reader, which is much faster than Excel for anything over a few hundred thousand lines. The next screen maps the columns: effective date, posting date, amount or debit and credit, account, entry number, preparer, approver, description, source, and the rest. Unreadable dates and amounts are counted and dropped, and the message says how many.

The template is `data/gl_template.csv`, and the same file downloads from the upload screen. It is a few lines from a normal journal: an AP bill, a cash receipt, a payroll accrual, and the March rent.

The file stays in the browser session. We do not write it to disk, and we do not send it anywhere. The optional Claude draft is the exception: that call happens only if you paste an API key, and the key is not stored. If the call fails, the template note is what you see.

`data/sample_ledger.csv` is the older single-amount file. It still loads.

## Review and the record

Marks live in the session. Every change to a mark, a conclusion, a sample or a sign-off is written to an append-only SQLite log that refuses updates and deletes, and that log is the Z-1 sheet of the binder. Save the review file from the sidebar to pick the work up later. The reviewer cannot sign as the preparer.

![First-digit chart and the ones-digit chart](docs/digits.png)

## Results

Mean over 20 synthetic journals of 5,000 lines per difficulty, with a 95% interval across journals. Reproduce with `python -m ledgerguard.evaluation`. The full tables, the confusion matrix, precision at k and each test's recall are in [docs/evaluation_results.md](docs/evaluation_results.md).

| Difficulty | Recall | Precision | False-positive rate | PR-AUC |
|---|---:|---:|---:|---:|
| Easy | 95.5% (94.2 to 96.8) | 96.5% (96.1 to 96.9) | 0.11% | 0.912 |
| Standard | 95.9% (94.9 to 96.9) | 96.7% (96.4 to 96.9) | 0.10% | 0.943 |
| Hard | 96.0% (95.0 to 97.0) | 96.4% (96.0 to 96.7) | 0.12% | 0.940 |

On the standard ledgers the top 50 lines by score were all planted lines. Medium and High together catch half the plants at 98.8% precision; High alone is rare and was always right.

Synthetic is not real. The plants were written by the same person who wrote the tests, so these rates are an upper bound on what a real ledger will show. Treat them as a regression check, not as a field accuracy. The tests also check that recall and precision stay above 85% on fresh ledgers, so a change that breaks a test fails the build.

On a 100,000-line journal, the tests and scoring took about 23 seconds on the machine we used for development (`python scripts/benchmark.py`). That is one data point, not a guarantee.

## Layout

```
app.py                     Streamlit entry point (top menu, binder pages)
views/                     one module per binder section, plus state and charts
assets/style.css           the workpaper look
ledgerguard/config.py      thresholds
ledgerguard/engagement.py  client, period, materiality
ledgerguard/ledger.py      reading, mapping, cleaning
ledgerguard/presets.py     QuickBooks, NetSuite, SAP column presets
ledgerguard/quality.py     data-quality screen
ledgerguard/completeness.py  TB to GL roll-forward
ledgerguard/detectors.py   the tests (more_detectors.py has the newer ones)
ledgerguard/matching.py    fuzzy vendor names and duplicate pairs
ledgerguard/digits.py      Benford and the other digit tests
ledgerguard/scoring.py     the score, suppressions and materiality
ledgerguard/analytics.py   trends, ratios, SoD, revenue checks, AS 2401 checklist
ledgerguard/sampling.py    MUS sizing, key items and selection
ledgerguard/explore.py     find, account and party views, summaries, description groups
ledgerguard/flows.py       account-to-account flows, clearing-account paths, parked items
ledgerguard/yearend.py     cut-off window, profit-raising entries, recurring checks
ledgerguard/aging.py       payables and receivables aging
ledgerguard/misstatements.py  misstatement log, MUS projection, summary against materiality
ledgerguard/requests.py    client request list
ledgerguard/trail.py       append-only SQLite audit trail
ledgerguard/workpaper.py   Excel and PDF binder
ledgerguard/evaluation.py  planted-ledger evaluation and cut-off calibration
api/main.py                optional FastAPI service
```

## Limits

The tests are rules and one isolation forest that has to name the feature it is reacting to. They will not catch a scheme designed around them. Benford does not belong on payroll, rent, or any other tight range, and we skip parties whose amounts do not span a wide range. A filtered export will have gaps that are not missing entries, so the gap test turns itself off when too many numbers are missing. The holiday list is the US federal calendar. False positives are part of the job: recurring rent is suppressed, and a Saturday close is not.

This is not audit evidence. It does not replace the inquiry, the sample, or vouching the support.

## Redeploying the Streamlit app

The entry point is still `app.py`. After this branch is merged to `main`:

1. Open the existing Streamlit Community Cloud app for this repo.
2. Reboot it, or let the next push to `main` rebuild. NumPy, pandas, and scikit-learn are ranged so Community Cloud's Python 3.14 gets a wheel instead of a source build.
3. Confirm the home page comes up and "Open the sample" lands on B-1. No secrets are required. An Anthropic key, if you want drafted notes, is typed into the session. Sign-in with `st.login` turns on only if an `[auth]` section is added to the app's secrets.

Until that reboot, the public demo still serves the previous version.
