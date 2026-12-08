# Journal entry testing: what we read, and what we changed

This note is the background for the current LedgerGuard. We wrote it so we can walk through the tool in an interview without hand-waving: what the standards actually ask an auditor to do, what the packaged analytics tools do, where the first version of this project was thin, and which of those gaps we closed.

The measured rates are in [evaluation_results.md](evaluation_results.md). They come from `python -m ledgerguard.evaluation`. They are not a field accuracy rate.

## What the first version actually did

The pipeline was short, which was a virtue.

```
CSV -> normalize_ledger -> seven detectors -> one score -> one Streamlit page
```

`normalize_ledger` required a column named amount and a column named date or timestamp. It coerced `$1,234.50`, dropped rows it could not parse, and rewrote duplicate entry numbers so the join would not collide. Each detector returned `entry_id, rule, detail`. The score was `1 - product(1 - weight)` across the rules that fired, with High at 0.65 and Medium at 0.40. The page showed the flagged table, a first-digit Benford chart, a bar of rule counts, and, on the synthetic file only, recall.

The seven rules were duplicate amount, round thousands, weekend or night, just under a single approval limit, a median/MAD z-score by account, preparer equals approver, missing approver over the limit, and a per-vendor Benford failure. The README called the last group eight if you count the two control tests separately. Notes were a template, with an optional Claude draft.

On five synthetic 10,000-line files the old code flagged 98.9% of the planted lines, at 92.1% precision and a 0.26% false-positive rate. We are not going to quote that number as the current result. The plants were the same shapes as the rules, and they were obvious: a copied invoice, a number ending in 000, a 2 a.m. timestamp, a vendor whose every amount started with 7 or 8. Medium-or-higher recall was 59.2%, because a lone round number or a lone weekend post was left in Low on purpose.

## Where that version was weak

A few of these are bugs. The rest are tests an auditor would expect and that the code did not have.

The entry number was treated as a row id. If two lines shared a journal number, the loader appended `#2` and the journal ceased to exist. A debit/credit export, which is how most general ledgers actually come out, failed the "needs an amount column" check. Accounting parentheses, `(1,234.50)`, did not parse, so those rows disappeared with no count of how many were lost. "Alice" and "alice" did not match on the segregation test. If any row in the file had a clock time, date-only rows at midnight could be treated as the middle of the night.

Benford was first-digit only, and the vendor fail used a chi-square critical value. Chi-square gets harsher as the sample grows. Mark Nigrini's point, which we use now, is that you want a measure that does not do that. The mean absolute deviation does not. The old screen showed MAD and then ignored it for the pass/fail.

There was no test for the things AU-C 240 and AS 2401 name besides round numbers and unusual timing: seldom-used accounts, people who rarely post, period-end and post-close entries, blank descriptions, entries outside the normal source (manual journals, top-side), out-of-balance journals, gaps in the sequence, reversals, splits under the approval limit, or a bill that is many times the vendor's next bill. The threshold note talked about splits. The code did not look for them.

The score had no breakdown. You could read a paragraph, but you could not see the weight of each test. There was no status, no reviewer, no filter beyond a tier cutoff, and no way to open one account or one user. Upload was a single CSV with our column names. Download was one CSV.

## What the standards actually require

Two standards govern this work for an engagement. They are not software specs. They describe the procedure the software is supposed to help with.

**AU-C 240.32** (AICPA). Even when the auditor has not identified a specific fraud risk, management can override controls. The auditor responds by testing journal entries recorded in the general ledger and other adjustments made while preparing the financial statements, including entries posted straight to a draft of the statements. The procedure has five parts: understand the financial reporting process and the controls over entries; ask the people who post entries about anything unusual; consider fraud-risk indicators, the nature of the accounts, and entries outside the normal course of business; select entries made at the end of a reporting period; and consider testing entries from the rest of the period, not only the close.

**AS 2401.58 to .62** (PCAOB). The same job, written for an issuer audit. Paragraph .58 says misstatement from fraud often comes from inappropriate entries during the year or at period end, or from adjustments that never become a formal journal entry: consolidating entries, report combinations, reclassifications. The auditor has to understand the process (.59), understand the controls over it (.60), select entries (.61), and decide timing (.62). Paragraph .61 is the one we designed against. It says the auditor considers:

- the fraud-risk assessment
- whether controls over entries have been tested, with the explicit reminder that good controls do not remove the need to pick specific items and vouch them
- how the entity actually produces entries, including entries that exist only as electronic records
- the characteristics of fraudulent entries
- the nature of the accounts
- entries processed outside the normal course of business

The characteristics in .61, which match the application material in AU-C 240, are the practical list:

1. Entries to unrelated, unusual, or seldom-used accounts.
2. Entries made by people who do not usually make journal entries.
3. Entries at the end of the period, or post-closing entries, with little or no description.
4. Entries made while the statements are being prepared that have no account number.
5. Entries with round numbers or a consistent ending number.

Paragraph .62 says the testing ordinarily focuses on the end of the period, because that is when fraudulent entries are often booked, and then says the auditor still has to consider the rest of the period. A tool that only flags the last three days of each month is not doing the procedure. A tool that flags every ordinary invoice dated the 30th is not doing it either.

PCAOB staff published an Audit Focus on journal entries in January 2025. It is staff commentary, not a new rule. It repeats .61 and the point that selecting specific entries is required even where controls over posting look fine. Useful as a reminder of what reviewers have been finding in inspections: teams that "used analytics" but could not show which characteristics they actually searched for, or could not show the support for the items they selected.

What the tool is not: it does not understand the entity, it does not make the inquiry, and it does not vouch the support. Those are the auditor's steps. The tool builds a population and ranks it, and it writes down the threshold it used so the workpaper can say what was done.

## What the packaged tools do

We did not get a login to these products. This is from the public descriptions, the standards, and Nigrini's published digital-analysis methods. It is enough to see the shape of a real journal-entry program. It is not a feature matrix we can swear to line by line.

**CaseWare IDEA** is a desktop analytics workbench. The journal-entry routines people actually run are Benford (first digit, second digit, first two, last two), duplicate-key detection, gap detection, stratification, and summarization, plus whatever the firm codes in the equation editor. The duplicate logic that shows up in training materials is "same, same, different": same vendor, same amount, different invoice number. That is the duplicate-payment test. "Same, same, same" is often a repeated extract row rather than a second payment.

**ACL** (Galvanize, now Diligent ACL Analytics) is the same family of commands: classify, sequence, gaps, duplicates, age, stratify. Firms have kept journal-entry scripts on top of those commands for years. The script is the firm's methodology. The software is the place it runs.

**MindBridge Ai Auditor** is the product that changed the sales conversation. Public material describes an ensemble: rules, statistics, and machine learning, rolled into a score on the transaction, with the score opened back up into the tests that fired. They call those tests control points. We are not going to invent their private list. The part worth copying is the shape of the result. A number with no list of tests is not usable on an engagement. A list of tests with no ranking leaves the senior with ten thousand hits.

**Nigrini's tests**, from *Forensic Analytics* and the conformity tables that get cited with it, are the statistical layer underneath a lot of the IDEA scripts:

- First-digit MAD bands: close under 0.006, acceptable under 0.012, marginal under 0.015, nonconformity above 0.015.
- First-two-digit bands: close under 0.0012, acceptable under 0.0018, marginal under 0.0022, nonconformity above 0.0022.
- A z-score on a single digit, which answers "which digit is off?" rather than "does the whole distribution fail?"
- Last-two digits, or the ones digit, for invented numbers. Spikes at 0 and 5 are the usual tell. This is not a Benford test. Under a fair draw each digit is about 10%.
- The relative size factor: largest amount in a subset divided by the second largest. A ratio around 10 is the teaching cutoff. We use 10, computed once per entry so the debit and the credit of the same bill are not treated as the largest and the second largest.

Benford does not belong on every column. It wants numbers that span orders of magnitude and that are not capped, priced from a tariff, or assigned. Payroll, rent, and a utility bill that lives between $1,500 and $2,200 will fail it for a boring reason. We skip a party whose amounts span less than 50 times, and we say so on the run.

## The tests on a normal journal-entry program

This is the list we would expect to see on a firm's program, whether or not a product packages it. The last column is the state of this repo after the change.

| Test | Why it is on the program | In this version |
|---|---|---|
| Manual and top-side entries, especially to cash | .61, outside the normal course. Routine AP and payroll are controlled differently from a journal someone typed. | Manual source to a cash account, over $1,000 |
| Seldom-used accounts | Named in .61 | Accounts used 6 times or fewer, once the file is large enough that "6" means rare |
| Unusual preparer | Named in .61 | Users with 12 or fewer lines, and only if that would not flag more than 3% of the file |
| New account for an established preparer | The practical form of "unrelated account" | One posting to an account the person otherwise does not use |
| Unusual account pair on one entry | What IDEA and MindBridge surface as a rare flow | A pair of common accounts that shows up once or twice |
| Round amounts, and a repeated ending digit | Named in .61 | Multiples of the chosen round number, unless the same amount recurs across months. Ones-digit spike by preparer. |
| Just under an approval limit, and a split | Override of the approval control | The 5% band, and 2 to 4 pieces that each clear 90% of the limit and together clear it |
| Duplicate amount or invoice number | Duplicate payment, a recoverable error as often as a fraud | Same party, account, amount, and sign, inside the window. Opposite signs are reversals, not duplicates. |
| Reversal | A reversal can hide the original entry | Same party and account, opposite sign, inside 45 days |
| Weekend, night, holiday | Timing, and access that should not have been in use | Weekends, hours outside the band, US federal holidays |
| Period-end manual entry | .32 and .62. Focus on the close, but not every invoice dated the 30th. | Manual source, last N days of the month, over a dollar floor |
| Posted after the period | Backdated effective date, late posting | Posting date in a later month and at least 5 days after the effective date |
| Blank or non-description | .61, little or no explanation | Empty, or `.`, `n/a`, `none`, and the same sort of filler |
| Description keywords | The words people type when they are forcing a tie-out | A short list: plug, write-off, to balance, per management, true-up, correction, and a few others. "Adjust" and "reverse" are not on it. Those words are normal. |
| Out of balance | A recording error before it is a fraud question | Debits minus credits, but only if most multi-line entries already balance. Otherwise the file is not a journal and the test is skipped. |
| Gap in entry numbers | Deleted or unrecorded entries | A jump of 2 to 25 in the numeric tail. If more than 2% of numbers follow a break, the export is probably filtered and the test is skipped. |
| Amount unusual for the account | Mis-key, wrong account, one-off | Median and MAD on the log amount, by account |
| Relative size factor | One bill that dwarfs the vendor's other bills | Largest entry at least 10 times the next, by vendor |
| Vendor digit pattern | Fabricated invoices | First-digit MAD over 0.06, and the line's own digit at least 15 points over Benford |
| Statistical outlier | Combinations no single rule names | Isolation forest, and only if we can name the feature that sits far from the file |

The weights are in `ledgerguard/detectors.py`. An out-of-balance journal is 0.70, so it is High on its own: the entry does not even total. A duplicate is 0.62, Medium on its own. A weekend post is 0.30, Low on its own. Two Lows can reach Medium. That is the behavior we want a senior to see. A Saturday close is a sample item. A Saturday close that is also a round manual entry to a suspense account is a different conversation.

## How we rank and explain a line

MindBridge's public claim is the standard we aimed at, at a size we can explain: the score is a rollup, and the rollup opens into the tests.

We kept the old formula.

```
score = 1 - product over fired tests of (1 - weight)
```

It stays below 1. A second test still moves it, by less than the first. Nothing in the number is learned from data, so there is nothing to retrain and nothing that changes because the file got bigger. The line detail shows each test, its weight, and the sentence that says why that line fired. The PDF and the workbook repeat the thresholds that were used.

The isolation forest (Liu, Ting, and Zhou, 2008) is the one piece that is not a rule. It isolates a point by asking how quickly random cuts can separate it from the rest of the file. A point that separates quickly is a candidate. We then refuse to flag it unless the amount, the hour, or the account's frequency has a median/MAD z-score of at least 3. A hit we cannot name does not enter the score. Weekend and "this person posts less than the AP clerk" are left out of that explanation on purpose, because those already have their own tests and they would otherwise dominate the forest. On the Hartwell files the forest rarely adds a line. The planted patterns are simple enough for the rules. That is acceptable. The forest is there for a file whose odd line is odd in combination, not for one odd field.

We do not train a classifier on "fraud" labels. We do not have any. Labels from a synthetic planter, used as a training target, would teach the model our own rules and then congratulate itself. The evaluation is a check on the rules, not a training set.

## What we shipped, and what we left

Shipped in this version:

- CSV and Excel upload, with a mapping step, a template, and a count of rows dropped for a bad date or a bad amount. Processing stays in memory.
- Debit and credit, or a single amount. Parentheses are negatives. The entry number is allowed to repeat. The line id is what the score joins on.
- The tests in the table above, with the thresholds in the sidebar and the rest in `Config`.
- A review status (open, reviewed, cleared, escalated), a reviewer, and a note. They live in the browser session. The download is the record. A saved review file can be loaded back.
- Filters, search, and a lookup by entry, account, or preparer.
- Overview counts and charts, a digit page (first digit, first two, ones digit, by party), a workbook, a short PDF, and a monetary-unit sample.
- Pytest on the detectors, the loader, and the exports. The evaluation script reports precision and recall per test.

Left alone, on purpose:

- Connectors to QuickBooks, Xero, or SAP. The export is the input. A connector is a different project, and it would put credentials in a student app.
- A supervised model. No real labels.
- Fuzzy duplicate matching (within 2%, or one digit transposed). It flags a lot of ordinary bills. Worth doing per client, with their invoice numbering in hand, not as a default.
- A holiday calendar other than the US federal set. The checkbox turns it off.
- Full monetary-unit sample sizing from tolerable misstatement and expected error. We draw the sample. We do not pick the sample size for the engagement.
- Network links between vendors and employees. We do not have an employee master or an address file.
- Anything that stores the ledger. Community Cloud is a public app. The workpaper is the download.

## How to talk about the numbers

On five Hartwell journals of 10,000 lines, about 282 planted lines each:

| Alert level | Recall | Precision | False-positive rate |
|---|---:|---:|---:|
| Any flag | 97.7% | 95.2% | 0.14% |
| Medium or higher | 56.1% | 98.8% | 0.02% |
| High | 6.5% | 100% | 0.00% |

The per-test table is in the evaluation file. The honest exceptions: vendor Benford recall is 84%, because we flag the invoices that carry the over-used digit, not every invoice from that vendor. Off-hours precision is 48%, because the controller's Saturday close is in the clean population and it should flag. Duplicate precision is 80%, because the same vendor, account, and amount sometimes really does repeat inside a week.

High is rare on this file because most plants are one test, and one mild test is not High. That is the design. If a reviewer wants more in the High pile, they lower the cutoff. They should write the cutoff in the workpaper either way.

The old 98.9% was a real measurement. It was also an easy one. The current file asks the tool to find about three times as many kinds of plant, including some that only show up as a digit pattern or a missing number in the sequence. Recall stayed in the mid-90s. The thing that changed is what the tool can show a senior, and whether we can explain every hit.
