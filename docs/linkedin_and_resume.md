# Resume bullets and LinkedIn copy

Only use numbers from `python -m ledgerguard.evaluation` or from [evaluation_results.md](evaluation_results.md). Say the data is synthetic.

The 98.9% figure is the previous version, on an easier planted file. Do not use it for the current tool.

## Resume bullets

- Built LedgerGuard, a Python and Streamlit journal-entry testing tool: duplicates, Benford's Law, round amounts, period-end and off-hours entries, approval-limit splits, segregation of duties, out-of-balance journals, and an isolation forest that only flags a line when it can name the feature.
- Scored each line as 1 minus the product of (1 minus the test weight), and showed the tests and weights on the line. On five synthetic 10,000-line journals, any-flag recall was 97.7% and precision was 95.2%, with a 0.14% false-positive rate. Medium-or-higher precision was 98.8%.
- Added CSV and Excel upload with column mapping, a review status and note, and Excel, CSV, and PDF exports. Documented the AU-C 240 / AS 2401 basis and the limits of the synthetic test.

## LinkedIn project

**Title:** LedgerGuard

**Description:** Journal-entry testing on a general ledger. The tests are the ones from a normal audit program (duplicates, Benford, round amounts, timing, approval limits, segregation of duties, unusual accounts and preparers), with a score that opens into the tests that fired. Validated on synthetic journals. A flag is a reason to look, not a finding.

**Link:** https://ledgerguard-abdullah.streamlit.app/ once this version is redeployed. Code: https://github.com/aboba34256/ledger-anomaly-detector
