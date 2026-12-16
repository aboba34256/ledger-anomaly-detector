"""What each test is, in plain words, and where it comes from.

The app's test library and the workbook read from here. ``family`` groups the
tests the way an audit program does: timing, amounts, controls, who and where,
digits, and statistics.
"""
from __future__ import annotations

from .detectors import RULE_LABELS, RULE_WEIGHTS

FAMILIES = {
    "Timing": "When the entry was made, and whether that fits the close.",
    "Amounts": "What the number itself looks like.",
    "Controls": "Approval, segregation of duties, and whether the entry balances.",
    "Who and where": "People and accounts that do not usually show up together.",
    "Digits": "Digit patterns that invented numbers tend to leave behind.",
    "Statistics": "Lines that sit far from the rest of the file.",
}

# rule: (family, what it asks, why an auditor cares, standard or source)
CATALOG = {
    "duplicate": ("Amounts", "Is this the same bill twice?",
                  "Duplicate payments are the most common recoverable error in AP. "
                  "A matching invoice number weighs more than a matching amount.",
                  "Same-same-different testing (IDEA, ACL)"),
    "round_number": ("Amounts", "Is the amount suspiciously round?",
                     "Estimates and invented figures end in zeros. Recurring rent is ignored.",
                     "AS 2401.61, AU-C 240.A47"),
    "threshold": ("Controls", "Was it kept just under the approval limit?",
                  "An entry sized to dodge a reviewer is a control override in miniature.",
                  "AS 2401.58"),
    "split": ("Controls", "Was one purchase cut into pieces?",
              "Two to four pieces, each near the limit, that clear it together.",
              "Approval-control testing"),
    "outlier": ("Amounts", "Is the amount unusual for this account?",
                "A robust z-score on the log amount, by account. Catches mis-keys and one-offs.",
                "Median absolute deviation (Iglewicz and Hoaglin)"),
    "rsf": ("Amounts", "Does one bill dwarf the vendor's others?",
            "Largest invoice at least 10 times the vendor's next one.",
            "Nigrini, relative size factor"),
    "off_hours": ("Timing", "Was it posted at an odd time?",
                  "Weekends, nights and holidays, unless that preparer always posts that entry then.",
                  "AS 2401.61"),
    "period_end": ("Timing", "Is it a manual entry right at the close?",
                   "Fraudulent entries cluster at period end, when there is pressure to hit a number.",
                   "AU-C 240.32, AS 2401.62"),
    "backdated": ("Timing", "Was it posted after the period closed?",
                  "A late posting with an early effective date can move results between periods.",
                  "Cut-off testing"),
    "cutoff": ("Timing", "Was revenue booked at month end and reversed right after?",
               "The classic cut-off problem: a sale that props up one month and disappears the next.",
               "AU-C 240.A3, revenue cut-off"),
    "self_approved": ("Controls", "Did the preparer approve their own entry?",
                      "Segregation of duties: nobody should sign off on their own work.",
                      "COSO principle 10"),
    "missing_approval": ("Controls", "Is an approval missing over the limit?",
                         "Only fires when the file records approvers elsewhere.",
                         "COSO principle 10"),
    "out_of_balance": ("Controls", "Do the debits equal the credits?",
                       "An entry that does not total is wrong before it is suspicious.",
                       "Double-entry integrity"),
    "sequence_gap": ("Controls", "Are entry numbers missing?",
                     "A short break in the sequence can mean a deleted entry.",
                     "Completeness testing"),
    "manual_cash": ("Controls", "Is it a manual entry to cash?",
                    "Cash should move through controlled sources, not a typed journal.",
                    "AS 2401.61, entries outside the normal course"),
    "rare_account": ("Who and where", "Is the account seldom used?",
                     "Named directly in the standard.", "AS 2401.61(a)"),
    "unusual_user": ("Who and where", "Does this person rarely post?",
                     "Named directly in the standard.", "AS 2401.61(b)"),
    "new_for_user": ("Who and where", "Has this preparer used this account before?",
                     "A familiar user reaching into an unfamiliar account.", "AS 2401.61(a)"),
    "unusual_pairing": ("Who and where", "Do these two accounts belong together?",
                        "Two busy accounts that almost never share an entry.", "Rare-flow analysis"),
    "dormant_party": ("Who and where", "Has a quiet vendor or customer suddenly come back?",
                      "Reactivated vendors are a classic route for fictitious billing.",
                      "Vendor master-file testing"),
    "keyword": ("Who and where", "Does the description say plug, true-up or per management?",
                "The words people type when they are forcing a number.", "AS 2401.61"),
    "blank_description": ("Who and where", "Is the description blank or filler?",
                          "Named directly in the standard.", "AS 2401.61(c)"),
    "reversal": ("Timing", "Does this undo an earlier entry?",
                 "A reversal can hide what the original entry did.", "Journal-entry testing"),
    "benford_vendor": ("Digits", "Do this vendor's amounts follow Benford's Law?",
                       "Invented invoices rarely follow the natural first-digit curve.",
                       "Nigrini, first-digit MAD"),
    "ending_digit": ("Digits", "Do this preparer's amounts end in 0 too often?",
                     "People who make up numbers favour 0 and 5.", "Nigrini, last-digit test"),
    "isolation": ("Statistics", "Is this line unlike everything else?",
                  "Three models (isolation forest, local outlier factor, a small autoencoder) rank every line on "
                  "amount, hour, day of month, account and preparer frequency, and days to period end. "
                  "A line counts only when it is in the top half-percent and the amount or hour is itself unusual. "
                  "Its weight is capped at 0.30, below every control test.",
                  "Liu, Ting and Zhou 2008; Breunig et al. 2000"),
    "near_duplicate": ("Amounts", "Is this the same bill keyed twice with a small change?",
                       "Amounts within 1.5%, transposed digits, re-keyed invoice numbers (INV-0042 and 42A) "
                       "or the same vendor under a slightly different name.",
                       "Fuzzy duplicate testing (IDEA, Nigrini)"),
    "new_vendor_large": ("Who and where", "Is a brand-new party getting a large first bill?",
                         "Shell vendors are set up and paid quickly. A large first bill deserves a look at the "
                         "vendor master change.", "AS 2401.66, vendor master testing"),
    "first_weekend": ("Timing", "Is this the preparer's first weekend post ever?",
                      "A change in habit can mean someone else used the login, or a rushed fix.",
                      "AS 2401.61"),
    "manual_sensitive": ("Who and where", "Is it a manual entry to revenue, suspense or a reserve?",
                         "Management override most often runs through these accounts.",
                         "AS 2401.61, AU-C 240.A47"),
    "terse_description": ("Who and where", "Does a large manual entry have a one-word description?",
                          "Big manual entries should explain themselves.", "AS 2401.61"),
    "unauthorized_preparer": ("Controls", "Is the preparer on the authorized list?",
                              "Only fires when the engagement setup lists who may post.",
                              "COSO principle 10, access controls"),
    "late_approval": ("Controls", "Was it approved after it was posted?",
                      "An approval that comes after the fact is not a preventive control.",
                      "COSO principle 10"),
    "bulk_approval": ("Controls", "Was it part of a bulk approval run?",
                      "Dozens of approvals inside a few minutes suggest the reviewer did not look.",
                      "COSO principle 12"),
}


def catalog_rows() -> list[dict]:
    rows = []
    for rule, label in RULE_LABELS.items():
        family, question, why, source = CATALOG.get(rule, ("Statistics", label, "", ""))
        rows.append({
            "rule": rule, "test": label, "family": family, "question": question,
            "why": why, "source": source, "weight": RULE_WEIGHTS.get(rule, 0.25),
        })
    return rows
