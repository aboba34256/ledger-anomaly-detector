"""Session state, cached runs, and the shared context every page reads.

Nothing here draws a page. ``context()`` returns None until an engagement is
open; pages show the start prompt in that case.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, replace
from io import BytesIO

import pandas as pd
import streamlit as st

from ledgerguard import Config, analyze
from ledgerguard.completeness import normalize_tb, reconcile, sample_trial_balance
from ledgerguard.engagement import Engagement, sample_engagement
from ledgerguard.generate import generate_ledger, prior_period_sample
from ledgerguard.trail import AuditTrail, now
from ledgerguard.workflow import attach_reviews, suppressions_from_reviews

SAMPLE_N = 10_000
SAMPLE_SEED = 7

DEFAULTS = {
    "kind": None,            # "sample" or "upload"
    "difficulty": "standard",
    "eng": None,
    "raw": None,             # mapped ledger, before normalizing
    "source": "",
    "truth": None,
    "mapping": {},
    "tb_raw": None,
    "tb_source": "",
    "prior_raw": None,
    "prior_source": "",
    "reviews": {},
    "suppressions": [],
    "conclusions": {},
    "signoffs": {},
    "user": "",
    "role": "Preparer",
    "high_cut": 0.65,
    "medium_cut": 0.40,
    "use_claude": False,
    "sample_pick": None,
    "heat_filter": None,
    "focus_line": None,
    "misstatements": [],
    "requests": [],
    "review_notes": [],
    "find_query": "",
    "x_account": None,
    "x_party": None,
}


def init() -> None:
    for key, value in DEFAULTS.items():
        if key not in st.session_state:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value
    if "trail" not in st.session_state:
        st.session_state["trail"] = AuditTrail()


def S():  # noqa: N802 - short on purpose, used everywhere
    return st.session_state


# -- cached work --------------------------------------------------------------
@st.cache_data(show_spinner="Writing the sample ledger")
def sample_raw(n: int, seed: int, difficulty: str):
    return generate_ledger(int(n), int(seed), 0.03, difficulty=difficulty)


@st.cache_data(show_spinner="Writing last year's ledger")
def sample_prior(n: int, seed: int, difficulty: str):
    return prior_period_sample(int(n), int(seed), 0.03, difficulty=difficulty)[0]


@st.cache_data(show_spinner="Running the tests")
def run_tests(raw: pd.DataFrame, cfg: dict):
    return analyze(raw, Config(**cfg))


@st.cache_data(show_spinner=False)
def read_table(name: str, payload: bytes, sheet: str | None = None) -> pd.DataFrame:
    buffer = BytesIO(payload)
    lower = name.lower()
    if lower.endswith((".xlsx", ".xlsm", ".xls")):
        return pd.read_excel(buffer, sheet_name=sheet or 0)
    if lower.endswith(".parquet"):
        return pd.read_parquet(buffer)
    sep = "\t" if lower.endswith((".tsv", ".txt")) else ","
    if len(payload) > 20_000_000:  # big exports: the Arrow reader is several times faster
        try:
            return pd.read_csv(buffer, sep=sep, encoding="utf-8-sig", engine="pyarrow")
        except Exception:  # noqa: BLE001 - fall back to the plain reader on anything Arrow can't parse
            buffer.seek(0)
    return pd.read_csv(buffer, sep=sep, encoding="utf-8-sig", low_memory=False)


@st.cache_data(show_spinner=False)
def excel_sheets(name: str, payload: bytes) -> list[str]:
    if not name.lower().endswith((".xlsx", ".xlsm", ".xls")):
        return []
    return list(pd.ExcelFile(BytesIO(payload)).sheet_names)


# -- opening an engagement ----------------------------------------------------
def reset_engagement() -> None:
    keep = {"user", "role", "trail"}
    for key, value in DEFAULTS.items():
        if key not in keep:
            st.session_state[key] = value.copy() if isinstance(value, (dict, list)) else value


def open_sample(difficulty: str = "standard") -> None:
    reset_engagement()
    raw, truth = sample_raw(SAMPLE_N, SAMPLE_SEED, difficulty)
    s = S()
    s.kind, s.difficulty, s.raw, s.truth = "sample", difficulty, raw, truth
    s.source = f"Hartwell sample ledger, {difficulty}"
    ledger, *_ = run_tests(raw, asdict(Config()))
    s.eng = sample_engagement(ledger)
    s.tb_raw = sample_trial_balance(ledger, seed=SAMPLE_SEED, breaks=1)
    s.tb_source = "Hartwell trial balance (sample, one account knocked out on purpose)"
    s.prior_raw = sample_prior(SAMPLE_N, SAMPLE_SEED, difficulty)
    s.prior_source = "Hartwell FY2024 (sample)"
    log("open", "engagement", after={"kind": "sample", "difficulty": difficulty})


def open_new(eng: Engagement) -> None:
    reset_engagement()
    s = S()
    s.kind, s.eng = "upload", eng
    log("open", "engagement", after={"kind": "upload", "client": eng.client})


# -- the shared context -------------------------------------------------------
@dataclass
class Ctx:
    eng: Engagement
    cfg: Config
    ledger: pd.DataFrame
    flags: pd.DataFrame
    scored: pd.DataFrame
    notes: list
    truth: pd.DataFrame | None
    is_sample: bool
    source: str
    prior: tuple | None

    @property
    def materiality(self) -> float:
        return float(self.eng.materiality.overall or 0)


def config() -> Config:
    s = S()
    eng = s.eng or Engagement()
    cfg = eng.to_config(Config())
    return replace(cfg, high_threshold=float(s.high_cut), medium_threshold=float(s.medium_cut),
                   suppressions=tuple(tuple(x) for x in s.suppressions))


def context() -> Ctx | None:
    s = S()
    if s.eng is None or s.raw is None:
        return None
    cfg = config()
    try:
        ledger, flags, scored, notes = run_tests(s.raw, asdict(cfg))
    except ValueError as exc:
        st.error(f"The tests could not run on this file: {exc}")
        return None
    scored = attach_reviews(scored, s.reviews)
    prior = None
    if s.prior_raw is not None:
        try:
            p_ledger, p_flags, p_scored, _ = run_tests(s.prior_raw, asdict(cfg))
            prior = (p_ledger, p_flags, p_scored)
        except ValueError:
            prior = None
    return Ctx(s.eng, cfg, ledger, flags, scored, notes, s.truth, s.kind == "sample", s.source, prior)


def completeness(ctx: Ctx):
    s = S()
    if s.tb_raw is None:
        return None, None
    try:
        tb = normalize_tb(s.tb_raw, s.get("tb_map") or None)
    except (ValueError, KeyError) as exc:
        st.warning(f"The trial balance could not be read: {exc}")
        return None, None
    return reconcile(ctx.ledger, tb)


# -- reviews, suppressions and the trail -------------------------------------
def who() -> str:
    return S().user.strip() or "unnamed"


def add_review_note(page: str, text: str) -> None:
    s = S()
    note = {"id": max([n["id"] for n in s.review_notes], default=0) + 1, "page": page, "note": text.strip(),
            "by": who(), "at": now(), "status": "open", "reply": "", "cleared_by": "", "cleared_at": ""}
    s.review_notes.append(note)
    log("review note", page, after={"note": note["note"]})


def log(action: str, target: str, before=None, after=None) -> None:
    s = S()
    client = getattr(s.eng, "client", "") if s.eng is not None else ""
    s.trail.log(client or "no engagement", who(), s.role, action, target, before, after)


def save_reviews(new: dict, ctx: Ctx) -> int:
    """Merge reviewer marks, write each change to the trail, refresh suppressions."""
    s = S()
    changed = 0
    for line, mark in new.items():
        old = s.reviews.get(line) or {"status": "open", "tickmark": "", "reviewer": "", "note": ""}
        if {k: old.get(k, "") for k in mark} != mark:
            if not mark.get("reviewer") and mark.get("status") != "open":
                mark = {**mark, "reviewer": who()}
            s.trail.log(getattr(s.eng, "client", ""), who(), s.role, "review", line,
                        json.dumps(old, sort_keys=True), json.dumps(mark, sort_keys=True))
            s.reviews[line] = mark
            changed += 1
    s.suppressions = [list(x) for x in suppressions_from_reviews(s.reviews, ctx.scored, ctx.flags)]
    return changed


def sign(role: str) -> str | None:
    """Sign as preparer or reviewer. Returns an error message, or None."""
    s = S()
    name = s.user.strip()
    if not name:
        return "Enter your name at the top of the page first."
    if role == "reviewed" and name == s.signoffs.get("prepared_by"):
        return "The reviewer cannot be the preparer. Ask someone else to review."
    if role == "prepared" and name == s.signoffs.get("reviewed_by"):
        return "The preparer cannot be the reviewer."
    s.signoffs[f"{role}_by"] = name
    s.signoffs[f"{role}_at"] = now()
    log("sign-off", role, after={"name": name})
    return None


# -- the review file: everything needed to pick the work back up --------------
def review_file() -> str:
    s = S()
    payload = {
        "format": "ledgerguard-engagement/3",
        "kind": s.kind, "difficulty": s.difficulty, "source": s.source,
        "engagement": json.loads(s.eng.to_json()) if s.eng is not None else None,
        "mapping": s.mapping, "reviews": s.reviews, "suppressions": s.suppressions,
        "conclusions": s.conclusions, "signoffs": s.signoffs,
        "misstatements": s.misstatements, "requests": s.requests, "review_notes": s.review_notes,
        "sample_pick": s.sample_pick,
        "thresholds": {"high": s.high_cut, "medium": s.medium_cut},
        "trail": s.trail.frame().to_dict("records"),
        "saved_at": now(),
    }
    return json.dumps(payload, indent=2, default=str)


def load_review_file(text: str) -> str:
    """Restore a saved engagement. For an uploaded ledger the GL file is needed again."""
    data = json.loads(text)
    if data.get("format", "").split("/")[0] != "ledgerguard-engagement":
        raise ValueError("This is not a LedgerGuard engagement file.")
    if data.get("kind") == "sample":
        open_sample(data.get("difficulty") or "standard")
    else:
        reset_engagement()
        S().kind = "upload"
    s = S()
    if data.get("engagement"):
        s.eng = Engagement.from_dict(data["engagement"])
    s.mapping = data.get("mapping") or {}
    s.reviews = data.get("reviews") or {}
    s.suppressions = data.get("suppressions") or []
    s.conclusions = data.get("conclusions") or {}
    s.signoffs = data.get("signoffs") or {}
    s.misstatements = data.get("misstatements") or []
    s.requests = data.get("requests") or []
    s.review_notes = data.get("review_notes") or []
    if data.get("sample_pick"):
        s.sample_pick = data["sample_pick"]
    th = data.get("thresholds") or {}
    s.high_cut = float(th.get("high", 0.65))
    s.medium_cut = float(th.get("medium", 0.40))
    for row in data.get("trail") or []:
        s.trail.log(row.get("engagement", ""), row.get("user", ""), row.get("role", ""),
                    f"restored {row.get('action', '')}", row.get("target", ""), row.get("before"), row.get("after"))
    log("resume", "engagement", after={"saved_at": data.get("saved_at")})
    return data.get("kind") or "upload"
