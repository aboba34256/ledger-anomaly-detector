"""A small HTTP API over the same tests the app runs.

    pip install -r requirements-api.txt
    uvicorn api.main:app --reload

POST /analyze   upload a GL file (CSV or Excel), get the flagged lines as JSON
GET  /sample    a planted sample ledger with its answer key
POST /export    upload a GL file, get the Excel or PDF workpaper binder back

Nothing is stored. The file is read in memory and dropped after the response.
"""
from __future__ import annotations

from io import BytesIO

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import Response

from ledgerguard import Config, __version__, analyze, generate_ledger
from ledgerguard.engagement import sample_engagement
from ledgerguard.ledger import suggest_mapping
from ledgerguard.workpaper import Binder, pdf, workbook

app = FastAPI(title="LedgerGuard", version=__version__,
              description="Journal-entry tests with an explainable score. Results are reasons to look, "
                          "not conclusions.")
MAX_BYTES = 50 * 1024 * 1024


async def _read(file: UploadFile) -> pd.DataFrame:
    payload = await file.read()
    if len(payload) > MAX_BYTES:
        raise HTTPException(413, "The file is over 50 MB.")
    name = (file.filename or "").lower()
    try:
        if name.endswith((".xlsx", ".xlsm", ".xls")):
            raw = pd.read_excel(BytesIO(payload))
        else:
            raw = pd.read_csv(BytesIO(payload), encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001 - any parse failure is the caller's file
        raise HTTPException(400, f"The file could not be read: {exc}") from exc
    mapping = suggest_mapping(list(raw.columns))
    rename = {col: field for field, col in mapping.items() if col}
    return raw.rename(columns=rename)


def _run(raw: pd.DataFrame, high: float, medium: float):
    cfg = Config(high_threshold=high, medium_threshold=medium)
    try:
        return cfg, analyze(raw, cfg)
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.get("/health")
def health() -> dict:
    return {"ok": True, "version": __version__}


@app.post("/analyze")
async def analyze_file(file: UploadFile = File(...), high: float = Query(0.65, ge=0, le=1),
                       medium: float = Query(0.40, ge=0, le=1), limit: int = Query(500, ge=1, le=50_000)) -> dict:
    cfg, (ledger, flags, scored, notes) = _run(await _read(file), high, medium)
    cols = [c for c in ("entry_id", "line_id", "date", "account", "vendor", "amount", "posted_by", "risk_score",
                        "risk_tier", "rule_labels", "reasons") if c in scored.columns]
    top = scored.sort_values("risk_score", ascending=False).head(limit)[cols]
    return {
        "lines": int(len(ledger)), "flagged": int(len(scored)),
        "tiers": scored["risk_tier"].value_counts().to_dict(),
        "notes": notes, "thresholds": {"high": cfg.high_threshold, "medium": cfg.medium_threshold},
        "results": top.astype(object).where(top.notna(), None).to_dict("records"),
    }


@app.get("/sample")
def sample(n: int = Query(2_000, ge=100, le=50_000), seed: int = 7,
           difficulty: str = Query("standard", pattern="^(easy|standard|hard)$")) -> dict:
    ledger, truth = generate_ledger(n, seed, difficulty=difficulty)
    return {"ledger": ledger.astype(object).where(ledger.notna(), None).to_dict("records"),
            "answer_key": truth.to_dict("records")}


@app.post("/export")
async def export(file: UploadFile = File(...), fmt: str = Query("xlsx", pattern="^(xlsx|pdf)$")) -> Response:
    raw = await _read(file)
    cfg, (ledger, flags, scored, notes) = _run(raw, 0.65, 0.40)
    binder = Binder(ledger=ledger, flags=flags, scored=scored, cfg=cfg, engagement=sample_engagement(ledger),
                    notes=notes, source_name=file.filename or "upload")
    if fmt == "pdf":
        return Response(pdf(binder), media_type="application/pdf",
                        headers={"Content-Disposition": 'attachment; filename="ledgerguard_binder.pdf"'})
    return Response(workbook(binder),
                    media_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    headers={"Content-Disposition": 'attachment; filename="ledgerguard_binder.xlsx"'})
