"""The optional API answers on the sample ledger. Skipped when FastAPI is not installed."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402
from ledgerguard import generate_ledger  # noqa: E402

client = TestClient(app)


def _csv() -> bytes:
    ledger, _ = generate_ledger(1500, 4)
    return ledger.to_csv(index=False).encode()


def test_health_and_sample():
    assert client.get("/health").json()["ok"]
    body = client.get("/sample", params={"n": 300}).json()
    assert len(body["ledger"]) > 0 and len(body["answer_key"]) == len(body["ledger"])


def test_analyze_returns_ranked_results():
    body = client.post("/analyze", files={"file": ("gl.csv", _csv(), "text/csv")}).json()
    assert body["lines"] > 0 and body["flagged"] > 0
    scores = [r["risk_score"] for r in body["results"]]
    assert scores == sorted(scores, reverse=True)


def test_export_returns_a_binder():
    resp = client.post("/export", params={"fmt": "xlsx"}, files={"file": ("gl.csv", _csv(), "text/csv")})
    assert resp.status_code == 200 and resp.content[:2] == b"PK"


def test_bad_file_is_a_client_error():
    resp = client.post("/analyze", files={"file": ("gl.csv", b"just,two\ncolumns,here\n", "text/csv")})
    assert resp.status_code in (400, 422)
