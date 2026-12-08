"""Start the Streamlit app on the sample journal and render every page.

Importing app.py is not enough: Altair's Vega-Lite schema is what crashed
Community Cloud on Python 3.14, and that only happens when the module loads.
"""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_renders_sample_pages():
    at = AppTest.from_file(str(APP), default_timeout=180)
    at.run()
    assert not at.exception, getattr(at.exception[0], "stack_trace", at.exception)

    metrics = {m.label: m.value for m in at.metric}
    assert int(str(metrics["Lines"]).replace(",", "")) > 0
    assert "Flagged" in metrics
    assert "First-digit conformity" in metrics

    headings = [s.value for s in at.subheader]
    for title in ("Flagged lines", "Investigate", "Digits", "Export"):
        assert title in headings

    assert at.dataframe
    assert at.download_button
    assert not at.error
