"""LedgerGuard: journal-entry testing laid out like an audit binder.

Run with:  streamlit run app.py
"""
from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="LedgerGuard", page_icon=":material/fact_check:", layout="wide")

from views import common, nav, state  # noqa: E402

common.css()
common.motion()
state.init()
binder = nav.build()
common.sidebar()
binder.run()
