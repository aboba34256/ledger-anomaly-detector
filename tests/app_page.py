"""Test harness: the app with a chosen page as the default, and the sample open."""
import streamlit as st

st.set_page_config(layout="wide")

from views import common, nav, state  # noqa: E402

common.css()
state.init()
if st.session_state.get("_open_sample") and st.session_state.get("raw") is None:
    state.open_sample(st.session_state.get("_difficulty", "standard"))
binder = nav.build(st.session_state.get("_test_page", "home"))
common.sidebar()
binder.run()
