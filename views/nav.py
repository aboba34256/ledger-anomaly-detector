"""The binder's tabs: every page, its reference and its address."""
from __future__ import annotations

import streamlit as st

from . import common, completion, home, planning, reference, testing

SECTIONS = {
    "": ("home",),
    "Planning": ("A-1", "A-2", "A-3"),
    "Testing": ("B-1", "B-2", "B-3", "B-4", "B-5", "B-6", "B-7", "B-8"),
    "Completion": ("C-1", "C-2"),
    "Reference": ("R-1", "R-2"),
}
ROUTES = {
    "home": (home.render, "home"),
    "A-1": (planning.setup, "setup"),
    "A-2": (planning.import_page, "import"),
    "A-3": (planning.completeness_page, "completeness"),
    "B-1": (testing.lead, "lead"),
    "B-2": (testing.queue, "queue"),
    "B-3": (testing.investigate, "investigate"),
    "B-4": (testing.duplicates, "duplicates"),
    "B-5": (testing.patterns, "patterns"),
    "B-6": (testing.digits_page, "digits"),
    "B-7": (testing.analytics_page, "analytics"),
    "B-8": (testing.fraud, "fraud-risk"),
    "C-1": (completion.sampling, "sampling"),
    "C-2": (completion.conclude, "conclude"),
    "R-1": (reference.library, "tests"),
    "R-2": (reference.accuracy, "accuracy"),
}


def build(default: str = "home"):
    pages = {}
    for ref, (fn, url) in ROUTES.items():
        title = "Home" if ref == "home" else f"{ref}  {common.PAGES[ref][0]}"
        pages[ref] = st.Page(fn, title=title, url_path=url, default=(ref == default),
                             icon=":material/home:" if ref == "home" else None)
    st.session_state["_pages"] = pages
    return st.navigation({name: [pages[r] for r in refs] for name, refs in SECTIONS.items()}, position="top")
