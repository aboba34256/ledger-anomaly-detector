"""LedgerGuard: journal-entry tests with an explainable score."""
from .config import Config
from .detectors import RULE_LABELS, RULE_WEIGHTS, run_all_detectors
from .digits import benford_table
from .explain import explain_entry, template_note
from .ledger import coerce_ledger, normalize_ledger, suggest_mapping
from .scoring import analyze, score_entries

__version__ = "2.0.0"
__all__ = [
    "Config", "RULE_LABELS", "RULE_WEIGHTS", "analyze", "benford_table", "coerce_ledger",
    "explain_entry", "generate_ledger", "normalize_ledger", "run_all_detectors",
    "score_entries", "suggest_mapping", "template_note",
]


def __getattr__(name):
    if name == "generate_ledger":
        from .generate import generate_ledger
        return generate_ledger
    raise AttributeError(name)
