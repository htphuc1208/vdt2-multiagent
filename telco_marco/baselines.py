"""Built-in RCA baselines were removed.

TELCO-MARCO now reports its own LLM-bounded runtime metrics only. External
baseline integrations can be reintroduced through a new, explicit protocol.
"""
from __future__ import annotations

METHODS = {}
LEGACY_METHOD_ALIASES = {}
CONFIDENCE = {}


def resolve_method(name: str):
    raise KeyError(f"built-in baseline removed: {name}")
