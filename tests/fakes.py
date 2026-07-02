"""Backward-compatible re-export of the deterministic mock backend.

The deterministic provider now lives in the package (``telco_marco.llm.mock``)
so the documented CLI can reproduce results offline. Tests keep importing
``StructuredFakeLLM`` from here for stability.
"""
from telco_marco.llm.mock import MockLLM, StructuredFakeLLM, _json, _load, _refs_for_node

__all__ = ["MockLLM", "StructuredFakeLLM", "_json", "_load", "_refs_for_node"]
