import pytest


@pytest.fixture(autouse=True)
def offline_llm_by_default(monkeypatch):
    """Keep the test suite deterministic even when the local .env uses a real API."""
    monkeypatch.setenv("TELCO_MARCO_LLM", "mock")
    monkeypatch.delenv("TELCO_MARCO_MODEL", raising=False)
