import pytest

from tests.fakes import StructuredFakeLLM


@pytest.fixture
def fake_llm():
    return StructuredFakeLLM()


@pytest.fixture(autouse=True)
def test_llm_backend(monkeypatch):
    """Inject a test-only structured provider without changing production defaults."""
    monkeypatch.delenv("TELCO_MARCO_LLM", raising=False)
    monkeypatch.delenv("TELCO_MARCO_MODEL", raising=False)

    from telco_marco import ablation, cli, evaluation
    from telco_marco.core.orchestrator import EDGAROrchestrator

    original_init = EDGAROrchestrator.__init__

    def init_with_fake(self, *args, **kwargs):
        if kwargs.get("llm_backend") is None:
            kwargs["llm_backend"] = StructuredFakeLLM()
        return original_init(self, *args, **kwargs)

    monkeypatch.setattr(EDGAROrchestrator, "__init__", init_with_fake)
    monkeypatch.setattr(cli, "get_backend", lambda provider=None, model=None: StructuredFakeLLM())
    monkeypatch.setattr(evaluation, "get_backend", lambda: StructuredFakeLLM())
    monkeypatch.setattr(ablation, "get_backend", lambda: StructuredFakeLLM())
