import sys
import types

import pytest

from telco_marco.llm.backend import (
    DeepSeekLLM,
    LLMConfigurationError,
    MockLLM,
    OpenAILLM,
    get_backend,
)
from telco_marco.data.generator import build_scenario
from telco_marco.llm.rca_baseline import predict_direct_llm


def _install_fake_openai(monkeypatch):
    clients = []
    calls = []

    class FakeCompletions:
        def create(self, **kwargs):
            calls.append(kwargs)
            message = types.SimpleNamespace(content="grounded response")
            return types.SimpleNamespace(
                choices=[types.SimpleNamespace(message=message)]
            )

    class FakeOpenAI:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.chat = types.SimpleNamespace(completions=FakeCompletions())
            clients.append(self)

    monkeypatch.setitem(sys.modules, "openai", types.SimpleNamespace(OpenAI=FakeOpenAI))
    return clients, calls


def test_llm_provider_defaults_to_mock(monkeypatch):
    monkeypatch.delenv("TELCO_MARCO_LLM", raising=False)
    assert isinstance(get_backend(), MockLLM)


def test_openai_backend_uses_key_and_explicit_model(monkeypatch):
    clients, _calls = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("TELCO_MARCO_MODEL", "env-model")

    backend = get_backend("openai", "cli-model")

    assert isinstance(backend, OpenAILLM)
    assert backend.model == "cli-model"
    assert clients[0].kwargs == {"api_key": "test-openai-key"}


def test_openai_backend_applies_timeout_and_retry_env(monkeypatch):
    clients, _calls = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("OPENAI_API_KEY", "test-openai-key")
    monkeypatch.setenv("TELCO_MARCO_LLM_TIMEOUT", "12.5")
    monkeypatch.setenv("TELCO_MARCO_LLM_MAX_RETRIES", "0")

    get_backend("openai", "cli-model")

    assert clients[0].kwargs == {
        "api_key": "test-openai-key",
        "timeout": 12.5,
        "max_retries": 0,
    }


def test_deepseek_backend_uses_official_base_url(monkeypatch):
    clients, calls = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.delenv("TELCO_MARCO_MODEL", raising=False)

    backend = get_backend("deepseek")
    backend.complete("system", "user", temperature=0.0)

    assert isinstance(backend, DeepSeekLLM)
    assert backend.model == "deepseek-v4-pro"
    assert clients[0].kwargs == {
        "api_key": "test-deepseek-key",
        "base_url": "https://api.deepseek.com",
    }
    assert calls[0]["model"] == "deepseek-v4-pro"
    assert calls[0]["reasoning_effort"] == "max"
    assert calls[0]["extra_body"] == {"thinking": {"type": "enabled"}}


def test_deepseek_backend_can_disable_thinking_for_bounded_runs(monkeypatch):
    clients, calls = _install_fake_openai(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setenv("TELCO_MARCO_DEEPSEEK_THINKING", "disabled")

    backend = get_backend("deepseek")
    backend.complete("system", "user", temperature=0.0)

    assert clients[0].kwargs["base_url"] == "https://api.deepseek.com"
    assert "reasoning_effort" not in calls[0]
    assert "extra_body" not in calls[0]


def test_llm_model_environment_precedes_provider_default(monkeypatch):
    _install_fake_openai(monkeypatch)
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
    monkeypatch.setenv("TELCO_MARCO_MODEL", "deepseek-v4-pro")
    assert get_backend("deepseek").model == "deepseek-v4-pro"


def test_real_llm_provider_requires_key(monkeypatch):
    _install_fake_openai(monkeypatch)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(LLMConfigurationError, match="OPENAI_API_KEY"):
        get_backend("openai")


def test_unknown_llm_provider_is_rejected(monkeypatch):
    monkeypatch.setenv("TELCO_MARCO_LLM", "not-a-provider")
    with pytest.raises(LLMConfigurationError, match="Unknown LLM provider"):
        get_backend()


def test_direct_llm_baseline_accepts_only_grounded_structured_output():
    inc = build_scenario(8, seed=42)

    class ValidBackend:
        def complete(self, system, user, **kwargs):
            return (
                '{"root_node":"CORE-DNS1",'
                '"fault_class":"dns_resolution_failure","confidence":0.9,'
                '"evidence_refs":["A0","L0"],"reason":"grounded"}'
            )

    pred = predict_direct_llm(inc, ValidBackend())
    assert pred.root_node == "CORE-DNS1"
    assert not pred.abstained

    class HallucinatingBackend:
        def complete(self, system, user, **kwargs):
            return (
                '{"root_node":"GHOST","fault_class":"x","confidence":1.0,'
                '"evidence_refs":["FAKE1","FAKE2"],"reason":"invented"}'
            )

    rejected = predict_direct_llm(inc, HallucinatingBackend())
    assert rejected.abstained
    assert rejected.confidence == 0.0
