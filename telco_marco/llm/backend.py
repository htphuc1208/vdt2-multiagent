"""Pluggable LLM backend.

The prototype ships a deterministic MockLLM so the whole system runs offline with
no API key. A real backend (OpenAI-compatible) can be enabled via env vars.

LLM calls in TELCO-MARCO are intentionally narrow: agents do structured reasoning
and the framework grounds/verifies everything, so a weak/mock backend still yields
a coherent, auditable trace.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional, Protocol

try:
    from dotenv import load_dotenv
except ImportError:  # dotenv is optional for the offline mock backend
    load_dotenv = None

if load_dotenv is not None:
    load_dotenv(override=False)


class LLMConfigurationError(RuntimeError):
    """Raised when a real LLM provider is selected but misconfigured."""


class LLMRequestError(RuntimeError):
    """Raised when a required provider request fails during orchestration."""


class LLMBackend(Protocol):
    def complete(self, system: str, user: str, **kw) -> str: ...


class MockLLM:
    """Deterministic, rule-free narrator.

    It does NOT invent root causes; the agents pass structured context and the
    mock simply renders short natural-language summaries. This keeps the demo
    reproducible and hallucination-free by construction.
    """

    name = "mock"

    def complete(self, system: str, user: str, **kw) -> str:
        # The mock echoes a compact, deterministic summary of provided facts.
        # Agents call narrate() helpers instead of relying on free generation.
        return user.strip()

    def narrate(self, kind: str, ctx: Dict[str, Any]) -> str:
        if kind == "hypothesis":
            return (f"{ctx['fault_class']} at {ctx['root_node']} best explains "
                    f"{ctx['explained']} of {ctx['total']} observed symptoms "
                    f"across domains {', '.join(ctx.get('domains', []))}.")
        if kind == "prosecute":
            doms = ", ".join(ctx.get("domains", [])) or "1 domain"
            t = ctx.get("t_root")
            tp = (f"its root alarm fired first at t={t}s, before downstream effects"
                  if t is not None else "it is upstream of the observed symptoms")
            return (f"I argue {ctx['root_node']} ({ctx['fault_class']}) is the root "
                    f"cause: {ctx.get('n_ev', 0)} corroborating evidence items across "
                    f"{doms}; {tp}, explaining {ctx.get('explained',0)}/"
                    f"{ctx.get('total',0)} symptoms.")
        if kind == "defend":
            reb = ctx.get("rebuttals") or []
            if reb:
                return ("I object: " + " ".join(reb))
            return (f"I find no valid objection to {ctx['root_node']}; the root-level "
                    f"fault signal is present and corroborated.")
        if kind == "verdict":
            comp = ctx.get("components", {})
            comp_str = " ".join(f"{k}={v}" for k, v in comp.items())
            if ctx.get("accepted"):
                return (f"Verdict: ACCEPT {ctx['root_node']} (conf={ctx['conf']:.2f}, "
                        f"margin={ctx['margin']:.2f}, verified={ctx.get('verified')}, "
                        f"uncertainty={ctx.get('uncertainty', 0.0):.2f}). "
                        f"EWAC: {comp_str}.")
            return (f"Verdict: INCONCLUSIVE for {ctx['root_node']} "
                    f"(conf={ctx['conf']:.2f}, margin={ctx['margin']:.2f}, "
                    f"uncertainty={ctx.get('uncertainty', 1.0):.2f}); "
                    f"escalating ranked shortlist to a human engineer. EWAC: {comp_str}.")
        return json.dumps(ctx)


class OpenAICompatibleLLM:
    """Shared Chat Completions client for OpenAI-compatible providers."""

    name = "openai-compatible"
    default_model = ""
    api_key_env = ""
    base_url: Optional[str] = None
    completion_defaults: Dict[str, Any] = {}

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        key = api_key or os.getenv(self.api_key_env)
        if not key:
            raise LLMConfigurationError(
                f"{self.name} requires {self.api_key_env}. "
                "Set it in the environment or a local .env file."
            )
        try:
            from openai import OpenAI  # lazy import
        except ImportError as exc:
            raise LLMConfigurationError(
                "The openai package is required for real LLM providers. "
                "Install it with: pip install -e '.[llm]'"
            ) from exc
        client_args = {"api_key": key}
        if self.base_url:
            client_args["base_url"] = self.base_url
        self.client = OpenAI(**client_args)
        self.model = model or os.getenv("TELCO_MARCO_MODEL") or self.default_model

    def complete(self, system: str, user: str, temperature: float = 0.2, **kw) -> str:
        request = {
            "model": self.model,
            "temperature": temperature,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        request.update(self.completion_defaults)
        request.update(kw)
        resp = self.client.chat.completions.create(**request)
        return resp.choices[0].message.content or ""

    # OpenAI backend can also narrate via free-form generation.
    def narrate(self, kind: str, ctx: Dict[str, Any]) -> str:
        sys = "You are a telecom NOC assistant. Summarize the given facts in <=2 sentences. Do not invent facts."
        return self.complete(sys, json.dumps(ctx))


class OpenAILLM(OpenAICompatibleLLM):
    name = "openai"
    default_model = "gpt-4o-mini"
    api_key_env = "OPENAI_API_KEY"


class DeepSeekLLM(OpenAICompatibleLLM):
    name = "deepseek"
    default_model = "deepseek-v4-pro"
    api_key_env = "DEEPSEEK_API_KEY"
    base_url = "https://api.deepseek.com"
    completion_defaults = {
        "reasoning_effort": "high",
        "extra_body": {"thinking": {"type": "enabled"}},
    }


def get_backend(provider: Optional[str] = None,
                model: Optional[str] = None) -> LLMBackend:
    """Build a backend using explicit arguments before environment defaults."""
    selected = (provider or os.getenv("TELCO_MARCO_LLM", "mock")).strip().lower()
    if selected == "mock":
        return MockLLM()
    if selected == "openai":
        return OpenAILLM(model=model)
    if selected == "deepseek":
        return DeepSeekLLM(model=model)
    raise LLMConfigurationError(
        f"Unknown LLM provider '{selected}'. Choose mock, openai, or deepseek."
    )
