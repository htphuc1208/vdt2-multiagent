"""Pluggable LLM backend.

The prototype ships a deterministic MockLLM so the whole system runs offline with
no API key. A real backend (OpenAI-compatible) can be enabled via env vars.

LLM calls in TELCO-MARCO are LLM-first when a real backend is configured:
reasoning, arbitration narration, planning, execution handoff, and operator
briefing all prefer structured LLM outputs. Deterministic code remains as a
guardrail/fallback so the system is still auditable and runnable offline.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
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


@dataclass
class LLMCallUsage:
    """Metered usage for one backend call.

    Token counts are provider-reported when available and approximate otherwise.
    The approximation keeps offline/fake-provider tests deterministic while real
    OpenAI-compatible clients can expose exact usage via ``last_usage``.
    """
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0


@dataclass
class LLMUsageMeter:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    estimated_cost_usd: float = 0.0
    events: list[LLMCallUsage] = field(default_factory=list)

    def add(self, event: LLMCallUsage) -> None:
        self.calls += 1
        self.prompt_tokens += int(event.prompt_tokens)
        self.completion_tokens += int(event.completion_tokens)
        self.latency_ms += float(event.latency_ms)
        self.estimated_cost_usd += float(event.estimated_cost_usd)
        self.events.append(event)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "calls": self.calls,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "latency_ms": self.latency_ms,
            "estimated_cost_usd": self.estimated_cost_usd,
        }


def _approx_tokens(text: str) -> int:
    # A conservative English/Vietnamese mixed-text approximation. Provider
    # usage wins when exposed by the backend.
    return max(1, int(len(text or "") / 4.0))


class MeteredLLM:
    """Transparent wrapper that records calls, tokens, latency and cost."""

    def __init__(
        self,
        backend: LLMBackend,
        pricing: Optional[Dict[str, float]] = None,
        provider_key: str = "",
    ):
        self.backend = backend
        self.name = getattr(backend, "name", "unknown")
        self.model = getattr(backend, "model", "unknown")
        self.provider_key = provider_key or f"{self.name}:{self.model}"
        self.pricing = pricing or {}
        self.meter = LLMUsageMeter()

    def _cost(self, prompt_tokens: int, completion_tokens: int) -> float:
        input_per_1m = float(
            self.pricing.get("input_per_1m")
            or self.pricing.get("prompt_per_1m")
            or 0.0
        )
        output_per_1m = float(
            self.pricing.get("output_per_1m")
            or self.pricing.get("completion_per_1m")
            or 0.0
        )
        return (
            prompt_tokens * input_per_1m
            + completion_tokens * output_per_1m
        ) / 1_000_000.0

    def complete(self, system: str, user: str, **kw) -> str:
        before_events = len(getattr(self.backend, "usage_events", []))
        started = time.perf_counter()
        response = self.backend.complete(system, user, **kw)
        latency_ms = (time.perf_counter() - started) * 1000.0
        usage = getattr(self.backend, "last_usage", None)
        if (
            usage is None
            and len(getattr(self.backend, "usage_events", [])) > before_events
        ):
            usage = getattr(self.backend, "usage_events")[-1]
        prompt_tokens = int(
            (usage or {}).get("prompt_tokens")
            or _approx_tokens(system) + _approx_tokens(user)
        )
        completion_tokens = int(
            (usage or {}).get("completion_tokens")
            or _approx_tokens(response)
        )
        event = LLMCallUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=latency_ms,
            estimated_cost_usd=self._cost(prompt_tokens, completion_tokens),
        )
        self.meter.add(event)
        return response

    def narrate(self, kind: str, ctx: Dict[str, Any]) -> str:
        if isinstance(self.backend, MockLLM):
            return self.backend.narrate(kind, ctx)
        return self.complete(
            "Summarize the given structured incident facts without inventing.",
            json.dumps({"kind": kind, "context": ctx}, ensure_ascii=False),
            temperature=0.0,
        )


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
        client_args: Dict[str, Any] = {"api_key": key}
        if self.base_url:
            client_args["base_url"] = self.base_url
        timeout = os.getenv("TELCO_MARCO_LLM_TIMEOUT")
        if timeout:
            try:
                timeout_value = float(timeout)
            except ValueError as exc:
                raise LLMConfigurationError(
                    "TELCO_MARCO_LLM_TIMEOUT must be a positive number of seconds"
                ) from exc
            if timeout_value <= 0:
                raise LLMConfigurationError(
                    "TELCO_MARCO_LLM_TIMEOUT must be a positive number of seconds"
                )
            client_args["timeout"] = timeout_value
        max_retries = os.getenv("TELCO_MARCO_LLM_MAX_RETRIES")
        if max_retries:
            try:
                retry_value = int(max_retries)
            except ValueError as exc:
                raise LLMConfigurationError(
                    "TELCO_MARCO_LLM_MAX_RETRIES must be a non-negative integer"
                ) from exc
            if retry_value < 0:
                raise LLMConfigurationError(
                    "TELCO_MARCO_LLM_MAX_RETRIES must be a non-negative integer"
                )
            client_args["max_retries"] = retry_value
        self.client = OpenAI(**client_args)
        self.model = model or os.getenv("TELCO_MARCO_MODEL") or self.default_model
        self.last_usage: Optional[Dict[str, int]] = None
        self.usage_events: list[Dict[str, int]] = []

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
        usage = getattr(resp, "usage", None)
        if usage is not None:
            prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
            total_tokens = int(getattr(usage, "total_tokens", 0) or 0)
            self.last_usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": total_tokens,
            }
            self.usage_events.append(self.last_usage)
        else:
            self.last_usage = None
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
        "reasoning_effort": "max",
        "extra_body": {"thinking": {"type": "enabled"}},
    }

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None):
        super().__init__(model=model, api_key=api_key)
        thinking = os.getenv("TELCO_MARCO_DEEPSEEK_THINKING", "enabled").lower()
        disabled = {"0", "false", "off", "disabled", "none", "no"}
        if thinking in disabled:
            self.completion_defaults = {}
            return
        self.completion_defaults = dict(self.completion_defaults)
        effort = os.getenv("TELCO_MARCO_DEEPSEEK_REASONING_EFFORT")
        if effort:
            self.completion_defaults["reasoning_effort"] = effort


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
