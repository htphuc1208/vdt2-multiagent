"""Remote embedding backends used by the knowledge retriever.

Embedding configuration is intentionally separate from the completion backend:
a deployment may use DeepSeek for reasoning and an OpenAI-compatible endpoint
for retrieval without sharing models, credentials, or retry policy.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import List, Optional, Protocol

from telco_marco.llm.backend import LLMConfigurationError, LLMRequestError


class EmbeddingBackend(Protocol):
    model: str

    def embed(self, texts: List[str]) -> List[List[float]]: ...


@dataclass
class EmbeddingUsage:
    calls: int = 0
    input_tokens: int = 0
    latency_ms: float = 0.0
    events: list[dict] = field(default_factory=list)


class OpenAICompatibleEmbedding:
    """OpenAI embeddings API adapter with independent endpoint settings."""

    name = "openai-compatible"

    def __init__(
        self,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
    ):
        self.model = model or os.getenv("TELCO_MARCO_EMBEDDING_MODEL", "")
        if not self.model:
            raise LLMConfigurationError(
                "TELCO_MARCO_EMBEDDING_MODEL is required for dense retrieval"
            )
        key = (
            api_key
            or os.getenv("TELCO_MARCO_EMBEDDING_API_KEY")
            or os.getenv("OPENAI_API_KEY")
        )
        if not key:
            raise LLMConfigurationError(
                "TELCO_MARCO_EMBEDDING_API_KEY or OPENAI_API_KEY is required"
            )
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMConfigurationError(
                "The openai package is required for remote embeddings"
            ) from exc
        client_args = {"api_key": key}
        endpoint = base_url or os.getenv("TELCO_MARCO_EMBEDDING_BASE_URL")
        if endpoint:
            client_args["base_url"] = endpoint
        timeout = os.getenv("TELCO_MARCO_EMBEDDING_TIMEOUT")
        if timeout:
            client_args["timeout"] = float(timeout)
        self.client = OpenAI(**client_args)
        self.usage = EmbeddingUsage()

    def embed(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        started = time.perf_counter()
        try:
            response = self.client.embeddings.create(
                model=self.model,
                input=texts,
            )
        except Exception as exc:
            raise LLMRequestError(f"embedding request failed: {exc}") from exc
        vectors = [list(item.embedding) for item in response.data]
        if len(vectors) != len(texts) or any(not vector for vector in vectors):
            raise LLMRequestError("embedding response has an invalid shape")
        usage = getattr(response, "usage", None)
        tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        elapsed = (time.perf_counter() - started) * 1000.0
        self.usage.calls += 1
        self.usage.input_tokens += tokens
        self.usage.latency_ms += elapsed
        self.usage.events.append(
            {"texts": len(texts), "input_tokens": tokens, "latency_ms": elapsed}
        )
        return vectors


def get_embedding_backend(
    provider: Optional[str] = None,
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    base_url: Optional[str] = None,
) -> EmbeddingBackend:
    selected = (
        provider or os.getenv("TELCO_MARCO_EMBEDDING_PROVIDER", "")
    ).strip().lower()
    if selected in {"openai", "openai-compatible", "compatible"}:
        return OpenAICompatibleEmbedding(
            model=model,
            api_key=api_key,
            base_url=base_url,
        )
    raise LLMConfigurationError(
        "Embedding provider is required; choose openai-compatible"
    )
