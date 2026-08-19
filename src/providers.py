"""LLM providers behind a single minimal interface.

Every provider returns an LLMResponse so approaches and the harness never
depend on a specific vendor SDK.
"""

from __future__ import annotations

import json
import os
import urllib.request
from dataclasses import dataclass


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    refused: bool = False


class MockProvider:
    """Deterministic offline provider for testing the harness itself."""

    name = "mock"

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        return LLMResponse(text="ANSWER: mock", input_tokens=0, output_tokens=0)


class AnthropicProvider:
    """Claude via the official Anthropic SDK.

    Model comes from ANTHROPIC_MODEL (default: claude-opus-5). No server-side
    fallbacks on purpose: a refusal must count as a failed task, silently
    rerouting to another model would corrupt the comparison.
    """

    def __init__(self, model: str | None = None):
        import anthropic  # imported lazily so mock/ollama runs don't need the SDK

        self._client = anthropic.Anthropic()
        self.model = model or os.environ.get("ANTHROPIC_MODEL", "claude-opus-5")
        self.name = f"anthropic:{self.model}"

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        kwargs = {"system": system} if system else {}
        response = self._client.messages.create(
            model=self.model,
            max_tokens=16000,
            messages=[{"role": "user", "content": prompt}],
            **kwargs,
        )
        if response.stop_reason == "refusal":
            return LLMResponse(
                text="", refused=True,
                input_tokens=response.usage.input_tokens,
                output_tokens=response.usage.output_tokens,
            )
        text = "".join(b.text for b in response.content if b.type == "text")
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


class OllamaProvider:
    """Local models via the Ollama HTTP API (free, reproducible baseline)."""

    def __init__(self, model: str | None = None, host: str | None = None):
        self.model = model or os.environ.get("OLLAMA_MODEL", "llama3.1")
        self.host = (host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")).rstrip("/")
        self.name = f"ollama:{self.model}"

    def complete(self, prompt: str, system: str | None = None) -> LLMResponse:
        messages = ([{"role": "system", "content": system}] if system else []) + [
            {"role": "user", "content": prompt}
        ]
        body = json.dumps({"model": self.model, "messages": messages, "stream": False}).encode()
        request = urllib.request.Request(
            f"{self.host}/api/chat", data=body, headers={"Content-Type": "application/json"}
        )
        with urllib.request.urlopen(request, timeout=300) as raw:
            data = json.loads(raw.read())
        return LLMResponse(
            text=data["message"]["content"],
            input_tokens=data.get("prompt_eval_count", 0),
            output_tokens=data.get("eval_count", 0),
        )


def get_provider(name: str, model: str | None = None):
    if name == "mock":
        return MockProvider()
    if name == "anthropic":
        return AnthropicProvider(model)
    if name == "ollama":
        return OllamaProvider(model)
    raise ValueError(f"Unknown provider: {name}")
