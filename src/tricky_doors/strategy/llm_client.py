"""LLM clients (Member 4). All are behind the ``LLMClient`` protocol and counted by a budget."""

from __future__ import annotations

import os
from typing import Any

from tricky_doors.core.registries import LLMS


@LLMS.register("none")
class NullLLM:
    """No LLM: always abstains, so routers fall back to rules."""

    calls = 0

    def __init__(self, **_: Any) -> None: ...

    def complete(self, prompt: str) -> str:
        return ""

    def choose(self, prompt: str, options: list[str]) -> str | None:
        return None


@LLMS.register("mock")
class MockLLM:
    """Deterministic stand-in for tests: follows ``script`` then picks the first option."""

    def __init__(self, script: list[str] | None = None, **_: Any) -> None:
        self.script = list(script or [])
        self.calls = 0
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.calls += 1
        self.prompts.append(prompt)
        return self.script.pop(0) if self.script else ""

    def choose(self, prompt: str, options: list[str]) -> str | None:
        self.calls += 1
        self.prompts.append(prompt)
        if self.script:
            return self.script.pop(0)
        return options[0] if options else None


@LLMS.register("anthropic")
class AnthropicLLM:
    """Real client; needs the ``llm`` extra and ANTHROPIC_API_KEY. Member 4 fills in prompts."""

    def __init__(self, model: str = "claude-sonnet-5-5", max_tokens: int = 300, **_: Any) -> None:
        import anthropic  # noqa: PLC0415

        self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        self.model, self.max_tokens, self.calls = model, max_tokens, 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        msg = self._client.messages.create(
            model=self.model, max_tokens=self.max_tokens, messages=[{"role": "user", "content": prompt}]
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

    def choose(self, prompt: str, options: list[str]) -> str | None:
        answer = self.complete(f"{prompt}\n\nAnswer with exactly one of: {', '.join(options)}").strip()
        return answer if answer in options else None


class BudgetedLLM:
    """Wraps any client and refuses (abstains) after ``budget`` calls."""

    def __init__(self, inner: Any, budget: int = 0) -> None:
        self.inner, self.budget, self.calls = inner, budget, 0

    def _ok(self) -> bool:
        if self.budget and self.calls >= self.budget:
            return False
        self.calls += 1
        return True

    def complete(self, prompt: str) -> str:
        return self.inner.complete(prompt) if self._ok() else ""

    def choose(self, prompt: str, options: list[str]) -> str | None:
        return self.inner.choose(prompt, options) if self._ok() else None
