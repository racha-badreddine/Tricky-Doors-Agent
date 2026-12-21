from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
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


class LLMHTTPError(RuntimeError):
    """Raised by a transport for a non-2xx answer (``status``) so the client can decide to retry."""

    def __init__(self, status: int, body: str = "") -> None:
        super().__init__(f"HTTP {status}: {body[:200]}")
        self.status = status


def _urllib_transport(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # noqa: S310 (url comes from our own config)
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise LLMHTTPError(e.code, e.read().decode("utf-8", "replace")) from e


_THINK = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_RETRY_STATUS = {429, 500, 502, 503, 504}


def parse_choice(answer: str, options: list[str]) -> str | None:
    """Map a free-text answer to one of ``options`` (exact name first, else the only option mentioned)."""
    text = _THINK.sub("", answer).strip().strip("`\"'*.:;, \n").lower()
    by_lower = {o.lower(): o for o in options}
    if text in by_lower:
        return by_lower[text]
    mentioned = [o for o in options if re.search(rf"(?<![\w]){re.escape(o.lower())}(?![\w])", text)]
    return mentioned[0] if len(mentioned) == 1 else None


@LLMS.register("openai_compat")
class OpenAICompatLLM:
    """One client for every OpenAI-compatible ``/chat/completions`` server.

    Works with Ollama / LM Studio / llama.cpp (local, or on Colab behind a tunnel) and hosted free tiers
    (Groq, OpenRouter, Gemini's OpenAI endpoint, Cerebras, Mistral, GitHub Models). Text only for now;
    needs no extra dependency. Failures (network, quota, bad JSON) never raise: the call abstains
    (``""`` / ``None``), so the router falls back to its priority order and the run keeps going.
    """

    def __init__(
        self,
        base_url: str = "http://localhost:11434/v1",
        model: str = "qwen2.5:7b-instruct",
        api_key: str = "",
        api_key_env: str = "TD_LLM_KEY",
        temperature: float = 0.0,
        max_tokens: int = 300,
        timeout: float = 120.0,
        max_retries: int = 2,
        retry_backoff: float = 1.0,
        extra_body: dict[str, Any] | None = None,
        transport: Callable[[str, dict[str, str], dict[str, Any], float], dict[str, Any]] | None = None,
        url_env: str = "TD_LLM_URL",
        model_env: str = "TD_LLM_MODEL",
        **_: Any,
    ) -> None:
        # ``TD_LLM_URL`` overrides the config, like TD_PERCEPTION_URL: a teammate can use the Ollama of another
        # laptop through a tunnel without editing configs (docs/remote-llm.md). "https://x.trycloudflare.com"
        # alone is completed to the OpenAI-compatible path "/v1".
        env_url = os.environ.get(url_env, "").strip() if url_env else ""
        if env_url:
            base_url = env_url if urllib.parse.urlsplit(env_url).path.strip("/") else env_url.rstrip("/") + "/v1"
        self.base_url = base_url.rstrip("/")
        # ``TD_LLM_MODEL`` overrides the config's model in the same way (e.g. a 14B model on a Colab T4), and
        # ``TD_LLM_KEY`` (default api_key_env) is the token of notebooks/colab_llm_server.ipynb's proxy.
        self.model = (os.environ.get(model_env, "").strip() if model_env else "") or model
        self.temperature, self.max_tokens, self.timeout = temperature, max_tokens, timeout
        self.max_retries, self.retry_backoff = max_retries, retry_backoff
        self.extra_body = dict(extra_body or {})
        self._key = api_key or (os.environ.get(api_key_env, "") if api_key_env else "")
        self._send = transport or _urllib_transport
        self.calls = 0
        self.errors = 0
        self.last_error = ""
        self.prompt_tokens = self.completion_tokens = 0

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self._key:
            h["Authorization"] = f"Bearer {self._key}"
        return h

    def complete(self, prompt: str) -> str:
        self.calls += 1
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            **self.extra_body,
        }
        url = f"{self.base_url}/chat/completions"
        for attempt in range(self.max_retries + 1):
            try:
                data = self._send(url, self._headers(), payload, self.timeout)
                usage = data.get("usage") or {}
                self.prompt_tokens += int(usage.get("prompt_tokens", 0) or 0)
                self.completion_tokens += int(usage.get("completion_tokens", 0) or 0)
                content = data["choices"][0]["message"]["content"] or ""
                return _THINK.sub("", content).strip()
            except LLMHTTPError as e:
                self.last_error = str(e)
                if e.status not in _RETRY_STATUS or attempt == self.max_retries:
                    break
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
                self.last_error = f"{type(e).__name__}: {e}"
                if attempt == self.max_retries:
                    break
            except (KeyError, IndexError, TypeError, ValueError) as e:  # malformed answer: retrying will not help
                self.last_error = f"bad response: {type(e).__name__}: {e}"
                break
            time.sleep(self.retry_backoff * (2**attempt))
        self.errors += 1
        return ""

    def preflight(self) -> str:
        """Is the server up, and does it serve ``model``? Raises with a clear message if not (a phone run
        would otherwise fall back to the rules on every decision without saying so)."""
        req = urllib.request.Request(f"{self.base_url}/models", headers=self._headers())
        try:
            with urllib.request.urlopen(req, timeout=10) as resp:  # noqa: S310 (url comes from our own config)
                data = json.loads(resp.read().decode("utf-8") or "{}")
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, ValueError) as e:
            raise RuntimeError(f"LLM server {self.base_url} not reachable ({type(e).__name__}: {e}); "
                               "start it (Ollama: `ollama serve`) or use a B1 config") from e
        names = [str(m.get("id", "")) for m in data.get("data") or [] if isinstance(m, dict)]
        if names and self.model not in names:
            raise RuntimeError(f"model {self.model!r} is not on {self.base_url} (it has: {', '.join(names[:8])}); "
                               f"Ollama: `ollama pull {self.model}`")
        return f"LLM server {self.base_url}: {self.model} ready"

    def choose(self, prompt: str, options: list[str]) -> str | None:
        if not options:
            return None
        answer = self.complete(
            f"{prompt}\n\nAnswer with exactly one of these words and nothing else: {', '.join(options)}"
        )
        return parse_choice(answer, options)


class BudgetedLLM:
    """Wraps any client and refuses (abstains) after ``budget`` calls."""

    def __init__(self, inner: Any, budget: int = 0) -> None:
        self.inner, self.budget, self.calls = inner, budget, 0
        self.abstentions = 0                      # choose() calls that returned no usable answer

    @property
    def model(self) -> str:
        """Name logged with every episode so results can be compared fairly."""
        return str(getattr(self.inner, "model", type(self.inner).__name__))

    def _ok(self) -> bool:
        if self.budget and self.calls >= self.budget:
            return False
        self.calls += 1
        return True

    def complete(self, prompt: str) -> str:
        return self.inner.complete(prompt) if self._ok() else ""

    def choose(self, prompt: str, options: list[str]) -> str | None:
        answer = self.inner.choose(prompt, options) if self._ok() else None
        if answer is None:
            self.abstentions += 1
        return answer

    @property
    def errors(self) -> int:
        return int(getattr(self.inner, "errors", 0) or 0)

    @property
    def last_error(self) -> str:
        return str(getattr(self.inner, "last_error", "") or "")

    def preflight(self) -> str:
        check = getattr(self.inner, "preflight", None)
        return check() if callable(check) else "no check for this LLM"

    def record_abstention(self) -> None:
        """For callers that use ``complete`` and parse the answer themselves (e.g. the reasoning router)."""
        self.abstentions += 1
