import pytest

from tricky_doors.core.registries import LLMS
from tricky_doors.strategy.llm_client import BudgetedLLM, LLMHTTPError, OpenAICompatLLM, parse_choice


def _reply(text, usage=None):
    return {"choices": [{"message": {"content": text}}], "usage": usage or {}}


def _client(responses, **kw):
    """Client whose transport replays ``responses`` (a value, or an exception to raise) and records requests."""
    sent = []
    queue = list(responses)

    def transport(url, headers, payload, timeout):
        sent.append((url, headers, payload))
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    return OpenAICompatLLM(transport=transport, retry_backoff=0, **kw), sent


def test_registered_and_request_shape():
    assert LLMS.create("openai_compat", model="m") is not None
    llm, sent = _client([_reply("hi", {"prompt_tokens": 5, "completion_tokens": 2})], base_url="http://x/v1/", model="m")
    assert llm.complete("hello") == "hi"
    url, headers, payload = sent[0]
    assert url == "http://x/v1/chat/completions"
    assert payload["model"] == "m" and payload["temperature"] == 0.0
    assert payload["messages"] == [{"role": "user", "content": "hello"}]
    assert "Authorization" not in headers
    assert (llm.prompt_tokens, llm.completion_tokens, llm.calls) == (5, 2, 1)


def test_api_key_from_env(monkeypatch):
    monkeypatch.setenv("MY_KEY", "secret")
    llm, sent = _client([_reply("ok")], api_key_env="MY_KEY")
    llm.complete("x")
    assert sent[0][1]["Authorization"] == "Bearer secret"


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("explore", "explore"), ("  Explore.\n", "explore"), ("`investigate`", "investigate"),
     ("<think>explore is bad</think>investigate", "investigate"),
     ("I would pick explore here", "explore"),
     ("explore or investigate", None), ("something else", None), ("", None)],
)
def test_parse_choice(answer, expected):
    assert parse_choice(answer, ["explore", "investigate"]) == expected


def test_choose_validates_and_abstains():
    llm, sent = _client([_reply("solve_puzzle"), _reply("explore")])
    assert llm.choose("which?", ["explore", "investigate"]) is None      # not an option -> abstain
    assert llm.choose("which?", ["explore", "investigate"]) == "explore"
    assert "explore, investigate" in sent[0][2]["messages"][0]["content"]


def test_retries_then_succeeds_on_rate_limit():
    llm, sent = _client([LLMHTTPError(429), _reply("fine")])
    assert llm.complete("x") == "fine"
    assert len(sent) == 2 and llm.errors == 0


def test_gives_up_quietly_and_counts_errors():
    llm, _ = _client([LLMHTTPError(503)] * 3, max_retries=2)
    assert llm.complete("x") == "" and llm.errors == 1 and "503" in llm.last_error
    llm2, sent2 = _client([LLMHTTPError(401)])                           # not retryable
    assert llm2.choose("q", ["a", "b"]) is None and len(sent2) == 1
    llm3, _ = _client([{"unexpected": 1}])                               # malformed body
    assert llm3.complete("x") == "" and "bad response" in llm3.last_error


def test_budget_wrapper_exposes_model_name():
    llm, _ = _client([_reply("a")], model="qwen-test")
    budgeted = BudgetedLLM(llm, budget=1)
    assert budgeted.model == "qwen-test"
    assert budgeted.choose("q", ["a", "b"]) == "a"
    assert budgeted.choose("q", ["a", "b"]) is None                      # budget spent -> abstains, no request
    assert budgeted.abstentions == 1


def test_b2_config_builds_and_logs_model(cfg_path):
    from tricky_doors.app.build import build
    from tricky_doors.core.config import load_config

    parts = build(load_config(cfg_path("eval_b2_ollama")))
    assert parts.llm.model == "qwen2.5:7b-instruct"


class _Resp:
    def __init__(self, body):
        self.body = body

    def read(self):
        return self.body.encode()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_preflight_names_the_model_problem(monkeypatch):
    import urllib.request

    import pytest

    from tricky_doors.strategy.llm_client import BudgetedLLM, OpenAICompatLLM

    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda req, timeout: _Resp('{"data": [{"id": "qwen2.5:7b-instruct"}]}'))
    assert "ready" in BudgetedLLM(OpenAICompatLLM(model="qwen2.5:7b-instruct")).preflight()
    with pytest.raises(RuntimeError, match="ollama pull llama3.1:8b"):
        OpenAICompatLLM(model="llama3.1:8b").preflight()

    def down(req, timeout):
        raise OSError("connection refused")

    monkeypatch.setattr(urllib.request, "urlopen", down)
    with pytest.raises(RuntimeError, match="not reachable"):
        OpenAICompatLLM().preflight()


def test_failed_calls_are_counted_for_the_report():
    from tricky_doors.strategy.llm_client import BudgetedLLM, OpenAICompatLLM

    def refuse(url, headers, payload, timeout):
        raise ConnectionError("refused")

    llm = BudgetedLLM(OpenAICompatLLM(transport=refuse, max_retries=0, retry_backoff=0))
    assert llm.complete("hi") == ""
    assert llm.errors == 1 and "refused" in llm.last_error


def test_a_b2_run_checks_the_llm_before_it_starts():
    from types import SimpleNamespace

    from tricky_doors.app.main import preflight
    from tricky_doors.strategy.llm_client import BudgetedLLM

    class Down:
        def preflight(self):
            raise RuntimeError("LLM server http://localhost:11434/v1 not reachable")

    class LLMRouter:
        pass

    class RuleRouter:
        pass

    def parts(router):
        return SimpleNamespace(device=None, perceiver=None, llm=BudgetedLLM(Down()), router=router(), skills={})

    assert preflight(parts(RuleRouter)) == []                       # B1: the LLM is not used, not checked
    assert preflight(parts(LLMRouter)) == ["llm: LLM server http://localhost:11434/v1 not reachable"]


def test_td_llm_url_overrides_the_config(monkeypatch):
    """docs/remote-llm.md: a teammate uses another laptop's Ollama through a tunnel, without editing configs."""
    from tricky_doors.strategy.llm_client import OpenAICompatLLM

    monkeypatch.delenv("TD_LLM_URL", raising=False)
    assert OpenAICompatLLM().base_url == "http://localhost:11434/v1"
    monkeypatch.setenv("TD_LLM_URL", "https://abc-def.trycloudflare.com")
    assert OpenAICompatLLM().base_url == "https://abc-def.trycloudflare.com/v1"        # /v1 added to a bare host
    monkeypatch.setenv("TD_LLM_URL", "https://abc-def.trycloudflare.com/v1/")
    assert OpenAICompatLLM(base_url="http://other:1/v1").base_url == "https://abc-def.trycloudflare.com/v1"


def test_td_llm_model_overrides_the_configured_model(monkeypatch):
    from tricky_doors.strategy.llm_client import OpenAICompatLLM

    monkeypatch.setenv("TD_LLM_MODEL", "qwen2.5:14b-instruct")
    assert OpenAICompatLLM(model="qwen2.5:7b-instruct").model == "qwen2.5:14b-instruct"
    monkeypatch.delenv("TD_LLM_MODEL")
    assert OpenAICompatLLM(model="qwen2.5:7b-instruct").model == "qwen2.5:7b-instruct"
