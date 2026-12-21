"""notebooks/colab_llm_server.ipynb: Ollama on a Colab T4 behind a token check (B2's LLM from a teammate)."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks" / "colab_llm_server.ipynb"


def _cells() -> list[str]:
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    return ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]


def test_notebook_is_valid_and_every_cell_compiles():
    cells = _cells()
    for src in cells:
        compile(src, "cell", "exec")
    joined = "\n".join(cells)
    assert 'MODEL = "qwen2.5:14b-instruct"' in joined and "start_new_session=True" in joined
    assert "$env:TD_LLM_KEY" in joined and "$env:TD_LLM_URL" in joined and "$env:TD_LLM_MODEL" in joined


def test_the_token_check_forwards_only_requests_with_the_token(monkeypatch):
    class Upstream(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            data = json.dumps({"data": [{"id": "qwen2.5:14b-instruct"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    up = ThreadingHTTPServer(("127.0.0.1", 0), Upstream)
    threading.Thread(target=up.serve_forever, daemon=True).start()
    proxy_cell = next(c for c in _cells() if "class TokenProxy" in c)
    env = {"PROXY_PORT": 0, "TOKEN": "s3cret"}
    exec(proxy_cell.replace('"http://127.0.0.1:11434"', f'"http://127.0.0.1:{up.server_port}"'), env)  # noqa: S102
    port = env["proxy"].server_port

    def get(path, token=None):
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        try:
            with urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}{path}", headers=headers),
                                        timeout=5) as r:
                return r.status
        except urllib.error.HTTPError as e:
            return e.code

    try:
        assert get("/v1/models") == 401 and get("/v1/models", "wrong") == 401
        assert get("/v1/models", "s3cret") == 200
        assert get("/api/pull", "s3cret") == 404                     # only the OpenAI-compatible API
        from tricky_doors.strategy.llm_client import OpenAICompatLLM

        monkeypatch.setenv("TD_LLM_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("TD_LLM_KEY", "s3cret")
        monkeypatch.setenv("TD_LLM_MODEL", "qwen2.5:14b-instruct")
        assert "qwen2.5:14b-instruct ready" in OpenAICompatLLM().preflight()
    finally:
        env["proxy"].shutdown()
        up.shutdown()
