from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import logging
import os
import secrets
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from tricky_doors.contracts.observation import Observation
from tricky_doors.core.registries import PERCEIVERS

log = logging.getLogger(__name__)

TOKEN_ENV = "TD_PERCEPTION_TOKEN"
URL_ENV = "TD_PERCEPTION_URL"         # when set, it replaces the config's url (one place per Colab session)
# A restarted Colab server has a new tunnel URL (and token): written to this file while a run waits for the
# server, the run moves to it and gives it the identities it kept (python -m tricky_doors.perception.remote switch).
SWITCH_ENV = "TD_PERCEPTION_SWITCH"
SWITCH_FILE = "perception_switch.txt"
MAX_BODY = 30 * 1024 * 1024          # a phone screenshot is a few MB at most


# Answers that mean "the server is not there right now", not "perception failed on this frame":
# gateway errors, and Cloudflare's 52x codes when the quick tunnel or the Colab runtime is down.
UNREACHABLE_STATUS = {502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 527, 530}


class RemotePerceptionError(RuntimeError):
    """The perception server could not be reached or could not produce an Observation.

    ``unreachable``: no server answered (network, tunnel, Colab disconnect); waiting may help.
    ``fatal``: retrying cannot help (no token, wrong token); the agent stops at once.
    Neither: the server answered that perception failed on this frame; another screenshot may work.
    """

    def __init__(self, message: str, status: int | None = None, unreachable: bool = False,
                 fatal: bool = False) -> None:
        super().__init__(message)
        self.status = status                       # HTTP status when the server answered, else None
        self.unreachable, self.fatal = unreachable, fatal


# ----------------------------------------------------------------------------------------- server
def build_perceiver(config_path: str | Path, model: str | None = None) -> tuple[Any, str]:
    from tricky_doors.core.config import load_config  # noqa: PLC0415
    from tricky_doors.core.plugins import load_components  # noqa: PLC0415

    overrides = {"perception": {"options": {"model": model}}} if model else None
    cfg = load_config(config_path, overrides)
    load_components(cfg.plugins)
    if cfg.perception.kind == "remote":
        raise ValueError("the server needs a real perceiver config (e.g. configs/model_perception.yaml), not 'remote'")
    return PERCEIVERS.create(cfg.perception.kind, **cfg.perception.options), cfg.perception.kind


class PerceptionService:
    """The state behind the HTTP server: one perceiver, used by one request at a time."""

    def __init__(self, factory, token: str, kind: str = "") -> None:
        self.factory, self.token, self.kind = factory, token, kind
        self.perceiver = factory()
        self.requests = self.failures = 0
        self.started = time.time()
        self.history: dict[str, Any] | None = None   # the client's memory of hotspot boxes (POST /history)

    def authorized(self, given: str | None) -> bool:
        return bool(self.token) and hmac.compare_digest(given or "", self.token)

    def reset(self) -> None:
        """Fresh identities (rooms, items) for a new run, keeping the loaded models when possible."""
        old, new = self.perceiver, self.factory()
        if hasattr(old, "pipeline") and hasattr(new, "pipeline"):
            new.pipeline = old.pipeline
        self.perceiver = new
        self.history = None

    def export_session(self, have: str | None = None) -> dict[str, Any]:
        """The perceiver's identity session (scene/item IDs), or only its hash when the client already has it."""
        export = getattr(self.perceiver, "export_identity", None)
        payload = export() if callable(export) else None
        if payload is None:
            return {"supported": False}
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()
        return {"hash": digest, **({"unchanged": True} if digest == have else {"session": payload})}

    def import_session(self, payload: Any) -> None:
        """Continue the client's exploration after a server restart: same scenes and items, same IDs."""
        restore = getattr(self.perceiver, "import_identity", None)
        if not callable(restore):
            raise ValueError("this perceiver keeps no identity session")
        if not isinstance(payload, dict):
            raise ValueError("session must be a JSON object")
        restore(payload)

    def set_history(self, data: dict[str, Any]) -> int:
        """Keep the client's hotspot memory for the next frames; returns how many scenes it covers."""
        if not isinstance(data, dict) or not isinstance(data.get("scenes"), dict):
            raise ValueError("history must be a JSON object with a 'scenes' object")
        self.history = data
        return len(data["scenes"])

    def observe(self, image: bytes, step: int) -> dict[str, Any]:
        self.requests += 1
        if hasattr(self.perceiver, "hotspot_history_provider"):    # same object -> same hotspot id
            from .memory_history import snapshot_provider  # noqa: PLC0415

            self.perceiver.hotspot_history_provider = snapshot_provider(self.history) if self.history else None
        t0 = time.monotonic()
        obs = self.perceiver.observe(image, step)
        result = {"observation": obs.model_dump(mode="json"), "seconds": round(time.monotonic() - t0, 3)}
        if (reuse := getattr(self.perceiver, "last_prediction_reuse", None)) is not None:
            result["prediction_reuse"] = reuse
        if (inference := getattr(self.perceiver, "last_inference", None)) is not None:
            result["inference"] = inference
        return result


def make_handler(service: PerceptionService) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, fmt: str, *args: Any) -> None:  # one short line per request
            sys.stderr.write(f"[perception-server] {self.command} {self.path} -> {args[1] if len(args) > 1 else ''}\n")

        def do_GET(self) -> None:  # noqa: N802
            if urlparse(self.path).path != "/health":
                return self._send(404, {"error": "not found"})
            profile = getattr(service.perceiver, "profile", None)
            self._send(200, {"status": "ok", "perceiver": service.kind, "requests": service.requests,
                             "failures": service.failures, "uptime_s": round(time.time() - service.started),
                             **({"backend": profile()} if profile else {})})

        def do_POST(self) -> None:  # noqa: N802
            url = urlparse(self.path)
            if not service.authorized(self.headers.get("X-Token")):
                return self._send(401, {"error": "missing or wrong X-Token"})
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                return self._send(413, {"error": f"body larger than {MAX_BODY} bytes"})
            body = self.rfile.read(length) if length else b""
            if url.path == "/reset":
                service.reset()
                return self._send(200, {"status": "reset"})
            if url.path in ("/session/export", "/session/import"):
                try:
                    data = json.loads(body.decode("utf-8") or "{}")
                    if url.path == "/session/export":
                        return self._send(200, service.export_session((data or {}).get("have")))
                    service.import_session(data)
                except (ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
                    return self._send(400, {"error": f"bad session: {e}"})
                return self._send(200, {"status": "imported"})
            if url.path == "/history":
                try:
                    scenes = service.set_history(json.loads(body.decode("utf-8") or "null"))
                except (ValueError, UnicodeDecodeError) as e:
                    return self._send(400, {"error": f"bad history: {e}"})
                return self._send(200, {"status": "ok", "scenes": scenes})
            if url.path != "/observe":
                return self._send(404, {"error": "not found"})
            if not body:
                return self._send(400, {"error": "empty body: send the screenshot bytes"})
            step = None
            try:
                step = int(parse_qs(url.query).get("step", ["0"])[0])
                self._send(200, service.observe(body, step))
            except NotImplementedError as e:
                service.failures += 1
                self._send(501, {"error": f"NotImplementedError: {e}"})
            except Exception as e:  # noqa: BLE001 (report every perception failure to the client)
                service.failures += 1
                error: dict[str, Any] = {"error": f"{type(e).__name__}: {e}"}
                if step is not None and (inference := getattr(service.perceiver, "last_inference", None)) is not None:
                    error["inference"] = inference
                self._send(422, error)

    return Handler


def serve(
    config: str, host: str = "127.0.0.1", port: int = 8765, token: str = "", warmup: str = "", *,
    model: str | None = None, smoke_frames: tuple[str, ...] = (),
) -> None:
    token = token or os.environ.get(TOKEN_ENV, "") or secrets.token_urlsafe(16)
    kind_holder: dict[str, str] = {}

    def factory():
        perceiver, kind = build_perceiver(config, model) if model else build_perceiver(config)
        kind_holder["kind"] = kind
        return perceiver

    service = PerceptionService(factory, token)
    service.kind = kind_holder.get("kind", "")
    if warmup:                                     # load the models now, then forget the warm-up frame
        t0 = time.monotonic()
        try:
            service.observe(Path(warmup).read_bytes(), 0)
            print(f"warm-up done in {time.monotonic() - t0:.1f}s", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"warm-up frame not observed ({type(e).__name__}: {e}); models may still be loaded", flush=True)
        service.reset()
        service.requests = service.failures = 0
    resident = service.perceiver.live_resident() if smoke_frames else nullcontext()
    with resident:
        if smoke_frames:
            print(json.dumps({"backend": service.perceiver.profile()}), flush=True)
            for step, path in enumerate(smoke_frames):
                try:
                    result = service.observe(Path(path).read_bytes(), step)
                except Exception as e:  # noqa: BLE001
                    # The model loaded and answered, but the answer could not be read: the agent retries such
                    # frames in a run (a 422), so this must not stop the server (20 Dec Colab).
                    if type(e).__name__ != "SceneJSONError":
                        raise
                    print(json.dumps({"smoke_frame": Path(path).name, "unreadable_answer": str(e)[:300]}), flush=True)
                    continue
                obs = result["observation"]
                print(json.dumps({
                    "smoke_frame": Path(path).name, "seconds": result["seconds"],
                    "puzzle_kind": obs["puzzle_kind"], "inventory_known": obs["inventory_known"],
                    "key_candidates": [h for h in obs["hotspots"] if "key" in (h["label"] or "").casefold().split()],
                    "model_calls": result.get("inference", {}).get("model_calls"),
                    "gpu_memory": result.get("inference", {}).get("gpu_memory"),
                }), flush=True)
            service.reset()
            service.requests = service.failures = 0
        print(f"perception server ({service.kind}) on http://{host}:{port}", flush=True)
        if not smoke_frames:
            print(f"token: {token}", flush=True)
        with HTTPServer((host, port), make_handler(service)) as server:
            server.serve_forever()


# ----------------------------------------------------------------------------------------- client
def _frame_bytes(frame: Any) -> bytes:
    if isinstance(frame, bytes):
        return frame
    if isinstance(frame, Path):
        return frame.read_bytes()
    if hasattr(frame, "save") and hasattr(frame, "mode"):        # PIL image
        buf = BytesIO()
        frame.save(buf, format="PNG")
        return buf.getvalue()
    raise TypeError(f"remote perception needs an image (bytes, path or PIL image), got {type(frame).__name__}")


@PERCEIVERS.register("remote")
class RemotePerceiver:
    """Sends each screenshot to a perception server and returns its Observation."""

    def __init__(
        self, url: str = "http://127.0.0.1:8765", token: str = "", token_env: str = TOKEN_ENV,
        timeout: float = 300.0, reset_on_start: bool = True, reconnect_s: float = 120.0,
        reconnect_wait_s: float = 5.0, url_env: str | None = URL_ENV, **_: Any,
    ) -> None:
        configured_url = os.environ.get(url_env, "").strip() if url_env else ""
        self.url = (configured_url or url).rstrip("/")
        self.token = token or os.environ.get(token_env, "")
        self.timeout, self.reset_on_start = timeout, reset_on_start
        # When the server is unreachable, keep checking /health for up to reconnect_s seconds (waits
        # double from reconnect_wait_s, at most 30 s) before giving the frame up. 0 = fail at once.
        self.reconnect_s, self.reconnect_wait_s = reconnect_s, reconnect_wait_s
        self._started = False
        self.last_seconds: float | None = None      # model time on the server for the last frame
        self.last_prediction_reuse: dict[str, str | float] | None = None
        self.last_inference: dict[str, Any] | None = None
        # Set by app/build.py to WorldModel.hotspot_snapshot: sent before a frame whenever it changed,
        # so the server's perceiver keeps each object's id (perception/memory_history.py).
        self.hotspot_history_source: Callable[[], dict[str, Any]] | None = None
        self._history_sent: str | None = None
        self._history_supported = True
        # The server's identity session, fetched after each frame (only when it changed) and kept here and in
        # ``session_file`` (set by the agent to the run folder). A restarted server gets it back before the next
        # frame, so a Colab restart does not start a new exploration (20 Dec run 190208 stopped at step 153).
        self.session_payload: dict[str, Any] | None = None
        self.session_file: Path | None = None
        self.switch_file = Path(os.environ.get(SWITCH_ENV, "").strip() or SWITCH_FILE)
        self._session_hash: str | None = None
        self._session_supported = True
        self._observed = 0                  # frames this server answered for us
        self._restore = False
        self._switch_seen = self._switch_text()   # an old switch file from an earlier session is not followed

    def _request(self, method: str, path: str, body: bytes | None = None,
                 timeout: float | None = None) -> dict[str, Any]:
        headers = {"X-Token": self.token, "Content-Type": "application/octet-stream"}
        req = urllib.request.Request(f"{self.url}{path}", data=body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout or self.timeout) as resp:  # noqa: S310 (our config)
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            try:
                error = json.loads(e.read().decode("utf-8"))
                detail = error.get("error", "")
                if path.startswith("/observe?"):
                    self.last_inference = error.get("inference")
            except (ValueError, OSError):
                detail = ""
            if e.code in UNREACHABLE_STATUS:
                raise RemotePerceptionError(
                    f"cannot reach perception server at {self.url}: answered {e.code} (tunnel or Colab down?)",
                    e.code, unreachable=True) from e
            raise RemotePerceptionError(f"server answered {e.code}: {detail or e.reason}", e.code,
                                        fatal=e.code in (401, 403)) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise RemotePerceptionError(f"cannot reach perception server at {self.url}: {e}",
                                        unreachable=True) from e

    def _switch_text(self) -> str:
        try:
            return self.switch_file.read_text(encoding="utf-8")
        except OSError:
            return ""

    def _check_switch(self) -> bool:
        """A new server address (and token) written to ``switch_file`` since the run started: use it."""
        text = self._switch_text()
        if text == self._switch_seen:
            return False
        self._switch_seen = text
        lines = [line.strip() for line in text.splitlines() if line.strip()]
        if not lines:
            return False
        url, token = lines[0].rstrip("/"), (lines[1] if len(lines) > 1 else self.token)
        if (url, token) == (self.url, self.token):
            return False
        log.warning("perception server switch: %s -> %s (from %s)", self.url, url, self.switch_file)
        self.url, self.token = url, token
        return True

    def _wait_until_back(self, error: RemotePerceptionError, deadline: float) -> None:
        """Poll /health until the server answers again; re-raise ``error`` once ``deadline`` passes.

        Meanwhile a new address in ``switch_file`` is followed. A server that is new (switched to, or one that
        answered fewer frames than it gave us) gets the kept identity session before the next frame.
        """
        wait = max(0.05, self.reconnect_wait_s)
        log.warning("%s; waiting up to %.0f s for it to come back (a restarted Colab: write its URL and token to "
                    "%s, or run: python -m tricky_doors.perception.remote switch --url ... --token ...)",
                    error, max(0.0, deadline - time.monotonic()), self.switch_file.resolve())
        switched = False
        while time.monotonic() < deadline:
            time.sleep(min(wait, max(0.0, deadline - time.monotonic())))
            wait = min(wait * 2, 30.0)
            switched = self._check_switch() or switched
            try:
                info = self._request("GET", "/health", timeout=min(self.timeout, 15.0))
            except RemotePerceptionError as e:
                if not e.unreachable:
                    raise
                continue
            restarted = switched or int(info.get("requests", 0) or 0) < self._observed
            if restarted:
                self._restore = True
                self._observed = 0
            log.warning("perception server at %s is back%s", self.url,
                        " (a new server: it gets the kept rooms and items)" if restarted else "")
            return
        raise RemotePerceptionError(f"{error} (still unreachable after {self.reconnect_s:.0f} s)",
                                    error.status, unreachable=True) from error

    def _with_reconnect(self, call: Callable[[], Any]) -> Any:
        deadline: float | None = None
        while True:
            try:
                return call()
            except RemotePerceptionError as e:
                if not e.unreachable or self.reconnect_s <= 0:
                    raise
                if deadline is None:
                    deadline = time.monotonic() + self.reconnect_s
                self._wait_until_back(e, deadline)
                self._history_sent = None        # a restarted server has lost the ids: send them again

    def _send_history(self) -> None:
        if self.hotspot_history_source is None or not self._history_supported:
            return
        body = json.dumps(self.hotspot_history_source(), sort_keys=True)
        if body == self._history_sent:
            return
        try:
            self._request("POST", "/history", body.encode("utf-8"))
        except RemotePerceptionError as e:
            if e.status != 404:
                raise
            self._history_supported = False          # an older server: ids just will not carry over
            log.warning("perception server has no /history endpoint; hotspot ids will not be kept across frames")
            return
        self._history_sent = body

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health")

    def preflight(self) -> str:
        """Checked before a run (``tricky-doors --run``): token set and server answering. Fails fast."""
        if not self.token:
            raise RemotePerceptionError(f"no token: set the {TOKEN_ENV} environment variable (printed by the server)",
                                        fatal=True)
        if "CHANGE-ME" in self.url:
            raise RemotePerceptionError(f"no server url: set the {URL_ENV} environment variable to the tunnel URL "
                                        "(printed by the server), or url: in the config", fatal=True)
        info = self._request("GET", "/health", timeout=min(self.timeout, 15.0))
        return (f"perception server {self.url}: {info.get('perceiver', '?')}, up {info.get('uptime_s', '?')} s, "
                f"{info.get('requests', 0)} frames so far")

    def _observe_once(self, frame: Any, step: int) -> dict[str, Any]:
        if self.reset_on_start and not self._started:
            self._request("POST", "/reset", b"")
            self._history_sent = None
            self._started = True
        if self._restore:
            self._request("POST", "/reset", b"")
            if self.session_payload is not None:
                self._request("POST", "/session/import", json.dumps(self.session_payload).encode("utf-8"))
                log.warning("perception server got the kept identity session (%s)", self._session_hash)
            self._history_sent = None
            self._restore = False
        self._send_history()
        return self._request("POST", f"/observe?step={step}", _frame_bytes(frame))

    def _keep_session(self) -> None:
        """Fetch the server's identity session when it changed; never fails the frame."""
        if not self._session_supported:
            return
        try:
            data = self._request("POST", "/session/export", json.dumps({"have": self._session_hash}).encode("utf-8"))
        except RemotePerceptionError as e:
            if e.status == 404:
                self._session_supported = False       # an older server: a restart starts new identities
            else:
                log.warning("identity session not kept this frame: %s", e)
            return
        except Exception as e:  # noqa: BLE001 (keeping the session is a safety net, never a reason to fail a frame)
            log.warning("identity session not kept (%s: %s); a server restart will start new identities",
                        type(e).__name__, e)
            self._session_supported = False
            return
        if data.get("supported") is False:
            self._session_supported = False
            return
        if "session" in data:
            self.session_payload = data["session"]
            if self.session_file is not None:
                try:
                    staged = self.session_file.with_suffix(".tmp")
                    staged.write_text(json.dumps(self.session_payload), encoding="utf-8")
                    staged.replace(self.session_file)
                except OSError as e:
                    log.warning("could not write %s: %s", self.session_file, e)
        self._session_hash = data.get("hash", self._session_hash)

    def observe(self, frame: Any, step: int) -> Observation:
        self.last_prediction_reuse = None
        self.last_inference = None
        if not self.token:
            raise RemotePerceptionError(f"no token: set the {TOKEN_ENV} environment variable (printed by the server)",
                                        fatal=True)
        data = self._with_reconnect(lambda: self._observe_once(frame, step))
        self._observed += 1
        self._keep_session()
        self.last_seconds = data.get("seconds")
        self.last_prediction_reuse = data.get("prediction_reuse")
        self.last_inference = data.get("inference")
        return Observation.model_validate(data["observation"])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m tricky_doors.perception.remote")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve", help="run the perception server (on the GPU machine)")
    s.add_argument("--config", default="configs/model_perception.yaml")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8765)
    s.add_argument("--token", default="", help=f"shared secret (default: ${TOKEN_ENV}, else a random one is printed)")
    s.add_argument("--warmup", default="", help="a screenshot to load the models with before serving")
    s.add_argument("--model", help="override the configured perception model without fallback")
    s.add_argument("--smoke-frame", action="append", default=[],
                   help="require successful observation of this screenshot before serving and keep models resident")
    h = sub.add_parser("health", help="check a running server (from the local PC)")
    h.add_argument("--url", required=True)
    w = sub.add_parser("switch", help="a running agent waiting for a restarted Colab: move it to the new server")
    w.add_argument("--url", required=True)
    w.add_argument("--token", default="", help=f"the new server's token (default: ${TOKEN_ENV})")
    args = ap.parse_args(argv)
    if args.cmd == "switch":
        target = Path(os.environ.get(SWITCH_ENV, "").strip() or SWITCH_FILE)
        token = args.token or os.environ.get(TOKEN_ENV, "")
        target.write_text(f"{args.url.strip().rstrip('/')}\n{token}\n", encoding="utf-8")
        print(f"wrote {target.resolve()}: a run waiting for its perception server moves to {args.url} "
              "within ~30 s and keeps its rooms and items")
        return 0
    if args.cmd == "serve":
        serve(args.config, args.host, args.port, args.token, args.warmup,
              model=args.model, smoke_frames=tuple(args.smoke_frame))
        return 0
    try:
        health = RemotePerceiver(url=args.url, url_env="").health()     # exactly the --url given
    except RemotePerceptionError as e:
        hint = ("the tunnel address does not resolve (yet): wait a minute, check that cell 5 is still running "
                "and that the URL is the current one; or try another DNS / network"
                if "getaddrinfo" in str(e) or "Name or service" in str(e) else "is the server running?")
        print(f"not reachable: {e}\n  -> {hint}", file=sys.stderr)
        return 1
    print(json.dumps(health, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
