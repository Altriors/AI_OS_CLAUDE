"""Local, offline HTTP server: the dashboard API contract (JSON + Server-Sent Events) and the built React UI. stdlib only; binds to 127.0.0.1."""
from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
import traceback
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
from urllib.parse import parse_qs, unquote, urlparse

from . import paths
from .contract import ContractApi
from .monitor import RunMonitor
from .registry import DemoError

MAX_BODY = 1_000_000
LOCAL_ORIGIN = re.compile(r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$")
TERMINAL = ("completed", "failed", "stopped")
NO_UI_PAGE = ("<html><body style='font:15px sans-serif;max-width:640px;margin:40px auto'><h2>UH-QDQN backend is running</h2>"
              "<p>The dashboard UI has not been built yet. In the project folder run:</p><pre>cd dashboard\nnpm install\nnpm run build</pre>"
              "<p>then reload this page. The API is available under <code>/api/</code> (try <a href='/api/health'>/api/health</a>).</p></body></html>")


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """ThreadingHTTPServer that does not print a traceback when a client disconnects (see Handler.handle). Genuine errors are still printed."""
    client_disconnects = 0

    def handle_error(self, request, client_address) -> None:
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionError, TimeoutError)):
            self.client_disconnects += 1
            return
        super().handle_error(request, client_address)


def make_handler(api: ContractApi, dist: Path) -> type:
    monitor = RunMonitor(api.root)  # read-only observer of outputs/ (see monitor.py)

    mimetypes.add_type("application/javascript", ".js")
    mimetypes.add_type("text/css", ".css")

    class Handler(BaseHTTPRequestHandler):
        server_version = "UHQDQN-Demo"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt, *args):  # quiet
            pass

        def handle(self) -> None:
            """Browsers routinely abandon keep-alive sockets (tab navigation, fetch timeouts, EventSource reconnects). On Windows that surfaces as
            ConnectionAbortedError (WinError 10053) / ConnectionResetError (10054) while reading the next request line: normal, not an error."""
            try:
                super().handle()
            except ConnectionError:
                self.close_connection = True

        # ---- helpers
        def _cors(self) -> None:
            origin = self.headers.get("Origin")
            if origin and LOCAL_ORIGIN.match(origin):  # only the local dev server / same machine may call the API from a browser
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self._cors()
            self.end_headers()
            self.wfile.write(body)

        def _json(self, obj: Any, code: int = 200) -> None:
            self._send(code, json.dumps(obj, default=str, allow_nan=False).encode("utf-8"))

        def _body(self) -> Dict[str, Any]:
            n = int(self.headers.get("Content-Length") or 0)
            if n > MAX_BODY:
                raise DemoError("request too large")
            raw = self.rfile.read(n) if n else b"{}"
            try:
                data = json.loads(raw or b"{}")
            except json.JSONDecodeError:
                raise DemoError("invalid JSON body") from None
            if not isinstance(data, dict):
                raise DemoError("JSON body must be an object")
            return data

        def do_OPTIONS(self):  # CORS preflight
            self.send_response(204)
            self._cors()
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self): self._dispatch("GET")
        def do_POST(self): self._dispatch("POST")

        # ---- routing
        def _dispatch(self, method: str) -> None:
            url = urlparse(self.path)
            segs = [unquote(s) for s in url.path.split("/")]  # split first, THEN decode (ids may contain %2F)
            q = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if not url.path.startswith("/api/") and method == "GET":
                    return self._static(url.path)
                body = self._body() if method == "POST" else {}
                res = self._api(method, segs[2:], q, body)
                if res is None:  # SSE handled directly
                    return
                return self._json(res)
            except DemoError as e:
                return self._json({"error": str(e)}, 400)
            except ConnectionError:  # BrokenPipe / ConnectionReset / ConnectionAborted (WinError 10053): the browser abandoned the request; nothing to answer
                return
            except Exception as e:
                traceback.print_exc()
                try:
                    self._json({"error": f"{type(e).__name__}: {e}"}, 500)
                except Exception:
                    pass

        def _static(self, path: str) -> None:
            if path.startswith("/videos/"):
                name = Path(unquote(path[len("/videos/"):])).name  # no directory traversal
                f = api.videos_dir / name
                if not f.exists() or f.suffix not in (".mp4", ".gif"):
                    return self._json({"error": "video not found"}, 404)
                return self._send(200, f.read_bytes(), mimetypes.guess_type(name)[0] or "application/octet-stream")
            if not dist.exists():
                return self._send(200, NO_UI_PAGE.encode(), "text/html; charset=utf-8")
            rel = unquote(path).lstrip("/") or "index.html"
            f = (dist / rel).resolve()
            if dist.resolve() not in f.parents and f != dist.resolve() / "index.html":
                return self._json({"error": "not found"}, 404)
            if not f.is_file():
                return self._json({"error": "not found"}, 404)
            return self._send(200, f.read_bytes(), mimetypes.guess_type(str(f))[0] or "application/octet-stream")

        def _list(self, items) -> Dict[str, Any]:
            return {"source": "recorded" if not any(i.get("source") == "live" for i in items) else "live", "items": items}

        def _api(self, method: str, r: list, q: Dict[str, str], body: Dict[str, Any]) -> Any:
            n = len(r)
            if method == "GET":
                if r == ["health"]: return api.health()
                if r == ["algorithms"]: return {"source": "live", "items": api.algorithms()}
                if r == ["environments"]: return {"source": "live", "items": api.environments()}
                if r == ["models"]: return self._list(api.models(q.get("environment"), q.get("algorithm")))
                if r == ["models", "active"]: return api.active_model()
                if r == ["checkpoints"]: return self._list(api.checkpoints(q.get("model_id", "")))
                if r == ["experiments"]: return self._list(api.experiments(q.get("category")))
                if n == 3 and r[0] == "experiments" and r[2] == "metrics": return self._list(api.experiment_metrics(r[1]))
                if r == ["training", "config-schema"]: return api.config_schema(q.get("algorithm", ""), q.get("environment"))
                if n == 3 and r[0] == "training" and r[2] == "status": return api.training_status(r[1])
                if n == 3 and r[0] == "training" and r[2] == "stream": return self._stream_training(r[1])
                if n == 3 and r[0] == "watch" and r[2] == "state": return api.watch_state(r[1])
                if n == 3 and r[0] == "watch" and r[2] == "stream": return self._stream_watch(r[1])
                if r == ["recordings"]: return self._list(api.recordings())
                if r == ["compare"]:
                    ids = [x for x in q.get("run_ids", "").split(",") if x] or None
                    return self._list(api.compare(q.get("environment", ""), ids))
                if r == ["inspect", "circuit"]: return api.circuit(q.get("model_id", ""))
                if r == ["inspect", "observation"]: return api.observation(q.get("model_id", ""), int(q.get("seed", 0)))
                if r[:1] == ["monitor"]: return self._monitor(r[1:], q)
            else:
                if n == 3 and r[0] == "models" and r[2] == "load": return api.load_model_api(r[1])
                if r == ["training", "start"]: return api.training_start(body)
                if n == 3 and r[0] == "training": return api.training_control(r[1], r[2])
                if r == ["watch", "session"]: return api.watch_create(body)
                if n >= 3 and r[0] == "watch": return api.watch_control(r[1], "/".join(r[2:]), body)
                if r == ["inspect", "forward"]: return api.forward(body)
            raise DemoError(f"unknown endpoint {method} /api/{'/'.join(r)}")

        # ---- experiment monitor (read-only)
        def _monitor(self, r: list, q: Dict[str, str]) -> Any:
            try:
                if r == ["runs"]: return {"source": "live", "items": monitor.runs(q.get("kind"), q.get("name"), q.get("status"))}
                if len(r) == 2 and r[0] == "runs": return monitor.detail(r[1])
                if r == ["plans"]: return {"source": "recorded", "items": monitor.plans()}
                if r == ["matrix"]: return monitor.matrix(q.get("plan", ""))
                if r == ["results"]: return monitor.results(q.get("kind", ""), q.get("name", ""))
                if r == ["curves"]: return monitor.curves(q.get("kind", ""), q.get("name", ""), q.get("env"))
                if r == ["stream"]: return self._stream_monitor(q)
            except KeyError as e:
                raise DemoError(str(e.args[0] if e.args else e)) from None
            raise DemoError(f"unknown endpoint GET /api/monitor/{'/'.join(r)}")

        def _stream_monitor(self, q: Dict[str, str]) -> None:
            """Pushes the run list (+ the selected run's detail) whenever something observable changes; keep-alive otherwise."""
            rid, kind, name = q.get("run"), q.get("kind"), q.get("name")
            self._sse_open()
            last, idle = None, 0.0
            try:
                while True:
                    sig = monitor.signature(rid)
                    if sig != last:
                        payload: Dict[str, Any] = {"serverTime": time.time(), "runs": monitor.runs(kind, name)}
                        if rid:
                            try:
                                payload["detail"] = monitor.detail(rid)
                            except KeyError:
                                payload["detail"] = None
                        self._sse(payload)
                        last, idle = sig, 0.0
                    else:
                        idle += 1.0
                        if idle >= 8:
                            self.wfile.write(b": keep-alive\n\n"); self.wfile.flush(); idle = 0.0
                    time.sleep(1.0)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return None

        # ---- Server-Sent Events
        def _sse_open(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self._cors()
            self.end_headers()

        def _sse(self, obj: Any) -> None:
            self.wfile.write(b"data: " + json.dumps(obj, default=str, allow_nan=False).encode() + b"\n\n")
            self.wfile.flush()

        def _stream_watch(self, sid: str) -> None:
            s = api._session(sid)
            self._sse_open()
            last, idle = 0, 0.0
            try:
                while sid in api.watch:
                    evs = s.events_since(last)
                    for seq, ev in evs:
                        self._sse(api.watch_step(sid, ev))
                        last = seq
                    if evs:
                        idle = 0.0
                    else:
                        idle += 0.03
                        if idle >= 10:  # keep-alive comment so proxies / the browser keep the connection
                            self.wfile.write(b": keep-alive\n\n"); self.wfile.flush(); idle = 0.0
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return None

        def _stream_training(self, run_id: str) -> None:
            api.trainer.get(run_id)  # 400 if unknown
            self._sse_open()
            log_state = {"pos": 0}
            last_key, idle = None, 0.0
            try:
                while True:
                    ev = api.trainer.event(run_id, log_state)
                    key = json.dumps({k: v for k, v in ev.items() if k not in ("elapsedSec", "etaSec")}, default=str)
                    if key != last_key or ev.get("log"):
                        self._sse(ev)
                        last_key, idle = key, 0.0
                    else:
                        idle += 0.8
                        if idle >= 8:
                            self.wfile.write(b": keep-alive\n\n"); self.wfile.flush(); idle = 0.0
                    time.sleep(0.8)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass
            return None

    return Handler


def start_server(api: Optional[ContractApi] = None, host: str = "127.0.0.1", port: int = 0, dist: Optional[Path] = None
                 ) -> Tuple[QuietThreadingHTTPServer, threading.Thread, ContractApi, str]:
    api = api or ContractApi()
    srv = QuietThreadingHTTPServer((host, port), make_handler(api, Path(dist) if dist else paths.DASHBOARD_DIST))
    srv.daemon_threads = True
    t = threading.Thread(target=srv.serve_forever, daemon=True, name="demo-http")
    t.start()
    return srv, t, api, f"http://{host}:{srv.server_address[1]}"
