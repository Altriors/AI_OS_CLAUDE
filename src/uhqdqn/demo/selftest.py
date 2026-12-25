"""End-to-end self-test of the examiner demo workflow against a REAL server: launch -> catalog -> load checkpoint -> run environment ->
inspect Q-values/circuit -> compare/evaluate -> train from the dashboard -> pause/resume -> save checkpoint -> record video.

Used by ``python scripts/demo.py --selftest`` (run it on the examiner's laptop before presenting) and by the test-suite.
Nothing is mocked: every step talks HTTP to the same server the browser uses.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from .contract import ContractApi
from .server import start_server


class Client:
    def __init__(self, base: str):
        self.base = base

    def get(self, path: str) -> Any:
        return self._do(urllib.request.Request(self.base + path))

    def post(self, path: str, body: Optional[Dict[str, Any]] = None) -> Any:
        return self._do(urllib.request.Request(self.base + path, data=json.dumps(body or {}).encode(), headers={"Content-Type": "application/json"}))

    def _do(self, req) -> Any:
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                raw = r.read()
                return json.loads(raw) if r.headers.get_content_type() == "application/json" else raw
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"HTTP {e.code}: {json.loads(e.read() or b'{}').get('error')}") from None


def _wait(cond: Callable[[], bool], timeout: float, what: str, every: float = 0.4) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(every)
    raise TimeoutError(f"timed out waiting for {what}")


def run_selftest(root: Optional[Path] = None, train_steps: int = 1200, verbose: bool = True, hybrid_train: bool = False) -> List[Tuple[str, bool, str]]:
    api = ContractApi(root) if root else ContractApi()
    srv, _, api, url = start_server(api, port=0)
    c = Client(url)
    results: List[Tuple[str, bool, str]] = []

    def step(name: str, fn: Callable[[], str]) -> None:
        try:
            detail = fn() or ""
            results.append((name, True, detail))
        except Exception as e:  # noqa: BLE001 - report every failure, keep going
            results.append((name, False, f"{type(e).__name__}: {e}"))
        if verbose:
            n, ok, d = results[-1]
            print(f"  [{'PASS' if ok else 'FAIL'}] {n}" + (f"  ({d})" if d else ""), flush=True)

    ctx: Dict[str, Any] = {}

    def s_health():
        h = c.get("/api/health")
        assert h["status"] == "ok" and h["quantumAvailable"], h
        return f"rendering={h['renderingAvailable']} gpu={h['gpu']}"

    def s_catalog():
        assert len(c.get("/api/algorithms")["items"]) == 4
        envs = c.get("/api/environments")["items"]
        assert len(envs) == 4
        ctx["models"] = c.get("/api/models")["items"]
        pre = [m for m in ctx["models"] if m.get("provenance") == "PRETRAINED" and m["status"] == "available"]
        ctx["pre"] = pre
        return f"{len(pre)} pretrained, {len(ctx['models'])} models total"

    def s_load():
        if not ctx["pre"]:
            return "no pretrained model found: skipped (use scripts/make_demo_models.py)"
        m = ctx["pre"][0]
        assert c.post(f"/api/models/{urllib.request.quote(m['id'], safe='')}/load")["modelId"] == m["id"]
        ctx["m"] = m
        assert c.get(f"/api/checkpoints?model_id={urllib.request.quote(m['id'], safe='')}")["items"]
        return m["name"]

    def s_watch():
        m = ctx.get("m")
        body = {"algorithm": m["algorithm"], "environment": m["environment"], "modelId": m["id"], "seed": 0, "greedy": True} if m else \
               {"algorithm": "dqn", "environment": "CartPole-v1", "seed": 0, "greedy": True}
        w = c.post("/api/watch/session", body)
        sid = w["sessionId"]
        ctx["sid"] = sid
        c.post(f"/api/watch/{sid}/play", {"speed": 4})
        _wait(lambda: c.get(f"/api/watch/{sid}/state").get("step", 0) >= 3, 30, "environment steps")
        s1 = c.get(f"/api/watch/{sid}/state")
        c.post(f"/api/watch/{sid}/pause")
        time.sleep(0.4)
        a = c.get(f"/api/watch/{sid}/state")["step"]
        time.sleep(0.5)
        assert c.get(f"/api/watch/{sid}/state")["step"] == a, "pause did not freeze the environment"
        c.post(f"/api/watch/{sid}/step")
        _wait(lambda: c.get(f"/api/watch/{sid}/state")["step"] != a, 10, "single step")
        assert s1["qValues"] and len(s1["qValues"]) >= 2 and s1["frame"] and s1["observation"]
        c.post(f"/api/watch/{sid}/reset")
        return f"badge={w['modelBadge']} q={['%.2f' % q for q in s1['qValues']]}"

    def s_record():
        sid = ctx["sid"]
        c.post(f"/api/watch/{sid}/record/start")
        c.post(f"/api/watch/{sid}/play", {"speed": 4})
        time.sleep(2.0)
        r = c.post(f"/api/watch/{sid}/record/stop")["recording"]
        vid = c.get(r["url"])
        assert isinstance(vid, (bytes, bytearray)) and len(vid) > 1000
        c.post(f"/api/watch/{sid}/stop")
        assert any(x["id"] == r["id"] for x in c.get("/api/recordings")["items"])
        return f"{r['format']} {r['frames']} frames {len(vid) // 1024} KB"

    def s_inspect():
        mid = ctx["m"]["id"] if ctx.get("m") and ctx["m"]["algorithm"] in ("hqdqn",) \
            else "untrained:hqdqn:cartpole"
        enc = urllib.request.quote(mid, safe="")
        circ = c.get(f"/api/inspect/circuit?model_id={enc}")
        f = c.post("/api/inspect/forward", {"modelId": mid})
        st = f["stages"]
        assert circ["nQubits"] >= 4 and circ["layers"] and st["measurement"]["expectations"] and st["qValues"]["values"]
        f2 = c.post("/api/inspect/forward", {"modelId": mid, "shots": 500})
        assert f2["stages"]["measurement"]["exact"] is False
        return f"{f['provenance']} qubits={circ['nQubits']} layers={len(circ['layers'])} Q={['%.2f' % v for v in st['qValues']['values']]}"

    def s_compare():
        envs = {m["environment"] for m in ctx["models"]}
        if not envs:
            return "no saved runs: skipped"
        env = sorted(envs)[0]
        runs = c.get(f"/api/compare?environment={urllib.request.quote(env, safe='')}")["items"]
        assert runs and all("curve" in r for r in runs)
        return f"{len(runs)} recorded runs on {env}"

    def s_train():
        sch = c.get("/api/training/config-schema?algorithm=hqdqn&environment=CartPole-v1")
        keys = [f["key"] for f in sch["fields"]]
        assert "quantum.n_qubits" in keys and "train.total_steps" in keys
        algo = "hqdqn" if hybrid_train else "dqn"
        cfg = {"train.total_steps": train_steps, "experiment.seed": 3001, "agent.learning_starts": 200}
        if hybrid_train:
            cfg["quantum.n_qubits"] = 4
        r = c.post("/api/training/start", {"algorithm": algo, "environment": "CartPole-v1", "config": cfg})
        rid = r["runId"]
        ctx["rid"] = rid
        _wait(lambda: c.get(f"/api/training/{rid}/status")["step"] > 0, 90, "first training progress")
        st = c.get(f"/api/training/{rid}/status")
        c.post(f"/api/training/{rid}/pause")
        _wait(lambda: c.get(f"/api/training/{rid}/status")["status"] in ("paused", "completed"), 90, "pause")
        stat = c.get(f"/api/training/{rid}/status")["status"]
        if stat == "paused":
            c.post(f"/api/training/{rid}/resume")
            _wait(lambda: c.get(f"/api/training/{rid}/status")["status"] in ("completed", "failed"), 240, "completion after resume", 1.0)
        fin = c.get(f"/api/training/{rid}/status")
        assert fin["status"] == "completed", fin
        assert fin["step"] == train_steps
        return f"paused->{'resumed' if stat == 'paused' else 'finished before pause'}; final step={fin['step']} evalReward={fin.get('evalReward')}"

    def s_saved():
        models = c.get("/api/models")["items"]
        live = [m for m in models if m.get("provenance") == "LIVE TRAINING"]
        assert live, "the finished live run did not appear as a LIVE TRAINING model"
        m = live[-1]
        enc = urllib.request.quote(m["id"], safe="")
        ck = c.get(f"/api/checkpoints?model_id={enc}")["items"]
        assert any(x["name"].startswith("last") for x in ck)
        w = c.post("/api/watch/session", {"algorithm": m["algorithm"], "environment": m["environment"], "modelId": m["id"], "seed": 0, "greedy": True})
        c.post(f"/api/watch/{w['sessionId']}/step")
        _wait(lambda: c.get(f"/api/watch/{w['sessionId']}/state").get("step", -1) >= 1, 20, "step on the freshly trained model")
        c.post(f"/api/watch/{w['sessionId']}/stop")
        return f"{m['id']} loadable; checkpoints: {[x['id'].split(':')[-1] for x in ck]}"

    def s_ui():
        page = c.get("/")
        return "UI served" if b"<div id=\"root\"" in page else "backend only (UI not built)"

    print(f"Self-test against {url}") if verbose else None
    for name, fn in (("health", s_health), ("catalog (algorithms/environments/models)", s_catalog), ("load checkpoint", s_load),
                     ("watch: play / pause / step / reset on the real environment", s_watch), ("record video from the live session", s_record),
                     ("quantum inspector: circuit + forward pass (exact and shots)", s_inspect), ("compare recorded runs", s_compare),
                     ("live training: start / pause / resume / complete", s_train), ("trained model is saved and watchable", s_saved), ("dashboard UI", s_ui)):
        step(name, fn)
    srv.shutdown()
    api.shutdown()
    return results
