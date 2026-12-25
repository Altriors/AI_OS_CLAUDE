"""Demo backend: registry/provenance, checkpoint loading, real-environment sessions, recording, training schema, and the API contract
checked against the UI's own TypeScript types (dashboard/src/api/types.ts)."""
import http.client
import json
import re
import shutil
import time
from pathlib import Path
from urllib.parse import quote, urlparse

import numpy as np
import pytest

from uhqdqn.demo.contract import ContractApi
from uhqdqn.demo.record import record_video
from uhqdqn.demo.registry import DemoError, list_models, load_checkpoint_agent, load_model
from uhqdqn.demo.selftest import Client
from uhqdqn.demo.server import start_server
from uhqdqn.demo.session import PlaySession
from uhqdqn.demo.training_manager import TrainingManager, config_fields, validate_config_values
from uhqdqn.config import build_config

TYPES_TS = Path(__file__).parents[1] / "dashboard" / "src" / "api" / "types.ts"


# ----------------------------------------------------------------------------- UI type contract (parsed from types.ts)
def required_fields(name: str, src: str) -> set:
    m = re.search(rf"export interface {name}\b([^{{]*)\{{", src)
    assert m, f"interface {name} not found in types.ts"
    i, depth = m.end(), 1
    while depth:
        depth += (src[i] == "{") - (src[i] == "}")
        i += 1
    body = src[m.end():i - 1]
    flat, d = "", 0
    for ch in body:
        d += (ch == "{") - (ch == "}") if ch in "{}" else 0
        if d == 0 and ch not in "{}":
            flat += ch
    flat = re.sub(r"/\*.*?\*/", "", re.sub(r"//[^\n]*", "", flat), flags=re.S)
    req = {n for n, q in re.findall(r"(\w+)(\?)?\s*:", flat) if not q}
    for base in re.findall(r"extends\s+(\w+)", m.group(1)):
        if base != "ListResponse":
            req |= required_fields(base, src)
    return req


def check(obj: dict, iface: str):
    src = TYPES_TS.read_text()
    missing = required_fields(iface, src) - set(obj)
    assert not missing, f"{iface}: response is missing required field(s) {sorted(missing)}"


needs_ui = pytest.mark.skipif(not TYPES_TS.exists(), reason="dashboard source not present")


@pytest.fixture(scope="module")
def server(demo_root):
    api = ContractApi(demo_root)
    srv, _, api, url = start_server(api, port=0)
    yield api, Client(url), url
    srv.shutdown()
    api.shutdown()


def mid(models, algo):
    return next(m["id"] for m in models if m["algorithm"] == algo)


# ----------------------------------------------------------------------------- registry & provenance
def test_pretrained_models_are_registered_with_honest_provenance(demo_root):
    entries = [e for e in list_models(demo_root) if e["badge"] == "PRETRAINED"]
    assert {e["algo"] for e in entries} == {"dqn", "hqdqn"}
    reg = json.load(open(demo_root / "demo_models" / "manifest.json"))["models"]
    for m in reg:
        assert m["selection"].startswith("final (last) checkpoint") and m["attempts"] == 1 and m["seed"] == 2000 and m["total_steps"] == 300
        assert m["eval"]["episodes"] == 3 and m["eval"]["seed_stream"] == "demo_export_eval" and len(m["eval"]["returns"]) == 3
        assert (demo_root / "demo_models" / "provenance" / m["id"] / "run_manifest.json").exists() and m["curve"]
    assert all(e["id"].startswith("pre:") and e["status"] == "ok" for e in entries)


def test_checkpoint_loading_detects_missing_corrupt_and_mismatched_files(demo_root, tmp_path):
    root = tmp_path / "r"
    shutil.copytree(demo_root, root)
    pid = "pre:cartpole_dqn_s2000"
    ck = root / "demo_models" / "cartpole_dqn_s2000.pt"
    assert load_model(pid, root).badge == "PRETRAINED"
    with pytest.raises(DemoError, match="trained on 'CartPole-v1'"):
        load_model(pid, root, expect_env="maze_v2")
    with pytest.raises(DemoError, match="not 'hqdqn'"):
        load_checkpoint_agent(ck, expect_algo="hqdqn")
    with pytest.raises(DemoError, match="not in the registry"):
        load_model("pre:nope", root)
    ck.write_bytes(b"corrupted" * 10)                      # file changed -> checksum differs from the manifest
    (e,) = [e for e in list_models(root) if e["id"] == pid]
    assert e["status"] == "checksum_mismatch"
    with pytest.raises(DemoError, match="cannot be loaded"):
        load_model(pid, root)
    with pytest.raises(DemoError, match="corrupted"):
        load_checkpoint_agent(ck)                          # unreadable payload
    ck.unlink()
    assert [e for e in list_models(root) if e["id"] == pid][0]["status"] == "missing_file"
    with pytest.raises(DemoError, match="not found"):
        load_checkpoint_agent(ck)


def test_untrained_models_are_never_listed_as_results_but_load_with_a_badge(demo_root):
    assert not [e for e in list_models(demo_root) if e["badge"] == "UNTRAINED"]
    lm = load_model("untrained:hqdqn:cartpole", demo_root)
    assert lm.badge == "UNTRAINED" and lm.agent.n_quantum_parameters() == 24


# ----------------------------------------------------------------------------- sessions drive the REAL env with the REAL model
def _session(demo_root, ids, **kw):
    lms = [load_model(i, demo_root) for i in ids]
    return PlaySession("t", lms, "cartpole", kw.pop("seed", 3), kw.pop("episodes", 50), kw.pop("fps", 100), **kw), lms


def _wait(cond, t=20):
    t0 = time.time()
    while time.time() - t0 < t:
        if cond():
            return
        time.sleep(0.05)
    raise TimeoutError


def test_the_models_action_is_what_the_environment_executes(demo_root):
    s, (lm,) = _session(demo_root, ["pre:cartpole_dqn_s2000"])
    try:
        s.pause()
        time.sleep(0.3)                                                    # let any in-flight live step finish before the override is installed
        calls = []
        lm_agent = s.slots[0].agent
        orig = lm_agent.greedy_action
        lm_agent.greedy_action = lambda obs: (calls.append(1), 1)[1]       # force "push right" and watch the real env respond
        base_seq = max((q for q, _ in s.events), default=-1)
        for i in range(6):                                                 # wait on the events themselves, never on fixed sleeps
            s.step_once()
            _wait(lambda: sum(1 for q, _ in s.events if q > base_seq) > i)
        evs = [e for q, e in s.events if q > base_seq and e["step"] > 0]
        assert len(evs) >= 2
        assert calls and all(e["action"] == 1 for e in evs)
        pos = [e["observation"][0] for e in evs]
        assert pos[-1] > pos[0]                                             # the cart really moved right under the model's actions
        assert len({e["frame"] for e in evs}) > 1 and all(len(e["qValues"]) == 2 for e in evs)
        lm_agent.greedy_action = orig
    finally:
        s.stop()


def test_pause_step_reset_and_episode_flow(demo_root):
    s, _ = _session(demo_root, ["pre:cartpole_dqn_s2000"], fps=60)
    try:
        _wait(lambda: s.latest_event() and s.latest_event()["step"] >= 3)
        s.pause(); time.sleep(0.3)
        a = s.latest_event()["step"]; time.sleep(0.4)
        assert s.latest_event()["step"] == a                                # paused: nothing moves
        s.step_once(); _wait(lambda: s.latest_event()["step"] != a)
        s.resume(); _wait(lambda: s.latest_event()["episode"] >= 2, 40)    # episodes roll over
        s.reset(full=True); _wait(lambda: s.latest_event()["episode"] == 1 and s.latest_event()["step"] <= 2)
        assert s.resets >= 1
    finally:
        s.stop()


def test_compared_agents_see_identical_start_states(demo_root):
    s, _ = _session(demo_root, ["pre:cartpole_dqn_s2000", "pre:cartpole_hqdqn_s2000"], fps=100)
    try:
        _wait(lambda: len([e for _, e in s.events if e["step"] == 0]) >= 2)
        starts = [e["observation"] for _, e in s.events if e["step"] == 0 and e["episode"] == 1][:2]
        assert starts[0] == starts[1]                                       # same seed -> same initial observation for both agents
        assert {e["modelBadge"] for _, e in s.events} == {"PRETRAINED"}
    finally:
        s.stop()


def test_greedy_false_adds_labelled_exploration(demo_root):
    s, _ = _session(demo_root, ["pre:cartpole_dqn_s2000"], greedy=False, fps=100)
    try:
        _wait(lambda: len(s.events) >= 120)
        assert any(e["explored"] for _, e in s.events)
    finally:
        s.stop()


# ----------------------------------------------------------------------------- recording
def test_video_recording_writes_a_readable_mp4_of_real_behaviour(demo_root, tmp_path):
    lm = load_model("pre:cartpole_hqdqn_s2000", demo_root)
    res = record_video(lm, "cartpole", tmp_path, seed=1, episodes=1, fmt="mp4")
    assert res["format"] == "mp4" and res["fallback_reason"] is None and res["bytes"] > 1000
    import imageio.v2 as imageio
    reader = imageio.get_reader(res["path"])
    frames = [f for f in reader]  # not list(reader): the ffmpeg reader reports len() == 2**63-1 (unknown), which makes list() try to preallocate
    reader.close()
    assert len(frames) == res["frames"] and not np.array_equal(frames[0], frames[len(frames) // 2])
    assert res["returns"] and res["returns"][0] > 0                         # the recorded return is the real episode return


def test_recording_falls_back_to_gif_when_mp4_is_unavailable(demo_root, tmp_path, monkeypatch):
    import imageio.v2 as imageio
    monkeypatch.setattr(imageio, "get_writer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no ffmpeg")))
    lm = load_model("pre:cartpole_dqn_s2000", demo_root)
    res = record_video(lm, "cartpole", tmp_path, seed=1, episodes=1, fmt="mp4")
    assert res["format"] == "gif" and "MP4 unavailable" in res["fallback_reason"] and Path(res["path"]).exists()


# ----------------------------------------------------------------------------- training schema (no process launched)
def test_config_schema_defaults_are_the_real_resolved_defaults():
    for algo, env in (("dqn", "cartpole"), ("hqdqn", "lunarlander"), ("rainbow", "maze_v2"), ("double_dqn", "mountaincar")):
        cfg = build_config(algo, env)
        f = {x["key"]: x for x in config_fields(algo, env)}
        assert f["agent.lr"]["default"] == cfg.agent.lr and f["agent.gamma"]["default"] == cfg.agent.gamma
        assert ("quantum.n_qubits" in f) == (algo.endswith("hqdqn")) and "agent.epsilon_end" in f  # every algorithm (canonical Rainbow too) explores epsilon-greedy
    assert "quantum.dueling_placement" not in {x["key"] for x in config_fields("hqdqn", "cartpole")}


def test_training_config_validation_rejects_bad_input(tmp_path):
    fields = config_fields("hqdqn", "cartpole")
    ok = validate_config_values(fields, {"quantum.n_qubits": 6, "agent.lr": "0.002", "quantum.reupload": True, "quantum.ansatz": "hardware_efficient"})
    assert ok["quantum.n_qubits"] == 6 and ok["agent.lr"] == 0.002
    for bad in ({"quantum.n_qubits": 9}, {"quantum.n_qubits": 4.5}, {"agent.lr": 5}, {"quantum.ansatz": "x"}, {"quantum.reupload": "yes"}, {"agent.evil": 1}, {"train.total_steps": 10}):
        with pytest.raises(DemoError):
            validate_config_values(fields, bad)
    tm = TrainingManager(tmp_path)
    with pytest.raises(DemoError, match="reserved"):
        tm.start("dqn", "cartpole", {"experiment.seed": 2})
    with pytest.raises(DemoError, match="barely start"):
        tm.start("dqn", "cartpole", {"train.total_steps": 600, "agent.learning_starts": 500})
    with pytest.raises(DemoError, match="Unsupported"):
        tm.start("dqn", "cartpole", {"quantum.n_qubits": 4})                 # classical algorithm: quantum keys are not accepted
    assert not (tmp_path / "demo_runs" / "dev").exists() and tm.active_id() is None


# ----------------------------------------------------------------------------- API contract vs the UI's types.ts
@needs_ui
def test_api_responses_satisfy_the_ui_types(server, tmp_path):
    api, c, url = server
    check(c.get("/api/health"), "Health")
    algos = c.get("/api/algorithms"); check(algos, "ListResponse")
    assert len(algos["items"]) == 4 and all(not (required_fields("AlgorithmInfo", TYPES_TS.read_text()) - set(i)) for i in algos["items"])
    envs = c.get("/api/environments")["items"]
    assert [e["id"] for e in envs] == ["CartPole-v1", "LunarLander-v3", "maze_v2", "MountainCar-v0"]
    for e in envs:
        check(e, "EnvInfo")
    models = c.get("/api/models")["items"]
    assert len(models) == 2
    for m in models:
        check(m, "ModelRecord")
        assert m["provenance"] == "PRETRAINED" and m["status"] == "available" and m["evalEpisodes"] == 3
    for ck in c.get(f"/api/checkpoints?model_id={quote(models[0]['id'], safe='')}")["items"]:
        check(ck, "CheckpointRecord")
    runs = c.get("/api/compare?environment=CartPole-v1")["items"]
    assert len(runs) == 2
    for r in runs:
        check(r, "CompareRun")
        assert r["curve"] and r["evalEpisodes"] == 3
    sch = c.get("/api/training/config-schema?algorithm=hqdqn&environment=CartPole-v1")
    check(sch, "ConfigSchema")
    for f in sch["fields"]:
        check(f, "ConfigField")
    assert c.get("/api/experiments")["items"] == [] and c.get("/api/recordings")["items"] == []


@needs_ui
def test_quantum_inspection_returns_real_stages_that_satisfy_the_ui_types(server):
    api, c, url = server
    hq = quote(mid(c.get("/api/models")["items"], "hqdqn"), safe="")
    circ = c.get(f"/api/inspect/circuit?model_id={hq}")
    check(circ, "CircuitDesc")
    assert circ["nQubits"] == 4 and circ["provenance"] == "PRETRAINED" and circ["layers"][0]["name"] == "Encoding" and len(circ["parameters"]) == 24
    assert circ["differentiation"] == "backprop" and "no quantum hardware" in circ["execution"]
    obs = [0.05, -0.3, 0.02, 0.4]
    f = c.post("/api/inspect/forward", {"modelId": mid(c.get("/api/models")["items"], "hqdqn"), "observation": obs})
    check(f, "ForwardResult")
    st = f["stages"]
    assert st["raw"]["values"] == obs and len(st["encoded"]["values"]) == 4 and all(abs(v) <= np.pi + 1e-6 for v in st["encoded"]["values"])
    assert len(st["measurement"]["expectations"]) == 4 and all(abs(v) <= 1 + 1e-6 for v in st["measurement"]["expectations"])
    assert len(st["measurement"]["probabilities"]) == 16 and abs(sum(st["measurement"]["probabilities"]) - 1) < 1e-6 and st["measurement"]["exact"] is True
    assert len(st["qValues"]["values"]) == 2 and st["qValues"]["selectedAction"] == int(np.argmax(st["qValues"]["values"]))
    assert f["baselineQValues"]["note"].startswith("Q-values of the separately trained classical DQN")  # clearly a different model
    # the inspector's numbers ARE the model's numbers: same Q-values as the agent that plays the environment
    from uhqdqn.demo.session import q_values_of
    lm = load_model(mid(c.get("/api/models")["items"], "hqdqn"), api.root)
    assert np.allclose(q_values_of(lm.agent, np.array(obs, np.float32)), st["qValues"]["values"], atol=1e-5)
    # a different observation changes the circuit outputs
    f2 = c.post("/api/inspect/forward", {"modelId": mid(c.get("/api/models")["items"], "hqdqn"), "observation": [0.9, 1.0, -0.2, -1.2]})
    assert f2["stages"]["measurement"]["expectations"] != st["measurement"]["expectations"]
    # finite shots: flagged as estimates, decoder recomputed from sampled features
    fs = c.post("/api/inspect/forward", {"modelId": mid(c.get("/api/models")["items"], "hqdqn"), "observation": obs, "shots": 2000})
    assert fs["stages"]["measurement"]["exact"] is False and fs["stages"]["measurement"]["shots"] == 2000
    assert np.allclose(fs["stages"]["measurement"]["expectations"], st["measurement"]["expectations"], atol=0.12)


def test_inspector_refuses_models_without_a_circuit_and_bad_input(server):
    api, c, url = server
    dqn = mid(c.get("/api/models")["items"], "dqn")
    with pytest.raises(RuntimeError, match="no quantum circuit"):
        c.get(f"/api/inspect/circuit?model_id={quote(dqn, safe='')}")
    with pytest.raises(RuntimeError, match="finite numbers"):
        c.post("/api/inspect/forward", {"modelId": mid(c.get("/api/models")["items"], "hqdqn"), "observation": [1, 2]})
    with pytest.raises(RuntimeError, match="shots"):
        c.post("/api/inspect/forward", {"modelId": mid(c.get("/api/models")["items"], "hqdqn"), "observation": [0, 0, 0, 0], "shots": 0})


@needs_ui
def test_watch_api_streams_real_steps_and_records(server):
    api, c, url = server
    m = next(m for m in c.get("/api/models")["items"] if m["algorithm"] == "hqdqn")
    w = c.post("/api/watch/session", {"algorithm": "hqdqn", "environment": "CartPole-v1", "modelId": m["id"], "seed": 0, "greedy": True})
    assert w["modelBadge"] == "PRETRAINED"
    sid = w["sessionId"]
    host = urlparse(url)
    conn = http.client.HTTPConnection(host.hostname, host.port, timeout=30)
    conn.request("GET", f"/api/watch/{sid}/stream")
    resp = conn.getresponse()
    assert resp.getheader("Content-Type") == "text/event-stream"
    c.post(f"/api/watch/{sid}/record/start")
    c.post(f"/api/watch/{sid}/play", {"speed": 4})
    msgs = []
    while len(msgs) < 6:
        line = resp.readline().decode()
        if line.startswith("data: "):
            msgs.append(json.loads(line[6:]))
    conn.close()
    for s in msgs:
        check(s, "WatchStep")
        assert s["sessionId"] == sid and s["modelBadge"] == "PRETRAINED"
    assert [s["step"] for s in msgs[:3]] == sorted(s["step"] for s in msgs[:3]) and msgs[1]["qValues"] and msgs[1]["frame"]
    rec = c.post(f"/api/watch/{sid}/record/stop")["recording"]
    check(rec, "Recording")
    assert rec["format"] == "mp4" and len(c.get(rec["url"])) > 1000
    c.post(f"/api/watch/{sid}/stop")
    with pytest.raises(RuntimeError, match="Unknown or closed"):
        c.get(f"/api/watch/{sid}/state")


def test_untrained_watch_is_clearly_labelled(server):
    api, c, url = server
    w = c.post("/api/watch/session", {"algorithm": "hqdqn", "environment": "CartPole-v1", "seed": 0, "greedy": True})
    try:
        assert w["modelBadge"] == "UNTRAINED" and w["modelId"] == "untrained:hqdqn:cartpole"
    finally:
        c.post(f"/api/watch/{w['sessionId']}/stop")


# ----------------------------------------------------------------------------- server hardening
def test_server_cors_traversal_and_error_handling(server, tmp_path):
    api, c, url = server
    host = urlparse(url)

    def raw(method, path, headers=None, body=None):
        conn = http.client.HTTPConnection(host.hostname, host.port, timeout=10)
        conn.request(method, path, body=body, headers=headers or {})
        r = conn.getresponse()
        data = r.read()
        return r, data

    r, _ = raw("GET", "/api/health", {"Origin": "http://localhost:5173"})
    assert r.getheader("Access-Control-Allow-Origin") == "http://localhost:5173"
    r, _ = raw("GET", "/api/health", {"Origin": "http://evil.example.com"})
    assert r.getheader("Access-Control-Allow-Origin") is None                # only local origins may call the API from a browser
    r, _ = raw("OPTIONS", "/api/watch/session", {"Origin": "http://127.0.0.1:5173"})
    assert r.status == 204 and "POST" in r.getheader("Access-Control-Allow-Methods")
    r, _ = raw("GET", "/videos/..%2F..%2Fdemo_models%2Fmanifest.json")
    assert r.status == 404
    r, data = raw("POST", "/api/watch/session", {"Content-Type": "application/json"}, b"{not json")
    assert r.status == 400 and "invalid JSON" in json.loads(data)["error"]
    r, data = raw("GET", "/api/nope")
    assert r.status == 400 and "unknown endpoint" in json.loads(data)["error"]


def test_static_ui_is_served_when_built_and_a_helpful_page_otherwise(demo_root, tmp_path):
    api = ContractApi(demo_root)
    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text("<div id=\"root\"></div>")
    (dist / "assets" / "a.js").write_text("console.log(1)")
    for d, expect_ui in ((dist, True), (tmp_path / "missing", False)):
        srv, _, _, url = start_server(api, port=0, dist=d)
        try:
            c = Client(url)
            page = c.get("/")
            assert (b'id="root"' in page) == expect_ui and (b"npm run build" in page) == (not expect_ui)
            if expect_ui:
                assert b"console.log" in c.get("/assets/a.js")
                with pytest.raises(RuntimeError):
                    c.get("/..%2F..%2Fetc/passwd")
        finally:
            srv.shutdown()
