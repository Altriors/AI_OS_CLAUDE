"""Quantum Inspector: the observation description, labels and forward pass must follow the SELECTED model's environment.

Checkpoints: the project's own demo HQDQN checkpoints (CartPole, Maze V2) are real trained models. LunarLander and MountainCar HQDQN models for the
default run use UNTRAINED hybrids (same code path, clearly not results); when the pilot archive is present under outputs/pilot/pilot_v1 the same checks
also run against the REAL trained pilot checkpoints (skipped, with a reason, otherwise)."""
import contextlib
import http.client
import io
import json
import socket
import struct
import time
from pathlib import Path

import numpy as np
import pytest

from uhqdqn.config import build_config
from uhqdqn.demo import inspector
from uhqdqn.demo.contract import ContractApi
from uhqdqn.demo.registry import DemoError
from uhqdqn.demo.server import start_server
from uhqdqn.envs import make_env

ROOT = Path(__file__).resolve().parents[1]
PILOT = ROOT / "outputs" / "pilot" / "pilot_v1"
EXPECTED = {
    "cartpole": ["Cart position", "Cart velocity", "Pole angle", "Pole angular velocity"],
    "lunarlander": ["Horizontal position", "Vertical position", "Horizontal velocity", "Vertical velocity", "Angle", "Angular velocity", "Left leg contact", "Right leg contact"],
    "maze_v2": ["Agent row (normalised)", "Agent column (normalised)", "Goal row offset", "Goal column offset", "Blocked up", "Blocked down", "Blocked left", "Blocked right"],
    "mountaincar": ["Car position", "Car velocity"],
}
DEMO_IDS = {"cartpole": "pre:cartpole_hqdqn_s2000", "maze_v2": "pre:maze_v2_hqdqn_s2000"}
MODEL_IDS = {**{s: f"untrained:hqdqn:{s}" for s in EXPECTED}, **DEMO_IDS}  # real demo checkpoints where they exist
ENV_TITLE = {"cartpole": "CartPole-v1", "lunarlander": "LunarLander-v3", "maze_v2": "Maze V2", "mountaincar": "MountainCar-v0"}


@pytest.fixture(scope="module")
def api():
    return ContractApi(ROOT)


@pytest.mark.parametrize("slug", list(EXPECTED))
def test_description_is_read_from_the_live_environment(slug):
    cfg = build_config("hqdqn", slug)
    info = inspector.observation_info(cfg, slug)
    env = make_env(cfg.env)
    assert info["dimension"] == env.observation_space.shape[0] == len(EXPECTED[slug])  # actual dimension, not an assumption
    assert [f["name"] for f in info["features"]] == EXPECTED[slug] and info["labelsVerified"] is True
    assert info["scaling"]["applied"] == (slug == "mountaincar")  # only MountainCar is scaled before the network sees it
    assert info["envName"] == ENV_TITLE[slug] and len(info["representation"]) > 20
    assert inspector.obs_labels(slug) == EXPECTED[slug]  # the legacy label table derives from the same source


def test_only_the_four_raw_dimensions_differ_while_the_circuit_has_four_qubits():
    dims = {s: inspector.observation_info(build_config("hqdqn", s), s)["dimension"] for s in EXPECTED}
    assert dims == {"cartpole": 4, "lunarlander": 8, "maze_v2": 8, "mountaincar": 2}
    assert {build_config("hqdqn", s).quantum.n_qubits for s in EXPECTED} == {4}  # raw dimension and qubit count are independent


@pytest.mark.parametrize("slug", ["lunarlander", "maze_v2", "mountaincar"])
def test_no_cartpole_vocabulary_outside_cartpole(slug):
    blob = json.dumps(inspector.observation_info(build_config("hqdqn", slug), slug)).lower()
    for word in ("cart", "pole"):
        assert word not in blob, f"{slug} description mentions '{word}'"


def test_maze_has_no_direction_and_the_reconstructed_state_equals_the_real_environment():
    cfg = build_config("hqdqn", "maze_v2")
    info = inspector.observation_info(cfg, "maze_v2")
    assert not any(w in f["name"].lower() or w in f["description"].lower() for f in info["features"] for w in ("direction", "heading", "orientation"))
    assert (info["maze"]["rows"], info["maze"]["cols"]) == (8, 8) and info["maze"]["walls"]
    env = make_env(cfg.env)
    obs, _ = env.reset(seed=1)
    rng = np.random.default_rng(0)
    for _ in range(40):  # compare with the environment's own position/goal at many states, not just the start
        st = inspector.maze_state(info, [float(x) for x in obs])
        u = env.unwrapped
        assert st["agentCell"] == [int(u.pos[0]), int(u.pos[1])] and st["goalCell"] == [int(u.goal[0]), int(u.goal[1])]
        obs, _, term, trunc, _ = env.step(int(rng.integers(4)))
        if term or trunc:
            obs, _ = env.reset(seed=2)


def test_mountaincar_raw_values_are_the_physical_observation():
    import gymnasium as gym
    cfg = build_config("hqdqn", "mountaincar")
    info = inspector.observation_info(cfg, "mountaincar")
    wrapped, plain = make_env(cfg.env), gym.make("MountainCar-v0")
    o_w, _ = wrapped.reset(seed=3)
    o_p, _ = plain.reset(seed=3)
    for a in [2, 2, 0, 1, 2, 2, 2, 0] * 5:
        o_w, *_ = wrapped.step(a)
        o_p, *_ = plain.step(a)
        np.testing.assert_allclose(inspector.network_to_raw(info, [float(x) for x in o_w]), o_p, atol=1e-6)  # inverse scaling reproduces the real physical values
        np.testing.assert_allclose(inspector.raw_to_network(info, [float(x) for x in o_p]), o_w, atol=1e-6)
    assert -1.2 <= o_p[0] <= 0.6 and -0.07 <= o_p[1] <= 0.07
    assert all(-1.0 <= v <= 1.0 for v in o_w)


@pytest.mark.parametrize("slug", list(EXPECTED))
def test_forward_pass_reports_actual_dimensions_labels_and_stages(api, slug):
    mid = MODEL_IDS[slug]
    obs = api.observation(mid)
    assert obs["dimension"] == len(EXPECTED[slug]) and obs["matchesModel"] is True and len(obs["sample"]["raw"]) == obs["dimension"]
    fw = api.forward({"modelId": mid, "observation": obs["sample"]["networkInput"]})
    raw, st, arch = fw["stages"]["raw"], fw["stages"], fw["architecture"]
    assert raw["labels"] == EXPECTED[slug] and raw["dimension"] == len(EXPECTED[slug]) and raw["envName"] == ENV_TITLE[slug]
    assert len(raw["values"]) == len(raw["networkInput"]) == arch["rawDim"] == arch["networkInputDim"]
    # the six stages have the sizes the architecture says: N raw -> encoder -> n_qubits angles -> measurements -> decoder -> actions
    assert len(st["preprocessed"]["values"]) == arch["encoderOutDim"] and len(st["encoded"]["values"]) == arch["nQubits"] == 4
    assert len(st["measurement"]["expectations"]) == arch["nMeasurements"] and len(st["qValues"]["values"]) == arch["nActions"] == len(arch["actionLabels"])
    assert st["qValues"]["labels"] == arch["actionLabels"] == inspector.ACTION_NAMES[slug]
    assert all(np.isfinite(v) for v in st["qValues"]["values"])
    if slug == "mountaincar":
        assert raw["scaling"]["applied"] and any(abs(a - b) > 1e-9 for a, b in zip(raw["values"], raw["networkInput"]))  # raw (physical) differs from the scaled input
    else:
        assert not raw["scaling"]["applied"] and raw["values"] == raw["networkInput"]
    assert (raw["derived"] is not None) == (slug == "maze_v2")


@pytest.mark.parametrize("slug", list(EXPECTED))
def test_raw_observation_input_gives_the_same_forward_pass_as_network_input(api, slug):
    mid = MODEL_IDS[slug]
    s = api.observation(mid)["sample"]
    a = api.forward({"modelId": mid, "observation": s["networkInput"]})["stages"]["qValues"]["values"]
    b = api.forward({"modelId": mid, "rawObservation": s["raw"]})["stages"]["qValues"]["values"]
    np.testing.assert_allclose(a, b, atol=1e-6)


@pytest.mark.parametrize("slug", list(EXPECTED))
def test_wrong_length_names_the_environment_and_its_features(api, slug):
    wrong = [0.0] * (len(EXPECTED[slug]) + 1)
    with pytest.raises(DemoError) as e:
        api.forward({"modelId": MODEL_IDS[slug], "observation": wrong})
    msg = str(e.value)
    assert f"{len(EXPECTED[slug])} finite numbers for {ENV_TITLE[slug]}" in msg and EXPECTED[slug][0] in msg and f"received {len(wrong)}" in msg


def test_sending_both_representations_is_refused(api):
    with pytest.raises(DemoError, match="not both"):
        api.forward({"modelId": MODEL_IDS["cartpole"], "observation": [0, 0, 0, 0], "rawObservation": [0, 0, 0, 0]})


@pytest.mark.skipif(not PILOT.is_dir(), reason="the pilot archive (outputs/pilot/pilot_v1) is not present on this machine")
@pytest.mark.parametrize("slug,seed", [(s, sd) for s in ("cartpole", "lunarlander", "maze_v2", "mountaincar") for sd in (1000, 1001)])
def test_real_trained_pilot_hqdqn_checkpoints(slug, seed):
    api = ContractApi(ROOT)
    mid = f"exp:outputs/pilot/pilot_v1/{slug}/hqdqn/seed_{seed}"
    obs = api.observation(mid)
    assert obs["provenance"] == "SAVED EXPERIMENT" and obs["dimension"] == len(EXPECTED[slug]) and obs["matchesModel"]
    fw = api.forward({"modelId": mid, "observation": obs["sample"]["networkInput"]})
    assert fw["stages"]["raw"]["labels"] == EXPECTED[slug] and len(fw["stages"]["encoded"]["values"]) == 4
    assert all(np.isfinite(fw["stages"]["qValues"]["values"]))


# ----------------------------------------------------------------------------------------------- HTTP and the Windows connection-abort noise
def _http(port, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    c.request(method, path, body=json.dumps(body) if body is not None else None, headers={"Content-Type": "application/json"})
    r = c.getresponse()
    return r.status, json.loads(r.read())


def test_http_observation_endpoint_and_the_error_body_the_page_displays(tmp_path):
    srv, th, _, _ = start_server(ContractApi(ROOT), port=0, dist=tmp_path / "nodist")
    port = srv.server_address[1]
    try:
        st, o = _http(port, "GET", "/api/inspect/observation?model_id=" + DEMO_IDS["maze_v2"].replace(":", "%3A"))
        assert st == 200 and o["dimension"] == 8 and o["envName"] == "Maze V2" and o["maze"]["rows"] == 8
        assert _http(port, "GET", "/api/inspect/observation?model_id=nope")[0] == 400
        st, e = _http(port, "POST", "/api/inspect/forward", {"modelId": DEMO_IDS["maze_v2"], "observation": [0, 0, 0, 0]})  # the original bug report
        assert st == 400 and "Observation must be 8 finite numbers for Maze V2" in e["error"]
        assert _http(port, "POST", "/api/inspect/forward", {"modelId": DEMO_IDS["maze_v2"], "rawObservation": o["sample"]["raw"]})[0] == 200
    finally:
        srv.shutdown()


def _serve_with(api_patch, tmp_path):
    api = ContractApi(ROOT)
    api_patch(api)
    err = io.StringIO()
    cm = contextlib.redirect_stderr(err)
    cm.__enter__()
    srv, th, _, _ = start_server(api, port=0, dist=tmp_path / "nodist")
    return srv, err, cm


def test_client_aborts_do_not_print_tracebacks_but_real_errors_still_do(tmp_path):
    def patch(api):
        def abort(*a, **k):
            raise ConnectionAbortedError(10053, "An established connection was aborted by the software in your host machine")  # what Windows raises
        api.algorithms = abort
        api.environments = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("genuine bug"))
    srv, err, cm = _serve_with(patch, tmp_path)
    port = srv.server_address[1]
    try:
        for path in ("/api/algorithms",):  # response aborted mid-request
            try:
                http.client.HTTPConnection("127.0.0.1", port, timeout=5).request("GET", path)
                c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
                c.request("GET", path)
                c.getresponse()
            except Exception:
                pass
        for _ in range(3):  # sockets dropped before any request (reset)
            s = socket.create_connection(("127.0.0.1", port))
            s.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            s.close()
        time.sleep(0.8)
        quiet = err.getvalue()
        assert "ConnectionAbortedError" not in quiet and "ConnectionResetError" not in quiet and "Exception occurred" not in quiet
        assert _http(port, "GET", "/api/health")[0] == 200  # the server keeps serving
        try:  # a GENUINE exception must still be reported
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            c.request("GET", "/api/environments")
            c.getresponse()
        except Exception:
            pass
        time.sleep(0.5)
        assert "genuine bug" in err.getvalue()
    finally:
        srv.shutdown()
        cm.__exit__(None, None, None)
