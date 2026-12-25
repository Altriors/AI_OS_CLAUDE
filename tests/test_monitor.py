"""Tests of the read-only experiment monitor. The lifecycle tests run the REAL trainer through the real CLI (tiny CartPole budgets, separate
temporary output roots, non-reserved seeds); nothing is mocked and nothing touches outputs/ of the project."""
import hashlib
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.parse import quote

import pytest

from uhqdqn.demo.contract import ContractApi
from uhqdqn.demo.monitor import RunMonitor, derive_status, downsample, pid_alive, read_csv_safe, read_json
from uhqdqn.demo.server import start_server
from uhqdqn.io_utils import LOCK_NAME, MANIFEST_NAME

ROOT = Path(__file__).resolve().parents[1]
TRAIN = str(ROOT / "scripts" / "train.py")
RUN_EXP = str(ROOT / "scripts" / "run_experiments.py")
TINY = ["--set", "agent.learning_starts=100", "--set", "train.eval_interval=500", "--set", "train.log_interval=100",
        "--set", "train.checkpoint_interval=500", "--set", "evaluation.episodes=2", "--set", "evaluation.final_episodes=2"]


def train_cmd(out: Path, seed: int, steps: int, name: str = "t", algo: str = "dqn", extra=()):
    return [sys.executable, TRAIN, "--algo", algo, "--env", "cartpole", "--seed", str(seed), "--kind", "pilot", "--name", name,
            "--output-root", str(out), "--total-steps", str(steps), "--quiet", *TINY, *extra]


def run_dir(out: Path, seed: int, name: str = "t", algo: str = "dqn") -> Path:
    return out / "pilot" / name / "cartpole" / algo / f"seed_{seed}"


def wait_for(cond, timeout=60.0, every=0.1):
    t0 = time.time()
    while time.time() - t0 < timeout:
        v = cond()
        if v:
            return v
        time.sleep(every)
    raise AssertionError("timed out waiting for condition")


def tree_hash(root: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(root.rglob("*")):
        if p.is_file():
            h.update(str(p.relative_to(root)).encode())
            h.update(p.read_bytes())
    return h.hexdigest()


def monitor_for(out: Path) -> RunMonitor:
    """Monitor whose project root is the parent of `out` (so outputs root == out when out is named 'outputs')."""
    return RunMonitor(out.parent)


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory):
    out = tmp_path_factory.mktemp("proj") / "outputs"
    r = subprocess.run(train_cmd(out, 9101, 1500), capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-500:] + r.stderr[-500:]
    return out


# ------------------------------------------------------------------------------------------------ helpers / tolerance
def test_pid_alive_never_signals_and_is_correct():
    assert pid_alive(os.getpid()) is True
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    assert pid_alive(p.pid) is False
    assert pid_alive("garbage") is None and pid_alive(-5) is False


def test_csv_reader_tolerates_partial_and_malformed_rows_and_never_invents_zeros(tmp_path):
    f = tmp_path / "eval.csv"
    f.write_text("global_step,n_episodes,mean_return,std_return,success_rate\n0,3,9.5,1.0,0.0\n500,3,,nan,0.5\n1000,3,12\n1500,3,20.0,2.0,1.0\n2000,3,7.0,", encoding="utf-8")
    rows = read_csv_safe(f)
    assert [r["global_step"] for r in rows] == ["0", "500", "1500"]  # short rows (incl. the half-written last line) are skipped
    assert read_csv_safe(tmp_path / "missing.csv") == []
    (tmp_path / "bad.csv").write_bytes(b"\xff\xfe\x00garbage\n\x00\x01")
    assert isinstance(read_csv_safe(tmp_path / "bad.csv"), list)
    assert read_json(tmp_path / "nope.json") is None
    (tmp_path / "trunc.json").write_text('{"a": 1', encoding="utf-8")
    assert read_json(tmp_path / "trunc.json") is None


def test_monitor_detail_maps_blank_or_nan_values_to_null_not_zero(completed_run, tmp_path):
    out = tmp_path / "outputs"
    dst = run_dir(out, 9101)
    dst.parent.mkdir(parents=True)
    shutil.copytree(run_dir(completed_run, 9101), dst)
    f = dst / "train_log.csv"
    lines = f.read_text().splitlines()
    head = lines[0].split(",")
    row = lines[1].split(",")
    row[head.index("loss")] = ""          # a logging window with no gradient update has no loss: blank in the CSV
    row[head.index("mean_q")] = "nan"
    lines[1] = ",".join(row)
    f.write_text("\n".join(lines) + "\n")
    m = monitor_for(out)
    tr = m.detail(m.runs()[0]["id"])["series"]["train"]
    assert tr[0]["loss"] is None and tr[0]["meanQ"] is None  # missing is null, never 0
    assert all(p["loss"] is None or p["loss"] > 0 for p in tr)


def test_downsample_keeps_endpoints_and_order():
    pts = [{"step": i} for i in range(5000)]
    d = downsample(pts, 100)
    assert len(d) <= 100 and d[0]["step"] == 0 and d[-1]["step"] == 4999 and [p["step"] for p in d] == sorted(p["step"] for p in d)
    assert downsample(pts[:50], 100) == pts[:50]


# ------------------------------------------------------------------------------------------------ status derivation
def _mk(tmp_path, manifest=None, lock=None, progress=False):
    d = tmp_path / "run"
    d.mkdir()
    if manifest is not None:
        (d / MANIFEST_NAME).write_text(json.dumps(manifest))
    if lock is not None:
        (d / LOCK_NAME).write_text(json.dumps(lock))
    if progress:
        (d / "progress.json").write_text("{}")
    return d


def test_status_mapping_for_every_terminal_state(tmp_path):
    for i, (raw, want) in enumerate((("completed", "completed"), ("failed", "failed"), ("interrupted", "interrupted"), ("weird", "unknown"))):
        d = tmp_path / f"r{i}"
        d.mkdir()
        (d / MANIFEST_NAME).write_text(json.dumps({"status": raw, "error": "boom"}))
        assert derive_status({"status": raw, "error": "boom"}, d)[0] == want
    assert derive_status(None, tmp_path)[0] == "unknown"


def test_running_requires_a_live_process_not_just_the_manifest(tmp_path):
    host = socket.gethostname()
    alive = _mk(tmp_path, {"status": "running"}, {"pid": os.getpid(), "host": host, "time": time.time()})
    assert derive_status({"status": "running"}, alive)[0] == "running"
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    d2 = tmp_path / "dead"
    d2.mkdir()
    (d2 / LOCK_NAME).write_text(json.dumps({"pid": p.pid, "host": host, "time": 0}))
    st, note = derive_status({"status": "running"}, d2)
    assert st == "interrupted" and "gone" in note
    d3 = tmp_path / "nolock"
    d3.mkdir()
    st, _ = derive_status({"status": "running"}, d3)
    assert st == "interrupted"  # no lock, no progress: abnormal end
    d4 = tmp_path / "foreign"
    d4.mkdir()
    (d4 / LOCK_NAME).write_text(json.dumps({"pid": 1, "host": "some-other-host", "time": 0}))
    (d4 / "progress.json").write_text("{}")
    assert derive_status({"status": "running"}, d4)[0] == "running"  # fresh progress from another host
    old = time.time() - 7200
    os.utime(d4 / "progress.json", (old, old))
    assert derive_status({"status": "running"}, d4)[0] == "interrupted"


# ------------------------------------------------------------------------------------------------ real runs
def test_observer_never_writes_to_run_directories(completed_run):
    out = completed_run
    before = tree_hash(out)
    m = monitor_for(out)
    rid = m.runs()[0]["id"]
    m.detail(rid), m.signature(rid), m.results("pilot", "t"), m.curves("pilot", "t"), m.runs(status="completed")
    assert tree_hash(out) == before


def test_completed_run_is_verified_and_final_result_is_the_last_checkpoint(completed_run):
    m = monitor_for(completed_run)
    (s,) = m.runs()
    assert s["status"] == "completed" and s["pct"] == 100.0 and s["kind"] == "pilot" and s["experiment"] == "t" and s["seed"] == 9101
    d = m.detail(s["id"])
    assert d["integrity"]["verified"] is True
    assert d["finalEval"]["primary"] == "last" and d["finalEval"]["last"]["episodes"] == 2
    res = m.results("pilot", "t")
    assert len(res["runs"]) == 1 and res["excluded"] == []
    assert res["summary"][0]["landed_mean"] is None and res["summary"][0]["steps_to_success_mean"] in (None,) or isinstance(res["summary"][0]["steps_to_success_mean"], float)
    assert "" not in res["summary"][0].values()  # not-applicable fields are null, never empty strings that a UI could coerce to 0
    assert res["runs"][0]["finalMean"] == d["finalEval"]["last"]["meanReturn"]


def test_graceful_stop_is_reported_interrupted_and_resume_completes(tmp_path):
    out = tmp_path / "outputs"
    cmd = train_cmd(out, 9102, 6000)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = monitor_for(out)
    try:
        wait_for(lambda: any(r["status"] == "running" and (r["step"] or 0) >= 500 for r in m.runs()), timeout=90)
        first = [r for r in m.runs()][0]
        assert first["status"] == "running" and first["checkpoints"]["last.pt"] in (True, False)
        wait_for(lambda: m.runs()[0]["checkpoints"]["last.pt"], timeout=60)
        (run_dir(out, 9102) / "STOP").write_text("")  # the project's documented graceful-stop mechanism
        p.wait(timeout=60)
    finally:
        if p.poll() is None:
            p.kill()
    (s,) = m.runs()
    assert s["status"] == "interrupted" and s["resumable"] is True and 0 < s["step"] < 6000
    stopped_at = s["step"]
    (run_dir(out, 9102) / "STOP").unlink(missing_ok=True)
    r = subprocess.run([*cmd, "--resume"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    (s,) = m.runs()
    assert s["status"] == "completed" and s["step"] == 6000 and stopped_at < 6000
    assert m.detail(s["id"])["integrity"]["verified"] is True
    assert m.detail(s["id"])["manifest"]["resumeSteps"]  # the resume is recorded in the manifest


def test_hard_kill_is_detected_as_interrupted_and_can_be_resumed(tmp_path):
    out = tmp_path / "outputs"
    cmd = train_cmd(out, 9103, 5000)
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    m = monitor_for(out)
    try:
        wait_for(lambda: any(r["status"] == "running" and r["checkpoints"]["last.pt"] for r in m.runs()), timeout=90)
        p.kill()  # a HARD kill on every platform (SIGKILL on POSIX, TerminateProcess on Windows): no cleanup, so the manifest still says "running" and the lock file is left behind
        p.wait(timeout=30)
    finally:
        if p.poll() is None:
            p.kill()
    assert read_json(run_dir(out, 9103) / MANIFEST_NAME)["status"] == "running"
    (run_dir(out, 9103) / LOCK_NAME).exists()
    (s,) = m.runs()
    assert s["manifestStatus"] == "running" and s["status"] == "interrupted" and "gone" in s["statusNote"] and s["resumable"] is True
    refused = subprocess.run([*cmd, "--resume"], cwd=ROOT, capture_output=True, text=True)  # stale lock: the trainer refuses without --break-lock
    assert refused.returncode != 0
    r = subprocess.run([*cmd, "--resume", "--break-lock"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    assert m.runs()[0]["status"] == "completed"


def test_failed_status_is_reported_with_the_recorded_error(completed_run, tmp_path):
    out = tmp_path / "outputs"
    d = run_dir(out, 9104)
    d.mkdir(parents=True)
    (d / MANIFEST_NAME).write_text(json.dumps({"schema_version": 1, "status": "failed", "error": "RuntimeError: boom", "algo": "dqn", "env_slug": "cartpole",
                                               "kind": "pilot", "experiment_name": "t", "seed": 9104, "total_steps_budget": 100}))
    (s,) = monitor_for(out).runs()
    assert s["status"] == "failed" and "boom" in s["error"] and s["resumable"] is False and s["pct"] is None


def test_a_corrupt_run_directory_does_not_break_the_listing(completed_run, tmp_path):
    out = tmp_path / "outputs"
    good = run_dir(out, 9101)
    good.parent.mkdir(parents=True)
    shutil.copytree(run_dir(completed_run, 9101), good)
    bad = run_dir(out, 9105)
    bad.mkdir(parents=True)
    (bad / MANIFEST_NAME).write_text("{ not json")
    (bad / "eval.csv").write_bytes(b"\x00\x01garbage")
    (bad / "progress.json").write_text("[1,2")
    rows = monitor_for(out).runs()
    assert {r["seed"] for r in rows} == {9101, 9105}
    assert next(r for r in rows if r["seed"] == 9105)["status"] == "unknown"
    assert next(r for r in rows if r["seed"] == 9101)["status"] == "completed"
    monitor_for(out).detail(next(r for r in rows if r["seed"] == 9105)["id"])  # must not raise


# ------------------------------------------------------------------------------------------------ plans / matrix
def test_formal_matrix_is_exactly_the_80_planned_runs():
    mx = RunMonitor(ROOT).matrix("formal")
    cells = mx["cells"]
    assert mx["total"] == 80 and len(cells) == 80
    assert len({(c["env"], c["label"], c["seed"]) for c in cells}) == 80  # no duplicates
    assert {c["seed"] for c in cells} == {0, 1, 2, 3, 4}
    assert {c["env"] for c in cells} == {"cartpole", "lunarlander", "maze_v2", "mountaincar"}
    assert {c["label"] for c in cells} == {"dqn", "double_dqn", "rainbow", "hqdqn"}
    assert len({c["expectedPath"] for c in cells}) == 80  # every run has its own directory
    assert all(c["expectedPath"].startswith("outputs/formal/formal_v1/") for c in cells)
    assert mx["plan"]["kind"] == "formal"
    pilot = RunMonitor(ROOT).matrix("pilot")
    assert pilot["total"] == 32 and not ({c["seed"] for c in pilot["cells"]} & {0, 1, 2, 3, 4})  # pilot and formal never share seeds
    assert all(c["expectedPath"].startswith("outputs/pilot/") for c in pilot["cells"])


def test_matrix_mixes_queued_completed_and_flags_unexpected_runs(tmp_path):
    proj = tmp_path
    (proj / "configs" / "experiments").mkdir(parents=True)
    (proj / "configs" / "experiments" / "mini.yaml").write_text(
        "experiment:\n  kind: pilot\n  name: mini\n  seeds: [9201, 9202]\n  environments: [cartpole]\n  algorithms: [dqn, double_dqn]\n"
        "overrides:\n  train: {total_steps: 600, eval_interval: 300, log_interval: 100, checkpoint_interval: 300}\n  evaluation: {episodes: 2, final_episodes: 2}\n"
        "  agent: {learning_starts: 100}\n")
    out = proj / "outputs"
    r = subprocess.run([sys.executable, RUN_EXP, "--spec", str(proj / "configs" / "experiments" / "mini.yaml"), "--output-root", str(out),
                        "--seeds", "9201", "--algos", "dqn"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-400:] + r.stderr[-400:]
    r = subprocess.run(train_cmd(out, 9299, 400, name="mini", extra=["--set", "agent.learning_starts=100"]), cwd=ROOT, capture_output=True, text=True)  # not in the plan
    assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]
    mx = RunMonitor(proj).matrix("mini")
    assert mx["total"] == 4 and mx["counts"]["completed"] == 1 and mx["counts"]["queued"] == 3 and mx["pct"] == 25.0
    done = next(c for c in mx["cells"] if c["status"] == "completed")
    assert (done["label"], done["seed"]) == ("dqn", 9201) and done["configMatchesPlan"] is True and done["checkpoints"]["last.pt"]
    # a run whose budget differs from the plan (400 vs 600 steps) is flagged as NOT matching the plan
    r = subprocess.run(train_cmd(out, 9201, 400, name="mini", algo="double_dqn", extra=["--set", "agent.learning_starts=100"]), cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-300:] + r.stderr[-300:]
    mx = RunMonitor(proj).matrix("mini")
    off = next(c for c in mx["cells"] if c["label"] == "double_dqn" and c["seed"] == 9201)
    assert off["status"] == "completed" and off["configMatchesPlan"] is False
    assert mx["counts"]["completed"] == 2 and mx["counts"]["queued"] == 2
    assert all(c["pct"] == 0.0 and c["runId"] is None for c in mx["cells"] if c["status"] == "queued")
    assert [u["seed"] for u in mx["unexpected"]] == [9299]
    by_seed = {g["key"]: g for g in mx["bySeed"]}
    assert by_seed[9201]["completed"] == 2 and by_seed[9202]["queued"] == 2
    assert mx["estimate"]["complete"] is True and mx["estimate"]["remainingSeconds"] is not None  # both algorithms have a completed reference run


def test_formal_run_requires_explicit_authorization_and_dry_run_creates_nothing(tmp_path):
    out = tmp_path / "o"
    r = subprocess.run([sys.executable, RUN_EXP, "--spec", str(ROOT / "configs" / "experiments" / "formal.yaml"), "--output-root", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2 and "authorization" in r.stderr and not out.exists()
    r = subprocess.run([sys.executable, RUN_EXP, "--spec", str(ROOT / "configs" / "experiments" / "formal.yaml"), "--output-root", str(out), "--dry-run"],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and "80 run(s)" in r.stdout and not out.exists()


# ------------------------------------------------------------------------------------------------ HTTP / SSE
def test_http_endpoints_and_sse_stream(completed_run, tmp_path):
    root = completed_run.parent
    srv, th, api, url = start_server(ContractApi(root), port=0, dist=tmp_path / "nodist")
    port = srv.server_address[1]
    try:
        def get(path):
            c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
            c.request("GET", path)
            r = c.getresponse()
            return r.status, json.loads(r.read())

        st, runs = get("/api/monitor/runs")
        assert st == 200 and len(runs["items"]) == 1
        rid = runs["items"][0]["id"]
        st, d = get("/api/monitor/runs/" + quote(rid, safe=""))
        assert st == 200 and d["run"]["status"] == "completed" and d["series"]["eval"]
        st, e = get("/api/monitor/runs/" + quote("nope/none", safe=""))
        assert st == 400 and "unknown run" in e["error"]
        assert get("/api/monitor/plans")[1]["items"]
        assert get("/api/monitor/matrix?plan=formal")[1]["total"] == 80
        assert get("/api/monitor/matrix?plan=does_not_exist")[0] == 400
        assert get("/api/monitor/results?kind=pilot&name=t")[1]["runs"]
        assert get("/api/monitor/curves?kind=pilot&name=t")[1]["items"]
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        c.request("GET", "/api/monitor/stream?run=" + quote(rid, safe=""))
        resp = c.getresponse()
        assert resp.status == 200 and "text/event-stream" in resp.getheader("Content-Type")
        line = b""
        while not line.startswith(b"data: "):
            line = resp.fp.readline()
        ev = json.loads(line[6:])
        assert ev["runs"][0]["id"] == rid and ev["detail"]["run"]["status"] == "completed"
        c.close()
    finally:
        srv.shutdown()


def test_live_sse_sees_progress_while_a_real_run_trains(tmp_path):
    out = tmp_path / "outputs"
    cmd = train_cmd(out, 9106, 4000)
    srv, th, api, url = start_server(ContractApi(tmp_path), port=0, dist=tmp_path / "nodist")
    port = srv.server_address[1]
    p = subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
        c.request("GET", "/api/monitor/stream")
        resp = c.getresponse()
        steps, statuses, t0 = [], set(), time.time()
        while time.time() - t0 < 120:
            line = resp.fp.readline()
            if not line.startswith(b"data: "):
                continue
            ev = json.loads(line[6:])
            if ev["runs"]:
                steps.append(ev["runs"][0]["step"])
                statuses.add(ev["runs"][0]["status"])
                if ev["runs"][0]["status"] == "completed":
                    break
        c.close()
        assert "running" in statuses and "completed" in statuses
        real = [s for s in steps if s is not None]
        assert len(set(real)) >= 3 and real == sorted(real)  # several distinct, monotonically increasing pushes without any page refresh
    finally:
        srv.shutdown()
        if p.poll() is None:
            p.kill()
