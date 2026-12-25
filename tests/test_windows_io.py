"""Windows file-sharing safety of the trainer <-> monitor interaction (regression tests for `PermissionError: [WinError 5]` raised by os.replace(progress.json)).

On Windows an ordinary open() does not grant FILE_SHARE_DELETE, so a file that a reader holds open cannot be replaced or deleted. The trainer replaces progress.json /
the manifest / the CSVs and deletes .run.lock, so a monitor read used to make the TRAINING RUN fail. Defences under test: readers open files with ``open_shared`` and writers
retry a bounded time on a sharing violation. What each test proves:
* test_concurrent_*: the real cross-process scenario. On Windows it reproduces the original failure without the fix; on POSIX it cannot (POSIX has no such restriction) and passes trivially.
* fault-injection tests: the retry logic (portable, run everywhere).
* emulated-Windows-API tests: the ctypes call sequence (flags, error mapping, fallback) with a fake kernel32, so typos are caught anywhere; they do NOT prove real Windows semantics.
* source-guard tests: no raw open() of a trainer-replaced file can be reintroduced."""
import ast
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from uhqdqn import io_utils
from uhqdqn.demo import monitor
from uhqdqn.io_utils import (LOCK_NAME, MANIFEST_NAME, RunLock, atomic_write_json, open_shared, read_manifest, read_text_shared, replace_with_retry, unlink_with_retry,
                             write_manifest)
from uhqdqn.metrics import truncate_csv_after_step

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def fast_sleep(monkeypatch):
    monkeypatch.setattr(io_utils.time, "sleep", lambda s: None)


# ----------------------------------------------------------------------------------------------- writer-side retry (fault injection)
def test_atomic_write_survives_transient_sharing_violations(tmp_path, monkeypatch, fast_sleep):
    target = tmp_path / "progress.json"
    atomic_write_json(target, {"global_step": 1})
    real, calls = os.replace, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 4:  # what Windows does while a reader holds the destination open
            raise PermissionError(13, "[WinError 5] Access is denied")
        return real(src, dst)

    monkeypatch.setattr(io_utils.os, "replace", flaky)
    atomic_write_json(target, {"global_step": 2})
    assert calls["n"] == 5 and json.loads(target.read_text()) == {"global_step": 2}
    assert [p.name for p in tmp_path.iterdir()] == ["progress.json"]  # no temp file left behind


def test_atomic_write_gives_up_after_a_bounded_time_and_keeps_the_old_file(tmp_path, monkeypatch, fast_sleep):
    target = tmp_path / "progress.json"
    atomic_write_json(target, {"global_step": 1})
    calls = {"n": 0}

    def always(src, dst):
        calls["n"] += 1
        raise PermissionError(13, "[WinError 5] Access is denied")

    monkeypatch.setattr(io_utils.os, "replace", always)
    with pytest.raises(PermissionError):
        atomic_write_json(target, {"global_step": 2})
    assert calls["n"] == len(io_utils._RETRY_DELAYS) + 1  # bounded: not an infinite loop
    assert json.loads(target.read_text()) == {"global_step": 1}  # the atomic guarantee: the old content is intact, never half-written
    assert [p.name for p in tmp_path.iterdir()] == ["progress.json"]  # the temp file was cleaned up


def test_non_sharing_errors_are_not_retried(tmp_path, monkeypatch, fast_sleep):
    calls = {"n": 0}

    def disk_full(src, dst):
        calls["n"] += 1
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(io_utils.os, "replace", disk_full)
    with pytest.raises(OSError):
        replace_with_retry(tmp_path / "a", tmp_path / "b")
    assert calls["n"] == 1


def test_winerror_codes_count_as_sharing_violations():
    assert io_utils.is_sharing_violation(PermissionError())
    for code in (5, 32, 33):
        e = OSError(0, "x")
        e.winerror = code
        assert io_utils.is_sharing_violation(e)
    assert not io_utils.is_sharing_violation(FileNotFoundError())


def test_lock_release_and_unlink_survive_a_reader_holding_the_file(tmp_path, monkeypatch, fast_sleep):
    run = tmp_path / "run"
    real, calls = Path.unlink, {"n": 0}

    def flaky(self, missing_ok=False):
        if self.name == LOCK_NAME:
            calls["n"] += 1
            if calls["n"] <= 3:
                raise PermissionError(13, "[WinError 32] being used by another process")
        return real(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "unlink", flaky)
    with RunLock(run):
        assert (run / LOCK_NAME).exists()
    assert not (run / LOCK_NAME).exists() and calls["n"] == 4  # released after retries; the run does not fail at exit
    unlink_with_retry(run / "does-not-exist")  # a missing file is fine


def test_csv_truncate_on_resume_survives_a_reader(tmp_path, monkeypatch, fast_sleep):
    f = tmp_path / "eval.csv"
    f.write_text("global_step,mean_return\n0,1\n500,2\n1000,3\n", encoding="utf-8")
    real, calls = os.replace, {"n": 0}

    def flaky(src, dst):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "[WinError 5] Access is denied")
        return real(src, dst)

    monkeypatch.setattr(io_utils.os, "replace", flaky)
    assert truncate_csv_after_step(f, 500) == 2 and calls["n"] == 3
    assert f.read_text(encoding="utf-8").replace("\r\n", "\n") == "global_step,mean_return\n0,1\n500,2\n"


# ----------------------------------------------------------------------------------------------- reader side
def test_open_shared_reads_text_binary_and_reports_missing_files(tmp_path):
    f = tmp_path / "a.json"
    f.write_bytes(b'{"x": 1}\r\n')
    with open_shared(f, "r", encoding="utf-8") as h:
        assert json.load(h) == {"x": 1}
    with open_shared(f, "rb") as h:
        assert h.read() == b'{"x": 1}\r\n'
    assert read_text_shared(f).strip() == '{"x": 1}'
    with pytest.raises(FileNotFoundError):
        open_shared(tmp_path / "missing.json")
    with open_shared(tmp_path / "w.txt", "w", encoding="utf-8") as h:  # write modes are the ordinary open()
        h.write("ok")
    assert (tmp_path / "w.txt").read_text() == "ok"


class _FakeKernel32:
    """Stands in for kernel32 so the call sequence and flags of the Windows branch run on any OS. Its 'handle' is a real file descriptor."""

    def __init__(self, fail_with=None):
        self.calls, self.closed, self.fail_with = [], [], fail_with
        self.INVALID = (1 << 64) - 1

    def CreateFileW(self, path, access, share, sec, disposition, attrs, template):
        self.calls.append((path, access, share, disposition, attrs))
        if self.fail_with is not None:
            return self.INVALID
        return os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))

    def CloseHandle(self, h):
        self.closed.append(h)


def _fake_windows(monkeypatch, k32, open_osfhandle=None, last_error=2):
    import ctypes
    api_ctypes = SimpleNamespace(c_void_p=ctypes.c_void_p, get_last_error=lambda: last_error,
                                 WinError=lambda code: (FileNotFoundError(2, "The system cannot find the file specified") if code == 2 else PermissionError(13, f"[WinError {code}]")))
    msvcrt = SimpleNamespace(open_osfhandle=open_osfhandle or (lambda handle, flags: handle))
    monkeypatch.setattr(io_utils, "_IS_WINDOWS", True)
    monkeypatch.setattr(io_utils, "_win_api", lambda: (api_ctypes, k32, msvcrt))


def test_emulated_windows_branch_grants_share_delete_and_reads_correctly(tmp_path, monkeypatch):
    f = tmp_path / "progress.json"
    f.write_text('{"global_step": 7}', encoding="utf-8")
    k32 = _FakeKernel32()
    k32.INVALID = __import__("ctypes").c_void_p(-1).value
    _fake_windows(monkeypatch, k32)
    with open_shared(f, "r", encoding="utf-8") as h:
        assert json.load(h) == {"global_step": 7}
    path, access, share, disposition, attrs = k32.calls[0]
    assert os.fspath(path) == os.fspath(f) and access == 0x80000000 and disposition == 3  # GENERIC_READ, OPEN_EXISTING
    assert share == 0x7 and share & 0x4  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE: the whole point of the fix
    with open_shared(f, "rb") as h:
        assert h.read() == b'{"global_step": 7}'


def test_emulated_windows_branch_error_mapping_and_cleanup(tmp_path, monkeypatch):
    import ctypes
    k32 = _FakeKernel32(fail_with=2)
    k32.INVALID = ctypes.c_void_p(-1).value
    _fake_windows(monkeypatch, k32, last_error=2)
    with pytest.raises(FileNotFoundError):  # a failed CreateFileW becomes the matching OSError subclass
        open_shared(tmp_path / "nope.json")
    k32b = _FakeKernel32()
    k32b.INVALID = ctypes.c_void_p(-1).value

    def boom(handle, flags):
        raise OSError("bad handle")

    f = tmp_path / "x.json"
    f.write_text("{}")
    _fake_windows(monkeypatch, k32b, open_osfhandle=boom)
    with pytest.raises(OSError):
        open_shared(f)
    assert len(k32b.closed) == 1  # the handle is closed again if it could not be wrapped


def test_open_shared_falls_back_to_plain_open_if_the_windows_api_is_unavailable(tmp_path, monkeypatch):
    f = tmp_path / "a.txt"
    f.write_text("hello", encoding="utf-8")
    monkeypatch.setattr(io_utils, "_IS_WINDOWS", True)

    def unavailable():
        raise ImportError("no ctypes.WinDLL")

    monkeypatch.setattr(io_utils, "_win_api", unavailable)
    assert read_text_shared(f) == "hello"


def test_monitor_retries_a_transient_sharing_violation_and_never_raises(tmp_path, monkeypatch):
    f = tmp_path / "progress.json"
    f.write_text('{"global_step": 3}', encoding="utf-8")
    real, calls = monitor.open_shared, {"n": 0}

    def flaky(*a, **k):
        calls["n"] += 1
        if calls["n"] <= 2:
            raise PermissionError(13, "[WinError 32] sharing violation")
        return real(*a, **k)

    monkeypatch.setattr(monitor, "open_shared", flaky)
    assert monitor.read_json(f) == {"global_step": 3} and calls["n"] == 3
    monkeypatch.setattr(monitor, "open_shared", lambda *a, **k: (_ for _ in ()).throw(PermissionError(13, "locked")))
    t0 = time.time()
    assert monitor.read_json(f) is None and monitor.read_csv_safe(tmp_path / "x.csv") == [] and monitor.read_yaml(f) == {}  # gives up quietly, quickly
    assert time.time() - t0 < 2.0
    calls["n"] = 0
    monkeypatch.setattr(monitor, "open_shared", lambda *a, **k: (calls.__setitem__("n", calls["n"] + 1), (_ for _ in ()).throw(FileNotFoundError()))[1])
    assert monitor.read_json(tmp_path / "gone.json") is None and calls["n"] == 1  # a missing file is 'no data yet': not retried


# ----------------------------------------------------------------------------------------------- source guards
def _raw_open_calls(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Call) and ((isinstance(n.func, ast.Name) and n.func.id == "open") or (isinstance(n.func, ast.Attribute) and n.func.attr == "read_text"))]


def test_the_monitor_never_uses_a_raw_open_or_read_text():
    lines = _raw_open_calls(ROOT / "src" / "uhqdqn" / "demo" / "monitor.py")
    src = (ROOT / "src" / "uhqdqn" / "demo" / "monitor.py").read_text(encoding="utf-8").splitlines()
    offending = [(n, src[n - 1].strip()) for n in lines if "/proc/" not in src[n - 1]]  # the only exception: the POSIX zombie check in /proc
    assert offending == [], f"raw open()/read_text() in monitor.py (must use io_utils.open_shared): {offending}"


@pytest.mark.parametrize("rel,forbidden", [
    ("src/uhqdqn/demo/contract.py", ['open(d / "config.yaml"', '(rd / "progress.json").read_text']),
    ("src/uhqdqn/demo/registry.py", ['(run_dir / "final_eval.json").read_text']),
    ("src/uhqdqn/demo/training_manager.py", ['(rd / "progress.json").read_text']),
    ("src/uhqdqn/analysis/aggregate.py", ["open(fe_path", 'open(run_dir / "config.yaml"']),
    ("src/uhqdqn/analysis/pilot.py", ['open(d / "config.yaml"']),
    ("src/uhqdqn/metrics.py", ["os.replace("]),
])
def test_no_raw_access_to_trainer_replaced_files_in(rel, forbidden):
    text = (ROOT / rel).read_text(encoding="utf-8")
    assert not [f for f in forbidden if f in text], f"{rel} reintroduced {forbidden}"


def test_os_replace_only_appears_inside_the_retry_helper():
    text = (ROOT / "src" / "uhqdqn" / "io_utils.py").read_text(encoding="utf-8")
    code = [ln for ln in text.splitlines() if "os.replace(" in ln and not ln.strip().startswith(("#", '"""', "``"))]
    assert len(code) == 1 and "os.replace(src, dst)" in code[0]  # atomic_write -> replace_with_retry -> one os.replace


# ----------------------------------------------------------------------------------------------- the real concurrent scenario
WRITER = r"""
import json, sys, time
from pathlib import Path
from uhqdqn.io_utils import RunLock, atomic_write_json, write_manifest
from uhqdqn.metrics import truncate_csv_after_step
run = Path(sys.argv[1]); n = int(sys.argv[2])
csv = run / "eval.csv"
csv.write_text("global_step,n_episodes,mean_return,std_return,success_rate\n" + "".join(f"{i*500},3,{i},1.0,0.0\n" for i in range(40)), encoding="utf-8")
for i in range(1, n + 1):
    atomic_write_json(run / "progress.json", {"global_step": i, "total_steps": n, "episodes": i // 10, "status": "running", "loss": 0.5, "epsilon": 0.9, "elapsed_s": i * 0.01, "last_return": 10.0, "updates": i})
    if i % 4 == 0:
        write_manifest(run, {"status": "running", "algo": "dqn", "env_slug": "cartpole", "kind": "pilot", "experiment_name": "stress", "seed": 1, "env_steps": i, "total_steps_budget": n})
    if i % 25 == 0:
        truncate_csv_after_step(csv, 10**9)          # the resume-time CSV rewrite (os.replace) while the monitor reads the CSV
    if i % 10 == 0:
        with RunLock(run):                           # creates and deletes .run.lock while the monitor reads it
            pass
write_manifest(run, {"status": "completed", "algo": "dqn", "env_slug": "cartpole", "kind": "pilot", "experiment_name": "stress", "seed": 1, "env_steps": n, "total_steps_budget": n, "files": {}})
print("WRITER-DONE")
"""


def test_concurrent_monitor_reads_and_trainer_atomic_writes(tmp_path):
    out = tmp_path / "outputs"
    run = out / "pilot" / "stress" / "cartpole" / "dqn" / "seed_1"
    run.mkdir(parents=True)
    N = 1500
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")}
    proc = subprocess.Popen([sys.executable, "-c", WRITER, str(run), str(N)], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    mon = monitor.RunMonitor(tmp_path)
    errors, reads, seen_steps, stop = [], {"n": 0}, [], threading.Event()

    def reader():
        while not stop.is_set():
            try:
                p = monitor.read_json(run / "progress.json")
                if p is not None:
                    assert isinstance(p.get("global_step"), int) and p["total_steps"] == N  # always a COMPLETE document, never a half-written one
                    seen_steps.append(p["global_step"])
                read_manifest(run)
                monitor.read_json(run / LOCK_NAME)
                monitor.read_csv_safe(run / "eval.csv")
                monitor.read_yaml(run / "config.yaml")
                monitor.derive_status(read_manifest(run), run)
                for root, d in mon.run_dirs():
                    mon.summary(root, d)
                reads["n"] += 1
            except BaseException as e:  # noqa: BLE001 - any exception from a monitor read is a failure
                errors.append(repr(e))
                return

    threads = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
    for t in threads:
        t.start()
    try:
        out_text, err_text = proc.communicate(timeout=240)
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=10)
        if proc.poll() is None:
            proc.kill()
    assert proc.returncode == 0 and "WRITER-DONE" in out_text, f"the trainer-side writer failed (this is the WinError 5 scenario):\n{err_text[-1500:]}"
    assert errors == [], errors
    assert reads["n"] > 100 and len(seen_steps) > 50  # the reads genuinely overlapped the writes
    for t_steps in (seen_steps,):
        assert max(t_steps) <= N and all(isinstance(s, int) for s in t_steps)
    assert mon.summary(*mon.run_dirs()[0])["status"] == "completed"
