"""Atomic file writes, hashing, run locking, and run manifests (corruption-safe result handling)."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

MANIFEST_NAME = "run_manifest.json"
LOCK_NAME = ".run.lock"
SCHEMA_VERSION = 1
STATUSES = ("running", "interrupted", "failed", "completed")


# ----------------------------------------------------------------------------------------------- Windows-safe file sharing
# On Windows an ordinary open() grants FILE_SHARE_READ | FILE_SHARE_WRITE but NOT FILE_SHARE_DELETE, so while ANY process (for example the dashboard's monitor)
# holds a file open, os.replace() onto it and unlink() of it are refused with WinError 5 / 32. The trainer replaces progress.json, the manifest, the CSVs and the
# checkpoints and deletes .run.lock, so such a collision used to kill a training run. Two complementary defences:
#   * readers open files with ``open_shared`` (FILE_SHARE_DELETE granted, so they can never block a replacement);
#   * writers retry a short, bounded time on a sharing violation (``replace_with_retry`` / ``unlink_with_retry``) for readers that are not ours (antivirus, indexers).
_IS_WINDOWS = os.name == "nt"
_RETRY_DELAYS = (0.002, 0.004, 0.008, 0.016, 0.032, 0.05, 0.05, 0.05, 0.05, 0.05, 0.1, 0.1, 0.1, 0.1, 0.1, 0.2, 0.2, 0.2)  # about 1.7 s in total
_FILE_SHARE_ALL = 0x7  # FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE
_GENERIC_READ, _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL = 0x80000000, 3, 0x80


def is_sharing_violation(exc: BaseException) -> bool:
    """A transient 'someone else has this file open' error (Windows: access denied / sharing violation / lock violation)."""
    return isinstance(exc, PermissionError) or getattr(exc, "winerror", None) in (5, 32, 33)


def replace_with_retry(src: Any, dst: Any) -> None:
    """``os.replace`` that survives a transient sharing violation (bounded: it re-raises after about 1.7 s). The replacement stays atomic: one os.replace call."""
    for delay in (*_RETRY_DELAYS, None):
        try:
            os.replace(src, dst)
            return
        except OSError as e:
            if delay is None or not is_sharing_violation(e):
                raise
            time.sleep(delay)


def unlink_with_retry(path: Any, missing_ok: bool = True) -> None:
    for delay in (*_RETRY_DELAYS, None):
        try:
            Path(path).unlink()
            return
        except FileNotFoundError:
            if missing_ok:
                return
            raise
        except OSError as e:
            if delay is None or not is_sharing_violation(e):
                raise
            time.sleep(delay)


def _win_api():  # separated so tests can substitute the Windows API
    import ctypes
    import msvcrt
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    return ctypes, k32, msvcrt


def open_shared(path: Any, mode: str = "r", encoding: Optional[str] = None, errors: Optional[str] = None, newline: Optional[str] = None):
    """Open a file for READING without ever blocking another process from replacing or deleting it (Windows: FILE_SHARE_DELETE). Elsewhere it is plain open().
    Write/append modes use plain open(). If the Windows API cannot be set up, it falls back to plain open() rather than failing."""
    plain = lambda: open(path, mode, encoding=encoding, errors=errors, newline=newline)  # noqa: E731
    if not _IS_WINDOWS or any(c in mode for c in "wax+"):
        return plain()
    try:
        ctypes_mod, k32, msvcrt = _win_api()
        invalid = ctypes_mod.c_void_p(-1).value
    except Exception:  # pragma: no cover - API unavailable: ordinary open
        return plain()
    handle = k32.CreateFileW(os.fspath(path), _GENERIC_READ, _FILE_SHARE_ALL, None, _OPEN_EXISTING, _FILE_ATTRIBUTE_NORMAL, None)
    if handle is None or handle == invalid:
        raise ctypes_mod.WinError(ctypes_mod.get_last_error())  # an OSError subclass (FileNotFoundError, PermissionError, ...)
    try:
        fd = msvcrt.open_osfhandle(int(handle), os.O_RDONLY | getattr(os, "O_BINARY", 0))
    except Exception:
        k32.CloseHandle(handle)
        raise
    try:
        return open(fd, mode, encoding=encoding, errors=errors, newline=newline)
    except Exception:
        os.close(fd)
        raise


def read_text_shared(path: Any, encoding: str = "utf-8", errors: Optional[str] = None) -> str:
    with open_shared(path, "r", encoding=encoding, errors=errors) as f:
        return f.read()


def atomic_write(path: Path, writer: Callable[[Any], None], mode: str = "wb") -> None:
    """Write via a temp file in the same directory then ``os.replace`` (atomic on POSIX and Windows)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, mode) as f:
            writer(f)
            f.flush()
            os.fsync(f.fileno())
        replace_with_retry(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def atomic_write_json(path: Path, obj: Any) -> None:
    atomic_write(path, lambda f: f.write(json.dumps(obj, indent=2, sort_keys=True, default=str)), mode="w")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open_shared(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


class RunLockedError(RuntimeError):
    pass


class RunLock:
    """Exclusive per-run lock (O_CREAT|O_EXCL). A hard crash can leave a stale lock: use break_lock=True to override."""

    def __init__(self, run_dir: Path, break_lock: bool = False):
        self.path = Path(run_dir) / LOCK_NAME
        self.break_lock = break_lock

    def __enter__(self) -> "RunLock":
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.break_lock and self.path.exists():
            unlink_with_retry(self.path)
        try:
            fd = os.open(str(self.path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            raise RunLockedError(
                f"Run directory is locked ({self.path}). Another process may be running it. If a previous process "
                f"crashed, re-run with --break-lock (only when you are sure nothing else is using it)."
            ) from None
        with os.fdopen(fd, "w") as f:
            json.dump({"pid": os.getpid(), "host": socket.gethostname(), "time": time.time()}, f)
        return self

    def __exit__(self, *exc) -> None:
        unlink_with_retry(self.path)  # a monitor reading the lock must not make the run fail at exit


def software_info() -> Dict[str, str]:
    import gymnasium
    import numpy
    import pennylane
    import torch
    import yaml
    return {
        "python": sys.version.split()[0], "platform": platform.platform(), "torch": torch.__version__,
        "pennylane": pennylane.__version__, "gymnasium": gymnasium.__version__, "numpy": numpy.__version__,
        "pyyaml": yaml.__version__,
    }


def read_manifest(run_dir: Path) -> Optional[Dict[str, Any]]:
    p = Path(run_dir) / MANIFEST_NAME
    if not p.exists():
        return None
    try:
        with open_shared(p, "r", encoding="utf-8") as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return None


def write_manifest(run_dir: Path, manifest: Dict[str, Any]) -> None:
    manifest["schema_version"] = SCHEMA_VERSION
    atomic_write_json(Path(run_dir) / MANIFEST_NAME, manifest)


def hash_run_files(run_dir: Path, rel_paths: List[str]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for rel in rel_paths:
        p = Path(run_dir) / rel
        if p.exists():
            out[rel] = {"sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def verify_manifest(run_dir: Path) -> Tuple[bool, List[str]]:
    """Check a finished run: manifest present/valid, status completed, recorded file hashes still match."""
    problems: List[str] = []
    m = read_manifest(run_dir)
    if m is None:
        return False, ["missing or unreadable run_manifest.json"]
    if m.get("schema_version") != SCHEMA_VERSION:
        problems.append(f"unsupported schema_version {m.get('schema_version')}")
    if m.get("status") != "completed":
        problems.append(f"status is '{m.get('status')}', not 'completed'")
    if (Path(run_dir) / LOCK_NAME).exists():
        problems.append("run is locked (possibly still running)")
    for rel, info in (m.get("files") or {}).items():
        p = Path(run_dir) / rel
        if not p.exists():
            problems.append(f"missing file {rel}")
        elif sha256_file(p) != info["sha256"]:
            problems.append(f"checksum mismatch for {rel}")
    if m.get("status") == "completed" and not m.get("files"):
        problems.append("completed manifest has no file hashes")
    return (not problems), problems
