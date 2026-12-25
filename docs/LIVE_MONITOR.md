# Live Monitor and Benchmark dashboard

The dashboard is an **observer**. It reads the files the trainer already writes under `outputs/`; it never writes to a run directory, never starts,
stops or resumes a run, and never changes how training behaves. Closing the dashboard (or never opening it) cannot affect a run. Verified by
`tests/test_monitor.py::test_observer_never_writes_to_run_directories` (byte-identical tree before and after every monitor call).

## What it reads (all written by the existing trainer; no runner change was needed)
| File (per run directory) | Used for |
|---|---|
| `run_manifest.json` | identity (algorithm, environment, seed, kind, experiment), declared status, parameters, runtime, config hash |
| `progress.json` | current step, episode count, elapsed time, epsilon, loss, last training-episode return (updated at every logging interval) |
| `train_log.csv` / `eval.csv` / `episodes.csv` | loss/epsilon curves, periodic evaluation curve (mean, success), training-episode rewards |
| `final_eval.json` | final evaluation after training: `last` (primary result) and `best` (selected on evaluation, biased) |
| `.run.lock` + `checkpoints/*.pt` | is the process alive; which checkpoint files exist (name, size, time written) |

Pages: **Live Monitor** (`#/monitor`), **Benchmark & Results** (`#/benchmark`: overview, 80-run matrix, algorithm comparison, environment analysis, experiment history).
The existing Watch / Training / Comparison / Models / Experiments pages are unchanged.

## Status semantics (derived, not trusted)
`queued` planned but no run directory yet · `running` · `completed` · `interrupted` · `failed` · `unknown` (malformed directory).
A manifest that says `running` is **only** reported as running if the process named in the lock file is alive (same machine), or, for a lock from another
machine, if `progress.json` changed in the last 15 minutes. Otherwise the run is `interrupted` with the reason ("process N is gone (crash, kill or power loss)"),
and the dashboard states whether a resumable checkpoint exists. Process liveness uses `OpenProcess`/`GetExitCodeProcess` on Windows and never `os.kill`
(on Windows `os.kill(pid, 0)` terminates the process).

## Honesty rules built into the display
* A missing value is shown as "—" (API: `null`), never as 0. Half-written or malformed CSV rows are skipped.
* **Training-episode rewards** (exploratory policy) and **evaluation rewards** (greedy policy, fixed evaluation seeds) are separate fields with separate labels.
* **Periodic evaluation** (curves) and **final evaluation** (`final_eval.json`, last checkpoint) are separate; the "best checkpoint" value is always labelled biased.
* Pilot and formal results are separate (`PILOT` / `FORMAL` badges and banners); the pilot is never described as evidence.
* Only verified completed runs enter the results; others are listed under "excluded", with the reason.
* The learning rate shown is the configured constant (the trainer does not log a scheduled value; there is no scheduler).
* Remaining-time estimates are extrapolated from completed runs of the same algorithm/environment on this machine and are approximate.
* The monitor pages use no mock/synthetic data path at all; the "Demo Data" switch does not affect them.

## Start and use (PowerShell, project root)
```powershell
cd D:\PROJECTS\ps\uhqdqn_project
.\.venv\Scripts\Activate.ps1
python scripts\demo.py                    # dashboard at http://127.0.0.1:8000  (leave this terminal open)
```
Second terminal: start your experiment with the normal command, e.g. `python scripts\run_experiments.py --spec configs\experiments\pilot.yaml`.
Open http://127.0.0.1:8000/#/monitor. "Follow the running experiment" (on by default) shows whichever run is training. The selected run is kept in the URL,
so a browser refresh resumes monitoring. If the dashboard server is stopped, training continues; restart it and everything reappears from the files.

Extra output roots (for example the end-to-end test below): `$env:UHQDQN_MONITOR_OUTPUTS = "outputs_e2e"` before `python scripts\demo.py` (separate several with `;`).

## Short end-to-end test with a real experiment (does not touch `outputs/`)
```powershell
$env:UHQDQN_MONITOR_OUTPUTS = "outputs_e2e"
python scripts\demo.py                    # terminal 1
# terminal 2 (same folder, venv active):
python scripts\run_experiments.py --spec configs\experiments\monitor_e2e.yaml --output-root outputs_e2e
```
Then open `#/monitor` (live curves of 4 short CartPole runs, seeds 9001/9002) and `#/benchmark?plan=monitor_e2e` (matrix, results). It takes a few minutes.
Delete the folder `outputs_e2e` afterwards if you wish.

## API (read-only, `GET`)
`/api/monitor/runs[?kind=&name=&status=]` · `/api/monitor/runs/{id}` (URL-encode the id) · `/api/monitor/plans` · `/api/monitor/matrix?plan=formal` ·
`/api/monitor/results?kind=&name=` · `/api/monitor/curves?kind=&name=&env=` · `/api/monitor/stream[?run=&kind=&name=]` (Server-Sent Events: pushes the run list and
the selected run's detail whenever a file or a status changes, keep-alive every 8 s; the UI falls back to polling every 2 s if the stream fails).

## `WinError 10053` / `ConnectionAbortedError` messages in the PowerShell window
They are harmless. Browsers routinely abandon connections (navigating between pages, request time-outs, `EventSource` reconnects, speculative keep-alive sockets), and Windows reports that as `ConnectionAbortedError` (10053) or `ConnectionResetError` (10054).
The server previously handled only two of the three connection errors, and the standard library prints a traceback for anything else, so the window filled with scary-looking text while the dashboard kept working. The server now treats the whole `ConnectionError`
family as a normal disconnect (three layers: request dispatch, per-connection handler, server `handle_error`) and still prints genuine errors. Measured here by raising the real exception type mid-response and dropping sockets: 3 tracebacks before, 0 after, server healthy in both
(`tests/test_quantum_inspector.py::test_client_aborts_do_not_print_tracebacks_but_real_errors_still_do`).

## Windows file sharing: why the monitor can never make a run fail
On Windows an ordinary `open()` does not grant `FILE_SHARE_DELETE`, so while a reader holds `progress.json` open, the trainer's `os.replace()` onto it is refused (`PermissionError: [WinError 5]`). Found by your Windows test run: the monitor read `progress.json` while the trainer replaced it, the **training run failed** (manifest status `failed`), and the three lifecycle tests then timed out.
Fixed in two independent layers (atomic writes are kept: still one `os.replace`):
* **Readers never block a replacement.** Every read of a file the trainer replaces (`progress.json`, `run_manifest.json`, `final_eval.json`, `config.yaml`, the CSVs, `.run.lock`, files hashed for integrity) goes through `io_utils.open_shared` (`CreateFileW` with `FILE_SHARE_READ|WRITE|DELETE` on Windows, plain `open` elsewhere; falls back to plain `open` if the Windows API is unavailable). Covered: the monitor, the dashboard's own training view (`contract.py`, `training_manager.py`), `registry.py`, `analysis/aggregate.py`, `analysis/pilot.py`, `read_manifest`, `sha256_file`.
* **Writers tolerate readers that are not ours** (antivirus, indexers, other tools): `os.replace` and lock/unlink retry for about 1.7 s on a sharing violation (`replace_with_retry`, `unlink_with_retry`), then raise. This also covers `.run.lock` (previously unlinked without retry at the end of every run) and the CSV rewrite in `metrics.py` that runs when a run is resumed.
* **Transient reads are handled**: a missing file means "no data yet", a sharing violation is retried briefly, and nothing raises into the API.
Tests: `tests/test_windows_io.py` (fault injection of the retries, emulation of the Windows API call sequence, source guards that forbid reintroducing a raw `open()` of these files, and a cross-process stress test of the real scenario). **On Linux the stress test cannot reproduce the sharing restriction (POSIX has none); on Windows it reproduces the original failure without the fix.** Real Windows behaviour of the new `open_shared` is therefore verified only by running these tests on Windows.

## What has and has not been verified
Verified (Linux sandbox, real training runs): status derivation including a hard `SIGKILL`; graceful stop and resume; resume after kill with `--resume --break-lock`;
corrupt/truncated files; read-only guarantee; all endpoints; the SSE stream during a live run; the 80-run formal matrix; the React pages rendered in jsdom against the real
server with real run files, including following a live run and seeing the step advance without reload.
**Windows (your own run, 11 / PowerShell 5.1 / Python 3.12.10):** `pid_alive`, the status-derivation tests, graceful stop + resume, the live SSE stream, the 80-run matrix and the authorization guard passed; the three tests that used `cp` / `SIGKILL` failed and were rewritten
portably (`shutil.copytree`, `Popen.kill()`: SIGKILL on POSIX, TerminateProcess on Windows). **The real 32 pilot runs** load (32 discovered, 32/32 integrity-verified, matrix 32 completed, 0 config mismatches) and the Benchmark / Live Monitor pages show the same numbers as the files (jsdom against the real server).
**Not verified:** a real browser (layout, charts at real size, native `EventSource`) and the rewritten hard-kill test on Windows.
