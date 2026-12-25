"""Launch the offline examiner dashboard (local server + built React UI) or run its end-to-end self-test.

  python scripts/demo.py                 # start the dashboard and open it in the browser (http://127.0.0.1:8000)
  python scripts/demo.py --selftest      # verify the whole workflow (watch, inspect, train, record...) without a browser
  python scripts/demo.py --no-browser --port 8001

Everything runs locally on CPU; no internet is needed once dependencies and checkpoints are installed.
"""
import _bootstrap  # noqa: F401
import argparse
import socket
import sys
import time
import webbrowser


def port_free(host: str, port: int) -> bool:
    with socket.socket() as s:
        return s.connect_ex((host, port)) != 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--selftest", action="store_true", help="run the end-to-end self-test and exit (non-zero on failure)")
    p.add_argument("--hybrid-train", action="store_true", help="with --selftest: use a (slow) hybrid model for the live-training step")
    a = p.parse_args()

    if a.selftest:
        from uhqdqn.demo.selftest import run_selftest
        res = run_selftest(hybrid_train=a.hybrid_train)
        bad = [r for r in res if not r[1]]
        print(f"\n{len(res) - len(bad)}/{len(res)} checks passed")
        return 1 if bad else 0

    from uhqdqn.demo import paths
    from uhqdqn.demo.contract import ContractApi
    from uhqdqn.demo.server import start_server
    api = ContractApi()
    h = api.health()
    n_pre = sum(1 for m in api.models() if m.get("provenance") == "PRETRAINED" and m["status"] == "available")
    print("UH-QDQN examiner demo")
    print(f"  python {h['python']} | torch {h['torch']} | {h['execution']}")
    print(f"  rendering: {'ok' if h['renderingAvailable'] else 'UNAVAILABLE (pip install pygame)'} | pretrained models: {n_pre}")
    if not paths.DASHBOARD_DIST.exists():
        print("  NOTE: dashboard/dist not found. Build the UI once:  cd dashboard ; npm install ; npm run build   (the API still works)")
    if n_pre == 0:
        print("  NOTE: no PRETRAINED models yet: nothing will be shown as trained. See docs/EXAMINER_DEMO_GUIDE.md (make_demo_models.py).")
    port = a.port
    while not port_free("127.0.0.1", port) and port < a.port + 20:
        port += 1
    srv, _, _, url = start_server(api, port=port)
    print(f"\n  Dashboard: {url}\n  Press Ctrl+C to stop.\n", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nShutting down (stopping any live training safely)...")
    finally:
        srv.shutdown()
        api.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
