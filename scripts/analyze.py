"""Aggregate verified run outputs into tables, plots and a Markdown report.
    python scripts/analyze.py --root outputs/formal/formal_v1 --out analysis/formal_v1
Unfinished, locked, tampered or non-canonical runs are excluded and listed in excluded_runs.csv.
"""
import _bootstrap  # noqa: F401
import argparse
import json
import sys

from uhqdqn.analysis.report import generate_report


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True, help="directory containing run directories (searched recursively)")
    p.add_argument("--out", required=True, help="output directory for CSV/PNG/report.md")
    p.add_argument("--include-noncanonical", action="store_true")
    a = p.parse_args()
    info = generate_report(a.root, a.out, a.include_noncanonical)
    print(json.dumps(info, indent=2))
    if info["n_runs"] == 0:
        print("WARNING: no completed, verified runs found under --root.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
