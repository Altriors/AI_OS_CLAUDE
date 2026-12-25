#!/usr/bin/env python3
"""Guarded applier for the UH-QDQN objectives / epsilon-greedy Rainbow patch.

Existing source/test/doc files are NOT overwritten wholesale: each change is a hunk (old text -> new text) that must match YOUR file
exactly once. A file whose text differs from what the patch expects is reported and left untouched, so local fixes are never lost.
  python apply_objectives_patch.py --check              # report only (default)
  python apply_objectives_patch.py --apply              # apply every file that matches; originals saved to patch_backup\\
  python apply_objectives_patch.py --apply --skip-failed
"""
import argparse, json, shutil, sys
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--check", action="store_true"); ap.add_argument("--apply", action="store_true"); ap.add_argument("--skip-failed", action="store_true")
ap.add_argument("--root", default="."); a = ap.parse_args()
root = Path(a.root).resolve(); data = json.load(open(Path(__file__).with_name("patch_data.json"), encoding="utf-8"))["hunks"]
plan, bad = {}, []
for rel, hs in data.items():
    p = root / rel
    if not p.exists():
        bad.append((rel, "file missing")); continue
    raw = p.read_bytes().decode("utf-8"); crlf = "\r\n" in raw; text = raw.replace("\r\n", "\n"); status = []
    for i, h in enumerate(hs, 1):
        if h["new"] and h["new"] in text:
            status.append("already")  # checked first: a new block may contain the old one (e.g. a note prepended to a file)
        elif text.count(h["old"]) == 1:
            text = text.replace(h["old"], h["new"], 1); status.append("ok")
        else:
            status.append("MISMATCH")
            bad.append((rel, f"hunk {i}/{len(hs)} does not match your file (your copy differs from the version this patch was made against)"))
    if "MISMATCH" not in status and any(s == "ok" for s in status):
        plan[rel] = text.replace("\n", "\r\n") if crlf else text
    print(f"{'OK      ' if 'MISMATCH' not in status else 'CONFLICT'} {rel}  [{', '.join(status)}]")
print(f"\n{len(plan)} file(s) to change, {len(bad)} problem(s).")
for rel, why in bad:
    print("  PROBLEM:", rel, "-", why)
if not a.apply:
    print("Check only. Re-run with --apply (add --skip-failed to apply the matching files and leave conflicts for manual merge)."); sys.exit(1 if bad else 0)
if bad and not a.skip_failed:
    print("Nothing written: resolve conflicts first or use --skip-failed."); sys.exit(1)
bk = root / "patch_backup"
for rel, text in plan.items():
    dst = bk / rel; dst.parent.mkdir(parents=True, exist_ok=True); shutil.copy2(root / rel, dst)
    (root / rel).write_bytes(text.encode("utf-8"))
print(f"Applied {len(plan)} file(s). Originals saved under {bk}.")
