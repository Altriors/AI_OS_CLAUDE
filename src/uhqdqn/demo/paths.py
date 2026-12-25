"""Locations used by the demo (all relative to the project root; nothing outside it is touched)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_ROOT = Path(os.environ.get("UHQDQN_ROOT", Path(__file__).resolve().parents[3]))
DEMO_MODELS_DIR = PROJECT_ROOT / "demo_models"      # PRETRAINED checkpoints + manifest.json
DEMO_RUNS_DIR = PROJECT_ROOT / "demo_runs"          # runs started from the dashboard (LIVE TRAINING)
DEMO_VIDEOS_DIR = PROJECT_ROOT / "demo_videos"      # recordings
OUTPUTS_DIR = PROJECT_ROOT / "outputs"              # saved experiments (pilot / formal / dev)
DASHBOARD_DIST = PROJECT_ROOT / "dashboard" / "dist"  # built React UI (npm run build)
