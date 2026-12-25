"""Archived (historical) runs keep kind='formal' in their manifest but must never count toward the formal plan, matrix or estimate."""
import json
from pathlib import Path

from uhqdqn.demo.monitor import RunMonitor


def _run(root, rel, algo, seed):
    d = root / "outputs" / rel
    d.mkdir(parents=True)
    (d / "run_manifest.json").write_text(json.dumps({"status": "completed", "kind": "formal", "experiment_name": "formal_v1", "algo": algo, "env_slug": "maze_v2",
        "env": "Maze V2", "seed": seed, "config_hash": "x" * 64, "total_steps_budget": 40000, "env_steps": 40000, "runtime_seconds": {"total": 480.0}}), encoding="utf-8")


def test_archived_runs_are_not_part_of_the_formal_plan(tmp_path):
    _run(tmp_path, "formal/formal_v1/maze_v2/dqn/seed_0", "dqn", 0)
    _run(tmp_path, "historical/noisynet_rainbow_formal_v1/maze_v2/rainbow/seed_0", "rainbow", 0)
    mon = RunMonitor(tmp_path)
    assert [r["algo"] for r in mon.runs(kind="formal", name="formal_v1")] == ["dqn"]
    arch = mon.runs(kind="historical")
    assert len(arch) == 1 and arch[0]["archived"] and arch[0]["experiment"] == "noisynet_rainbow_formal_v1"
    m = mon.matrix("formal")
    assert m["counts"]["completed"] == 1 and m["unexpected"] == []
    cell = next(c for c in m["cells"] if (c["env"], c["algo"], c["seed"]) == ("maze_v2", "rainbow", 0))
    assert cell["status"] == "queued" and cell["runId"] is None


def test_archived_runs_are_not_used_for_time_estimates(tmp_path):
    _run(tmp_path, "historical/noisynet_rainbow_formal_v1/maze_v2/rainbow/seed_0", "rainbow", 0)
    assert "rainbow/maze_v2" in RunMonitor(tmp_path).matrix("formal")["estimate"]["missingReference"]
