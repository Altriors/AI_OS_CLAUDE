import json

import pytest
import torch

from uhqdqn.checkpoint import load_checkpoint
from uhqdqn.config import run_dir_for
from uhqdqn.io_utils import read_manifest, verify_manifest
from uhqdqn.training import STOP_FILE, STOP_POLL_STEPS, Trainer
from helpers import tiny_cfg


def test_progress_snapshot_audit_and_inference_are_written(tmp_path):
    cfg = tiny_cfg("hqdqn", "cartpole", output_root=tmp_path)
    m = Trainer(cfg, verbose=False).run()
    rd = run_dir_for(cfg)
    prog = json.load(open(rd / "progress.json"))
    assert prog["status"] == "completed" and prog["global_step"] == 120 and prog["total_steps"] == 120
    snap = load_checkpoint(rd / "checkpoints" / "latest_model.pt")
    assert snap["kind"] == "model" and snap["meta"]["snapshot"] is True and "quantum.q_weights" in snap["model"]["online"]
    assert m["audit"]["target_rule_probe"].startswith("dqn_target") and m["n_quantum_parameters"] == 24 and m["n_trainable_parameters"] <= m["n_parameters"]
    fe = json.load(open(rd / "final_eval.json"))
    assert fe["inference"]["per_action_ms_mean"] > 0 and fe["inference"]["batch64_ms_mean"] > 0
    assert verify_manifest(rd)[0]  # progress/snapshot are monitoring aids, not part of the verified file set


def test_stop_file_requests_graceful_stop_and_resume_completes(tmp_path, monkeypatch):
    sets = dict(train__total_steps=300, train__eval_interval=100, train__checkpoint_interval=1000)
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, **sets)
    rd = run_dir_for(cfg)
    orig = Trainer._periodic_eval

    def eval_and_request_stop(self):
        orig(self)
        if self.global_step == 100:
            (rd / STOP_FILE).write_text("stop")  # what the dashboard's pause/stop button does

    monkeypatch.setattr(Trainer, "_periodic_eval", eval_and_request_stop)
    with pytest.raises(KeyboardInterrupt):
        Trainer(cfg, verbose=False).run()
    assert read_manifest(rd)["status"] == "interrupted"
    ck = torch.load(rd / "checkpoints" / "last.pt", weights_only=False)["trainer"]["global_step"]
    assert 100 < ck <= 100 + STOP_POLL_STEPS and json.load(open(rd / "progress.json"))["status"] == "interrupted"
    monkeypatch.setattr(Trainer, "_periodic_eval", orig)
    m = Trainer(cfg, verbose=False, resume=True).run()  # stale STOP file must not stop the resumed run
    assert m["status"] == "completed" and m["env_steps"] == 300 and m["resume_steps"] == [ck]


def test_monitoring_hooks_do_not_change_training(tmp_path, monkeypatch):
    """Regression: progress/snapshot hooks consume no RNG and alter no training state."""
    def run(root, hooks):
        if not hooks:
            monkeypatch.setattr(Trainer, "_write_progress", lambda self, *a, **k: None)
            monkeypatch.setattr(Trainer, "_write_snapshot", lambda self: None)
        cfg = tiny_cfg("rainbow", "cartpole", output_root=root, seed=11, train__total_steps=150)
        Trainer(cfg, verbose=False).run()
        rd = run_dir_for(cfg)
        return torch.load(rd / "checkpoints" / "last.pt", weights_only=False)["agent"]["online"], open(rd / "eval.csv").read()

    w1, e1 = run(tmp_path / "a", True)
    monkeypatch.undo()
    w2, e2 = run(tmp_path / "b", False)
    assert e1 == e2 and all(torch.equal(w1[k], w2[k]) for k in w1)
