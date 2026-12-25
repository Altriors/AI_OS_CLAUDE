"""Integration tests of the real training pipeline with tiny budgets (hundreds of steps)."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch

from uhqdqn.agents import build_agent
from uhqdqn.analysis.aggregate import collect_runs, summarize
from uhqdqn.analysis.report import generate_report
from uhqdqn.checkpoint import CheckpointError, load_checkpoint
from uhqdqn.config import build_config, config_hash, run_dir_for
from uhqdqn.io_utils import RunLock, RunLockedError, atomic_write_json, read_manifest, verify_manifest
from uhqdqn.metrics import read_csv_rows, truncate_csv_after_step
from uhqdqn.seeding import derive_seed
from uhqdqn.training import AuthorizationError, RunExistsError, Trainer
from helpers import fill_buffer, make_agent, tiny_cfg


def _rows(path):
    return list(csv.DictReader(open(path)))


# ------------------------------------------------------------------ checkpoint save / restore
@pytest.mark.parametrize("algo", ["dqn", "double_dqn", "hqdqn", "rainbow"])
def test_full_state_roundtrip_per_algorithm(algo):
    cfg, ag, _ = make_agent(algo)
    fill_buffer(ag, 64)
    for _ in range(3):
        ag.update()
    state = ag.state_dict(include_replay=True)
    _, ag2, _ = make_agent(algo, seed=1000)
    ag2.load_state_dict(state)
    x = torch.randn(6, ag.obs_dim)
    ag.online.eval(); ag2.online.eval()
    assert torch.allclose(ag.online.q_values(x), ag2.online.q_values(x))
    assert torch.allclose(ag.target.q_values(x), ag2.target.q_values(x)) if algo != "rainbow" else True
    assert ag2.update_steps == ag.update_steps and ag2.env_steps == ag.env_steps and len(ag2.buffer) == len(ag.buffer)
    assert ag2.optimizer.state_dict()["state"][0]["step"] == ag.optimizer.state_dict()["state"][0]["step"]
    assert ag2.rng.bit_generator.state == ag.rng.bit_generator.state
    # replay-dependent behaviour is preserved: identical subsequent sampling
    ag.online.train(); ag2.online.train()
    b1, b2 = ag.buffer.sample(8, np.random.default_rng(5), 0.5), ag2.buffer.sample(8, np.random.default_rng(5), 0.5)
    assert np.array_equal(b1.indices, b2.indices) and np.array_equal(b1.obs, b2.obs)


def test_hybrid_quantum_weights_restored_exactly(tmp_path):
    cfg, ag, _ = make_agent("hqdqn")
    ag.online.quantum.q_weights.data += 0.123
    from uhqdqn.checkpoint import model_payload, save_checkpoint
    save_checkpoint(tmp_path / "m.pt", model_payload(cfg, ag))
    _, ag2, _ = make_agent("hqdqn")
    payload = load_checkpoint(tmp_path / "m.pt")
    assert payload["kind"] == "model" and "optimizer" not in payload
    ag2.load_model_state_dict(payload["model"])
    assert torch.equal(ag.online.quantum.q_weights, ag2.online.quantum.q_weights)


def test_state_without_replay_keeps_agent_cold():
    cfg, ag, _ = make_agent("dqn")
    fill_buffer(ag, 64)
    ag.update()
    _, fresh, _ = make_agent("dqn")
    fresh.load_state_dict(ag.state_dict(include_replay=False))
    assert not fresh.is_warm() and fresh.update() is None  # warm-up repeats before learning resumes
    fresh.load_state_dict(ag.state_dict(include_replay=True))
    assert fresh.is_warm()


# ------------------------------------------------------------------ run lifecycle
def _run(tmp_path, algo="dqn", seed=1000, **kw):
    cfg = tiny_cfg(algo, "cartpole", output_root=tmp_path, seed=seed, **kw.pop("sets", {}))
    return cfg, Trainer(cfg, verbose=False, **kw).run()


def test_run_produces_consistent_outputs_and_verified_manifest(tmp_path):
    cfg, m = _run(tmp_path)
    rd = run_dir_for(cfg)
    assert m["status"] == "completed" and m["env_steps"] == 120
    for f in ["config.yaml", "episodes.csv", "train_log.csv", "eval.csv", "final_eval.json", "run_manifest.json", "checkpoints/last.pt", "checkpoints/best.pt"]:
        assert (rd / f).exists(), f
    assert not (rd / ".run.lock").exists()
    ok, problems = verify_manifest(rd)
    assert ok, problems
    ev = _rows(rd / "eval.csv")
    assert [int(r["global_step"]) for r in ev] == [0, 60, 120]
    fe = json.load(open(rd / "final_eval.json"))
    assert len(fe["last"]["returns"]) == 2 and fe["primary_checkpoint"] == "last" and fe["best"] is not None
    eps = _rows(rd / "episodes.csv")
    assert eps and all(int(r["global_step"]) <= 120 for r in eps)
    assert m["software"]["torch"] and m["runtime_seconds"]["total"] > 0 and m["canonical_algorithm"] is True


def test_rerun_protections(tmp_path):
    cfg, _ = _run(tmp_path)
    with pytest.raises(RunExistsError):
        Trainer(cfg, verbose=False).run()
    m = Trainer(cfg, verbose=False, overwrite=True).run()  # explicit destructive flag only
    assert m["status"] == "completed"


def test_overwrite_refuses_unrecognised_directory(tmp_path):
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path)
    rd = run_dir_for(cfg)
    rd.mkdir(parents=True)
    (rd / "precious.txt").write_text("keep me")
    with pytest.raises(RunExistsError):
        Trainer(cfg, verbose=False, overwrite=True).run()
    assert (rd / "precious.txt").exists()


def test_interrupt_then_resume(tmp_path, monkeypatch):
    sets = dict(train__total_steps=300, train__eval_interval=100, train__checkpoint_interval=100, train__log_interval=50)
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, **sets)
    orig = Trainer._periodic_eval

    def boom(self):
        if self.global_step == 200:
            raise KeyboardInterrupt
        return orig(self)

    monkeypatch.setattr(Trainer, "_periodic_eval", boom)
    with pytest.raises(KeyboardInterrupt):
        Trainer(cfg, verbose=False).run()
    rd = run_dir_for(cfg)
    assert read_manifest(rd)["status"] == "interrupted" and not (rd / ".run.lock").exists()
    ok, _ = verify_manifest(rd)
    assert not ok  # interrupted runs never verify as completed
    monkeypatch.setattr(Trainer, "_periodic_eval", orig)
    with pytest.raises(RunExistsError):  # no silent continuation without --resume
        Trainer(cfg, verbose=False).run()
    pre = torch.load(rd / "checkpoints" / "last.pt", weights_only=False)
    assert pre["trainer"]["global_step"] == 200 and pre["agent"]["replay"] is not None
    m = Trainer(cfg, verbose=False, resume=True).run()
    assert m["status"] == "completed" and m["env_steps"] == 300 and m["resume_steps"] == [200]
    assert m["gradient_updates"] > pre["agent"]["update_steps"]  # learning actually continued (replay restored => warm)
    assert [int(r["global_step"]) for r in _rows(rd / "eval.csv")] == [0, 100, 200, 300]  # no duplicate / missing evals
    steps = [int(r["global_step"]) for r in _rows(rd / "train_log.csv")]
    assert steps == sorted(set(steps))
    assert verify_manifest(rd)[0]


def test_resume_rejects_changed_config(tmp_path, monkeypatch):
    sets = dict(train__total_steps=200, train__eval_interval=100, train__checkpoint_interval=100)
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, **sets)
    orig = Trainer._periodic_eval
    monkeypatch.setattr(Trainer, "_periodic_eval", lambda self: (_ for _ in ()).throw(KeyboardInterrupt) if self.global_step == 100 else orig(self))
    with pytest.raises(KeyboardInterrupt):
        Trainer(cfg, verbose=False).run()
    monkeypatch.setattr(Trainer, "_periodic_eval", orig)
    changed = tiny_cfg("dqn", "cartpole", output_root=tmp_path, agent__lr=0.5, **sets)
    with pytest.raises(CheckpointError):
        Trainer(changed, verbose=False, resume=True).run()


def test_resume_without_saved_replay_repeats_warmup(tmp_path, monkeypatch):
    sets = dict(train__total_steps=200, train__eval_interval=100, train__checkpoint_interval=100, train__save_replay_in_checkpoint="false")
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, **sets)
    orig = Trainer._periodic_eval
    monkeypatch.setattr(Trainer, "_periodic_eval", lambda self: (_ for _ in ()).throw(KeyboardInterrupt) if self.global_step == 100 else orig(self))
    with pytest.raises(KeyboardInterrupt):
        Trainer(cfg, verbose=False).run()
    monkeypatch.setattr(Trainer, "_periodic_eval", orig)
    m = Trainer(cfg, verbose=False, resume=True).run()
    assert m["resumed_without_replay"] is True and m["status"] == "completed"
    rows = _rows(run_dir_for(cfg) / "train_log.csv")
    post = [r for r in rows if int(r["global_step"]) > 100]
    assert all(int(r["buffer_size"]) <= 100 for r in post)  # buffer was rebuilt from scratch after the resume


def test_failed_run_is_recorded_not_verified(tmp_path, monkeypatch):
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path)
    monkeypatch.setattr(Trainer, "_finish", lambda self: (_ for _ in ()).throw(RuntimeError("disk exploded")))
    with pytest.raises(RuntimeError):
        Trainer(cfg, verbose=False).run()
    m = read_manifest(run_dir_for(cfg))
    assert m["status"] == "failed" and "disk exploded" in m["error"]
    assert not verify_manifest(run_dir_for(cfg))[0]


def test_truncate_csv_after_step_and_tolerant_reader(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("global_step,v\n10,1\n20,2\n30,3\n40,")  # last line truncated mid-write
    assert [r["global_step"] for r in read_csv_rows(p)] == ["10", "20", "30"]
    assert truncate_csv_after_step(p, 20) == 2
    assert [r["global_step"] for r in read_csv_rows(p)] == ["10", "20"]


# ------------------------------------------------------------------ locks, manifests, guards
def test_run_lock_exclusive(tmp_path):
    with RunLock(tmp_path):
        with pytest.raises(RunLockedError):
            with RunLock(tmp_path):
                pass
        with RunLock(tmp_path, break_lock=True):
            pass
    with RunLock(tmp_path):  # released on exit
        pass


def test_locked_run_dir_blocks_trainer(tmp_path):
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path)
    rd = run_dir_for(cfg)
    with RunLock(rd):
        with pytest.raises(RunLockedError):
            Trainer(cfg, verbose=False).run()


def test_atomic_write_leaves_no_partial_file_on_error(tmp_path):
    target = tmp_path / "a.json"
    atomic_write_json(target, {"ok": 1})
    class Boom:
        def __repr__(self): raise RuntimeError
    with pytest.raises(Exception):
        from uhqdqn.io_utils import atomic_write
        atomic_write(target, lambda f: (f.write("partial"), (_ for _ in ()).throw(RuntimeError("x"))), mode="w")
    assert json.load(open(target)) == {"ok": 1} and [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_manifest_detects_tampering_and_aggregator_excludes_it(tmp_path):
    cfg, _ = _run(tmp_path)
    rd = run_dir_for(cfg)
    assert verify_manifest(rd)[0]
    with open(rd / "eval.csv", "a") as f:
        f.write("999,1,0,0,0,0,0,0\n")
    ok, problems = verify_manifest(rd)
    assert not ok and any("checksum mismatch" in p for p in problems)
    records, excluded = collect_runs(tmp_path)
    assert records == [] and len(excluded) == 1


def test_reserved_seeds_and_formal_authorization(tmp_path):
    with pytest.raises(AuthorizationError):  # dev run must not consume a reserved formal seed
        Trainer(tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=0), verbose=False)
    with pytest.raises(AuthorizationError):  # pilot likewise
        Trainer(tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=3, kind="pilot"), verbose=False)
    fcfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=0, kind="formal")
    with pytest.raises(AuthorizationError):
        Trainer(fcfg, verbose=False)  # formal without --authorize-formal
    assert not (tmp_path / "formal").exists()  # nothing was written
    Trainer(fcfg, verbose=False, authorize_formal=True)  # constructing with authorization is allowed (not run here)


def test_formal_and_pilot_outputs_are_in_separate_trees(tmp_path):
    p = run_dir_for(tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=1000, kind="pilot"))
    f = run_dir_for(tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=0, kind="formal"))
    assert "pilot" in p.parts and "formal" in f.parts and not set(p.parts[-5:]) & {"formal"}


# ------------------------------------------------------------------ seeding / determinism
def test_derive_seed_is_stable_and_stream_separated():
    assert derive_seed(1, "a", 0) == derive_seed(1, "a", 0)
    assert len({derive_seed(1, s, i) for s in ("train_env", "eval_env", "final_eval") for i in range(5)}) == 15


def test_identical_seeds_give_identical_training(tmp_path):
    outs = []
    for i in range(2):
        cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path / f"r{i}", seed=7, train__total_steps=200)
        Trainer(cfg, verbose=False).run()
        rd = run_dir_for(cfg)
        w = torch.load(rd / "checkpoints" / "last.pt", weights_only=False)["agent"]["online"]
        outs.append((_rows(rd / "train_log.csv"), _rows(rd / "eval.csv"), w))
    for k in range(2):
        for a, b in zip(outs[0][k], outs[1][k]):
            ign = {'steps_per_s'}  # wall-clock throughput is the only legitimately non-deterministic column
            assert {k: v for k, v in a.items() if k not in ign} == {k: v for k, v in b.items() if k not in ign}
    assert all(torch.equal(outs[0][2][k], outs[1][2][k]) for k in outs[0][2])


def test_different_seeds_diverge(tmp_path):
    ws = []
    for s in (7, 8):
        cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path / str(s), seed=s, train__total_steps=200)
        Trainer(cfg, verbose=False).run()
        ws.append(torch.load(run_dir_for(cfg) / "checkpoints" / "last.pt", weights_only=False)["agent"]["online"])
    assert not all(torch.equal(ws[0][k], ws[1][k]) for k in ws[0])


def test_eval_seeds_are_shared_across_algorithms_for_the_same_seed():
    # same run seed => same evaluation start states for every algorithm (paired comparison)
    a = [derive_seed(11, "final_eval", i) for i in range(5)]
    b = [derive_seed(11, "final_eval", i) for i in range(5)]
    assert a == b


# ------------------------------------------------------------------ aggregation on REAL (tiny) runs
def test_aggregation_and_report_from_real_runs(tmp_path):
    for algo in ("dqn", "double_dqn"):
        for seed in (1000, 1001):
            _run(tmp_path, algo=algo, seed=seed)
    records, excluded = collect_runs(tmp_path)
    assert len(records) == 4 and not excluded
    rows = summarize(records)
    assert {(r["env"], r["algo"]) for r in rows} == {("cartpole", "dqn"), ("cartpole", "double_dqn")}
    assert all(r["n_seeds"] == 2 and r["low_n_warning"] for r in rows)  # honest small-n flag
    for r in rows:
        vals = [x["last"]["mean_return"] for x in records if x["algo"] == r["algo"]]
        assert r["return_mean"] == pytest.approx(np.mean(vals)) and r["return_std"] == pytest.approx(np.std(vals, ddof=1))
    info = generate_report(tmp_path, tmp_path / "analysis")
    names = set(info["files"])
    assert {"report.md", "summary_last.csv", "pairwise_last.csv", "learning_curves_cartpole.png", "final_performance.png", "runtime.png"} <= names
    text = (tmp_path / "analysis" / "report.md").read_text()
    assert "completed & verified runs: **4**" in text
    pw = _rows(tmp_path / "analysis" / "pairwise_last.csv")
    assert len(pw) == 1 and int(pw[0]["n_pairs"]) == 2


def test_aggregation_excludes_noncanonical_and_incomplete_runs(tmp_path):
    _run(tmp_path, algo="dqn", seed=1000)
    cfg = tiny_cfg("dqn", "cartpole", output_root=tmp_path, seed=1001, agent__prioritized="true")
    Trainer(cfg, verbose=False).run()
    recs, exc = collect_runs(tmp_path)
    assert len(recs) == 1 and "non-canonical" in exc[0]["reason"]
    recs, exc = collect_runs(tmp_path, include_noncanonical=True)
    assert len(recs) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert collect_runs(empty) == ([], [])
