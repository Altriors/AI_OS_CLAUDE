import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))  # lets tests import run_experiments.plan_runs


@pytest.fixture(autouse=True)
def _enable_planned_for_planned_tests(request, monkeypatch):
    """Planned variants are rejected everywhere unless the developer switch is set; only tests marked `planned` set it."""
    if request.node.get_closest_marker("planned"):
        monkeypatch.setenv("UHQDQN_ENABLE_PLANNED", "1")
    else:
        monkeypatch.delenv("UHQDQN_ENABLE_PLANNED", raising=False)


@pytest.fixture(scope="session")
def demo_root(tmp_path_factory):
    """A throw-away project data root holding two REAL (tiny) pretrained demo models, produced by scripts/make_demo_models.py:
    a classical DQN and a hybrid HQDQN on CartPole. Nothing is mocked: this is the same code path as the real demo models."""
    root = tmp_path_factory.mktemp("demo_root")
    env = dict(os.environ, UHQDQN_ROOT=str(root))
    common = ["--env", "cartpole", "--seed", "2000", "--steps", "300", "--eval-episodes", "3", "--set", "agent.learning_starts=64", "--set", "agent.batch_size=32",
              "--set", "agent.hidden_sizes=[16,16]", "--set", "train.eval_interval=150", "--set", "train.checkpoint_interval=300", "--set", "train.log_interval=100",
              "--set", "evaluation.episodes=2", "--set", "evaluation.final_episodes=2", "--set", "agent.epsilon_decay_steps=200"]
    for algo in ("dqn", "hqdqn"):
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "make_demo_models.py"), "--algo", algo, *common], env=env, capture_output=True, text=True, cwd=str(ROOT))
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
    return root
