"""Smoke tests: every algorithm x every required environment runs the full shared pipeline for ~100 steps.
They prove the plumbing works; they say NOTHING about whether any algorithm learns."""
import itertools

import pytest

from uhqdqn.config import ALGOS, ENV_SLUGS, run_dir_for
from uhqdqn.io_utils import verify_manifest
from uhqdqn.training import Trainer
from helpers import tiny_cfg

pytestmark = pytest.mark.smoke


@pytest.mark.parametrize("algo,env", list(itertools.product(ALGOS, ENV_SLUGS)))
def test_pipeline_smoke(tmp_path, algo, env):
    cfg = tiny_cfg(algo, env, output_root=tmp_path, train__total_steps=100, train__eval_interval=50, train__checkpoint_interval=50)
    m = Trainer(cfg, verbose=False).run()
    assert m["status"] == "completed" and m["env_steps"] == 100 and m["gradient_updates"] > 0
    assert verify_manifest(run_dir_for(cfg))[0]
    assert m["n_parameters"] > 0
