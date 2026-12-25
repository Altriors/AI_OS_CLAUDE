import numpy as np
import pytest

from uhqdqn.replay import NStepAccumulator, PrioritizedReplayBuffer, SumTree, UniformReplayBuffer


def _add(buf, i, term=0.0):
    return buf.add(np.full(3, i, np.float32), i % 2, float(i), np.full(3, i + 1, np.float32), term, 0.99)


def test_uniform_buffer_ring_and_sampling():
    b = UniformReplayBuffer(5, 3)
    for i in range(8):
        _add(b, i)
    assert len(b) == 5 and b.pos == 3
    assert sorted(b.rewards.tolist()) == [3, 4, 5, 6, 7]  # oldest three overwritten
    s = b.sample(32, np.random.default_rng(0))
    assert s.obs.shape == (32, 3) and s.actions.shape == (32,) and np.all(s.weights == 1)
    assert set(s.indices.tolist()) <= set(range(5))
    with pytest.raises(RuntimeError):
        UniformReplayBuffer(3, 3).sample(2, np.random.default_rng(0))


def test_buffer_state_roundtrip():
    b = UniformReplayBuffer(6, 3)
    for i in range(9):
        _add(b, i)
    c = UniformReplayBuffer(6, 3)
    c.load_state_dict(b.state_dict())
    assert c.pos == b.pos and c.size == b.size and np.array_equal(c.obs, b.obs)
    with pytest.raises(ValueError):
        UniformReplayBuffer(7, 3).load_state_dict(b.state_dict())


def test_sum_tree_total_and_find():
    t = SumTree(4)
    t.set(np.arange(4), np.array([1.0, 2.0, 3.0, 4.0]))
    assert t.total == 10.0
    assert t.find(np.array([0.5, 1.5, 3.5, 9.5])).tolist() == [0, 1, 2, 3]
    t.set(np.array([1]), np.array([6.0]))
    assert t.total == 14.0
    t.set(np.array([2, 2]), np.array([1.0, 2.0]))  # duplicate indices: last wins, tree stays consistent
    assert t.total == pytest.approx(1 + 6 + 2 + 4)


def test_sum_tree_non_power_of_two_capacity():
    t = SumTree(5)
    t.set(np.arange(5), np.ones(5))
    assert t.total == 5.0 and t.find(np.array([4.5])).tolist() == [4]


def test_per_new_items_get_max_priority_and_update_formula():
    b = PrioritizedReplayBuffer(8, 3, alpha=0.5, eps=1e-6)
    for i in range(4):
        _add(b, i)
    assert np.allclose(b.sum_tree.get(np.arange(4)), 1.0)
    b.update_priorities(np.array([0, 1]), np.array([4.0, -9.0]))  # |td|, sign ignored
    assert b.sum_tree.get(np.array([0]))[0] == pytest.approx((4.0 + 1e-6) ** 0.5)
    assert b.sum_tree.get(np.array([1]))[0] == pytest.approx((9.0 + 1e-6) ** 0.5)
    assert b.max_priority == pytest.approx(3.0, abs=1e-3)
    j = _add(b, 99)
    assert b.sum_tree.get(np.array([j]))[0] == pytest.approx(b.max_priority)


def test_per_sampling_is_proportional_to_priority():
    b = PrioritizedReplayBuffer(4, 3, alpha=1.0, eps=0.0)
    for i in range(4):
        _add(b, i)
    b.update_priorities(np.arange(4), np.array([1.0, 1.0, 1.0, 7.0]))
    rng = np.random.default_rng(0)
    counts = np.zeros(4)
    for _ in range(300):
        counts += np.bincount(b.sample(32, rng, 0.4).indices, minlength=4)
    freq = counts / counts.sum()
    assert freq == pytest.approx([0.1, 0.1, 0.1, 0.7], abs=0.03)


def test_per_importance_weights():
    b = PrioritizedReplayBuffer(4, 3, alpha=1.0, eps=0.0)
    for i in range(4):
        _add(b, i)
    b.update_priorities(np.arange(4), np.array([1.0, 1.0, 1.0, 7.0]))
    s = b.sample(64, np.random.default_rng(1), beta=1.0)
    assert s.weights.max() == pytest.approx(1.0)
    hi = s.weights[s.indices == 3]
    lo = s.weights[s.indices != 3]
    assert hi.max() < lo.min()  # frequently-sampled items are down-weighted
    assert lo.min() == pytest.approx(1.0) and hi[0] == pytest.approx(1 / 7)  # w ~ 1/P exactly when beta = 1
    assert np.allclose(b.sample(16, np.random.default_rng(1), beta=0.0).weights, 1.0)  # beta=0 -> no correction


def test_per_overwrite_and_state_roundtrip():
    b = PrioritizedReplayBuffer(4, 3)
    for i in range(6):
        _add(b, i)
    b.update_priorities(np.arange(4), np.array([1.0, 2.0, 3.0, 4.0]))
    c = PrioritizedReplayBuffer(4, 3)
    c.load_state_dict(b.state_dict())
    assert np.array_equal(c.sum_tree.tree, b.sum_tree.tree) and c.max_priority == b.max_priority
    s1 = b.sample(8, np.random.default_rng(3), 0.5)
    s2 = c.sample(8, np.random.default_rng(3), 0.5)
    assert np.array_equal(s1.indices, s2.indices) and np.allclose(s1.weights, s2.weights)


# ------------------------------------------------------------------ n-step
def _obs(i):
    return np.array([i], np.float32)


def test_nstep_windows_discount_and_boundaries():
    acc = NStepAccumulator(3, 0.5)
    outs = [acc.push(_obs(i), 0, r, _obs(i + 1), False, False) for i, r in enumerate([1.0, 2.0, 3.0])]
    assert outs[0] == [] and outs[1] == []
    (o, a, R, nxt, term, disc), = outs[2]
    assert R == pytest.approx(1 + 0.5 * 2 + 0.25 * 3) and disc == pytest.approx(0.125) and not term
    assert o[0] == 0 and nxt[0] == 3
    # 4th step terminates the episode: flush windows starting at steps 1,2,3 (never reaching past the episode)
    flushed = acc.push(_obs(3), 0, 4.0, _obs(4), True, False)
    assert len(flushed) == 3 and all(f[4] for f in flushed)
    assert [f[2] for f in flushed] == pytest.approx([2 + 1.5 + 1.0, 3 + 2.0, 4.0])
    assert [f[5] for f in flushed] == pytest.approx([0.125, 0.25, 0.5])
    assert len(acc) == 0
    # a new episode never mixes with the previous one
    assert acc.push(_obs(10), 0, 1.0, _obs(11), False, False) == []


def test_nstep_truncation_keeps_bootstrapping():
    acc = NStepAccumulator(3, 0.9)
    acc.push(_obs(0), 0, 1.0, _obs(1), False, False)
    out = acc.push(_obs(1), 1, 1.0, _obs(2), False, True)
    assert len(out) == 2 and not any(o[4] for o in out)  # terminated=False -> will bootstrap from final obs
    assert out[0][3][0] == 2 and out[0][5] == pytest.approx(0.81) and out[1][5] == pytest.approx(0.9)


def test_nstep_one_is_plain_transition_including_terminal():
    acc = NStepAccumulator(1, 0.99)
    (tr,) = acc.push(_obs(0), 1, 2.0, _obs(1), True, False)
    assert tr[2] == 2.0 and tr[4] is True and tr[5] == pytest.approx(0.99) and tr[1] == 1
    assert len(acc.push(_obs(1), 1, 2.0, _obs(2), False, False)) == 1
