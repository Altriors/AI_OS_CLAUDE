import numpy as np
import pennylane as qml
import pytest
import torch

from uhqdqn.models import HybridQuantumQNetwork, MLPQNetwork, NoisyLinear, QuantumLayer, RainbowNetwork, project_distribution


# ------------------------------------------------------------------ classical / dueling
def test_mlp_output_shape_and_dueling_structure():
    x = torch.randn(5, 4)
    assert MLPQNetwork(4, 3, [16, 16]).forward(x).shape == (5, 3)
    net = MLPQNetwork(4, 3, [16, 16], dueling=True)
    q = net(x)
    h = net.trunk(x)
    assert q.shape == (5, 3)
    assert torch.allclose(q.mean(dim=1, keepdim=True), net.value(h), atol=1e-5)  # mean-advantage subtracted => mean(Q)=V
    adv = net.advantage(h)
    assert torch.allclose(q - q.mean(1, keepdim=True), adv - adv.mean(1, keepdim=True), atol=1e-5)


# ------------------------------------------------------------------ quantum
@pytest.mark.parametrize("n_qubits", [4, 5, 8])
@pytest.mark.parametrize("ansatz", ["strongly_entangling", "basic_entangler"])
def test_quantum_layer_shapes_and_range(n_qubits, ansatz):
    layer = QuantumLayer(n_qubits, 2, ansatz)
    expected = (2, n_qubits, 3) if ansatz == "strongly_entangling" else (2, n_qubits)
    assert tuple(layer.q_weights.shape) == expected
    out = layer(torch.randn(3, n_qubits))
    assert out.shape == (3, n_qubits) and out.dtype == torch.float32
    assert out.abs().max() <= 1.0 + 1e-6  # Pauli-Z expectations


def test_quantum_layer_rejects_wrong_input_shape():
    with pytest.raises(ValueError):
        QuantumLayer(4, 1)(torch.randn(3, 5))
    with pytest.raises(ValueError):
        QuantumLayer(4, 1)(torch.randn(4))


def test_quantum_layer_matches_independent_pennylane_reference():
    n = 4
    layer = QuantumLayer(n, 1, "strongly_entangling")
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ref(x, w):
        for i in range(n):
            qml.RY(x[i], wires=i)
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    x = torch.randn(3, n)
    out = layer(x).detach().numpy()
    w = layer.q_weights.detach().numpy().astype(np.float64)
    expect = np.array([[float(v) for v in ref(x[b].double().numpy(), w)] for b in range(3)])
    assert np.allclose(out, expect, atol=1e-5)


def _grads(diff_method, x, w0):
    layer = QuantumLayer(4, 2, "strongly_entangling", diff_method)
    layer.q_weights.data.copy_(w0)
    xx = x.clone().requires_grad_(True)
    out = layer(xx)
    (out * torch.arange(1, 5.0)).sum().backward()
    return out.detach(), layer.q_weights.grad.clone(), xx.grad.clone()


def test_quantum_gradients_agree_across_diff_methods():
    torch.manual_seed(0)
    x, w0 = torch.randn(3, 4), torch.rand(2, 4, 3) * 6.28
    ob, wb, xb = _grads("backprop", x, w0)
    assert wb.abs().sum() > 0 and xb.abs().sum() > 0
    for dm in ("adjoint", "parameter-shift"):
        o, w, xg = _grads(dm, x, w0)
        assert torch.allclose(o, ob, atol=1e-5) and torch.allclose(w, wb, atol=1e-4) and torch.allclose(xg, xb, atol=1e-4), dm


def test_hybrid_network_dimensions_gradients_and_quantum_participation():
    net = HybridQuantumQNetwork(obs_dim=6, n_actions=3, hidden_sizes=[16], n_qubits=5, n_layers=2)
    x = torch.randn(7, 6)
    assert net.pre(x).shape == (7, 5)
    angles = net.encode(x)
    assert angles.abs().max() <= np.pi + 1e-6
    assert net.quantum_features(x).shape == (7, 5)
    q = net(x)
    assert q.shape == (7, 3)
    assert torch.allclose(q, net.post(net.quantum(net.encode(x))))  # output is literally post(circuit(pre(x)))
    q.pow(2).sum().backward()
    assert net.quantum.q_weights.grad is not None and net.quantum.q_weights.grad.abs().sum() > 0  # grad reaches circuit params
    assert all(p.grad is not None for p in net.pre.parameters()) and all(p.grad is not None for p in net.post.parameters())
    before = net(x).detach()
    net.quantum.q_weights.data += 0.7
    assert not torch.allclose(before, net(x).detach(), atol=1e-4)  # the quantum parameters change the output


def test_hybrid_state_dict_contains_circuit_parameters():
    net = HybridQuantumQNetwork(4, 2, [8], 4, 3)
    assert "quantum.q_weights" in net.state_dict() and tuple(net.state_dict()["quantum.q_weights"].shape) == (3, 4, 3)


# ------------------------------------------------------------------ noisy nets
def test_noisy_linear_modes_and_noise_structure():
    torch.manual_seed(0)
    layer = NoisyLinear(6, 4)
    x = torch.randn(3, 6)
    layer.eval()
    assert torch.equal(layer(x), torch.nn.functional.linear(x, layer.weight_mu, layer.bias_mu))  # deterministic mean
    layer.train()
    y1 = layer(x)
    layer.reset_noise()
    y2 = layer(x)
    assert not torch.allclose(y1, y2)
    assert torch.linalg.matrix_rank(layer.weight_epsilon) == 1  # factorised noise: eps_w = f(eps_out) f(eps_in)^T
    # factorised structure: weight_eps[i, j] = bias_eps[i] * f(eps_in)[j]  => each row is proportional to bias_eps[i]
    ratio = layer.weight_epsilon / layer.bias_epsilon.unsqueeze(1)
    assert torch.allclose(ratio, ratio[0:1].expand_as(ratio), atol=1e-5)
    layer(x).sum().backward()
    assert layer.weight_sigma.grad.abs().sum() > 0 and layer.weight_mu.grad.abs().sum() > 0  # sigma is learnable


def test_noisy_linear_initial_sigma():
    layer = NoisyLinear(16, 8, std_init=0.5)
    assert torch.allclose(layer.weight_sigma, torch.full((8, 16), 0.5 / 4))
    assert torch.allclose(layer.bias_sigma, torch.full((8,), 0.5 / np.sqrt(8)))


def test_rainbow_network_distribution_and_dueling():
    net = RainbowNetwork(4, 3, [16, 16], num_atoms=11, v_min=-2, v_max=2)
    x = torch.randn(5, 4)
    p = net.probs(x)
    assert p.shape == (5, 3, 11) and torch.allclose(p.sum(2), torch.ones(5, 3), atol=1e-5)
    assert torch.allclose(net.log_probs(x).exp(), p, atol=1e-5)
    q = net(x)
    assert q.shape == (5, 3) and torch.allclose(q, (p * net.support).sum(2))
    assert torch.allclose(net.support, torch.linspace(-2, 2, 11))
    net.eval()
    assert torch.equal(net(x), net(x))  # eval => no noise
    net.train()
    a = net(x)
    net.reset_noise()
    assert not torch.allclose(a, net(x))


# ------------------------------------------------------------------ C51 projection
def _support():
    return torch.arange(5.0)  # atoms 0..4


def test_projection_exact_atom_and_interpolation():
    z = _support()
    p = torch.tensor([[0.0, 0.0, 1.0, 0.0, 0.0]])  # all mass at z=2
    m = project_distribution(p, torch.tensor([0.5]), torch.tensor([1.0]), z)  # Tz = 2.5
    assert torch.allclose(m, torch.tensor([[0, 0, 0.5, 0.5, 0.0]]))
    m = project_distribution(p, torch.tensor([0.5]), torch.tensor([0.5]), z)  # Tz = 0.5*2+0.5 = 1.5
    assert torch.allclose(m, torch.tensor([[0, 0.5, 0.5, 0, 0]]))
    m = project_distribution(p, torch.tensor([1.0]), torch.tensor([1.0]), z)  # Tz = 3.0 exactly on an atom
    assert torch.allclose(m, torch.tensor([[0, 0, 0, 1.0, 0]]))


def test_projection_terminal_and_clipping():
    z = _support()
    p = torch.softmax(torch.randn(1, 5), dim=1)
    m = project_distribution(p, torch.tensor([2.25]), torch.tensor([0.0]), z)  # terminal: discount 0 -> point mass at r
    assert torch.allclose(m, torch.tensor([[0, 0, 0.75, 0.25, 0]]))
    m_hi = project_distribution(p, torch.tensor([100.0]), torch.tensor([1.0]), z)
    m_lo = project_distribution(p, torch.tensor([-100.0]), torch.tensor([1.0]), z)
    assert torch.allclose(m_hi, torch.tensor([[0, 0, 0, 0, 1.0]])) and torch.allclose(m_lo, torch.tensor([[1.0, 0, 0, 0, 0]]))


def test_projection_conserves_mass_and_mean_when_unclipped():
    torch.manual_seed(1)
    z = torch.linspace(-10, 10, 51)
    p = torch.softmax(torch.randn(32, 51), dim=1)
    r = torch.rand(32) * 2 - 1
    d = torch.full((32,), 0.5)
    m = project_distribution(p, r, d, z)
    assert torch.allclose(m.sum(1), torch.ones(32), atol=1e-5) and (m >= -1e-7).all()
    expected_mean = r + d * (p * z).sum(1)
    assert torch.allclose((m * z).sum(1), expected_mean, atol=1e-4)  # projection preserves the expectation (no clipping here)


def test_distributional_cross_entropy_decreases_toward_target():
    torch.manual_seed(0)
    net = RainbowNetwork(3, 2, [16], 21, -5, 5)
    net.eval()
    x = torch.randn(8, 3)
    target = project_distribution(torch.softmax(torch.randn(8, 21), 1), torch.rand(8), torch.full((8,), 0.9), net.support)
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    losses = []
    for _ in range(40):
        loss = -(target * net.log_probs(x)[:, 0]).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] - 0.05
