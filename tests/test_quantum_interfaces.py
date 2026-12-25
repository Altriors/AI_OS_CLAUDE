"""Configurable quantum interfaces: embedding, ansatz/entanglement, measurement, differentiation, gradients, circuit description."""
import numpy as np
import pennylane as qml
import pytest
import torch

from uhqdqn.models import HybridQuantumQNetwork, QuantumLayer


def _layer(**kw):
    base = dict(n_qubits=4, n_layers=2)
    base.update(kw)
    torch.manual_seed(0)
    return QuantumLayer(**base)


@pytest.mark.parametrize("n_qubits", [4, 5, 8])
@pytest.mark.parametrize("ansatz", ["strongly_entangling", "basic_entangler", "hardware_efficient"])
def test_quantum_layer_shapes_and_range(n_qubits, ansatz):
    layer = _layer(n_qubits=n_qubits, ansatz=ansatz)
    out = layer(torch.randn(3, n_qubits))
    assert out.shape == (3, n_qubits) and out.dtype == torch.float32 and out.abs().max() <= 1.0 + 1e-6


def test_embedding_rotation_reupload_and_measurement_options():
    x = torch.tensor([[0.3, -1.1, 0.8, 2.0]])
    outs = {r: _layer(embedding_rotation=r)(x).detach() for r in "XYZ"}
    assert not torch.allclose(outs["X"], outs["Y"], atol=1e-4)
    a, b = _layer(n_layers=1), _layer(n_layers=1, reupload=True)
    assert torch.allclose(a(x), b(x), atol=1e-6)  # one layer: re-uploading == embedding once
    assert not torch.allclose(_layer(n_layers=3)(x), _layer(n_layers=3, reupload=True)(x), atol=1e-4)
    for n in (4, 6, 8):
        net = HybridQuantumQNetwork(5, 3, [8], n, 1, measurement="xyz")
        tr = net.forward_trace(torch.randn(4, 5))
        assert tr["features"].shape == (4, 3 * n) and tr["features"].abs().max() <= 1 + 1e-6 and net.post[0].in_features == 3 * n


def test_layerwise_strongly_entangling_matches_single_call_form():
    n, L = 5, 3
    dev = qml.device("default.qubit", wires=n)
    w = torch.rand(L, n, 3, dtype=torch.float64) * 6

    @qml.qnode(dev, interface="torch")
    def full(w):
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    @qml.qnode(dev, interface="torch")
    def layered(w):
        for l in range(L):
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(n), ranges=[(l % (n - 1)) + 1])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    assert torch.allclose(torch.stack(list(full(w))), torch.stack(list(layered(w))), atol=1e-10)


@pytest.mark.parametrize("pattern", ["linear", "ring"])
def test_hardware_efficient_ansatz_matches_independent_reference(pattern):
    n, L = 4, 2
    layer = _layer(ansatz="hardware_efficient", entangler_pattern=pattern)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ref(x, w):
        for i in range(n):
            qml.RY(x[i], wires=i)
        for l in range(L):
            for i in range(n):
                qml.RY(w[l, i, 0], wires=i)
                qml.RZ(w[l, i, 1], wires=i)
            for i in range(n - 1):
                qml.CNOT(wires=[i, i + 1])
            if pattern == "ring":
                qml.CNOT(wires=[n - 1, 0])
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    x = torch.randn(2, n)
    w = layer.q_weights.detach().numpy().astype(np.float64)
    exp = np.array([[float(v) for v in ref(x[b].double().numpy(), w)] for b in range(2)])
    assert np.allclose(layer(x).detach().numpy(), exp, atol=1e-5)


def test_circuit_matches_independent_pennylane_reference():
    n = 4
    layer = _layer(n_layers=1)
    dev = qml.device("default.qubit", wires=n)

    @qml.qnode(dev)
    def ref(x, w):
        for i in range(n):
            qml.RY(x[i], wires=i)
        qml.StronglyEntanglingLayers(w, wires=range(n))
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    x = torch.randn(3, n)
    w = layer.q_weights.detach().numpy().astype(np.float64)
    exp = np.array([[float(v) for v in ref(x[b].double().numpy(), w)] for b in range(3)])
    assert np.allclose(layer(x).detach().numpy(), exp, atol=1e-5)


@pytest.mark.parametrize("kw", [dict(), dict(ansatz="basic_entangler"), dict(ansatz="hardware_efficient"), dict(reupload=True), dict(embedding_rotation="X", measurement="xyz")])
def test_autograd_matches_finite_differences_for_circuit_parameters(kw):
    layer = _layer(n_qubits=4, n_layers=2, **kw)
    x = torch.randn(3, 4, dtype=torch.float64)
    proj = torch.randn(layer.n_features, dtype=torch.float64)
    loss = lambda: (layer(x).double() * proj).sum()  # noqa: E731
    layer.zero_grad()
    loss().backward()
    g = layer.q_weights.grad.clone()
    assert g.abs().sum() > 0
    flat = layer.q_weights.data.view(-1)
    for idx in np.random.default_rng(0).choice(flat.numel(), size=4, replace=False):
        old = flat[idx].item()
        flat[idx] = old + 1e-2; lp = loss().item()
        flat[idx] = old - 1e-2; lm = loss().item()
        flat[idx] = old
        assert g.view(-1)[idx].item() == pytest.approx((lp - lm) / 2e-2, abs=2e-3)


def test_gradient_flows_through_circuit_into_the_encoder():
    net = HybridQuantumQNetwork(4, 2, [8], 4, 2)
    net(torch.randn(5, 4)).sum().backward()
    assert net.pre[0].weight.grad.abs().sum() > 0 and net.quantum.q_weights.grad.abs().sum() > 0 and net.post[0].weight.grad.abs().sum() > 0


def test_hybrid_forward_trace_is_the_real_forward_pass():
    net = HybridQuantumQNetwork(6, 3, [16], 5, 2)
    x = torch.randn(7, 6)
    tr = net.forward_trace(x)
    assert [tuple(tr[k].shape) for k in ("input", "encoder_out", "angles", "features", "q_values")] == [(7, 6), (7, 5), (7, 5), (7, 5), (7, 3)]
    assert torch.allclose(tr["angles"], torch.pi * torch.tanh(tr["encoder_out"])) and torch.allclose(net(x), tr["q_values"])
    assert torch.allclose(tr["q_values"], net.post(net.quantum(tr["angles"])))
    before = net(x).detach()
    net.quantum.q_weights.data += 0.7
    assert not torch.allclose(before, net(x).detach(), atol=1e-4)  # the quantum parameters change the output


@pytest.mark.parametrize("dm", ["adjoint", "parameter-shift"])
def test_alternative_diff_methods_match_backprop(dm):
    x = torch.randn(2, 4)
    ref, alt = _layer(ansatz="hardware_efficient", reupload=True, measurement="xyz"), _layer(ansatz="hardware_efficient", reupload=True, measurement="xyz", diff_method=dm)
    alt.q_weights.data.copy_(ref.q_weights.data)
    outs = []
    for l in (ref, alt):
        l.zero_grad()
        o = l(x)
        (o * torch.arange(1, 13.0)).sum().backward()
        outs.append((o.detach(), l.q_weights.grad.clone()))
    assert torch.allclose(outs[0][0], outs[1][0], atol=1e-5) and torch.allclose(outs[0][1], outs[1][1], atol=1e-4)


# ---- inspection helpers used by the dashboard --------------------------------------------------
def _simulate_description(layer, angles):
    """Re-run the DESCRIBED gate list in an independent qnode: must reproduce the layer's output (the description is real)."""
    n = layer.n_qubits
    w = layer.q_weights.detach().double().numpy()
    dev = qml.device("default.qubit", wires=n)
    description = layer.describe()

    @qml.qnode(dev)
    def circ():
        import re
        for lay in description:
            for g in lay["gates"]:
                t = g["targets"][0]
                if g["name"] == "CNOT":
                    qml.CNOT(wires=[g["controls"][0], t])
                elif g["param"].startswith("x["):
                    getattr(qml, g["name"])(float(angles[t]), wires=t)
                else:
                    idx = [int(v) for v in re.findall(r"\d+", g["param"].split("[")[1])]
                    if g["name"] == "Rot":
                        qml.Rot(*[float(v) for v in w[idx[0], idx[1], :3]], wires=t)
                    else:
                        getattr(qml, g["name"])(g["value"], wires=t)
        return [qml.expval(qml.PauliZ(i)) for i in range(n)]

    return torch.tensor([float(v) for v in circ()])


@pytest.mark.parametrize("kw", [dict(), dict(n_qubits=6, n_layers=3), dict(ansatz="basic_entangler"), dict(ansatz="hardware_efficient"), dict(reupload=True, n_layers=3)])
def test_circuit_description_reproduces_the_model_output(kw):
    layer = _layer(**kw)
    angles = torch.randn(layer.n_qubits) * 1.5
    desc = layer.describe()
    assert desc[0]["name"].startswith("Encoding") and any(l["name"].startswith("Variational") for l in desc)
    got = _simulate_description(layer, angles.double().numpy())
    assert torch.allclose(got.float(), layer(angles[None])[0].detach(), atol=1e-5)


def test_shot_sampling_converges_to_exact_and_probabilities_are_exact():
    layer = _layer()
    a = torch.tensor([[0.5, -0.2, 0.9, 0.1]])
    exact = layer(a)[0].detach()
    sampled = layer.sample_features(a[0], 40000)
    assert torch.allclose(exact, sampled, atol=0.03)
    p = layer.probabilities(a[0])
    assert p.shape == (16,) and float(p.sum()) == pytest.approx(1.0) and (p >= 0).all()
    ps = layer.probabilities(a[0], shots=20000)
    assert torch.allclose(p, ps, atol=0.03)
    # <Z_0> from the exact probabilities equals the circuit's expectation
    z0 = sum(float(p[i]) * (1 if format(i, "04b")[0] == "0" else -1) for i in range(16))
    assert z0 == pytest.approx(float(exact[0]), abs=1e-5)


def test_decoder_is_shared_by_exact_and_sampled_paths():
    net = HybridQuantumQNetwork(4, 2, [8], 4, 2, dueling=True)
    x = torch.randn(1, 4)
    tr = net.forward_trace(x)
    assert torch.allclose(net.decode(tr["features"])["q_values"], tr["q_values"])
    sampled = net.quantum.sample_features(tr["angles"][0], 20000).unsqueeze(0)
    assert torch.allclose(net.decode(sampled)["q_values"], tr["q_values"], atol=0.1)


def test_draw_returns_gate_level_diagram():
    txt = _layer(n_qubits=5, embedding_rotation="X").draw()
    assert txt.count("\n") >= 4 and "RX" in txt and "Rot" in txt


def test_unknown_ansatz_and_bad_input_rejected():
    with pytest.raises(ValueError):
        QuantumLayer(4, 1, ansatz="nope")
    with pytest.raises(ValueError):
        QuantumLayer(4, 1)(torch.randn(3, 5))
