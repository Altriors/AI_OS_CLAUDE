"""Hybrid quantum-classical Q-network (PennyLane + PyTorch). See docs/QUANTUM_ARCHITECTURE.md.

Forward pass (every stage is exposed by ``forward_trace`` and is what the dashboard's inspector displays):

    s in R^d --[encoder: MLP hidden_sizes -> n_q]--> z in R^{n_q}
             --[theta = pi * tanh(z)]--------------> rotation angles in (-pi, pi)
             --[circuit: E(theta) then variational ansatz U(w); optional data re-uploading]--> |psi(theta, w)>
             --[measure <O_k>, O in {Z} or {Z, X, Y} on every qubit]--> f in [-1,1]^{n_f}   (n_f = n_q or 3 n_q)
             --[decoder: MLP post_hidden -> |A|]--> Q(s, .)                      (plain)
             --[decoder: V(f) + A(f) - mean A(f)]--> Q(s, .)                     (dueling)

The circuit runs on a classical *simulator* (PennyLane ``default.qubit``): no quantum hardware or quantum speed-up is involved.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import pennylane as qml
import torch
from torch import nn

from .mlp import QModelBase, build_mlp


class ClassicalFeatureLayer(nn.Module):
    """Control for the circuit: Linear(n_in -> n_out) + tanh (same input/output size and range [-1,1] as <Z>)."""

    def __init__(self, n_in: int, n_out: int):
        super().__init__()
        self.n_features = n_out
        self.linear = nn.Linear(n_in, n_out)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.linear(angles))


class QuantumLayer(nn.Module):
    """Parametrised circuit mapping (B, n_qubits) angles -> (B, n_features) Pauli expectation values."""

    def __init__(self, n_qubits: int, n_layers: int, ansatz: str = "strongly_entangling", diff_method: str = "backprop",
                 embedding_rotation: str = "Y", reupload: bool = False, entangler_pattern: str = "ring",
                 measurement: str = "z", train_circuit: bool = True):
        super().__init__()
        self.n_qubits, self.n_layers, self.ansatz, self.diff_method = n_qubits, n_layers, ansatz, diff_method
        self.embedding_rotation, self.reupload, self.entangler_pattern, self.measurement = embedding_rotation, reupload, entangler_pattern, measurement
        self.n_features = n_qubits * (3 if measurement == "xyz" else 1)
        if ansatz == "strongly_entangling":
            shape = qml.StronglyEntanglingLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        elif ansatz == "basic_entangler":
            shape = qml.BasicEntanglerLayers.shape(n_layers=n_layers, n_wires=n_qubits)
        elif ansatz == "hardware_efficient":
            shape = (n_layers, n_qubits, 2)  # RY, RZ per qubit per layer, then CNOT ladder/ring
        else:
            raise ValueError(f"unknown ansatz '{ansatz}'")
        self.weight_shape = tuple(shape)
        self.q_weights = nn.Parameter(torch.rand(*shape) * 2 * torch.pi, requires_grad=train_circuit)  # U[0, 2pi)
        dev = qml.device("default.qubit", wires=n_qubits)
        wires = list(range(n_qubits))

        def embed(inputs):
            qml.AngleEmbedding(inputs, wires=wires, rotation=embedding_rotation)

        def entangle(weights, l):  # one variational layer l
            if ansatz == "strongly_entangling":
                qml.StronglyEntanglingLayers(weights[l:l + 1], wires=wires, ranges=[(l % (n_qubits - 1)) + 1])
            elif ansatz == "basic_entangler":
                qml.BasicEntanglerLayers(weights[l:l + 1], wires=wires)
            else:
                for i in wires:
                    qml.RY(weights[l, i, 0], wires=i)
                    qml.RZ(weights[l, i, 1], wires=i)
                pairs = [(i, i + 1) for i in range(n_qubits - 1)] + ([(n_qubits - 1, 0)] if entangler_pattern == "ring" else [])
                for a, b in pairs:
                    qml.CNOT(wires=[a, b])

        def full_ansatz(weights):  # single-call form (identical numerics to the first release)
            if ansatz == "strongly_entangling":
                qml.StronglyEntanglingLayers(weights, wires=wires)
            else:
                qml.BasicEntanglerLayers(weights, wires=wires)

        # (kind, fn(inputs, weights)) segments: the SINGLE source of the gate sequence, used by the executable circuit,
        # by describe() (what the dashboard draws) and by the sampling/probability circuits below.
        segments = []
        if reupload or ansatz == "hardware_efficient":
            for l in range(n_layers):
                if reupload or l == 0:
                    segments.append(("encoding", lambda x, w: embed(x)))
                segments.append(("variational", lambda x, w, l=l: entangle(w, l)))
        else:
            segments.append(("encoding", lambda x, w: embed(x)))
            segments.append(("variational", lambda x, w: full_ansatz(w)))
        self._segments = segments

        def gates(inputs, weights):
            for _, fn in segments:
                fn(inputs, weights)

        def circuit_fn(inputs, weights):
            gates(inputs, weights)
            obs = [qml.expval(qml.PauliZ(i)) for i in wires]
            if measurement == "xyz":
                obs += [qml.expval(qml.PauliX(i)) for i in wires] + [qml.expval(qml.PauliY(i)) for i in wires]
            return obs

        def probs_fn(inputs, weights):
            gates(inputs, weights)
            return qml.probs(wires=wires)

        self._circuit = qml.QNode(circuit_fn, dev, interface="torch", diff_method=diff_method)
        # inspection-only circuits (never used for training): shot-based sampling and basis-state probabilities
        self._sample_circuit = qml.QNode(circuit_fn, dev, interface="torch", diff_method=None)
        self._probs_circuit = qml.QNode(probs_fn, dev, interface="torch", diff_method=None)

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        if angles.ndim != 2 or angles.shape[1] != self.n_qubits:
            raise ValueError(f"expected angles of shape (B, {self.n_qubits}), got {tuple(angles.shape)}")
        w = self.q_weights.to(torch.float64)
        x = angles.to(torch.float64)
        if self.diff_method == "parameter-shift":
            # PennyLane cannot parameter-shift through broadcasted (batched) inputs -> evaluate sample by sample.
            out = torch.stack([torch.stack(list(self._circuit(x[i], w))) for i in range(x.shape[0])])
        else:
            out = torch.stack(list(self._circuit(x, w)), dim=-1)
        return out.to(angles.dtype)

    # ---- inspection helpers (dashboard) ----------------------------------------------------------
    def sample_features(self, angles: torch.Tensor, shots: int) -> torch.Tensor:
        """Shot-based estimates of the measured expectation values for ONE sample (inspection only; not differentiable)."""
        x = angles.detach().cpu().double().reshape(-1)
        out = qml.set_shots(self._sample_circuit, shots=int(shots))(x, self.q_weights.detach().cpu().double())
        return torch.stack([torch.as_tensor(o, dtype=torch.float64) for o in out]).to(angles.dtype)

    def probabilities(self, angles: torch.Tensor, shots: Optional[int] = None) -> torch.Tensor:
        """Computational-basis probabilities (2**n_qubits values) for ONE sample: exact, or estimated from ``shots`` samples."""
        x = angles.detach().cpu().double().reshape(-1)
        c = self._probs_circuit if not shots else qml.set_shots(self._probs_circuit, shots=int(shots))
        return torch.as_tensor(c(x, self.q_weights.detach().cpu().double()), dtype=torch.float64)

    def describe(self) -> List[Dict[str, Any]]:
        """The REAL circuit as layers of native gates: [{name, gates:[{name, targets, controls?, param?, value?}]}].

        Built by queuing the very same segment functions the executable circuit runs, then decomposing templates into
        native gates (Rot/RX/RY/RZ/CNOT). Encoding gates carry the symbolic input ``x[i]``; variational gates carry ``w[l,i]``
        (with their current numeric value for single-parameter gates).
        """
        native = ("RX", "RY", "RZ", "Rot", "CNOT", "CZ")

        def flat(op):
            if op.name in native:
                return [op]
            return [g for sub in op.decomposition() for g in flat(sub)]

        with qml.QueuingManager.stop_recording():  # never leak operators into a caller's circuit
            return self._describe(flat)

    def _describe(self, flat) -> List[Dict[str, Any]]:
        x0 = np.zeros(self.n_qubits)
        w = self.q_weights.detach().cpu().double().numpy()
        layers: List[Dict[str, Any]] = []
        vlayer = 0
        n_enc = 0
        for kind, fn in self._segments:
            ops = [g for o in qml.tape.make_qscript(lambda fn=fn: fn(x0, w))().operations for g in flat(o)]
            if kind == "encoding":
                layers.append({"name": "Encoding" if n_enc == 0 else f"Encoding (re-upload {n_enc})",
                               "gates": [{"name": g.name, "targets": [int(q) for q in g.wires], "param": f"x[{int(g.wires[0])}]"} for g in ops]})
                n_enc += 1
                continue
            chunks: List[List[Any]] = []  # a new variational layer starts when a parametrised gate follows an entangler
            for g in ops:
                if not chunks or (g.num_params > 0 and chunks[-1][-1].num_params == 0):
                    chunks.append([])
                chunks[-1].append(g)
            for ch in chunks:
                gl = []
                for g in ch:
                    d: Dict[str, Any] = {"name": g.name, "targets": [int(g.wires[-1])] if g.name in ("CNOT", "CZ") else [int(q) for q in g.wires]}
                    if g.name in ("CNOT", "CZ"):
                        d["controls"] = [int(g.wires[0])]
                    elif g.num_params == 1:
                        d["param"], d["value"] = f"w[{vlayer},{int(g.wires[0])}]", float(g.data[0])
                    else:
                        d["param"] = f"w[{vlayer},{int(g.wires[0])},0:{g.num_params}]"
                    gl.append(d)
                layers.append({"name": f"Variational layer {vlayer}", "gates": gl})
                vlayer += 1
        return layers

    def parameter_table(self) -> List[Dict[str, Any]]:
        w = self.q_weights.detach().cpu().double().numpy()
        return [{"name": "w[" + ",".join(str(i) for i in idx) + "]", "value": float(w[idx]), "trainable": bool(self.q_weights.requires_grad)}
                for idx in np.ndindex(*w.shape)]

    def draw(self, angles: Optional[torch.Tensor] = None) -> str:
        """Gate-level ASCII drawing of the *actual* QNode for one sample (given angles, default zeros), numbers included."""
        x = np.zeros(self.n_qubits) if angles is None else angles.detach().cpu().double().numpy().reshape(-1)
        w = self.q_weights.detach().cpu().double().numpy()
        return qml.draw(self._circuit, decimals=2, max_length=110, level="device")(x, w)


class HybridQuantumQNetwork(QModelBase):
    """Classical encoder -> quantum circuit -> classical decoder (optionally dueling).

    ``feature_layer='classical'`` swaps the circuit for ``ClassicalFeatureLayer`` (the bottleneck control).
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_sizes: List[int], n_qubits: int, n_layers: int,
                 ansatz: str = "strongly_entangling", diff_method: str = "backprop", post_hidden: Optional[List[int]] = None, *,
                 embedding_rotation: str = "Y", reupload: bool = False, entangler_pattern: str = "ring", measurement: str = "z",
                 train_circuit: bool = True, dueling: bool = False, dueling_placement: str = "post_quantum",
                 feature_layer: str = "quantum"):
        super().__init__()
        self.obs_dim, self.n_actions, self.n_qubits = obs_dim, n_actions, n_qubits
        self.dueling, self.dueling_placement, self.feature_kind = dueling, dueling_placement, feature_layer
        post_hidden = list(post_hidden or [])
        self.pre = build_mlp(obs_dim, hidden_sizes, n_qubits)  # classical encoder / feature compression to n_qubits

        def make_features() -> nn.Module:
            if feature_layer == "quantum":
                return QuantumLayer(n_qubits, n_layers, ansatz, diff_method, embedding_rotation, reupload, entangler_pattern, measurement, train_circuit)
            return ClassicalFeatureLayer(n_qubits, n_qubits * (3 if measurement == "xyz" else 1))

        feats = make_features()
        if feature_layer == "quantum":
            self.quantum = feats
        else:
            self.bottleneck = feats
        self.n_features = feats.n_features
        self.separate = bool(dueling and dueling_placement == "separate_circuits")
        if self.separate:  # a second, independent circuit for the advantage stream
            adv_feats = make_features()
            if feature_layer == "quantum":
                self.quantum_adv = adv_feats
            else:
                self.bottleneck_adv = adv_feats
        if dueling:
            self.value = build_mlp(self.n_features, post_hidden, 1)
            self.advantage = build_mlp(self.n_features, post_hidden, n_actions)
        else:
            self.post = build_mlp(self.n_features, post_hidden, n_actions)

    # --- accessors ---------------------------------------------------------------------------
    @property
    def feature_module(self) -> nn.Module:
        return self.quantum if self.feature_kind == "quantum" else self.bottleneck

    @property
    def advantage_feature_module(self) -> Optional[nn.Module]:
        if not self.separate:
            return None
        return self.quantum_adv if self.feature_kind == "quantum" else self.bottleneck_adv

    def quantum_parameter_count(self) -> int:
        return int(sum(p.numel() for m in self.modules() if isinstance(m, QuantumLayer) for p in m.parameters()))

    # --- forward -----------------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Classical preprocessing -> rotation angles in (-pi, pi)."""
        return torch.pi * torch.tanh(self.pre(x))

    def quantum_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.feature_module(self.encode(x))

    def decode(self, f: torch.Tensor, f_adv: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """Classical decoder: measured features -> Q-values (shared by the exact path and shot-based inspection)."""
        if self.dueling:
            v, adv = self.value(f), self.advantage(f if f_adv is None else f_adv)
            return {"value": v, "advantage": adv, "q_values": v + adv - adv.mean(dim=1, keepdim=True)}
        return {"q_values": self.post(f)}

    def forward_trace(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Every intermediate quantity of the real forward pass (no separate/illustrative computation)."""
        z = self.pre(x)
        angles = torch.pi * torch.tanh(z)
        f = self.feature_module(angles)
        out: Dict[str, torch.Tensor] = {"input": x, "encoder_out": z, "angles": angles, "features": f}
        adv_mod = self.advantage_feature_module
        f_adv = adv_mod(angles) if adv_mod is not None else None
        if f_adv is not None:
            out["features_advantage"] = f_adv
        out.update(self.decode(f, f_adv))
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_trace(x)["q_values"]


class ClassicalBottleneckQNetwork(HybridQuantumQNetwork):
    """Control network: identical encoder/decoder, circuit replaced by a classical Linear+tanh layer."""

    def __init__(self, *args, **kwargs):
        kwargs["feature_layer"] = "classical"
        super().__init__(*args, **kwargs)
