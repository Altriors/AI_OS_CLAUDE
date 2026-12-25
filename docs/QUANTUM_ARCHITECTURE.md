# HQDQN quantum architecture

HQDQN is the project's proposed hybrid quantum-classical DQN. **The circuit is a classical simulation** (PennyLane `default.qubit`, PyTorch
interface). No quantum hardware is used and **no quantum speed-up or advantage is claimed**; wall-clock cost is far higher than DQN (see LIMITATIONS.md).

## Forward pass (source: `src/uhqdqn/models/quantum.py`)
```
state s in R^d
  -> encoder MLP (hidden_sizes, default [128,128]) -> z in R^n_qubits
  -> angles theta = pi * tanh(z)                      (bounded in (-pi, pi))
  -> embedding: RY(theta_i) on qubit i                (embedding_rotation=Y)
  -> variational ansatz U(w): StronglyEntanglingLayers, n_layers layers (default 2), ring entanglers
  -> measurement: <Z_i> on every qubit                (n features; 'xyz' gives 3n)
  -> decoder: Linear (or MLP if post_hidden) -> Q(s, a) for every action
```
Canonical HQDQN (the only configuration allowed in formal runs): 4 qubits, 2 layers, RY encoding, strongly-entangling ansatz, `backprop`.

## Parameters
* Circuit weights `quantum.q_weights`: shape `(n_layers, n_qubits, 3)` for the strongly-entangling ansatz, initialised U[0, 2*pi). Canonical: 2x4x3 = **24 quantum parameters**
  (asserted in `tests/test_trainer_hooks.py`).
* Encoder and decoder are ordinary classical layers; total counts are recorded per run (`scripts/param_counts.py`). Parameter count differs across algorithms and is a confound.

## Configurable options
`quantum.n_qubits` 4-8, `n_layers`, `ansatz` (`strongly_entangling` | `basic_entangler`), `embedding_rotation`, `measurement` (`z` | `xyz`), `diff_method`
(`backprop` recommended; `adjoint` and `parameter-shift` give the same gradients but are 100x+ slower here). Non-canonical developer settings (dueling, re-uploading,
separate circuits, frozen circuit) exist but are not part of the primary comparison.

## What the Quantum Inspector shows (HQDQN only)
`forward_trace` exposes each stage above; the API returns the gate-level circuit description, the exact expectation values, optional shot-sampled estimates,
and basis-state probabilities. Tests verify that the gate-level description reproduces the model's actual output and that autograd gradients match finite differences
(`tests/test_quantum_interfaces.py`, `tests/test_models.py`).

## Honest caveats
* Simulation cost grows exponentially with qubits; 4-8 qubits are supported.
* Shot sampling is a statistical estimate of the exact simulator result, not a hardware noise model.
* Whether the circuit helps, hurts or is neutral relative to a classical network is an **open question** that only the (not yet run) benchmark can address.

## What the Quantum Inspector shows (environment-aware)
The raw observation size is **independent of the number of qubits**: the classical encoder maps N raw inputs to one feature per qubit. The Inspector therefore reads everything from the selected model's environment and model, and keeps six stages apart:
1. **Raw environment observation**: CartPole 4 values (cart position/velocity, pole angle/angular velocity); LunarLander 8 (horizontal/vertical position and velocity, angle, angular velocity, left/right leg contact); Maze V2 8 (this project's own state vector: normalised agent row/column, goal row/column offset, four blocked-neighbour flags, no direction); MountainCar 2 (car position/velocity in physical units).
   The names, units and kinds come from one table (`demo/inspector.py::ENV_FEATURES`) and are checked against the live environment's observation dimension; if they do not match, features are shown as "Feature i" and flagged unverified.
2. **Classical preprocessing**: MountainCar's observation is scaled to [-1, 1] before the network sees it (the raw and scaled values are both shown); then the encoder MLP maps the network input to `n_qubits` features.
3. **Quantum circuit input features**: one rotation angle per qubit (theta = pi * tanh(z)).
4. **Quantum measurements**: expectation values (exact simulation) or shot estimates.
5. **Classical decoder output** and 6. **final action Q-values**, with action names and the greedy action.
All stage sizes shown are the actual vector lengths of the forward pass (`architecture` in the response). The page draws an environment-specific picture of the raw observation (CartPole, LunarLander, Maze V2 grid with the real layout, MountainCar hill), and no CartPole wording appears for the other environments.
