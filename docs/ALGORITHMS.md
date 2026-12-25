# Implemented algorithm components (where each lives)

| Component | File | Notes |
|---|---|---|
| DQN target `r_n + gamma^k (1-terminated) max_a Q_tgt(s',a)` | `agents/targets.py::dqn_target` | pure function, unit-tested |
| Double DQN target (online argmax, target evaluation) | `agents/targets.py::double_dqn_target` | tests prove it differs from DQN when the nets disagree |
| Scalar-Q learner (Huber or MSE, IS-weighted, grad-clip, hard/soft target sync) | `agents/dqn.py`, `agents/base.py` | `DQNAgent` / `DoubleDQNAgent` / `HQDQNAgent` differ only in `double` flag and model |
| Shared machinery: epsilon schedule, warm-up, n-step, replay, optimizer, target sync, checkpoint state | `agents/base.py::ValueBasedAgent` | all four algorithms |
| Uniform replay (ring buffer) | `replay/buffers.py` | stores `(s,a,R_n,s'_n,terminated,gamma^k)` |
| Prioritized replay, a component of Rainbow (not a separate algorithm; non-canonical option for other algorithms) (proportional, sum tree, stratified sampling, IS weights normalised by batch max, new items get max priority) | `replay/prioritized.py` | beta annealed linearly over gradient updates |
| N-step returns (flush at episode end, never cross episodes; truncation keeps bootstrapping) | `replay/nstep.py` | |
| Dueling MLP `Q = V + A - mean(A)` | `models/mlp.py` | optional for dqn/double_dqn; mandatory in Rainbow; unsupported (rejected) for HQDQN |
| Hybrid quantum network | `models/quantum.py` | MLP -> `pi*tanh` angles -> `AngleEmbedding(RY)` -> `StronglyEntanglingLayers`/`BasicEntanglerLayers` -> `<Z_i>` on all qubits -> Linear (+ optional hidden layers). 4-8 qubits, `n_layers` configurable. PennyLane `default.qubit` simulator, PyTorch interface. |
| Noisy linear layers (factorised Gaussian, noise off in eval mode) | `models/rainbow.py::NoisyLinear` | used only by the NoisyNet-only Rainbow ablation (`agent.noisy=true`); canonical Rainbow uses plain layers + epsilon-greedy |
| Distributional dueling network (C51; noisy layers only in the ablation) | `models/rainbow.py::RainbowNetwork` | |
| Categorical projection | `models/rainbow.py::project_distribution` | mass and mean preservation tested |
| Rainbow loss (double action selection, projected target, cross-entropy, PER priority = per-sample loss) | `agents/rainbow.py` | |

## Hybrid circuit details
* Parameters: `quantum.q_weights` with shape `(n_layers, n_qubits, 3)` (strongly entangling) or `(n_layers, n_qubits)` (basic entangler), initialised U[0, 2pi).
* Differentiation: `backprop` (default, batched, fast). `adjoint` and `parameter-shift` are available and verified to give the same gradients
  (`tests/test_models.py`), but PennyLane cannot parameter-shift broadcasted inputs, so `parameter-shift` evaluates sample-by-sample, and `adjoint` was
  measured ~100x slower than `backprop` in this setup. Use `backprop` for experiments.
* Circuit runs in float64, results cast back to float32.
* GPU: classical parts could use CUDA but the framework forces CPU for `hqdqn` (simulator); every configuration runs on CPU.
