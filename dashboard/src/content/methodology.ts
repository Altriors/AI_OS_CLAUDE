// Editable methodology text. [[FILL IN]] marks project-specific details that must be confirmed by the team.
export interface Section { id: string; title: string; body: string[] }

export const SECTIONS: Section[] = [
  { id: 'problem', title: '1. Research problem and motivation', body: [
    'Value-based deep reinforcement learning learns to estimate how good each action is in a given state. This project studies whether and how replacing part of that estimator with a parameterized quantum circuit changes learning behaviour, compared with classical baselines.',
    '[[FILL IN]] project-specific motivation and gap in the literature.'] },
  { id: 'objectives', title: '2. Objectives and research questions', body: [
    'Objective: compare DQN, Double DQN, HQDQN and Rainbow under a common experimental protocol on CartPole-v1, LunarLander-v3, Maze V2 and MountainCar-v0.',
    'RQ1: [[FILL IN]]    RQ2: [[FILL IN]]    RQ3: [[FILL IN]]'] },
  { id: 'rl', title: '3. Reinforcement learning fundamentals', body: [
    'An agent observes a state, chooses an action, receives a reward and a new state. The goal is to maximise expected discounted cumulative reward. The Q-function Q(s,a) is the expected return of taking action a in state s and then following a policy. Exploration (epsilon-greedy) balances trying new actions against exploiting known good ones.'] },
  { id: 'dqn', title: '4. DQN', body: [
    'DQN approximates Q(s,a) with a neural network, trains on random minibatches from a replay buffer to break correlations, and uses a periodically updated target network for stable bootstrapped targets: y = r + γ · max_a′ Q_target(s′, a′).',
    '[[FILL IN]] implementation details (network size, optimiser, target update rule).'] },
  { id: 'ddqn', title: '5. Double DQN', body: [
    'Double DQN selects the next action with the online network but evaluates it with the target network, reducing the overestimation bias of the max operator: y = r + γ · Q_target(s′, argmax_a′ Q_online(s′, a′)).'] },
  { id: 'rainbow', title: '6. Rainbow', body: [
    'Rainbow combines several DQN extensions. In this project canonical Rainbow uses the Double DQN target, dueling heads, prioritized experience replay (PER), 3-step returns and a distributional (C51) head, and explores epsilon-greedy.',
    'Dueling and PER are components of Rainbow, not separate algorithms. The original configuration with NoisyNet exploration (no epsilon-greedy) is kept as a separate ablation on all four environments; earlier Rainbow results were produced with it and are labelled Rainbow (NoisyNet-only).'] },
  { id: 'hqdqn', title: '7. HQDQN', body: [
    'HQDQN incorporates a parameterized quantum circuit into the Q-value prediction pipeline: observations are preprocessed, encoded into circuit inputs, processed by trainable gates, measured, and decoded into Q-values.',
    'If the circuit is executed by a classical simulator, the computation is classical simulation. No quantum advantage is claimed by this dashboard.',
    '[[FILL IN]] encoding scheme, ansatz, number of qubits/layers, measurement, simulator, gradient method.'] },
  { id: 'compare', title: '8. Comparison of the four algorithms', body: ['See table below. Entries marked [[FILL IN]] must be confirmed against the implementation.'] },
  { id: 'experiments', title: '11. Experimental methodology', body: [
    'Pilot experiments are exploratory. Ablation studies change one factor at a time. Formal benchmarks, run with multiple seeds and a fixed evaluation protocol, are intended for headline results.',
    'Seeds per configuration: [[FILL IN]]. Evaluation episodes: [[FILL IN]]. Training budget: [[FILL IN]].'] },
  { id: 'metrics', title: '12. Environments and evaluation metrics', body: [
    'Metrics shown: final evaluation reward (mean ± std across seeds), best recorded reward, steps to a user-defined threshold, area under the learning curve, training time. Environment details: see Home page; Maze V2: [[FILL IN]].'] },
  { id: 'repro', title: '13. Reproducibility and fairness', body: [
    'Fair comparison requires equal training budget, identical evaluation protocol and comparable hyperparameter-tuning effort. [[FILL IN]] how this was ensured. Record seeds, library versions and hardware (Experiments page).'] },
  { id: 'limits', title: '14. Limitations and threats to validity', body: [
    'Small seed counts give unreliable means and standard deviations. Quantum circuits are classically simulated, so runtime says nothing about hardware performance. Hyperparameter tuning effort may differ between algorithms. [[FILL IN]] further limitations.'] },
];

export const COMPARE_TABLE = {
  head: ['Aspect', 'DQN', 'Double DQN', 'HQDQN', 'Rainbow'],
  rows: [
    ['Function approximator', 'Classical NN', 'Classical NN', 'Classical MLP + parameterized quantum circuit (angle embedding, variational layers, Pauli-Z readout) + classical decoder', 'Classical NN with dueling and distributional (C51) heads'],
    ['Target computation', 'max over target net', 'Online selects, target evaluates', 'Plain DQN target', 'Double target, 3-step, distributional (C51)'],
    ['Replay', 'Uniform', 'Uniform', 'Uniform', 'Prioritized (PER)'],
    ['Exploration', 'ε-greedy', 'ε-greedy', 'ε-greedy', 'ε-greedy (NoisyNet-only = ablation)'],
  ],
};

export const GLOSSARY: [string, string][] = [
  ['Agent / Environment', 'The learner and the task it interacts with.'],
  ['Q-value', 'Estimated expected future reward for an action in a state.'],
  ['Replay buffer', 'Memory of past transitions sampled for training.'],
  ['Target network', 'Slowly updated copy of the network used to compute stable targets.'],
  ['Epsilon-greedy', 'Pick a random action with probability ε, otherwise the best-looking action.'],
  ['Seed', 'Random-number initialisation; multiple seeds measure run-to-run variability.'],
  ['Qubit', 'Basic unit of quantum information; here simulated or executed per the backend.'],
  ['Parameterized quantum circuit', 'Quantum gates with tunable angles trained like network weights.'],
  ['Shots', 'Number of repeated circuit executions used to estimate measurement results; exact simulation uses none.'],
  ['Expectation value', 'Average measurement outcome of an observable on a qubit.'],
  ['Truncation / Termination', 'Episode ends by time limit (truncation) or by reaching a terminal state (termination).'],
  ['AUC (learning curve)', 'Area under reward-vs-steps curve; summarises learning speed and level.'],
];

export const DEMO_STEPS: string[] = [
  'Home: confirm the readiness checklist (backend, model loaded, rendering, quantum).',
  'Models: load a trained checkpoint (check its status and evaluation record).',
  'Watch: run the agent in greedy mode; point out observation, Q-values, reward.',
  'Watch (HQDQN): send the current observation to the Quantum Inspector.',
  'Quantum Inspector: run the forward pass; walk through the seven stages; state whether execution is simulated.',
  'Comparison: show learning curves with seed counts; discuss variability, not a “winner”.',
  'Experiments: distinguish pilot, ablation and formal benchmark results.',
  'Methodology: close with limitations and threats to validity.',
];
