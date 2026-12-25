// Editable project text. Replace every [[FILL IN]] with confirmed project details.
export const PROJECT = {
  title: 'Unified Hybrid Quantum Deep Q-Network Framework (UH-QDQN)',
  description:
    'A research framework for studying and comparing classical and hybrid quantum-classical value-based reinforcement learning: DQN, Double DQN, HQDQN and Rainbow, across CartPole-v1, LunarLander-v3, Maze V2 and MountainCar-v0.',
  objectives: [
    'Integrate Classical DQN, Double DQN, Rainbow DQN and Hybrid Quantum DQN (HQDQN) into one unified reinforcement learning framework.',
    'Employ a Hybrid Quantum Neural Network (HQNN) for feature representation and investigate its contribution to reinforcement learning performance (no improvement is assumed).',
    'Use Prioritized Experience Replay (PER) to improve sample efficiency. PER is part of Rainbow; it is not a separate algorithm or an additional mandatory experiment.',
    'Use epsilon-greedy exploration for Rainbow in the main formal benchmark, keeping its other components (double, dueling, PER, 3-step, C51). The original NoisyNet-only Rainbow is kept for a separate ablation.',
    'Evaluate all four algorithms on CartPole, LunarLander, Maze V2 and MountainCar: learning speed, sample efficiency, stability, success rate and consistency across seeds.',
  ],
  neutrality: 'This dashboard displays data returned by the backend. It makes no claim of quantum advantage and does not rank algorithms.',
};
