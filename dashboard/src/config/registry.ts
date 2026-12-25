import type { AlgoId } from '../api/types';

// Fallback registries used for labels/colours. Real lists come from /api/algorithms and /api/environments.
type ActiveDef = { name: string; short: string; color: string; blurb: string };
// The four ACTIVE algorithms (the only ones the API serves and the UI renders).
export const ALGORITHMS: Record<AlgoId, ActiveDef> = {
  dqn: { name: 'DQN', short: 'DQN', color: '#2563eb', blurb: 'Deep Q-Network: neural network Q-function, replay buffer, target network.' },
  double_dqn: { name: 'Double DQN', short: 'DDQN', color: '#0d9488', blurb: 'Decouples action selection and evaluation in the target to reduce overestimation.' },
  hqdqn: { name: 'HQDQN', short: 'HQDQN', color: '#9333ea', blurb: 'Hybrid Quantum DQN: a parameterized quantum circuit inside the Q-value pipeline.' },
  rainbow: { name: 'Rainbow', short: 'Rainbow', color: '#ea580c', blurb: 'Rainbow DQN (classical benchmark): double + dueling + prioritized replay + 3-step returns + categorical (C51) distribution, epsilon-greedy exploration (NoisyNet-only Rainbow = ablation).' },
};

/** Design records only (NOT implemented, trained or evaluated). Deliberately never rendered; see docs/PLANNED_VARIANTS.md. */
export const PLANNED_ALGORITHMS: Record<string, ActiveDef> = {
  dueling_dqn: { name: 'Dueling DQN', short: 'Duel', color: '#0891b2', blurb: 'DQN with separate value and advantage streams: Q = V + A - mean(A).' },
  per_dqn: { name: 'PER DQN', short: 'PER', color: '#65a30d', blurb: 'DQN with proportional prioritized experience replay.' },
  nstep_dqn: { name: 'n-step DQN', short: 'n-step', color: '#ca8a04', blurb: 'DQN with 3-step returns that never cross episode boundaries.' },
  combined_dqn: { name: 'Combined DQN', short: 'Comb', color: '#be123c', blurb: 'DQN + double + dueling + PER + n-step (Rainbow without C51 and noisy nets).' },
  classical_bottleneck_dqn: { name: 'Classical bottleneck DQN', short: 'CB-DQN', color: '#475569', blurb: 'Control: same trunk and n-wide bottleneck as HQDQN, but the circuit is replaced by a classical layer.' },
  double_hqdqn: { name: 'Double HQDQN', short: 'D-HQ', color: '#7c3aed', blurb: 'HQDQN with the Double DQN target (online net selects, target net evaluates).' },
  dueling_hqdqn: { name: 'Dueling HQDQN', short: 'Duel-HQ', color: '#a855f7', blurb: 'HQDQN with value and advantage heads on the measured quantum features.' },
  per_hqdqn: { name: 'PER HQDQN', short: 'PER-HQ', color: '#c026d3', blurb: 'HQDQN with prioritized experience replay.' },
  nstep_hqdqn: { name: 'n-step HQDQN', short: 'n-HQ', color: '#db2777', blurb: 'HQDQN with 3-step returns.' },
  combined_hqdqn: { name: 'Combined HQDQN', short: 'Comb-HQ', color: '#6d28d9', blurb: 'HQDQN with double + dueling + PER + n-step.' },
  frozen_hqdqn: { name: 'Frozen-circuit HQDQN', short: 'Frozen-HQ', color: '#94a3b8', blurb: 'Control: HQDQN whose circuit weights stay at their random initial values (is training the circuit useful?).' },
};
export const ALGO_IDS = Object.keys(ALGORITHMS) as AlgoId[];
export const CORE_ALGO_IDS: AlgoId[] = ['dqn', 'double_dqn', 'hqdqn', 'rainbow'];
/** Algorithms whose Q-values come through a real parameterized quantum circuit (the Quantum Inspector can show them). */
export const HYBRID_ALGO_IDS: AlgoId[] = ['hqdqn'];
export const isHybridAlgo = (id?: string) => HYBRID_ALGO_IDS.includes(id as AlgoId);

export interface EnvDef { id: string; name: string; actions: string[]; obs: string[]; blurb: string }
export const ENVIRONMENTS: EnvDef[] = [
  { id: 'CartPole-v1', name: 'CartPole-v1', actions: ['Push left', 'Push right'], obs: ['Cart position', 'Cart velocity', 'Pole angle', 'Pole angular velocity'], blurb: 'Balance a pole on a moving cart.' },
  { id: 'LunarLander-v3', name: 'LunarLander-v3', actions: ['No-op', 'Fire left engine', 'Fire main engine', 'Fire right engine'], obs: ['x', 'y', 'vx', 'vy', 'angle', 'angular vel.', 'left leg contact', 'right leg contact'], blurb: 'Land a spacecraft on the pad.' },
  { id: 'maze_v2', name: 'Maze V2', actions: ['Up', 'Down', 'Left', 'Right'], obs: ['Row (normalised)', 'Column (normalised)', 'Goal row offset', 'Goal column offset', 'Wall up', 'Wall down', 'Wall left', 'Wall right'], blurb: 'This project\'s own 8x8 maze (the original maze specification is not yet incorporated). Reward -0.01/step, -0.02 extra for bumping a wall, +1 at the goal; 200-step limit.' },
  { id: 'MountainCar-v0', name: 'MountainCar-v0', actions: ['Accelerate left', 'No acceleration', 'Accelerate right'], obs: ['Position', 'Velocity'], blurb: 'Drive an underpowered car up a hill.' },
];
export const envName = (id: string) => ENVIRONMENTS.find((e) => e.id === id)?.name ?? id;
export const algoName = (id: string) => ALGORITHMS[id as AlgoId]?.name ?? id;
export const algoColor = (id: string) => ALGORITHMS[id as AlgoId]?.color ?? '#64748b';
