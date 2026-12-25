# Examiner demo guide (about 8 minutes)

Start: `python scripts/demo.py` then open http://127.0.0.1:8000 (Windows: `scripts\launch_demo.ps1`). Everything runs on CPU, locally.
Before the session run `python scripts/demo.py --selftest` (10 checks; takes about a minute) so you know the backend works on this machine.

| Min | Step | What to show / say |
|---|---|---|
| 0-1 | Scope | Four algorithms (DQN, Double DQN, Rainbow, HQDQN) x four environments = 16 combinations. 11 further variants are design records only, not implemented. |
| 1-3 | Watch a pretrained model | Pick an environment and model; note the **PRETRAINED** badge. Play / pause / step / reset on the real environment; show the model's action and Q-values per step. State the measured evaluation shown in the model registry, including failures (the CartPole DQN demo checkpoint has 0% success). |
| 3-5 | Quantum Inspector (HQDQN) | Show the circuit: encoder -> RY angles -> strongly-entangling layers -> <Z> -> decoder. Run a forward pass, then the shot-based estimate and note it only approximates the exact simulator value. Say it is a classical simulation, no hardware, no speed-up claim. |
| 5-7 | Live training | Start a short run (e.g. 5,000 steps, seed >= 3000; seeds 0-4 are reserved). Pause, resume, then watch the saved model. Badge: LIVE TRAINING. Short runs will not show convergence; say so. |
| 7-8 | Honesty slide | No formal benchmark has been run; hyperparameters are untuned; Maze V2 is my own design; Rainbow has ~7x DQN's parameters (capacity confound). |

Likely questions: *Does HQDQN beat DQN?* Unknown; the benchmark has not been run. *Is it quantum advantage?* No: simulator only, 10-20x slower than DQN.
*Why does a checkpoint fail?* Final checkpoints are reported unselected; DQN on CartPole is unstable at default settings.
Untrained models are always labelled UNTRAINED; the UI's mock mode (if ever used) is synthetic and labelled as such.
