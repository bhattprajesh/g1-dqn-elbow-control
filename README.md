# Unitree G1 DQN Assignment — CSCN8020 Assignment 3

**Student:** Prajesh Bhatt · **Student ID:** 9046277
**Course:** CSCN8020 — Reinforcement Learning, Conestoga College
**Instructor:** Prof. Enrique Espinosa

---

## 1. Project Summary

This project trains a student-written PyTorch **Deep Q-Network (DQN)** to control the left elbow joint of a Unitree G1 humanoid robot in MuJoCo, replacing the hand-written rule-based policy supplied by the Unitree MuJoCo G1 Primer Workshop.

| | |
|---|---|
| **Algorithm** | Deep Q-Network (DQN), value-based, off-policy |
| **Observation (state)** | 4 values: `[elbow_angle, elbow_velocity, goal_angle, goal_angle − elbow_angle]` |
| **Action space** | 3 discrete actions: decrease / hold / increase the controller target |
| **Goal range** | Angles sampled from **[−0.8, +0.8] rad** |
| **Configurations trained** | Two ε-decay variants: **Config A** (0.995) and **Config B** (0.985), 2,000 episodes each |
| **Evaluation protocol** | Greedy (ε = 0), 20 benchmark episodes (4 goals × 5 episodes) |
| **Result** | Both configurations reached **100% evaluation success**; **Config B** selected for faster convergence at equal final performance |

---

## 2. Why DQN, and How It Works Here

DQN was the required algorithm for this assignment because the action space is small and discrete — at every step the agent only ever chooses between 3 options (decrease / hold / increase), which is exactly the setting DQN is built for: it learns a **Q-value for every possible action** in a given state, then simply picks whichever action has the highest predicted value.

Concretely, the agent:
1. Observes the 4-value state above.
2. Feeds it through a small neural network (the **Q-network**) that outputs one Q-value per action.
3. Picks the action with the highest Q-value (or a random action, with probability ε, to keep exploring during training).
4. Stores what happened `(state, action, reward, next_state, terminated)` in a **replay buffer**.
5. Periodically samples a random batch from that buffer and updates the Q-network so its predictions better match the *actual* reward received plus the estimated value of what comes next (the **Bellman equation**).
6. A second, slower-updating **target network** is used to compute that "value of what comes next," which keeps training stable.

| Component | Configuration |
|---|---|
| Network architecture | 4 → 64 (ReLU) → 64 (ReLU) → 3, no output activation |
| Weight initialization | Kaiming-uniform (ReLU-appropriate), zero-initialized biases |
| Replay buffer capacity | 50,000 transitions (fixed-size deque) |
| Batch size | 64, sampled uniformly at random |
| Warm-up | No training until ≥ 500 transitions collected |
| Target network sync | Hard update every 250 optimizer steps |
| Loss function | Huber loss (`SmoothL1Loss`) |
| Gradient clipping | Max norm 10.0 |
| Discount factor (γ) | 0.95 |
| Exploration | ε-greedy, ε: 1.00 → 0.05, decayed per episode |

**Truncation vs. termination:** the environment distinguishes a genuine success (`terminated=True`, goal held for 8 consecutive steps) from simply running out of time (`truncated=True` at the 150-step cap). Only `terminated` zeroes out the Bellman bootstrap term — a `truncated` transition still bootstraps through the target network, since running out of time isn't evidence the state has no future value.

---

## 3. Results

### 3.1 Configuration Comparison (Section 8 of the technical report)

| Metric | Config A (decay = 0.995) | Config B (decay = 0.985) |
|---|---|---|
| Total episodes | 2000 | 2000 |
| Wall-clock training time | 202.8 s | **181.1 s** |
| Final epsilon | 0.05 | 0.05 |
| Episode ε reached 0.05 | ≈ episode 600 | **≈ episode 200** |
| Mean reward, final 20 training episodes | 15.236 | **15.385** |
| Training success rate, final 50 episodes | 100.0% | 100.0% |
| Greedy evaluation success (20 episodes) | 20/20 = 100% | 20/20 = 100% |
| Mean evaluation reward (overall) | ≈13.25 | ≈13.27 |

**Config B was selected** — same final performance, faster convergence, and a slightly higher final training reward (see report Section 12 for the full evidence-based justification).

### 3.2 Final Evaluation Table — Selected Configuration (Config B)

| Goal | Episodes | Successes | Success rate | Mean reward |
|---|---|---|---|---|
| −0.8 rad | 5 | 5 | 100% | 10.779 |
| −0.4 rad | 5 | 5 | 100% | 15.657 |
| +0.4 rad | 5 | 5 | 100% | 15.647 |
| +0.8 rad | 5 | 5 | 100% | 11.010 |
| **Overall** | **20** | **20** | **100%** | **13.27** |

Clears the required 80% success threshold with full performance credit; the DQN generalizes cleanly across all four benchmark goals with no weak angle.

### 3.3 DQN vs. Rule-Based Baseline (Section 10 of the technical report)

| Metric | Rule-based | Selected DQN (Config B) |
|---|---|---|
| Successes / 20 | 20 | 20 |
| Success rate | 100% | 100% |
| Mean reward (−0.8 rad) | 10.522 | 10.779 |
| Mean reward (−0.4 rad) | 15.214 | 15.657 |
| Mean reward (+0.4 rad) | 15.211 | 15.647 |
| Mean reward (+0.8 rad) | 10.520 | 11.010 |
| Mean cumulative reward (overall) | 12.87 | **13.27** |
| Mean episode length | 24.00 steps | **19.50 steps** |
| Mean final absolute error | 0.0122 rad | **0.0103 rad** |

Both policies succeed every time, but the trained DQN is slightly **faster** (fewer steps to finish) and slightly **more precise** (smaller final error) than the hand-written rule — despite having learned entirely from trial and error rather than being programmed directly. Full discussion (sample efficiency, stability, generalization, oscillation) is in report Section 10.

---

## 4. Environment Used for the Final Validated Run

| | |
|---|---|
| OS | Windows 11 + WSL2, Ubuntu 24.04 |
| Python | 3.12.3 |
| Hardware | AMD Ryzen 7 7435HS (CPU-only — no CUDA, per assignment Section 5.4) |

---

## 5. Prerequisites

- Completed Unitree MuJoCo G1 Primer Workshop, including:
  - `external/unitree_mujoco` cloned (unedited)
  - Fixed-base scene file generated: `assets/g1_fixed_base/scene_29dof_fixed_base.xml`
  - `G1ElbowTargetEnv` importable as `g1_rl.g1_elbow_env.G1ElbowTargetEnv`
  - `choose_rule_based_action` importable (from the primer workshop's `test_g1_elbow_env.py`)
- Python environment with: `torch`, `gymnasium`, `mujoco`, `numpy`, `pandas`, `matplotlib`, `jupyter`

---

## 6. How to Run

### 6.1 Set up the environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

### 6.2 Run the notebook (recommended — full end-to-end workflow)
```bash
source .venv/bin/activate
jupyter notebook DQN_Assignment_Notebook.ipynb
```
Run all cells top to bottom (**Cell → Run All**). By default the notebook **loads existing results and checkpoints** rather than retraining (`RUN_TRAINING = False`). Set it to `True` to reproduce training from scratch (~3–4 minutes per configuration on the hardware above).

### 6.3 Or run each stage manually from the command line

**Step 0 — Environment + rule-based baseline check (run first):**
```bash
python src/g1_rl/test_g1_elbow_env.py --render
python src/g1_rl/demo_g1_elbow_env.py
```

**Step 1 — Smoke test** (confirms replay insertion, batch sampling, action selection, and one optimization step before committing to a full run):
```bash
python src/g1_rl/train_dqn.py --config a --episodes 5 --seed 0 --time_limit_hours 0.05
```

**Step 2 — Train both configurations headlessly:**
```bash
python src/g1_rl/train_dqn.py --config a --episodes 2000 --seed 0 --time_limit_hours 2.0
python src/g1_rl/train_dqn.py --config b --episodes 2000 --seed 0 --time_limit_hours 2.0
```
Outputs: `results/config_a/train_metrics.csv`, `results/config_b/train_metrics.csv`, `models/dqn_config_a_final.pt`, `models/dqn_config_b_final.pt` (plus `_best.pt` checkpoints).

**Step 3 — Evaluate both configs greedily (20 benchmark episodes) + rule-based baseline:**
```bash
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_a_final.pt --tag config_a --compare_rule_based
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_b_final.pt --tag config_b
```

**Step 4 — Generate all required plots:**
```bash
python src/g1_rl/make_plots.py --out_root .
```
Outputs to `results/plots/`.

**Step 5 — Select the stronger configuration:**
Compare `results/config_a/eval_dqn.csv` vs `results/config_b/eval_dqn.csv` using success rate, stability, training time, and cross-goal consistency (not peak reward alone):
```bash
cp models/dqn_config_b_final.pt models/selected_dqn.pt   # Config B selected — see report Section 12
```

**Step 6 — Load the checkpoint and render the demonstration (no retraining):**
```bash
python src/g1_rl/render_dqn_policy.py --checkpoint models/selected_dqn.pt --goals -0.8 -0.4 0.4 0.8
```
Loads `models/selected_dqn.pt` directly and runs with ε = 0.0 (fully greedy) — **does not retrain**. Screen-record this run in the MuJoCo viewer, showing the viewer, console metrics, and success/failure per episode. See `demo/dqn_demo.mp4` for the recorded 2–3 minute demonstration.

---

## 7. Reproducibility

All seeds (Python `random`, NumPy, PyTorch, and the environment's `reset(seed=...)`) are set explicitly in `train_dqn.py`'s `set_global_seed()` and per-episode seeding. **Seed 0** was used for the final submitted run. See technical report Section 7 for full reproducibility details, including the independent action-selection RNG stream.

---

## 8. Repository Structure

```
DQN_Assignment_Notebook.ipynb   Completed notebook: end-to-end workflow
                                 (env check, training, evaluation, plots)
requirements.txt                Python dependencies
.gitignore                      Excludes venv, cache, and external/
README.md                       This file

src/g1_rl/
  g1_elbow_env.py                Gymnasium environment: G1ElbowTargetEnv
  dqn/
    q_network.py                 QNetwork: 4 -> 64 (ReLU) -> 64 (ReLU) -> 3
    replay_buffer.py              ReplayBuffer: fixed-capacity deque, uniform sampling
    agent.py                      DQNAgent: epsilon-greedy action selection,
                                   optimize_model() (Huber loss, gradient clipping,
                                   target-network hard sync), checkpoint save/load
    __init__.py
  train_dqn.py                    Headless training loop for Config A / Config B
  evaluate_dqn.py                 Greedy 20-episode evaluation + rule-based comparison
  render_dqn_policy.py            Loads a saved checkpoint and renders it in the
                                   MuJoCo viewer (used for the demo video)
  make_plots.py                   Regenerates all required plots from CSV metrics

results/
  config_a/, config_b/            train_metrics.csv, eval_dqn.csv, eval_rule_based.csv
  plots/                          All required training, exploration, loss,
                                   success, and comparison plots

models/
  dqn_config_a_final.pt, dqn_config_b_final.pt   Final checkpoints, both configs
  dqn_config_a_best.pt, dqn_config_b_best.pt      Best-reward checkpoints during training
  selected_dqn.pt                                 Selected configuration (Config B)

report/
  DQN_Assignment_Report.pdf       Full technical report (Sections 1-13 + AI disclosure)
```

---

## 9. DQN Implementation — Component Summary

All required DQN components (`src/g1_rl/dqn/`) were implemented per the assignment's Section 4 scaffolding requirements:

| File | Responsibility |
|---|---|
| `q_network.py` | The required 4-input, two-hidden-layer (64 units each, ReLU), 3-output architecture; no output activation (unconstrained Q-values); Kaiming-uniform weight initialization. |
| `replay_buffer.py` | Fixed-capacity (50,000) deque-backed buffer storing `(state, action, reward, next_state, terminated)` transitions, with uniform random mini-batch sampling (batch size 64). |
| `agent.py` | Epsilon-greedy `select_action()` with per-episode multiplicative decay (ε: 1.00 → 0.05); `optimize_model()` computing the Bellman target `r + γ · max_a' Q_target(s', a') · (1 − terminated)` under `torch.no_grad()`, Huber loss against the online network's Q-value for the action taken, gradient clipping (max norm 10.0), and hard target-network synchronization every 250 optimizer steps; checkpoint save/load support. |

**Truncation handling:** `terminated` (genuine goal-hold success) and `truncated` (150-step time-limit cutoff) are stored and treated differently — only `terminated` zeroes the bootstrap term, so `truncated` transitions still bootstrap through the target network rather than being treated as true terminal states. Full rationale in report Section 5.

Full architectural, hyperparameter, and methodology details, plus all required plots, the exploration-decay comparison, the rule-based comparison, and the evidence-based configuration recommendation, are in **`report/DQN_Assignment_Report.pdf`**.
