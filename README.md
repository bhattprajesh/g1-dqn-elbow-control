Unitree G1 DQN Assignment — CSCN8020 Assignment 3

Student: Prajesh Bhatt Student ID: 9046277 Course: CSCN8020 — Reinforcement Learning, Conestoga College Instructor: Prof. Enrique Espinosa

Project Summary

This project trains a student-written PyTorch Deep Q-Network (DQN) to control the left elbow joint of a Unitree G1 humanoid robot in MuJoCo, replacing the hand-written rule-based policy supplied by the Unitree MuJoCo G1 Primer Workshop. The DQN observes a 4-value state ([angle, velocity, goal, goal-angle]) and selects from 3 discrete actions (decrease/hold/increase the controller target) to move the elbow to goal angles sampled from [-0.8, +0.8] rad. Two exploration-decay configurations (epsilon decay 0.995 and 0.985) were trained for 2000 episodes each, evaluated greedily over 20 benchmark episodes (4 goals x 5 episodes), and compared against the supplied rule-based baseline. Both configurations reached 100% evaluation success; Configuration B (faster decay) was selected based on faster convergence at equal final performance.

Environment Used for the Final Validated Run
OS: Windows 11 + WSL2, Ubuntu 24.04
Python: 3.12.3
Hardware: AMD Ryzen 7 7435HS (CPU-only; no CUDA used, per assignment Section 5.4)
Prerequisites
Completed Unitree MuJoCo G1 Primer Workshop, including:
external/unitree_mujoco cloned (unedited)
Fixed-base scene file generated (assets/g1_fixed_base/scene_29dof_fixed_base.xml)
G1ElbowTargetEnv importable as g1_rl.g1_elbow_env.G1ElbowTargetEnv
choose_rule_based_action importable (primer workshop's test_g1_elbow_env.py)
Python environment with: torch, gymnasium, mujoco, numpy, pandas, matplotlib, jupyter
Create and activate the Python environment
bash
python3 -m venv .venv
source .venv/bin/activate
Install dependencies
bash
pip install -r requirements.txt
Set PYTHONPATH so g1_rl resolves
bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
Running the Notebook
bash
source .venv/bin/activate
jupyter notebook DQN_Assignment_Notebook.ipynb

Run all cells top to bottom (Cell -> Run All). By default the notebook loads existing training results and checkpoints rather than retraining (RUN_TRAINING = False in the training cell); set it to True to reproduce training from scratch (~3-4 minutes per configuration on the hardware above).

0. Environment + Rule-Based Baseline Check (run first)
bash
python src/g1_rl/test_g1_elbow_env.py --render   # from your primer workshop
python src/g1_rl/demo_g1_elbow_env.py             # from your primer workshop
1. Smoke Test

Confirms replay insertion, batch sampling, action selection, and one optimization step, before committing to a full training run:

bash
python src/g1_rl/train_dqn.py --config a --episodes 5 --seed 0 --time_limit_hours 0.05
2. Train Both Configurations Headlessly
bash
python src/g1_rl/train_dqn.py --config a --episodes 2000 --seed 0 --time_limit_hours 2.0
python src/g1_rl/train_dqn.py --config b --episodes 2000 --seed 0 --time_limit_hours 2.0

Outputs: results/config_a/train_metrics.csv, results/config_b/train_metrics.csv, models/dqn_config_a_final.pt, models/dqn_config_b_final.pt (plus _best.pt checkpoints).

3. Evaluate Both Configs Greedily (20 Benchmark Episodes) + Rule-Based Baseline
bash
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_a_final.pt --tag config_a --compare_rule_based
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_b_final.pt --tag config_b
4. Generate All Required Plots
bash
python src/g1_rl/make_plots.py --out_root .

Outputs to results/plots/.

5. Select the Stronger Configuration

Compare results/config_a/eval_dqn.csv vs results/config_b/eval_dqn.csv using success rate, stability, training time, and cross-goal consistency (not peak reward alone). Copy the winning checkpoint to models/selected_dqn.pt:

bash
cp models/dqn_config_b_final.pt models/selected_dqn.pt   # Config B selected — see report Section 12
6. Load the Checkpoint and Render the Demonstration (No Retraining)
bash
python src/g1_rl/render_dqn_policy.py --checkpoint models/selected_dqn.pt --goals -0.8 -0.4 0.4 0.8

This loads models/selected_dqn.pt directly and runs with epsilon = 0.0 (fully greedy) — it does not retrain. Screen-record this run in the MuJoCo viewer, showing the viewer, console metrics, and success/failure per episode. See demo/dqn_demo.mp4 for the recorded 2-3 minute demonstration.

Reproducibility

All seeds (Python random, NumPy, PyTorch, and environment reset(seed=...)) are set explicitly in train_dqn.py's set_global_seed() and per-episode seeding. Seed 0 was used for the final submitted run (see the technical report, Section 7, for full reproducibility details, including the independent action-selection RNG stream).

Repository Structure and File Descriptions
DQN_Assignment_Notebook.ipynb   Completed notebook: end-to-end workflow
                                 (env check, training, evaluation, plots)
requirements.txt                Python dependencies
.gitignore                      Excludes venv, cache, and external/ (see below)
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
  dqn_config_a_best.pt, dqn_config_b_best.pt     Best-reward checkpoints during training
  selected_dqn.pt                                Selected configuration (Config B)

report/
  DQN_Assignment_Report.pdf       Full technical report (Sections 1-13 + AI disclosure)

demo/
  dqn_demo.mp4                    2-3 minute rendered demonstration of the
                                   selected DQN policy across 4 target angles

Not included in this repository (excluded via .gitignore, per Section 12's requirement that these files not be edited, and Section 16.5's clone-time requirement): external/unitree_mujoco/ (clone it yourself using the command below) and the local .venv/ virtual environment (recreate it using the Setup instructions above).

bash
git clone https://github.com/unitreerobotics/unitree_mujoco.git external/unitree_mujoco
git -C external/unitree_mujoco checkout ae6a8403e272733e9996ef59990880330496177f
Student-Written DQN Implementation — Short Description

All required DQN components (src/g1_rl/dqn/) were implemented by the student per the assignment's Section 4 scaffolding requirements:

QNetwork (q_network.py): the required 4-input, two-hidden-layer (64 units each, ReLU), 3-output architecture, with no output activation (unconstrained Q-values) and Kaiming-uniform weight initialization.
ReplayBuffer (replay_buffer.py): a fixed-capacity (50,000) deque-backed buffer storing (state, action, reward, next_state, terminated) transitions, with uniform random mini-batch sampling (batch size 64).
DQNAgent (agent.py): epsilon-greedy select_action() with per-episode multiplicative decay (initial epsilon 1.00, minimum 0.05); optimize_model() computing the Bellman target r + gamma * max_a' Q_target(s', a') * (1 - terminated) under torch.no_grad(), a Huber loss (SmoothL1Loss) against the online network's Q-value for the action taken, gradient clipping (max norm 10.0), and a hard target-network synchronization every 250 optimizer steps; checkpoint save/load support.
Truncation handling: terminated (a genuine goal-hold success) and truncated (150-step time-limit cutoff) are stored and treated differently — only terminated zeroes the bootstrap term, so truncated transitions still bootstrap through the target network rather than being treated as true terminal states. This treatment and its rationale are explained in the technical report, Section 5.

Full architectural, hyperparameter, and methodology details, plus all required plots, the exploration-decay comparison, the rule-based comparison, and the evidence-based configuration recommendation, are in report/DQN_Assignment_Report.pdf.
