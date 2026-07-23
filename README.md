# Unitree G1 DQN Assignment — README

## Prerequisites
- Completed Unitree MuJoCo G1 Primer Workshop, including:
  - `external/unitree_mujoco` cloned (unedited)
  - Fixed-base scene file generated
  - `G1ElbowTargetEnv` importable as `g1_rl.g1_elbow_env.G1ElbowTargetEnv`
  - `choose_rule_based_action` importable from the same module
- Python environment with: `torch`, `gymnasium`, `mujoco`, `numpy`, `pandas`, `matplotlib`

Install (adjust to your existing venv):
```bash
pip install torch gymnasium mujoco numpy pandas matplotlib
```

Set PYTHONPATH so `g1_rl` resolves (run from the `src/` directory, or):
```bash
export PYTHONPATH="$PWD/src:$PYTHONPATH"
```

## 0. Environment + rule-based baseline check (run first)
```bash
python src/g1_rl/test_g1_elbow_env.py --render   # from your primer workshop
python src/g1_rl/demo_g1_elbow_env.py             # from your primer workshop
```

## 1. Smoke test (confirms replay/sampling/action-selection/one optimizer step)
```bash
python src/g1_rl/train_dqn.py --config a --episodes 5 --seed 0 --time_limit_hours 0.05
```

## 2. Train both configurations headlessly
```bash
python src/g1_rl/train_dqn.py --config a --episodes 2000 --seed 0 --time_limit_hours 2.0
python src/g1_rl/train_dqn.py --config b --episodes 2000 --seed 0 --time_limit_hours 2.0
```
Outputs: `results/config_a/train_metrics.csv`, `results/config_b/train_metrics.csv`,
`models/dqn_config_a_final.pt`, `models/dqn_config_b_final.pt` (plus `_best.pt` checkpoints).

## 3. Evaluate both configs greedily (20 benchmark episodes) + rule-based baseline
```bash
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_a_final.pt --tag config_a --compare_rule_based
python src/g1_rl/evaluate_dqn.py --checkpoint models/dqn_config_b_final.pt --tag config_b
```

## 4. Generate all required plots
```bash
python src/g1_rl/make_plots.py --out_root .
```
Outputs to `results/plots/`.

## 5. Select the stronger configuration
Compare `results/config_a/eval_dqn.csv` vs `results/config_b/eval_dqn.csv` using success
rate, stability, training time, and cross-goal consistency (not peak reward alone).
Copy the winning checkpoint to `models/selected_dqn.pt`:
```bash
cp models/dqn_config_a_final.pt models/selected_dqn.pt   # example if A wins
```

## 6. Record the demonstration video
```bash
python src/g1_rl/render_dqn_policy.py --checkpoint models/selected_dqn.pt --goals -0.8 0.8
```
Screen-record this run in the MuJoCo viewer (2-3 minutes), showing at least two
goals, the viewer, console metrics, and success/failure per episode.

## Reproducibility
All seeds (Python `random`, NumPy, PyTorch, environment `reset(seed=...)`) are set
explicitly in `train_dqn.py`'s `set_global_seed()` and per-episode seeding — record
the exact seed values used in the final run in the technical report.
