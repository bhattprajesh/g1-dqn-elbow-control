"""
evaluate_dqn.py

Greedy (epsilon=0.0) evaluation of a trained DQN checkpoint over the four
required benchmark goals (5 episodes each = 20 total), plus an optional
side-by-side run of the rule-based baseline on the same goals/seeds for
the Section 7 comparison table.

Usage:
    python evaluate_dqn.py --checkpoint models/dqn_config_a_final.pt --tag config_a
    python evaluate_dqn.py --checkpoint models/dqn_config_a_final.pt --tag config_a --compare_rule_based
"""

import argparse
import csv
import os
import os as _os
import sys as _sys
import importlib.util as _importlib_util

import numpy as np
import torch

PRIMER_WORKSHOP_ROOT = _os.path.expanduser("~/Unitree_MuJoCo_G1_Primer_Workshop-main")
DEFAULT_SCENE_PATH = _os.path.join(PRIMER_WORKSHOP_ROOT, "assets", "g1_fixed_base", "scene_29dof_fixed_base.xml")

# --- Load OUR real environment class first. ---
try:
    from g1_rl.g1_elbow_env import G1ElbowTargetEnv
    HAVE_REAL_ENV = True
except ImportError:
    from train_dqn import G1ElbowTargetEnv  # synthetic fallback, see train_dqn.py
    HAVE_REAL_ENV = False

# --- Load the REAL rule-based policy from the primer workshop's
# test_g1_elbow_env.py, without letting its own internal "g1_rl" import
# collide with / clobber OUR "g1_rl" package (which has the "dqn"
# submodule). We temporarily remove our g1_rl modules from sys.modules
# and sys.path, let the primer script's own g1_rl resolve fresh from its
# own src/, then restore everything exactly as it was. ---
_TEST_ENV_PATH = _os.path.join(PRIMER_WORKSHOP_ROOT, "src", "test_g1_elbow_env.py")
_PRIMER_SRC = _os.path.join(PRIMER_WORKSHOP_ROOT, "src")

_saved_modules = {
    name: mod for name, mod in _sys.modules.items()
    if name == "g1_rl" or name.startswith("g1_rl.")
}
for _name in list(_saved_modules.keys()):
    del _sys.modules[_name]

try:
    _sys.path.insert(0, _PRIMER_SRC)
    _spec = _importlib_util.spec_from_file_location("_primer_test_g1_elbow_env", _TEST_ENV_PATH)
    _primer_test_module = _importlib_util.module_from_spec(_spec)
    _spec.loader.exec_module(_primer_test_module)
    _real_rule_based_action = _primer_test_module.choose_rule_based_action
    HAVE_RULE_BASED = True
except Exception as _e:
    HAVE_RULE_BASED = False
    print(f"WARNING: could not load real choose_rule_based_action ({_e}); using placeholder.")

    def _real_rule_based_action(observation, controller_target, action_increment):
        goal_minus_angle = observation[3]
        if goal_minus_angle > 0.02:
            return 2
        elif goal_minus_angle < -0.02:
            return 0
        return 1
finally:
    if _PRIMER_SRC in _sys.path:
        _sys.path.remove(_PRIMER_SRC)
    for _name in list(_sys.modules.keys()):
        if _name == "g1_rl" or _name.startswith("g1_rl."):
            del _sys.modules[_name]
    _sys.modules.update(_saved_modules)

from g1_rl.dqn import DQNAgent, DQNConfig

BENCHMARK_GOALS = [-0.8, -0.4, 0.4, 0.8]
EPISODES_PER_GOAL = 5


def run_episode(env, action_fn, goal, seed, env_max_steps):
    state, _ = env.reset(seed=seed, options={"goal_angle": goal})
    total_reward = 0.0
    steps = 0
    success = False
    final_error = None
    for steps in range(1, env_max_steps + 1):
        action = action_fn(state)
        state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        final_error = abs(state[3])
        if terminated:
            success = True
            break
        if truncated:
            break
    return dict(reward=total_reward, success=success, length=steps, final_abs_error=final_error)


def evaluate_policy(env, action_fn, policy_name, out_path, env_max_steps, base_seed=1000):
    rows = []
    for goal in BENCHMARK_GOALS:
        for i in range(EPISODES_PER_GOAL):
            seed = base_seed + int(goal * 100) + i
            result = run_episode(env, action_fn, goal, seed, env_max_steps)
            rows.append(dict(goal=goal, episode=i, **result))

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["goal", "episode", "reward", "success", "length", "final_abs_error"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n=== {policy_name} evaluation summary ===")
    overall_success = 0
    for goal in BENCHMARK_GOALS:
        goal_rows = [r for r in rows if r["goal"] == goal]
        successes = sum(r["success"] for r in goal_rows)
        mean_reward = np.mean([r["reward"] for r in goal_rows])
        overall_success += successes
        print(f"  goal={goal:+.1f}  successes={successes}/{EPISODES_PER_GOAL}  "
              f"success_rate={successes/EPISODES_PER_GOAL:.0%}  mean_reward={mean_reward:.3f}")
    print(f"  OVERALL: {overall_success}/20 = {overall_success/20:.0%} success rate")
    print(f"  Saved detailed results to {out_path}")
    return rows, overall_success / 20.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tag", type=str, required=True, help="e.g. config_a")
    parser.add_argument("--out_root", type=str, default=".")
    parser.add_argument("--compare_rule_based", action="store_true")
    args = parser.parse_args()

    cfg = DQNConfig()
    agent = DQNAgent(cfg)
    agent.load_checkpoint(args.checkpoint)
    agent.online_net.eval()

    if HAVE_REAL_ENV:
        env = G1ElbowTargetEnv(scene_path=DEFAULT_SCENE_PATH, maximum_episode_steps=150)
        env_max_steps = env.maximum_episode_steps
    else:
        env = G1ElbowTargetEnv(max_steps=150)
        env_max_steps = env.max_steps

    def dqn_action_fn(state):
        return agent.select_action(state, epsilon=0.0, rng=np.random.default_rng(0))

    dqn_out = os.path.join(args.out_root, "results", args.tag, "eval_dqn.csv")
    evaluate_policy(env, dqn_action_fn, f"DQN [{args.tag}]", dqn_out, env_max_steps)

    if args.compare_rule_based:
        if not HAVE_RULE_BASED:
            print("WARNING: using placeholder rule-based policy — import your real "
                  "choose_rule_based_action from the primer workshop for valid results.")

        def rule_based_action_fn(state):
            return _real_rule_based_action(state, env.controller_target, env.action_increment)

        rb_out = os.path.join(args.out_root, "results", args.tag, "eval_rule_based.csv")
        evaluate_policy(env, rule_based_action_fn, "Rule-based baseline", rb_out, env_max_steps)


if __name__ == "__main__":
    main()