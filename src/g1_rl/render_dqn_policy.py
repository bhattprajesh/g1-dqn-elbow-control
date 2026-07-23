"""
render_dqn_policy.py

Loads a saved DQN checkpoint (does NOT retrain) and runs it greedily
(epsilon=0.0) in the MuJoCo viewer across at least two benchmark goals,
printing per-step console metrics and per-episode success/failure, for
the required 2-3 minute demonstration video (Section 10.2).

Usage:
    python render_dqn_policy.py --checkpoint models/dqn_config_a_final.pt --goals -0.8 0.8
"""

import argparse
import os as _os
import time

import numpy as np

from g1_rl.g1_elbow_env import G1ElbowTargetEnv  # must be the real MuJoCo env for the video
from g1_rl.dqn import DQNAgent, DQNConfig

PRIMER_WORKSHOP_ROOT = _os.path.expanduser(
    "~/Unitree_MuJoCo_G1_Primer_Workshop-main"
)
DEFAULT_SCENE_PATH = _os.path.join(
    PRIMER_WORKSHOP_ROOT, "assets", "g1_fixed_base", "scene_29dof_fixed_base.xml"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--goals", type=float, nargs="+", default=[-0.8, 0.8],
                         help="At least two target angles must be shown, per Section 10.2.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if len(args.goals) < 2:
        raise ValueError("Show at least two different target angles for the video (Section 10.2).")

    cfg = DQNConfig()
    agent = DQNAgent(cfg)
    agent.load_checkpoint(args.checkpoint)
    agent.online_net.eval()

    env = G1ElbowTargetEnv(
        scene_path=DEFAULT_SCENE_PATH,
        maximum_episode_steps=150,
        render_mode="human",  # required so the MuJoCo viewer window actually opens
    )
    env_max_steps = env.maximum_episode_steps

    try:
        rng = np.random.default_rng(args.seed)

        for goal in args.goals:
            state, _ = env.reset(seed=args.seed, options={"goal_angle": goal})
            print(f"\n=== Episode | target angle = {goal:+.2f} rad ===")
            success = False
            for step in range(1, env_max_steps + 1):
                action = agent.select_action(state, epsilon=0.0, rng=rng)
                state, reward, terminated, truncated, info = env.step(action)
                error = abs(state[3])
                print(f"  step={step:03d} action={action} angle={state[0]:+.3f} "
                      f"goal={goal:+.2f} error={error:.3f} reward={reward:+.3f}")
                time.sleep(0.02)
                if terminated:
                    success = True
                    break
                if truncated:
                    break
            print(f"=== Result: {'SUCCESS' if success else 'FAILURE'} "
                  f"(final error={error:.3f}, steps={step}) ===")
    finally:
        time.sleep(0.5)
        env.close()

if __name__ == "__main__":
    main()
