"""
train_dqn.py

Headless training loop for the G1 left-elbow DQN agent.

Usage:
    python train_dqn.py --config a --episodes 2000 --seed 0
    python train_dqn.py --config b --episodes 2000 --seed 0

Produces:
    results/config_<a|b>/train_metrics.csv
    models/dqn_config_<a|b>_final.pt   (and _best.pt)

NOTE ON THE ENVIRONMENT IMPORT:
    This script expects `G1ElbowTargetEnv` from your completed primer
    workshop, exposing the standard Gymnasium API:
        obs, info = env.reset(seed=..., options={"goal": <float or None>})
        obs, reward, terminated, truncated, info = env.step(action)
    and a 4-value observation [angle, velocity, goal, goal - angle],
    3 discrete actions, and default episode length 150.

    If that module can't be found (e.g. you're smoke-testing this DQN
    code before wiring in the real MuJoCo environment), this script
    falls back to a lightweight synthetic stand-in with the same
    interface, purely so you can verify replay/optimization plumbing.
    Replace/remove the fallback once your real environment is available.
"""

import argparse
import csv
import os
import random
import time

import numpy as np
import torch

import os as _os

# Absolute path to the MuJoCo scene file, since the real G1ElbowTargetEnv
# resolves scene_path relative to the CURRENT WORKING DIRECTORY, not this
# script's location. Adjust this if your primer workshop repo lives
# somewhere else.
PRIMER_WORKSHOP_ROOT = _os.path.expanduser(
    "~/Unitree_MuJoCo_G1_Primer_Workshop-main"
)
DEFAULT_SCENE_PATH = _os.path.join(
    PRIMER_WORKSHOP_ROOT, "assets", "g1_fixed_base", "scene_29dof_fixed_base.xml"
)

try:
    from g1_rl.g1_elbow_env import G1ElbowTargetEnv  # your real environment
    HAVE_REAL_ENV = True
except ImportError:
    HAVE_REAL_ENV = False

    class G1ElbowTargetEnv:
        """Minimal synthetic stand-in matching the assignment's spec,
        used ONLY when the real MuJoCo environment isn't importable yet.
        Do not use this for your actual submitted results."""

        def __init__(self, max_steps: int = 150):
            self.max_steps = max_steps
            self.dt_step = 0.05
            self.angle = 0.0
            self.velocity = 0.0
            self.goal = 0.0
            self._t = 0
            self._rng = np.random.default_rng(0)

        def reset(self, seed=None, options=None):
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            self.angle = 0.0
            self.velocity = 0.0
            goal = None if options is None else options.get("goal")
            self.goal = goal if goal is not None else float(self._rng.uniform(-0.8, 0.8))
            self._t = 0
            return self._obs(), {}

        def _obs(self):
            return np.array(
                [self.angle, self.velocity, self.goal, self.goal - self.angle],
                dtype=np.float32,
            )

        def step(self, action: int):
            delta = {0: -0.02, 1: 0.0, 2: 0.02}[action]
            self.velocity = 0.9 * self.velocity + delta
            self.angle += self.velocity
            self._t += 1
            error = abs(self.goal - self.angle)
            reward = -error
            terminated = bool(error < 0.03)
            if terminated:
                reward += 1.0
            truncated = bool(self._t >= self.max_steps)
            return self._obs(), reward, terminated, truncated, {}


from g1_rl.dqn import DQNAgent, DQNConfig


CONFIGS = {
    "a": dict(epsilon_decay=0.995),  # baseline: longer exploration
    "b": dict(epsilon_decay=0.985),  # faster decay: earlier exploitation
}


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train(config_name: str, n_episodes: int, seed: int, time_limit_hours: float, out_root: str):
    if config_name not in CONFIGS:
        raise ValueError("config_name must be 'a' or 'b'")

    set_global_seed(seed)
    env_rng = np.random.default_rng(seed)          # goal sampling
    action_rng = np.random.default_rng(seed + 1)    # epsilon-greedy randomness

    cfg = DQNConfig(epsilon_decay=CONFIGS[config_name]["epsilon_decay"], seed=seed)
    agent = DQNAgent(cfg)
    if HAVE_REAL_ENV:
        env = G1ElbowTargetEnv(
            scene_path=DEFAULT_SCENE_PATH,
            maximum_episode_steps=150,
        )
        env_max_steps = env.maximum_episode_steps
    else:
        env = G1ElbowTargetEnv(max_steps=150)
        env_max_steps = env.max_steps

    results_dir = os.path.join(out_root, "results", f"config_{config_name}")
    models_dir = os.path.join(out_root, "models")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    metrics_path = os.path.join(results_dir, "train_metrics.csv")
    fieldnames = [
        "episode", "reward", "success", "length", "final_abs_error",
        "epsilon", "avg_loss", "wall_clock_s",
    ]

    best_reward = -float("inf")
    start_time = time.time()
    deadline = start_time + time_limit_hours * 3600.0

    with open(metrics_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for episode in range(1, n_episodes + 1):
            if time.time() > deadline:
                print(f"[config_{config_name}] Time limit reached at episode {episode}. Stopping.")
                break

            goal = float(env_rng.uniform(-0.8, 0.8))
            state, _ = env.reset(seed=seed + episode, options={"goal_angle": goal})

            episode_reward = 0.0
            episode_losses = []
            success = False
            steps = 0
            final_error = None

            for steps in range(1, env_max_steps + 1):
                action = agent.select_action(state, agent.epsilon, action_rng)
                next_state, reward, terminated, truncated, _ = env.step(action)

                # Store terminated (True) separately from truncated so the
                # optimizer bootstraps correctly at time-limit cutoffs.
                agent.replay_buffer.push(state, action, reward, next_state, terminated)

                loss = agent.optimize_model()
                if loss is not None:
                    episode_losses.append(loss)

                episode_reward += reward
                state = next_state
                final_error = abs(next_state[3])  # goal - angle

                if terminated:
                    success = True
                    break
                if truncated:
                    break

            agent.decay_epsilon()

            avg_loss = float(np.mean(episode_losses)) if episode_losses else float("nan")
            wall_clock = time.time() - start_time

            writer.writerow(
                {
                    "episode": episode,
                    "reward": episode_reward,
                    "success": int(success),
                    "length": steps,
                    "final_abs_error": final_error,
                    "epsilon": agent.epsilon,
                    "avg_loss": avg_loss,
                    "wall_clock_s": wall_clock,
                }
            )

            if episode_reward > best_reward:
                best_reward = episode_reward
                agent.save_checkpoint(os.path.join(models_dir, f"dqn_config_{config_name}_best.pt"))

            if episode % 50 == 0:
                print(
                    f"[config_{config_name}] ep {episode}/{n_episodes} "
                    f"reward={episode_reward:.3f} success={success} eps={agent.epsilon:.3f} "
                    f"avg_loss={avg_loss:.4f} t={wall_clock:.0f}s"
                )

    agent.save_checkpoint(os.path.join(models_dir, f"dqn_config_{config_name}_final.pt"))
    total_time = time.time() - start_time
    print(f"[config_{config_name}] Training complete in {total_time:.1f}s. "
          f"Metrics: {metrics_path}")
    if not HAVE_REAL_ENV:
        print("WARNING: trained against the SYNTHETIC fallback environment, "
              "not the real G1ElbowTargetEnv. Re-run once the real env is wired in.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", choices=["a", "b"], required=True)
    parser.add_argument("--episodes", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--time_limit_hours", type=float, default=2.4,
                         help="Per-config wall-clock cap; both configs together must stay under 5h total.")
    parser.add_argument("--out_root", type=str, default=".")
    args = parser.parse_args()

    train(args.config, args.episodes, args.seed, args.time_limit_hours, args.out_root)
