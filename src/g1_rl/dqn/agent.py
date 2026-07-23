"""
agent.py

DQN agent wiring together the online/target QNetwork and the ReplayBuffer.

Implements:
    - epsilon-greedy action selection
    - optimize_model(): Bellman-target computation + Huber loss + grad step
    - target-network synchronization on a fixed interval (in optimizer steps)
    - checkpoint save / load

Truncation handling (Section 5.2, item 10):
    We store only `terminated` (true terminal, e.g. verified goal-hold
    success condition) in the replay buffer, and bootstrap through
    `next_state` whenever terminated is False. When the environment
    reports `truncated=True` (hit the 150-step cap) but `terminated=False`,
    we still pass `terminated=False` into the buffer, i.e. we DO bootstrap
    from the value of next_state at the truncation boundary. This is the
    standard, correct treatment: truncation is an artifact of the time
    limit, not evidence that no more reward is obtainable from that state,
    so cutting the bootstrap there would bias the value function downward
    near episode boundaries. This choice and its rationale should be
    restated in the technical report (Section 11, item 6 / Section 5.2
    item 10 explicitly requires this explanation).
"""

import copy
import os
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .q_network import QNetwork
from .replay_buffer import ReplayBuffer


@dataclass
class DQNConfig:
    obs_dim: int = 4
    n_actions: int = 3
    hidden_size: int = 64

    gamma: float = 0.95
    lr: float = 1e-3
    batch_size: int = 64
    buffer_capacity: int = 50_000
    warmup_transitions: int = 500

    epsilon_start: float = 1.00
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.995  # per-episode multiplicative decay

    target_update_interval: int = 250  # in optimizer steps
    grad_clip_norm: float = 10.0

    seed: int = 0
    device: str = "cpu"  # CPU-required per assignment; CUDA optional/opt-in


class DQNAgent:
    def __init__(self, config: DQNConfig):
        self.cfg = config
        self.device = torch.device(config.device)

        self.online_net = QNetwork(config.obs_dim, config.n_actions, config.hidden_size).to(
            self.device
        )
        self.target_net = QNetwork(config.obs_dim, config.n_actions, config.hidden_size).to(
            self.device
        )
        # Initialize target network from online network (Section 5.2, item 2)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()

        self.optimizer = optim.Adam(self.online_net.parameters(), lr=config.lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        self.replay_buffer = ReplayBuffer(config.buffer_capacity, seed=config.seed)

        self.epsilon = config.epsilon_start
        self._opt_steps = 0  # counts optimizer.step() calls, for target sync

    # ------------------------------------------------------------------ #
    # Action selection
    # ------------------------------------------------------------------ #
    def select_action(self, state: np.ndarray, epsilon: float, rng: np.random.Generator) -> int:
        """Epsilon-greedy action selection.

        Args:
            state: current observation, shape (obs_dim,)
            epsilon: exploration probability (pass 0.0 for greedy evaluation)
            rng: a numpy random Generator (pass a seeded one for reproducibility)
        """
        if rng.random() < epsilon:
            return int(rng.integers(0, self.cfg.n_actions))

        with torch.no_grad():
            state_t = torch.as_tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
            q_values = self.online_net(state_t)
            return int(torch.argmax(q_values, dim=1).item())

    def decay_epsilon(self) -> None:
        """Call once per completed episode."""
        self.epsilon = max(self.cfg.epsilon_min, self.epsilon * self.cfg.epsilon_decay)

    # ------------------------------------------------------------------ #
    # Learning
    # ------------------------------------------------------------------ #
    def can_optimize(self) -> bool:
        return len(self.replay_buffer) >= max(self.cfg.warmup_transitions, self.cfg.batch_size)

    def optimize_model(self) -> float | None:
        """One gradient step over a sampled mini-batch.
        Returns the scalar loss value, or None if not enough data yet.
        """
        if not self.can_optimize():
            return None

        states, actions, rewards, next_states, terminated = self.replay_buffer.sample(
            self.cfg.batch_size, self.device
        )

        # Current Q-values for the actions actually taken.
        q_values = self.online_net(states)
        current_q = q_values.gather(1, actions)  # shape (batch, 1)

        # Bellman target using the target network. Detached: no gradient
        # flows back through the target computation.
        with torch.no_grad():
            next_q_values = self.target_net(next_states)
            max_next_q = next_q_values.max(dim=1, keepdim=True).values
            # (1 - terminated) masks out bootstrapping for true terminal
            # states; truncated-but-not-terminated transitions still
            # bootstrap normally (see module docstring).
            target_q = rewards + self.cfg.gamma * max_next_q * (1.0 - terminated)

        loss = self.loss_fn(current_q, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        if self.cfg.grad_clip_norm is not None:
            nn.utils.clip_grad_norm_(self.online_net.parameters(), self.cfg.grad_clip_norm)
        self.optimizer.step()

        self._opt_steps += 1
        if self._opt_steps % self.cfg.target_update_interval == 0:
            self.target_net.load_state_dict(self.online_net.state_dict())

        return float(loss.item())

    # ------------------------------------------------------------------ #
    # Checkpointing
    # ------------------------------------------------------------------ #
    def save_checkpoint(self, path: str) -> None:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(
            {
                "online_state_dict": self.online_net.state_dict(),
                "target_state_dict": self.target_net.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epsilon": self.epsilon,
                "opt_steps": self._opt_steps,
                "config": self.cfg.__dict__,
            },
            path,
        )

    def load_checkpoint(self, path: str, map_location: str | None = None) -> None:
        checkpoint = torch.load(path, map_location=map_location or self.device)
        self.online_net.load_state_dict(checkpoint["online_state_dict"])
        self.target_net.load_state_dict(checkpoint["target_state_dict"])
        if "optimizer_state_dict" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.epsilon = checkpoint.get("epsilon", self.cfg.epsilon_min)
        self._opt_steps = checkpoint.get("opt_steps", 0)
