"""
replay_buffer.py

Fixed-capacity experience replay buffer for DQN.

Stores (state, action, reward, next_state, terminated) transitions and
supports uniform random mini-batch sampling. `terminated` is stored
separately from any notion of `truncated` so that the agent can correctly
avoid bootstrapping across *true* terminal states while still bootstrapping
across time-limit truncations (see agent.py for how this distinction is used).
"""

import random
from collections import deque
from typing import Tuple

import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000, seed: int = 0):
        self.buffer = deque(maxlen=capacity)
        self.rng = random.Random(seed)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        terminated: bool,
    ) -> None:
        """Store one transition. `terminated` = True only for a genuine
        terminal state (goal-hold success / true episode end), NOT for
        hitting the step-limit truncation."""
        self.buffer.append(
            (
                np.asarray(state, dtype=np.float32),
                int(action),
                float(reward),
                np.asarray(next_state, dtype=np.float32),
                bool(terminated),
            )
        )

    def __len__(self) -> int:
        return len(self.buffer)

    def sample(
        self, batch_size: int, device: torch.device
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample a random mini-batch and return it as ready-to-use tensors."""
        batch = self.rng.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, terminated = zip(*batch)

        states_t = torch.as_tensor(np.stack(states), dtype=torch.float32, device=device)
        actions_t = torch.as_tensor(actions, dtype=torch.int64, device=device).unsqueeze(1)
        rewards_t = torch.as_tensor(rewards, dtype=torch.float32, device=device).unsqueeze(1)
        next_states_t = torch.as_tensor(
            np.stack(next_states), dtype=torch.float32, device=device
        )
        terminated_t = torch.as_tensor(
            terminated, dtype=torch.float32, device=device
        ).unsqueeze(1)

        return states_t, actions_t, rewards_t, next_states_t, terminated_t
