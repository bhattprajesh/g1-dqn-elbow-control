"""
q_network.py

Defines the online / target Q-network used by the DQN agent controlling
the Unitree G1 left elbow.

Architecture (per assignment spec, Section 5.1):
    Input:            4 values  (elbow angle, elbow velocity, goal angle, goal - angle)
    Hidden layer 1:   64 units, ReLU
    Hidden layer 2:   64 units, ReLU
    Output:            3 Q-values (one per discrete action: decrease / hold / increase)

No activation (e.g. softmax) is applied to the output layer, since DQN
outputs unconstrained action-value estimates, not a probability distribution.
"""

import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """Simple feed-forward Q-network: 4 -> 64 -> 64 -> 3."""

    def __init__(self, obs_dim: int = 4, n_actions: int = 3, hidden_size: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, n_actions),
        )

        # Reasonable default init; not strictly required but keeps early
        # Q-values well-scaled instead of exploding at the start of training.
        for m in self.net:
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: tensor of shape (batch, obs_dim)
        Returns:
            tensor of shape (batch, n_actions) of raw Q-values.
        """
        return self.net(x)
