
"""
Minimal DQN components used for discrete setpoint-control experiments.

This file provides a reproducible implementation skeleton:
- Q-network with two hidden layers of 64 neurons,
- replay buffer,
- epsilon-greedy action selection with valid-action masking.

Full experiment notebooks can call these components.
"""

from collections import deque
import random
import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    DQN network: input state -> Q-values for all candidate actions.
    """

    def __init__(self, state_dim=8, n_actions=7, hidden_dim=64):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, n_actions),
        )

    def forward(self, x):
        return self.net(x)


class ReplayBuffer:
    """
    Standard replay buffer for DQN.
    """

    def __init__(self, capacity=20000):
        self.buffer = deque(maxlen=capacity)

    def push(self, transition):
        self.buffer.append(transition)

    def sample(self, batch_size=64):
        batch = random.sample(self.buffer, batch_size)
        return list(zip(*batch))

    def __len__(self):
        return len(self.buffer)


def epsilon_greedy_action(q_values, valid_action_indices, epsilon):
    """
    Select action index using epsilon-greedy exploration and valid-action masking.
    """
    if random.random() < epsilon:
        return random.choice(valid_action_indices)

    q = q_values.detach().cpu().numpy().copy()

    mask = np.ones_like(q, dtype=bool)
    mask[valid_action_indices] = False
    q[mask] = -1e9

    return int(np.argmax(q))


def action_to_index(setpoint):
    """
    Candidate actions are [24, 25, 26, 27, 28, 29, 30].
    """
    return int(setpoint - 24)


def index_to_action(index):
    return int(index + 24)


def valid_indices(occupied):
    if occupied:
        return [action_to_index(a) for a in [24, 25, 26, 27]]
    return [action_to_index(a) for a in [26, 27, 28, 29, 30]]
