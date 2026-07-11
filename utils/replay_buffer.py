"""
Replay Buffer
=============
Experience replay storage used by QMIX and MADDPG.
Stores transitions and samples random minibatches for training.
"""

import numpy as np


class ReplayBuffer:
    """
    Circular replay buffer for multi-agent transitions.

    Stores:
        obs       : per-agent observations  (n_agents, obs_size)
        actions   : per-agent actions       (n_agents, ...)
        rewards   : per-agent rewards       (n_agents,)
        next_obs  : next per-agent obs      (n_agents, obs_size)
        state     : global state            (state_size,)
        next_state: next global state       (state_size,)
        done      : episode done flag       (1,)
    """

    def __init__(self, capacity, n_agents, obs_size, action_size, state_size):
        self.capacity = capacity
        self.n_agents = n_agents
        self.ptr = 0
        self.size = 0

        self.obs        = np.zeros((capacity, n_agents, obs_size),  dtype=np.float32)
        self.actions    = np.zeros((capacity, n_agents, action_size), dtype=np.float32)
        self.rewards    = np.zeros((capacity, n_agents),             dtype=np.float32)
        self.next_obs   = np.zeros((capacity, n_agents, obs_size),  dtype=np.float32)
        self.state      = np.zeros((capacity, state_size),          dtype=np.float32)
        self.next_state = np.zeros((capacity, state_size),          dtype=np.float32)
        self.done       = np.zeros((capacity, 1),                   dtype=np.float32)

    def push(self, obs, actions, rewards, next_obs, state, next_state, done):
        """Store a single transition."""
        self.obs[self.ptr]        = obs           # (n_agents, obs_size)
        self.actions[self.ptr]    = actions       # (n_agents, action_size)
        self.rewards[self.ptr]    = rewards       # (n_agents,)
        self.next_obs[self.ptr]   = next_obs      # (n_agents, obs_size)
        self.state[self.ptr]      = state         # (state_size,)
        self.next_state[self.ptr] = next_state    # (state_size,)
        self.done[self.ptr]       = float(done)

        self.ptr  = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        """Sample a random minibatch. Returns dict of arrays."""
        idx = np.random.randint(0, self.size, size=batch_size)
        return dict(
            obs        = self.obs[idx],         # (B, n_agents, obs_size)
            actions    = self.actions[idx],     # (B, n_agents, action_size)
            rewards    = self.rewards[idx],     # (B, n_agents)
            next_obs   = self.next_obs[idx],    # (B, n_agents, obs_size)
            state      = self.state[idx],       # (B, state_size)
            next_state = self.next_state[idx],  # (B, state_size)
            done       = self.done[idx],        # (B, 1)
        )

    def __len__(self):
        return self.size


class EpisodeBuffer:
    """
    On-policy episode buffer for MAPPO (PPO-style).
    Stores full rollout trajectories, then clears after each update.
    """

    def __init__(self):
        self.clear()

    def clear(self):
        self.obs        = []   # list of (n_agents, obs_size)
        self.actions    = []   # list of (n_agents, action_size)
        self.log_probs  = []   # list of (n_agents,)
        self.rewards    = []   # list of (n_agents,)
        self.values     = []   # list of (n_agents,)  — critic estimates
        self.states     = []   # list of (state_size,)
        self.dones      = []   # list of bool

    def push(self, obs, actions, log_probs, rewards, values, state, done):
        self.obs.append(np.array(obs,       dtype=np.float32))
        self.actions.append(np.array(actions,   dtype=np.float32))
        self.log_probs.append(np.array(log_probs, dtype=np.float32))
        self.rewards.append(np.array(rewards,   dtype=np.float32))
        self.values.append(np.array(values,    dtype=np.float32))
        self.states.append(np.array(state,     dtype=np.float32))
        self.dones.append(float(done))

    def get(self):
        """Return all stored data as numpy arrays."""
        return dict(
            obs       = np.stack(self.obs),        # (T, n_agents, obs_size)
            actions   = np.stack(self.actions),    # (T, n_agents, action_size)
            log_probs = np.stack(self.log_probs),  # (T, n_agents)
            rewards   = np.stack(self.rewards),    # (T, n_agents)
            values    = np.stack(self.values),     # (T, n_agents)
            states    = np.stack(self.states),     # (T, state_size)
            dones     = np.array(self.dones),      # (T,)
        )

    def __len__(self):
        return len(self.rewards)
