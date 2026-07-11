"""
MAPPO — Multi-Agent Proximal Policy Optimization (Section 5.3)
===============================================================
Yu et al. (2022). "The Surprising Effectiveness of PPO in
Cooperative Multi-Agent Games."

Key idea:
  - Each agent has a decentralised stochastic actor  π_i(a|o_i)
  - A single shared centralised critic V(s) estimates state value
  - PPO clipped surrogate objective prevents destructive large updates
  - On-policy: rollouts are collected, advantages computed via GAE,
    then K epochs of minibatch gradient updates, then buffer cleared
  - Handles both discrete and continuous actions (Formation Flying task)
"""

import numpy as np
from utils.nn import MLP
from utils.replay_buffer import EpisodeBuffer


class MAPPOAgent:
    """
    Single MAPPO agent.

    Actor  : local obs → action mean (continuous Gaussian policy)
    The log_std is a learnable parameter vector (not input-dependent).
    """

    def __init__(self, obs_size, action_size,
                 hidden=(128, 128), lr=3e-4, seed=0):
        self.action_size = action_size

        # Actor: obs → action mean in (-∞, +∞); we clip/scale outside
        self.actor = MLP(obs_size, hidden, action_size,
                         activation='tanh', output_act='tanh',
                         lr=lr, seed=seed)

        # Log std as a separate learnable vector
        self.log_std = np.zeros(action_size, dtype=np.float32) - 0.5
        self.log_std_lr = lr
        self.log_std_m  = np.zeros_like(self.log_std)
        self.log_std_v  = np.zeros_like(self.log_std)
        self.log_std_t  = 0

    def act(self, obs, explore=True):
        """
        Returns (action, log_prob).
        action   : (action_size,) clipped to [-1, 1]
        log_prob : scalar
        """
        obs  = np.atleast_2d(obs).astype(np.float32)
        mean = self.actor.predict(obs).squeeze(0)     # (action_size,)
        std  = np.exp(np.clip(self.log_std, -4, 2))

        if explore:
            noise  = np.random.normal(0, 1, size=mean.shape).astype(np.float32)
            action = mean + std * noise
        else:
            action = mean
            noise  = np.zeros_like(mean)

        action = np.clip(action, -1.0, 1.0)

        # Gaussian log-prob (pre-clip approximation)
        log_prob = float(-0.5 * np.sum(
            ((action - mean) / (std + 1e-8)) ** 2
            + 2 * np.log(std + 1e-8)
            + np.log(2 * np.pi)
        ))
        return action, log_prob

    def log_prob_of(self, obs_batch, action_batch):
        """
        obs_batch    : (B, obs_size)
        action_batch : (B, action_size)
        Returns log_probs: (B,)
        """
        mean = self.actor.predict(obs_batch)              # (B, action_size)
        std  = np.exp(np.clip(self.log_std, -4, 2))      # (action_size,)
        log_probs = -0.5 * np.sum(
            ((action_batch - mean) / (std + 1e-8)) ** 2
            + 2 * np.log(std + 1e-8)
            + np.log(2 * np.pi),
            axis=1
        )
        return log_probs                                   # (B,)

    def update_actor(self, obs_batch, action_batch, advantages, clip_eps):
        """
        PPO clipped surrogate update for the actor.
        obs_batch   : (B, obs_size)
        action_batch: (B, action_size)
        advantages  : (B,)  normalised
        """
        B = obs_batch.shape[0]
        mean_old = self.actor.predict(obs_batch).copy()    # (B, action_size)
        std  = np.exp(np.clip(self.log_std, -4, 2))

        # Old log-probs (detached)
        log_prob_old = -0.5 * np.sum(
            ((action_batch - mean_old) / (std + 1e-8)) ** 2
            + 2 * np.log(std + 1e-8)
            + np.log(2 * np.pi), axis=1
        )

        # New log-probs (with gradient)
        mean_new = self.actor.forward(obs_batch)           # (B, action_size)
        log_prob_new = -0.5 * np.sum(
            ((action_batch - mean_new) / (std + 1e-8)) ** 2
            + 2 * np.log(std + 1e-8)
            + np.log(2 * np.pi), axis=1
        )

        ratio = np.exp(np.clip(log_prob_new - log_prob_old, -10, 10))  # (B,)

        # Clipped surrogate objective
        clip_ratio = np.clip(ratio, 1 - clip_eps, 1 + clip_eps)
        surrogate  = np.minimum(ratio * advantages, clip_ratio * advantages)
        loss       = -surrogate.mean()

        # Gradient of loss w.r.t. mean_new
        # ∂(-surrogate)/∂log_prob_new = -min(r*A, clip(r)*A) * ∂log_prob_new/∂mean
        d_surrogate_d_ratio = np.where(
            ratio * advantages <= clip_ratio * advantages,
            advantages, np.zeros_like(advantages)
        )
        d_ratio_d_logprob = ratio
        d_surrogate = d_surrogate_d_ratio * d_ratio_d_logprob  # (B,)

        # ∂log_prob/∂mean = (a - mean) / std²
        d_logprob_d_mean = (action_batch - mean_new) / (std**2 + 1e-8)  # (B, act_size)

        grad_mean = -d_surrogate[:, np.newaxis] * d_logprob_d_mean / B  # (B, act_size)

        grads = self.actor.backward(grad_mean)
        self.actor.update(grads)

        # Update log_std with Adam
        d_logprob_d_logstd = (
            ((action_batch - mean_new)**2 / (std**2 + 1e-8) - 1)
        )  # (B, act_size)
        grad_logstd = -(d_surrogate[:, np.newaxis] * d_logprob_d_logstd).mean(axis=0)

        self.log_std_t += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        self.log_std_m = beta1 * self.log_std_m + (1 - beta1) * grad_logstd
        self.log_std_v = beta2 * self.log_std_v + (1 - beta2) * grad_logstd**2
        m_hat = self.log_std_m / (1 - beta1**self.log_std_t)
        v_hat = self.log_std_v / (1 - beta2**self.log_std_t)
        self.log_std -= self.log_std_lr * m_hat / (np.sqrt(v_hat) + eps)
        self.log_std  = np.clip(self.log_std, -4, 2)

        return float(loss)


class MAPPO:
    """
    MAPPO trainer for N cooperative agents.

    Designed for the UAV Formation Flying task (continuous actions).

    Parameters
    ----------
    n_agents    : number of UAVs
    obs_size    : per-agent observation size
    action_size : per-agent action dimensionality
    state_size  : global state size (for centralised critic)
    gamma       : discount factor
    gae_lambda  : GAE λ for advantage estimation
    clip_eps    : PPO clip parameter ε
    ppo_epochs  : number of gradient epochs per rollout
    batch_size  : minibatch size per PPO epoch
    lr_actor    : actor learning rate
    lr_critic   : critic learning rate
    rollout_len : steps per rollout before update
    """

    def __init__(self, n_agents, obs_size, action_size, state_size,
                 gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
                 ppo_epochs=4, batch_size=64,
                 lr_actor=3e-4, lr_critic=5e-4,
                 rollout_len=128, seed=42):

        self.n_agents    = n_agents
        self.obs_size    = obs_size
        self.action_size = action_size
        self.state_size  = state_size
        self.gamma       = gamma
        self.gae_lambda  = gae_lambda
        self.clip_eps    = clip_eps
        self.ppo_epochs  = ppo_epochs
        self.batch_size  = batch_size
        self.rollout_len = rollout_len

        # Per-agent actors
        self.agents = [
            MAPPOAgent(obs_size, action_size, lr=lr_actor, seed=seed + i * 100)
            for i in range(n_agents)
        ]

        # Single shared centralised critic: V(s) → scalar
        self.critic = MLP(state_size, (128, 128), 1,
                          activation='tanh', output_act='none',
                          lr=lr_critic, seed=seed)

        self.buffer = EpisodeBuffer()
        self.losses_actor  = []
        self.losses_critic = []
        self.train_step    = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_actions(self, obs_list, explore=True):
        """
        Returns actions (n_agents, action_size) and log_probs (n_agents,).
        """
        actions, log_probs = [], []
        for i in range(self.n_agents):
            a, lp = self.agents[i].act(obs_list[i], explore=explore)
            actions.append(a)
            log_probs.append(lp)
        return np.stack(actions), np.array(log_probs, dtype=np.float32)

    def get_value(self, state):
        """Centralised critic value estimate for current state."""
        s = np.atleast_2d(state).astype(np.float32)
        return float(self.critic.predict(s).squeeze())

    # ------------------------------------------------------------------
    # Store transition
    # ------------------------------------------------------------------

    def store(self, obs_list, actions, log_probs, rewards, value, state, done):
        self.buffer.push(obs_list, actions, log_probs, rewards,
                         [value] * self.n_agents, state, done)

    # ------------------------------------------------------------------
    # GAE advantage computation
    # ------------------------------------------------------------------

    def _compute_gae(self, rewards, values, dones, last_value):
        """
        rewards : (T, n_agents)
        values  : (T,)  — centralised critic values
        dones   : (T,)
        Returns advantages (T, n_agents) and returns (T, n_agents).
        """
        T = len(rewards)
        advantages = np.zeros_like(rewards)
        last_gae   = np.zeros(self.n_agents, dtype=np.float32)

        for t in reversed(range(T)):
            next_val = last_value if t == T - 1 else values[t + 1]
            delta    = (rewards[t]
                        + self.gamma * next_val * (1 - dones[t])
                        - values[t])
            last_gae = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * last_gae
            advantages[t] = last_gae

        returns = advantages + values[:, np.newaxis]
        return advantages, returns

    # ------------------------------------------------------------------
    # PPO update
    # ------------------------------------------------------------------

    def train(self, last_state=None):
        if len(self.buffer) < 8:
            return None

        data = self.buffer.get()
        T    = data['obs'].shape[0]

        obs_all     = data['obs']       # (T, n_agents, obs_size)
        actions_all = data['actions']   # (T, n_agents, action_size)
        log_probs_old = data['log_probs']  # (T, n_agents)
        rewards_all = data['rewards']   # (T, n_agents)
        values_raw  = data['values']    # (T, n_agents)
        states_all  = data['states']    # (T, state_size)
        dones_all   = data['dones']     # (T,)

        # Use mean per-agent value as scalar critic input
        values_scalar = values_raw.mean(axis=1)  # (T,)

        last_val = 0.0
        if last_state is not None and not dones_all[-1]:
            last_val = self.get_value(last_state)

        advantages, returns = self._compute_gae(
            rewards_all, values_scalar, dones_all, last_val
        )

        # Normalise advantages per agent
        for i in range(self.n_agents):
            adv_i  = advantages[:, i]
            advantages[:, i] = (adv_i - adv_i.mean()) / (adv_i.std() + 1e-8)

        # Flatten time dimension for minibatch training
        idx = np.arange(T)
        total_actor_loss  = 0.0
        total_critic_loss = 0.0
        n_updates = 0

        for _ in range(self.ppo_epochs):
            np.random.shuffle(idx)
            for start in range(0, T, self.batch_size):
                mb = idx[start:start + self.batch_size]
                if len(mb) < 2:
                    continue

                # ---- Critic update ----
                states_mb  = states_all[mb]               # (B, state_size)
                returns_mb = returns[mb].mean(axis=1, keepdims=True)  # (B, 1)

                v_pred = self.critic.forward(states_mb)   # (B, 1)
                critic_loss = float(((returns_mb - v_pred) ** 2).mean())
                total_critic_loss += critic_loss

                grad_v = -2.0 * (returns_mb - v_pred) / len(mb)
                grads  = self.critic.backward(grad_v)
                self.critic.update(grads)

                # ---- Actor updates per agent ----
                for i, agent in enumerate(self.agents):
                    obs_mb    = obs_all[mb, i, :]          # (B, obs_size)
                    acts_mb   = actions_all[mb, i, :]      # (B, action_size)
                    adv_mb    = advantages[mb, i]          # (B,)

                    loss_a = agent.update_actor(obs_mb, acts_mb, adv_mb,
                                                self.clip_eps)
                    total_actor_loss += loss_a

                n_updates += 1

        self.buffer.clear()
        self.train_step += 1

        n_updates = max(n_updates, 1)
        avg_actor  = total_actor_loss  / (n_updates * self.n_agents)
        avg_critic = total_critic_loss / n_updates
        self.losses_actor.append(avg_actor)
        self.losses_critic.append(avg_critic)

        return avg_actor + avg_critic
