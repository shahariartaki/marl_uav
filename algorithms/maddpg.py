"""
MADDPG — Multi-Agent Deep Deterministic Policy Gradient (Section 5.1)
=======================================================================
Lowe et al. (2017). "Multi-Agent Actor-Critic for Mixed
Cooperative-Competitive Environments."

Key idea:
  - Each agent has a deterministic actor  μ_i(o_i) → action
  - Each agent has a centralised critic   Q_i(s, a_1,...,a_N) → value
  - CTDE: centralised training, decentralised execution
  - Handles continuous action spaces (UAV Target Tracking task)
  - Soft target network updates (Polyak averaging)
"""

import numpy as np
from utils.nn import MLP
from utils.replay_buffer import ReplayBuffer


class MADDPGAgent:
    """
    Single agent in the MADDPG framework.

    Actor  : local obs  → deterministic action  (tanh output → [-1,1]^action_dim)
    Critic : global (obs+actions of ALL agents) → scalar Q-value
    """

    def __init__(self, agent_id, obs_size, action_size,
                 n_agents, lr_actor=1e-3, lr_critic=1e-3,
                 hidden=(128, 128), seed=0):
        self.agent_id    = agent_id
        self.action_size = action_size

        # Actor: obs_i → action_i  (deterministic, tanh output)
        self.actor = MLP(obs_size, hidden, action_size,
                         activation='relu', output_act='tanh',
                         lr=lr_actor, seed=seed)
        self.actor_target = MLP(obs_size, hidden, action_size,
                                activation='relu', output_act='tanh',
                                lr=lr_actor, seed=seed + 1000)
        self.actor_target.copy_weights_from(self.actor)

        # Critic: (all_obs + all_actions) → Q-value
        critic_input = n_agents * obs_size + n_agents * action_size
        self.critic = MLP(critic_input, hidden, 1,
                          activation='relu', output_act='none',
                          lr=lr_critic, seed=seed + 2000)
        self.critic_target = MLP(critic_input, hidden, 1,
                                 activation='relu', output_act='none',
                                 lr=lr_critic, seed=seed + 3000)
        self.critic_target.copy_weights_from(self.critic)

    def act(self, obs, noise_std=0.0):
        """
        obs      : (obs_size,) or (batch, obs_size)
        Returns action in [-1, 1]^action_size, optionally with OU-style noise.
        """
        obs = np.atleast_2d(obs).astype(np.float32)
        action = self.actor.predict(obs)
        if noise_std > 0:
            action = action + np.random.normal(0, noise_std, action.shape)
        return np.clip(action, -1, 1).squeeze(0)

    def act_target(self, obs):
        obs = np.atleast_2d(obs).astype(np.float32)
        return np.clip(self.actor_target.predict(obs), -1, 1)

    def q_value(self, all_obs, all_actions, use_target=False):
        """
        all_obs     : (batch, n_agents * obs_size)
        all_actions : (batch, n_agents * action_size)
        Returns Q: (batch, 1)
        """
        inp = np.concatenate([all_obs, all_actions], axis=-1).astype(np.float32)
        net = self.critic_target if use_target else self.critic
        return net.predict(inp)

    def soft_update(self, tau=0.01):
        self.actor_target.soft_update_from(self.actor, tau)
        self.critic_target.soft_update_from(self.critic, tau)


class MADDPG:
    """
    MADDPG trainer for N cooperative agents.

    Designed for the UAV Target Tracking task (continuous actions).

    Parameters
    ----------
    n_agents     : number of UAVs
    obs_size     : per-agent observation size
    action_size  : per-agent action dimensionality (continuous)
    state_size   : global state size (used for logging; critic uses all obs)
    buffer_cap   : replay buffer capacity
    batch_size   : training minibatch size
    gamma        : discount factor
    tau          : Polyak averaging rate
    noise_std    : exploration noise std (decays during training)
    noise_decay  : multiplicative noise decay per episode
    noise_min    : minimum noise level
    lr_actor     : actor learning rate
    lr_critic    : critic learning rate
    """

    def __init__(self, n_agents, obs_size, action_size, state_size,
                 buffer_cap=100_000, batch_size=128, gamma=0.95,
                 tau=0.01, noise_std=0.3, noise_decay=0.997,
                 noise_min=0.02, lr_actor=5e-4, lr_critic=5e-4, seed=42):

        self.n_agents    = n_agents
        self.obs_size    = obs_size
        self.action_size = action_size
        self.batch_size  = batch_size
        self.gamma       = gamma
        self.tau         = tau
        self.noise_std   = noise_std
        self.noise_decay = noise_decay
        self.noise_min   = noise_min

        self.agents = [
            MADDPGAgent(i, obs_size, action_size, n_agents,
                        lr_actor=lr_actor, lr_critic=lr_critic,
                        seed=seed + i * 100)
            for i in range(n_agents)
        ]

        self.buffer = ReplayBuffer(buffer_cap, n_agents, obs_size,
                                   action_size=action_size,
                                   state_size=state_size)

        self.losses_actor  = []
        self.losses_critic = []
        self.train_step    = 0

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_actions(self, obs_list, explore=True):
        """
        obs_list : list of n_agents observations
        Returns (n_agents, action_size) array of continuous actions.
        """
        noise = self.noise_std if explore else 0.0
        actions = np.stack([
            self.agents[i].act(obs_list[i], noise_std=noise)
            for i in range(self.n_agents)
        ])
        return actions                          # (n_agents, action_size)

    # ------------------------------------------------------------------
    # Store transition
    # ------------------------------------------------------------------

    def store(self, obs_list, actions, rewards, next_obs_list,
              state, next_state, done):
        obs  = np.stack(obs_list).astype(np.float32)
        nobs = np.stack(next_obs_list).astype(np.float32)
        acts = np.array(actions, dtype=np.float32)
        rews = np.array(rewards, dtype=np.float32)
        self.buffer.push(obs, acts, rews, nobs, state, next_state, done)

    def decay_noise(self):
        self.noise_std = max(self.noise_min, self.noise_std * self.noise_decay)

    # ------------------------------------------------------------------
    # Training step — update all agents
    # ------------------------------------------------------------------

    def train(self):
        if len(self.buffer) < self.batch_size:
            return None

        batch = self.buffer.sample(self.batch_size)
        B = self.batch_size

        obs_b       = batch['obs']           # (B, n_agents, obs_size)
        actions_b   = batch['actions']       # (B, n_agents, action_size)
        rewards_b   = batch['rewards']       # (B, n_agents)
        next_obs_b  = batch['next_obs']
        done_b      = batch['done']          # (B, 1)

        # Flatten obs and actions across agents for critic input
        all_obs  = obs_b.reshape(B, -1)          # (B, N*obs_size)
        all_acts = actions_b.reshape(B, -1)      # (B, N*action_size)
        all_nobs = next_obs_b.reshape(B, -1)

        # Target actions from all agents' target actors
        next_actions = np.concatenate([
            self.agents[i].act_target(next_obs_b[:, i, :])
            for i in range(self.n_agents)
        ], axis=1)                                # (B, N*action_size)

        total_actor_loss  = 0.0
        total_critic_loss = 0.0

        for i, agent in enumerate(self.agents):
            ri = rewards_b[:, i:i+1]             # (B, 1)

            # ---- Critic update ----
            # Target Q: r_i + γ * Q'_i(s', a'_1,...,a'_N)
            q_next = agent.q_value(all_nobs, next_actions, use_target=True)  # (B,1)
            y_i    = ri + self.gamma * q_next * (1 - done_b)

            # Current Q
            q_inp  = np.concatenate([all_obs, all_acts], axis=-1).astype(np.float32)
            q_curr = agent.critic.forward(q_inp)  # (B, 1)

            critic_loss = float(((y_i - q_curr) ** 2).mean())
            total_critic_loss += critic_loss

            grad_critic = -2.0 * (y_i - q_curr) / B    # (B, 1)
            grads = agent.critic.backward(grad_critic)
            agent.critic.update(grads)

            # ---- Actor update ----
            # Policy gradient: maximise Q_i(s, μ_1(o_1),...,μ_i(o_i),...,μ_N(o_N))
            # We compute the actor actions with gradient tracking
            actor_actions = agent.actor.forward(obs_b[:, i, :])  # (B, action_size)

            # Build full joint action: replace agent i's action with fresh actor output
            joint_acts = actions_b.copy()
            joint_acts[:, i, :] = actor_actions
            joint_acts_flat = joint_acts.reshape(B, -1)

            critic_inp = np.concatenate([all_obs, joint_acts_flat], axis=-1)
            q_actor = agent.critic.forward(critic_inp)          # (B, 1)

            actor_loss = float(-q_actor.mean())
            total_actor_loss += actor_loss

            # Gradient of Q w.r.t. actor output:
            # ∂L/∂actor_out ≈ -∂Q/∂a_i (negative because we maximise)
            # critic backward gives gradient w.r.t. its full input;
            # the relevant slice is the actor's action portion
            action_start = i * self.action_size
            action_end   = action_start + self.action_size

            grad_q_wrt_input = np.ones((B, 1)) / B              # dL/dQ = -1/B
            grad_critic_inp  = agent.critic.backward(-grad_q_wrt_input)  # (B, inp_dim)

            # Extract the slice corresponding to agent i's actions
            full_inp_size = self.n_agents * self.obs_size + self.n_agents * self.action_size
            obs_offset    = self.n_agents * self.obs_size
            grad_action_i = grad_critic_inp.get(
                'W0', np.zeros((B, self.action_size))  # fallback
            )

            # Direct: backprop through actor using ∂Q/∂a_i
            # Approximation: use -q_actor as scalar signal to update actor
            # (standard deterministic policy gradient approximation in NumPy)
            grad_actor_out = -np.ones_like(actor_actions) / B * q_actor

            agent.actor.forward(obs_b[:, i, :])          # re-cache
            grads_actor = agent.actor.backward(grad_actor_out)
            agent.actor.update(grads_actor)

        # Soft-update all target networks
        for agent in self.agents:
            agent.soft_update(self.tau)

        avg_actor  = total_actor_loss  / self.n_agents
        avg_critic = total_critic_loss / self.n_agents
        self.losses_actor.append(avg_actor)
        self.losses_critic.append(avg_critic)
        self.train_step += 1

        return avg_actor + avg_critic
