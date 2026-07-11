"""
UAV Target Tracking Environment
=================================
Models multi-UAV cooperative target tracking (Section 5, Table 4, [106]):
  - N UAVs in continuous 2D space must track M moving targets
  - Continuous observations: relative positions of targets and teammates
  - Reward: negative distance to nearest untracked target + team bonus
  - Used with MADDPG (continuous action space, actor-critic)

Targets move with random walk + momentum. A UAV "tracks" a target when
within capture_radius. Reward encourages coverage without overlap.
"""

import numpy as np


class UAVTrackingEnv:
    """
    Continuous-space multi-UAV target tracking.

    State  : positions and velocities of all UAVs and targets
    Action : 2D velocity delta for each UAV (clipped to max_speed)
    Reward : shared cooperative reward based on tracking coverage
    """

    def __init__(self, n_agents=4, n_targets=3, world_size=20.0,
                 max_steps=300, max_speed=1.0, capture_radius=1.5, seed=42):
        self.n_agents = n_agents
        self.n_targets = n_targets
        self.world_size = world_size
        self.max_steps = max_steps
        self.max_speed = max_speed
        self.capture_radius = capture_radius
        self.rng = np.random.default_rng(seed)

        # obs per agent: own pos+vel (4), each target rel-pos+vel (4*n_t),
        #                each teammate rel-pos (2*(n_a-1))
        self.obs_size = 4 + 4 * n_targets + 2 * (n_agents - 1)
        self.action_size = 2          # delta_vx, delta_vy
        self.N_ACTIONS = self.action_size   # for compatibility

        # Target motion params
        self.target_speed = 0.4
        self.target_momentum = 0.85   # direction persistence

        self.reset()

    # ------------------------------------------------------------------

    def reset(self):
        self.step_count = 0

        # UAV positions and velocities
        self.agent_pos = self.rng.uniform(2, self.world_size - 2,
                                          size=(self.n_agents, 2)).astype(np.float32)
        self.agent_vel = np.zeros((self.n_agents, 2), dtype=np.float32)

        # Target positions and velocities (random walk with momentum)
        self.target_pos = self.rng.uniform(2, self.world_size - 2,
                                           size=(self.n_targets, 2)).astype(np.float32)
        angles = self.rng.uniform(0, 2 * np.pi, size=self.n_targets)
        self.target_vel = np.stack([np.cos(angles), np.sin(angles)],
                                   axis=1).astype(np.float32) * self.target_speed

        return self._get_obs()

    # ------------------------------------------------------------------

    def step(self, actions):
        """
        actions : (n_agents, 2) array of velocity deltas in [-max_speed, max_speed]
        """
        actions = np.array(actions, dtype=np.float32)
        actions = np.clip(actions, -self.max_speed, self.max_speed)
        self.step_count += 1

        # Update UAV velocities and positions
        self.agent_vel = np.clip(self.agent_vel + actions,
                                 -self.max_speed, self.max_speed)
        self.agent_pos += self.agent_vel
        self.agent_pos = np.clip(self.agent_pos, 0, self.world_size)

        # Update target positions (random walk with momentum)
        noise = self.rng.normal(0, 0.3, size=(self.n_targets, 2)).astype(np.float32)
        self.target_vel = (self.target_momentum * self.target_vel
                           + (1 - self.target_momentum) * noise)
        # Normalise target speed
        speeds = np.linalg.norm(self.target_vel, axis=1, keepdims=True)
        speeds = np.where(speeds > 1e-6, speeds, 1.0)
        self.target_vel = self.target_vel / speeds * self.target_speed

        self.target_pos += self.target_vel
        # Bounce off walls
        for t in range(self.n_targets):
            for dim in range(2):
                if self.target_pos[t, dim] < 0:
                    self.target_pos[t, dim] *= -1
                    self.target_vel[t, dim] *= -1
                elif self.target_pos[t, dim] > self.world_size:
                    self.target_pos[t, dim] = (2 * self.world_size
                                               - self.target_pos[t, dim])
                    self.target_vel[t, dim] *= -1

        # Compute rewards
        rewards = np.zeros(self.n_agents, dtype=np.float32)
        tracked_targets = set()

        for t_idx, tp in enumerate(self.target_pos):
            min_dist = np.min(np.linalg.norm(self.agent_pos - tp, axis=1))
            if min_dist <= self.capture_radius:
                tracked_targets.add(t_idx)

        n_tracked = len(tracked_targets)
        team_reward = n_tracked * 1.0  # +1 per tracked target

        # Proximity bonus: weighted by how close each agent is to nearest target
        for i in range(self.n_agents):
            dists = np.linalg.norm(self.target_pos - self.agent_pos[i], axis=1)
            min_dist = dists.min()
            proximity_bonus = max(0.0, 1.0 - min_dist / self.world_size)
            rewards[i] = team_reward + 0.1 * proximity_bonus - 0.01  # step cost

        done = (self.step_count >= self.max_steps)
        info = {
            "tracked": n_tracked,
            "tracking_rate": n_tracked / self.n_targets,
            "step": self.step_count,
        }
        return self._get_obs(), rewards, done, info

    # ------------------------------------------------------------------

    def _get_obs(self):
        obs_list = []
        for i in range(self.n_agents):
            # Own state
            own = np.concatenate([
                self.agent_pos[i] / self.world_size,
                self.agent_vel[i] / self.max_speed,
            ])
            # Relative target positions and velocities
            target_obs = []
            for tp, tv in zip(self.target_pos, self.target_vel):
                rel_pos = (tp - self.agent_pos[i]) / self.world_size
                target_obs.extend([*rel_pos, *tv / self.target_speed])
            # Relative teammate positions
            teammate_obs = []
            for j, ap in enumerate(self.agent_pos):
                if j != i:
                    rel = (ap - self.agent_pos[i]) / self.world_size
                    teammate_obs.extend(rel)

            obs = np.concatenate([own, target_obs, teammate_obs]).astype(np.float32)
            obs_list.append(obs)
        return obs_list

    def get_state(self):
        state = np.concatenate([
            self.agent_pos.flatten() / self.world_size,
            self.agent_vel.flatten() / self.max_speed,
            self.target_pos.flatten() / self.world_size,
            self.target_vel.flatten() / self.target_speed,
        ]).astype(np.float32)
        return state

    @property
    def state_size(self):
        return 4 * self.n_agents + 4 * self.n_targets
