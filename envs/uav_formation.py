"""
UAV Formation Flying Environment
==================================
Models multi-UAV cooperative formation control (Section 5, [67]):
  - N UAVs in continuous 2D space must maintain a geometric formation
    while navigating toward a goal waypoint
  - Continuous actions: velocity delta for each UAV
  - Reward: formation quality + goal progress - collision penalty
  - Used with MAPPO (continuous actions, centralised critic)

Formation is defined as offsets from the centroid (leader position).
E.g. for 4 UAVs: diamond, V-shape, line, etc.
"""

import numpy as np


# Pre-defined formation templates (offsets from centroid)
FORMATIONS = {
    "diamond": np.array([[0.0, 2.0], [-2.0, 0.0], [0.0, -2.0], [2.0, 0.0]]),
    "v_shape": np.array([[0.0, 2.0], [-1.5, 0.5], [1.5, 0.5], [-3.0, -1.0],
                         [3.0, -1.0], [-4.5, -2.5], [4.5, -2.5], [0.0, -1.0]]),
    "line":    np.array([[-3.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [3.0, 0.0],
                         [-5.0, 0.0], [-7.0, 0.0], [5.0, 0.0], [7.0, 0.0]]),
    "wedge":   np.array([[0.0, 3.0], [-2.0, 1.5], [2.0, 1.5], [-4.0, 0.0],
                         [4.0, 0.0], [-6.0, -1.5], [6.0, -1.5], [0.0, 0.0]]),
}


class UAVFormationEnv:
    """
    Multi-UAV formation flying with goal navigation.

    Agents must stay in formation while moving toward a goal.
    Reward combines formation error, goal progress, and collision avoidance.
    """

    def __init__(self, n_agents=4, world_size=30.0, max_steps=400,
                 max_speed=1.2, formation="diamond", collision_radius=0.8,
                 seed=42):
        self.n_agents = n_agents
        self.world_size = world_size
        self.max_steps = max_steps
        self.max_speed = max_speed
        self.collision_radius = collision_radius
        self.rng = np.random.default_rng(seed)

        # Select and trim formation to n_agents
        base = FORMATIONS.get(formation, FORMATIONS["diamond"])
        self.formation_offsets = base[:n_agents].astype(np.float32)
        if len(self.formation_offsets) < n_agents:
            # Pad with evenly spaced extras
            extra = n_agents - len(self.formation_offsets)
            angles = np.linspace(0, 2*np.pi, extra, endpoint=False)
            extras = np.stack([np.cos(angles), np.sin(angles)], axis=1) * 3.0
            self.formation_offsets = np.vstack(
                [self.formation_offsets, extras.astype(np.float32)]
            )

        # obs: own pos+vel(4), formation error(2), goal rel-pos(2),
        #      each teammate rel-pos+vel(4*(n-1))
        self.obs_size = 4 + 2 + 2 + 4 * (n_agents - 1)
        self.action_size = 2
        self.N_ACTIONS = 2

        self.reset()

    # ------------------------------------------------------------------

    def reset(self):
        self.step_count = 0

        # Start agents near centre in rough formation
        centre = np.array([self.world_size / 2, self.world_size / 2],
                          dtype=np.float32)
        self.agent_pos = (centre + self.formation_offsets
                          + self.rng.normal(0, 0.5,
                                            size=(self.n_agents, 2)).astype(np.float32))
        self.agent_vel = np.zeros((self.n_agents, 2), dtype=np.float32)

        # Random goal in the other half of the world
        self.goal = self.rng.uniform(5, self.world_size - 5,
                                     size=2).astype(np.float32)
        # Make sure goal is not too close to start
        while np.linalg.norm(self.goal - centre) < self.world_size * 0.3:
            self.goal = self.rng.uniform(5, self.world_size - 5,
                                         size=2).astype(np.float32)

        self._prev_centroid_to_goal = np.linalg.norm(
            self.agent_pos.mean(axis=0) - self.goal
        )
        return self._get_obs()

    # ------------------------------------------------------------------

    def step(self, actions):
        actions = np.array(actions, dtype=np.float32)
        actions = np.clip(actions, -self.max_speed, self.max_speed)
        self.step_count += 1

        # Update positions
        self.agent_vel = np.clip(self.agent_vel * 0.8 + actions,
                                 -self.max_speed, self.max_speed)
        self.agent_pos += self.agent_vel
        self.agent_pos = np.clip(self.agent_pos, 0, self.world_size)

        centroid = self.agent_pos.mean(axis=0)

        # ---- Formation quality reward ----
        # Desired positions = centroid + formation_offsets
        desired_pos = centroid + self.formation_offsets
        formation_errors = np.linalg.norm(
            self.agent_pos - desired_pos, axis=1
        )
        mean_formation_error = formation_errors.mean()
        formation_reward = max(0.0, 2.0 - mean_formation_error)

        # ---- Goal progress reward ----
        dist_to_goal = np.linalg.norm(centroid - self.goal)
        goal_reward = (self._prev_centroid_to_goal - dist_to_goal) * 0.5
        self._prev_centroid_to_goal = dist_to_goal

        # Bonus for reaching goal
        goal_reached = dist_to_goal < 2.0
        if goal_reached:
            goal_reward += 5.0
            # Relocate goal
            self.goal = self.rng.uniform(5, self.world_size - 5,
                                         size=2).astype(np.float32)
            self._prev_centroid_to_goal = np.linalg.norm(
                centroid - self.goal
            )

        # ---- Collision penalty ----
        collision_penalty = 0.0
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                dist = np.linalg.norm(self.agent_pos[i] - self.agent_pos[j])
                if dist < self.collision_radius:
                    collision_penalty += 0.5

        # Shared reward
        step_cost = -0.005
        total = formation_reward + goal_reward - collision_penalty + step_cost
        rewards = np.full(self.n_agents, total, dtype=np.float32)

        done = (self.step_count >= self.max_steps)
        info = {
            "formation_error": float(mean_formation_error),
            "dist_to_goal": float(dist_to_goal),
            "goal_reached": goal_reached,
            "collisions": collision_penalty > 0,
            "step": self.step_count,
        }
        return self._get_obs(), rewards, done, info

    # ------------------------------------------------------------------

    def _get_obs(self):
        centroid = self.agent_pos.mean(axis=0)
        obs_list = []
        for i in range(self.n_agents):
            desired = centroid + self.formation_offsets[i]
            formation_error = (desired - self.agent_pos[i]) / self.world_size

            own = np.concatenate([
                self.agent_pos[i] / self.world_size,
                self.agent_vel[i] / self.max_speed,
            ])
            goal_rel = (self.goal - self.agent_pos[i]) / self.world_size
            teammates = []
            for j in range(self.n_agents):
                if j != i:
                    rel_pos = (self.agent_pos[j] - self.agent_pos[i]) / self.world_size
                    teammates.extend([*rel_pos, *self.agent_vel[j] / self.max_speed])

            obs = np.concatenate([own, formation_error, goal_rel,
                                  teammates]).astype(np.float32)
            obs_list.append(obs)
        return obs_list

    def get_state(self):
        centroid = self.agent_pos.mean(axis=0)
        state = np.concatenate([
            self.agent_pos.flatten() / self.world_size,
            self.agent_vel.flatten() / self.max_speed,
            (self.goal - centroid) / self.world_size,
            (self.formation_offsets - self.formation_offsets.mean(axis=0)).flatten(),
        ]).astype(np.float32)
        return state

    @property
    def state_size(self):
        return 4 * self.n_agents + 2 + 2 * self.n_agents
