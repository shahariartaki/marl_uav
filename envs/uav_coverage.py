"""
UAV Coverage / Surveillance Environment
========================================
Models the grid-based UAV swarm surveillance scenario from the paper:
  - N UAVs on a 2D grid must cover M fixed targets
  - Discrete action space (Up, Down, Left, Right, Stay)
  - Reward: +1 per newly covered target, -0.01 step penalty, -0.5 collision
  - Observation: local grid window around each UAV + target positions
Used with: QMIX (value-based), as the paper matches grid/discrete tasks to
value-based MARL (Section 4).
"""

import numpy as np


class UAVCoverageEnv:
    """
    Multi-UAV grid coverage environment.

    Grid cells can be: empty, target, or occupied by a UAV.
    Multiple UAVs can overlap but incur a collision penalty.

    Parameters
    ----------
    n_agents   : number of UAVs
    grid_size  : width/height of square grid
    n_targets  : number of static surveillance targets
    max_steps  : episode length
    obs_radius : each UAV observes a (2r+1)x(2r+1) local window
    seed       : RNG seed
    """

    ACTIONS = {0: (-1, 0), 1: (1, 0), 2: (0, -1), 3: (0, 1), 4: (0, 0)}
    N_ACTIONS = 5

    def __init__(self, n_agents=3, grid_size=10, n_targets=4,
                 max_steps=200, obs_radius=3, seed=42):
        self.n_agents = n_agents
        self.grid_size = grid_size
        self.n_targets = n_targets
        self.max_steps = max_steps
        self.obs_radius = obs_radius
        self.rng = np.random.default_rng(seed)

        # Observation: flattened local window (3 channels: targets, agents, self)
        win = 2 * obs_radius + 1
        self.obs_size = 3 * win * win  # targets layer, other-agents layer, self layer

        self.reset()

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def reset(self):
        self.step_count = 0
        self.covered = np.zeros(self.n_targets, dtype=bool)

        # Place targets randomly, no overlap
        all_cells = [(r, c) for r in range(self.grid_size)
                     for c in range(self.grid_size)]
        chosen = self.rng.choice(len(all_cells),
                                 size=self.n_targets + self.n_agents,
                                 replace=False)
        chosen_cells = [all_cells[i] for i in chosen]
        self.target_pos = np.array(chosen_cells[:self.n_targets])
        self.agent_pos = np.array(chosen_cells[self.n_targets:])

        return self._get_obs()

    def step(self, actions):
        """
        actions : list/array of ints, length n_agents
        Returns observations, rewards, done, info
        """
        assert len(actions) == self.n_agents
        rewards = np.zeros(self.n_agents)
        self.step_count += 1

        # Move agents
        new_pos = self.agent_pos.copy()
        for i, a in enumerate(actions):
            dr, dc = self.ACTIONS[int(a)]
            nr = np.clip(self.agent_pos[i, 0] + dr, 0, self.grid_size - 1)
            nc = np.clip(self.agent_pos[i, 1] + dc, 0, self.grid_size - 1)
            new_pos[i] = [nr, nc]

        self.agent_pos = new_pos

        # Coverage reward
        newly_covered = 0
        for t_idx, tp in enumerate(self.target_pos):
            if not self.covered[t_idx]:
                for ap in self.agent_pos:
                    if np.array_equal(ap, tp):
                        self.covered[t_idx] = True
                        newly_covered += 1
                        break
        coverage_reward = newly_covered * 1.0

        # Collision penalty (any two agents on same cell)
        collision_penalty = 0.0
        positions = [tuple(p) for p in self.agent_pos]
        seen = {}
        for idx, pos in enumerate(positions):
            if pos in seen:
                collision_penalty += 0.5
            seen[pos] = True

        step_penalty = -0.01
        total_reward = coverage_reward - collision_penalty + step_penalty

        # Shared reward (cooperative)
        for i in range(self.n_agents):
            rewards[i] = total_reward

        done = bool(self.covered.all() or self.step_count >= self.max_steps)
        coverage_pct = self.covered.sum() / self.n_targets

        info = {
            "coverage": coverage_pct,
            "step": self.step_count,
            "collisions": collision_penalty > 0,
        }
        return self._get_obs(), rewards, done, info

    # ------------------------------------------------------------------
    # Observation builder
    # ------------------------------------------------------------------

    def _get_obs(self):
        """Returns list of per-agent observations (numpy arrays)."""
        r = self.obs_radius
        obs_list = []
        for i in range(self.n_agents):
            ar, ac = self.agent_pos[i]

            # Three channels: targets, other agents, self
            target_layer = np.zeros((2*r+1, 2*r+1), dtype=np.float32)
            other_layer  = np.zeros((2*r+1, 2*r+1), dtype=np.float32)
            self_layer   = np.zeros((2*r+1, 2*r+1), dtype=np.float32)

            # Self
            self_layer[r, r] = 1.0

            # Other agents
            for j, ap in enumerate(self.agent_pos):
                if j == i:
                    continue
                dr = ap[0] - ar
                dc = ap[1] - ac
                if -r <= dr <= r and -r <= dc <= r:
                    other_layer[dr + r, dc + r] = 1.0

            # Targets (mark uncovered vs covered differently)
            for t_idx, tp in enumerate(self.target_pos):
                dr = tp[0] - ar
                dc = tp[1] - ac
                if -r <= dr <= r and -r <= dc <= r:
                    target_layer[dr + r, dc + r] = (
                        0.5 if self.covered[t_idx] else 1.0
                    )

            obs = np.concatenate([
                target_layer.flatten(),
                other_layer.flatten(),
                self_layer.flatten(),
            ])
            obs_list.append(obs)

        return obs_list

    # ------------------------------------------------------------------
    # Global state for centralised training (QMIX/MAPPO)
    # ------------------------------------------------------------------

    def get_state(self):
        """Flattened global state: all agent positions + target positions + covered flags."""
        state = np.concatenate([
            self.agent_pos.flatten().astype(np.float32) / self.grid_size,
            self.target_pos.flatten().astype(np.float32) / self.grid_size,
            self.covered.astype(np.float32),
        ])
        return state

    @property
    def state_size(self):
        return 2 * self.n_agents + 2 * self.n_targets + self.n_targets

    def render_ascii(self):
        """Simple ASCII render for debugging."""
        grid = [['.' for _ in range(self.grid_size)]
                for _ in range(self.grid_size)]
        for t_idx, (tr, tc) in enumerate(self.target_pos):
            grid[tr][tc] = 'X' if self.covered[t_idx] else 'T'
        for i, (ar, ac) in enumerate(self.agent_pos):
            grid[ar][ac] = str(i)
        print(f"Step {self.step_count} | Coverage: "
              f"{self.covered.sum()}/{self.n_targets}")
        for row in grid:
            print(' '.join(row))
        print()
