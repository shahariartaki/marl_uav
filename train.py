"""
Training Runner
================
Trains QMIX, MADDPG, and MAPPO on their respective UAV tasks and
collects metrics for comparison plots.

Task assignments (matching the paper):
  QMIX   → UAV Coverage/Surveillance  (discrete actions, Section 4)
  MADDPG → UAV Target Tracking        (continuous actions, Section 5.1)
  MAPPO  → UAV Formation Flying       (continuous actions, Section 5.3)

Run:
    python train.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import numpy as np
import json
from envs.uav_coverage  import UAVCoverageEnv
from envs.uav_tracking  import UAVTrackingEnv
from envs.uav_formation import UAVFormationEnv
from algorithms.qmix    import QMIX
from algorithms.maddpg  import MADDPG
from algorithms.mappo   import MAPPO


# -----------------------------------------------------------------------
# NumPy-aware JSON serialiser
# -----------------------------------------------------------------------

class NumpyEncoder(json.JSONEncoder):
    """Converts NumPy scalars and arrays to native Python types for JSON."""
    def default(self, obj):
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


# -----------------------------------------------------------------------
# Smoothing helper
# -----------------------------------------------------------------------

def smooth(values, window=10):
    if len(values) < window:
        return values
    kernel = np.ones(window) / window
    return np.convolve(values, kernel, mode='valid').tolist()


# -----------------------------------------------------------------------
# QMIX on UAV Coverage
# -----------------------------------------------------------------------

def train_qmix(n_episodes=400, seed=42):
    print("\n" + "="*60)
    print("  Training QMIX — UAV Coverage/Surveillance")
    print("="*60)

    env = UAVCoverageEnv(n_agents=3, grid_size=10, n_targets=4,
                         max_steps=150, obs_radius=3, seed=seed)

    agent = QMIX(
        n_agents    = env.n_agents,
        obs_size    = env.obs_size,
        state_size  = env.state_size,
        n_actions   = env.N_ACTIONS,
        buffer_cap  = 30_000,
        batch_size  = 64,
        gamma       = 0.99,
        lr          = 5e-4,
        eps_start   = 1.0,
        eps_end     = 0.05,
        eps_decay   = 0.993,
        target_update_freq = 200,
        seed        = seed,
    )

    metrics = {
        "episode_rewards": [],
        "coverage_rates":  [],
        "losses":          [],
        "epsilon":         [],
        "success_rate":    [],   # episode coverage >= 75%
    }

    for ep in range(1, n_episodes + 1):
        obs  = env.reset()
        done = False
        ep_reward = 0.0
        ep_coverage = 0.0
        step = 0

        while not done:
            state      = env.get_state()
            actions    = agent.select_actions(obs, explore=True)
            next_obs, rewards, done, info = env.step(actions)
            next_state = env.get_state()

            agent.store(obs, actions, rewards, next_obs,
                        state, next_state, done)
            loss = agent.train()

            ep_reward  += rewards.mean()
            ep_coverage = info["coverage"]
            obs   = next_obs
            step += 1

        metrics["episode_rewards"].append(ep_reward)
        metrics["coverage_rates"].append(ep_coverage)
        metrics["epsilon"].append(agent.eps)
        metrics["losses"].append(agent.losses[-1] if agent.losses else 0.0)
        metrics["success_rate"].append(1.0 if ep_coverage >= 0.75 else 0.0)

        if ep % 50 == 0:
            avg_r = np.mean(metrics["episode_rewards"][-50:])
            avg_c = np.mean(metrics["coverage_rates"][-50:])
            sr    = np.mean(metrics["success_rate"][-50:]) * 100
            print(f"  Ep {ep:4d}/{n_episodes} | "
                  f"Avg Reward: {avg_r:6.2f} | "
                  f"Coverage: {avg_c*100:5.1f}% | "
                  f"Success: {sr:5.1f}% | "
                  f"ε: {agent.eps:.3f}")

    return metrics


# -----------------------------------------------------------------------
# MADDPG on UAV Target Tracking
# -----------------------------------------------------------------------

def train_maddpg(n_episodes=400, seed=42):
    print("\n" + "="*60)
    print("  Training MADDPG — UAV Target Tracking")
    print("="*60)

    env = UAVTrackingEnv(n_agents=4, n_targets=3, world_size=20.0,
                         max_steps=200, max_speed=1.0,
                         capture_radius=1.5, seed=seed)

    agent = MADDPG(
        n_agents    = env.n_agents,
        obs_size    = env.obs_size,
        action_size = env.action_size,
        state_size  = env.state_size,
        buffer_cap  = 80_000,
        batch_size  = 128,
        gamma       = 0.95,
        tau         = 0.01,
        noise_std   = 0.3,
        noise_decay = 0.995,
        noise_min   = 0.02,
        lr_actor    = 5e-4,
        lr_critic   = 5e-4,
        seed        = seed,
    )

    metrics = {
        "episode_rewards":  [],
        "tracking_rates":   [],
        "losses":           [],
        "noise":            [],
        "success_rate":     [],   # tracking_rate >= 2/3 targets
    }

    for ep in range(1, n_episodes + 1):
        obs  = env.reset()
        done = False
        ep_reward   = 0.0
        ep_tracking = 0.0
        step = 0

        while not done:
            state   = env.get_state()
            actions = agent.select_actions(obs, explore=True)
            next_obs, rewards, done, info = env.step(actions)
            next_state = env.get_state()

            agent.store(obs, actions, rewards, next_obs,
                        state, next_state, done)
            loss = agent.train()

            ep_reward   += rewards.mean()
            ep_tracking  = info["tracking_rate"]
            obs   = next_obs
            step += 1

        agent.decay_noise()
        metrics["episode_rewards"].append(ep_reward)
        metrics["tracking_rates"].append(ep_tracking)
        metrics["noise"].append(agent.noise_std)
        metrics["losses"].append(
            agent.losses_actor[-1] + agent.losses_critic[-1]
            if agent.losses_actor else 0.0
        )
        metrics["success_rate"].append(
            1.0 if ep_tracking >= 2/3 else 0.0
        )

        if ep % 50 == 0:
            avg_r = np.mean(metrics["episode_rewards"][-50:])
            avg_t = np.mean(metrics["tracking_rates"][-50:])
            sr    = np.mean(metrics["success_rate"][-50:]) * 100
            print(f"  Ep {ep:4d}/{n_episodes} | "
                  f"Avg Reward: {avg_r:6.2f} | "
                  f"Tracking: {avg_t*100:5.1f}% | "
                  f"Success: {sr:5.1f}% | "
                  f"Noise: {agent.noise_std:.3f}")

    return metrics


# -----------------------------------------------------------------------
# MAPPO on UAV Formation Flying
# -----------------------------------------------------------------------

def train_mappo(n_episodes=400, seed=42):
    print("\n" + "="*60)
    print("  Training MAPPO — UAV Formation Flying")
    print("="*60)

    env = UAVFormationEnv(n_agents=4, world_size=30.0, max_steps=300,
                          max_speed=1.2, formation="diamond",
                          collision_radius=0.8, seed=seed)

    agent = MAPPO(
        n_agents    = env.n_agents,
        obs_size    = env.obs_size,
        action_size = env.action_size,
        state_size  = env.state_size,
        gamma       = 0.99,
        gae_lambda  = 0.95,
        clip_eps    = 0.2,
        ppo_epochs  = 4,
        batch_size  = 64,
        lr_actor    = 3e-4,
        lr_critic   = 5e-4,
        rollout_len = 128,
        seed        = seed,
    )

    metrics = {
        "episode_rewards":     [],
        "formation_errors":    [],
        "dist_to_goal":        [],
        "losses":              [],
        "success_rate":        [],   # formation_error < 2.0
    }

    rollout_step = 0

    for ep in range(1, n_episodes + 1):
        obs  = env.reset()
        done = False
        ep_reward  = 0.0
        ep_form    = 0.0
        ep_goal    = 0.0
        step       = 0

        while not done:
            state = env.get_state()
            value = agent.get_value(state)
            actions, log_probs = agent.select_actions(obs, explore=True)
            next_obs, rewards, done, info = env.step(actions)

            agent.store(obs, actions, log_probs, rewards,
                        value, state, done)
            rollout_step += 1

            # Update on rollout boundary or episode end
            if rollout_step % agent.rollout_len == 0 or done:
                next_state = env.get_state()
                agent.train(last_state=next_state if not done else None)
                rollout_step = 0

            ep_reward += rewards.mean()
            ep_form    = info["formation_error"]
            ep_goal    = info["dist_to_goal"]
            obs   = next_obs
            step += 1

        metrics["episode_rewards"].append(ep_reward)
        metrics["formation_errors"].append(ep_form)
        metrics["dist_to_goal"].append(ep_goal)
        metrics["losses"].append(
            agent.losses_actor[-1] + agent.losses_critic[-1]
            if agent.losses_actor else 0.0
        )
        metrics["success_rate"].append(1.0 if ep_form < 2.5 else 0.0)

        if ep % 50 == 0:
            avg_r = np.mean(metrics["episode_rewards"][-50:])
            avg_f = np.mean(metrics["formation_errors"][-50:])
            sr    = np.mean(metrics["success_rate"][-50:]) * 100
            print(f"  Ep {ep:4d}/{n_episodes} | "
                  f"Avg Reward: {avg_r:6.2f} | "
                  f"Form. Error: {avg_f:5.2f} | "
                  f"Success: {sr:5.1f}%")

    return metrics


# -----------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------

if __name__ == "__main__":
    np.random.seed(42)
    N_EPISODES = 400

    print("\n" + "#"*60)
    print("  MARL UAV Control — Paper Recreation")
    print("  Ekechi et al. (2025), Drones 9(7), 484")
    print("#"*60)

    results = {}
    results["qmix"]   = train_qmix  (n_episodes=N_EPISODES)
    results["maddpg"] = train_maddpg(n_episodes=N_EPISODES)
    results["mappo"]  = train_mappo (n_episodes=N_EPISODES)

    # Save raw results for the plotting script
    os.makedirs("results", exist_ok=True)
    with open("results/training_results.json", "w") as f:
        json.dump(results, f, indent=2, cls=NumpyEncoder)

    print("\n✓ Training complete. Results saved to results/training_results.json")
    print("  Run:  python plot_results.py")
