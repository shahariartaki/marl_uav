"""
BiLSTM vs MLP Comparison Training Runner
==========================================
Runs 6 experiments comparing MLP and BiLSTM policy encoders
across all three MARL algorithms and UAV environments.

Usage:
    python train_bilstm.py
    python train_bilstm.py --n_episodes 200 --seed 0
"""

import sys
import os
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from envs.uav_coverage  import UAVCoverageEnv
from envs.uav_tracking  import UAVTrackingEnv
from envs.uav_formation import UAVFormationEnv
from algorithms.qmix    import QMIX
from algorithms.maddpg  import MADDPG
from algorithms.mappo   import MAPPO
from utils.bilstm       import BiLSTM, HistoryBuffer


def to_py(lst):
    return [float(x) for x in lst]


def run_qmix(n_episodes, seed, use_bilstm=False,
             hist_len=6, hidden_dim=32):
    """Train QMIX on UAV Coverage with MLP or BiLSTM encoder."""
    label = 'BiLSTM' if use_bilstm else 'MLP'
    print(f"\n  QMIX-{label} | Coverage | seed={seed}", flush=True)

    env = UAVCoverageEnv(n_agents=3, grid_size=10, n_targets=4,
                         max_steps=150, seed=seed)

    obs_size = hidden_dim * 2 if use_bilstm else env.obs_size

    agent = QMIX(
        n_agents=env.n_agents, obs_size=obs_size,
        state_size=env.state_size, n_actions=env.N_ACTIONS,
        buffer_cap=50_000, batch_size=64, gamma=0.99,
        lr=5e-4, eps_start=1.0, eps_end=0.05, eps_decay=0.995,
        target_update_freq=200, seed=seed
    )

    encoders = None
    hist_buf = None
    if use_bilstm:
        encoders = [BiLSTM(env.obs_size, hidden_dim, hidden_dim * 2,
                           hist_len, lr=5e-4, seed=seed + i)
                    for i in range(env.n_agents)]
        hist_buf = HistoryBuffer(env.n_agents, env.obs_size, hist_len)

    rewards, coverages, successes, losses, epsilons = [], [], [], [], []

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        if hist_buf:
            hist_buf.reset()
        done = False
        ep_reward = ep_coverage = 0.0

        while not done:
            state = env.get_state()

            if use_bilstm:
                hist_buf.update(obs)
                enc_obs = [encoders[i].encode(hist_buf.get_agent(i))[0]
                           for i in range(env.n_agents)]
                actions = agent.select_actions(enc_obs)
            else:
                actions = agent.select_actions(obs)

            next_obs, rews, done, info = env.step(actions)

            if use_bilstm:
                hist_buf.update(next_obs)
                enc_next = [encoders[i].encode(hist_buf.get_agent(i))[0]
                            for i in range(env.n_agents)]
                agent.store(enc_obs, actions, rews, enc_next,
                            state, env.get_state(), done)
            else:
                agent.store(obs, actions, rews, next_obs,
                            state, env.get_state(), done)

            agent.train()
            obs = next_obs
            ep_reward  += float(rews.mean())
            ep_coverage = float(info['coverage'])

        rewards.append(ep_reward)
        coverages.append(ep_coverage)
        successes.append(1.0 if ep_coverage >= 0.75 else 0.0)
        losses.append(float(agent.losses[-1]) if agent.losses else 0.0)
        epsilons.append(float(agent.eps))

        if ep % 50 == 0:
            print(f"    ep {ep:4d} | cov={np.mean(coverages[-50:]):.2f} | "
                  f"SR={np.mean(successes[-50:])*100:.1f}% | ε={agent.eps:.3f}",
                  flush=True)

    return {'rewards': to_py(rewards), 'task': to_py(coverages),
            'success': to_py(successes), 'losses': to_py(losses),
            'epsilon': to_py(epsilons)}


def run_maddpg(n_episodes, seed, use_bilstm=False,
               hist_len=6, hidden_dim=32):
    """Train MADDPG on UAV Tracking with MLP or BiLSTM encoder."""
    label = 'BiLSTM' if use_bilstm else 'MLP'
    print(f"\n  MADDPG-{label} | Tracking | seed={seed}", flush=True)

    env = UAVTrackingEnv(n_agents=4, n_targets=3, world_size=20.0,
                         max_steps=200, seed=seed)

    obs_size = hidden_dim * 2 if use_bilstm else env.obs_size

    agent = MADDPG(
        n_agents=env.n_agents, obs_size=obs_size,
        action_size=env.action_size, state_size=env.state_size,
        buffer_cap=100_000, batch_size=128, gamma=0.95,
        tau=0.01, noise_std=0.3, noise_decay=0.997,
        noise_min=0.02, lr_actor=5e-4, lr_critic=5e-4, seed=seed
    )

    encoders = None
    hist_buf = None
    if use_bilstm:
        encoders = [BiLSTM(env.obs_size, hidden_dim, hidden_dim * 2,
                           hist_len, lr=5e-4, seed=seed + i + 20)
                    for i in range(env.n_agents)]
        hist_buf = HistoryBuffer(env.n_agents, env.obs_size, hist_len)

    rewards, trackings, successes, losses, noises = [], [], [], [], []

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        if hist_buf:
            hist_buf.reset()
        done = False
        ep_reward = ep_tracking = 0.0

        while not done:
            state = env.get_state()

            if use_bilstm:
                hist_buf.update(obs)
                enc_obs = [encoders[i].encode(hist_buf.get_agent(i))[0]
                           for i in range(env.n_agents)]
                actions = agent.select_actions(enc_obs)
            else:
                actions = agent.select_actions(obs)

            next_obs, rews, done, info = env.step(actions)

            if use_bilstm:
                hist_buf.update(next_obs)
                enc_next = [encoders[i].encode(hist_buf.get_agent(i))[0]
                            for i in range(env.n_agents)]
                agent.store(enc_obs, actions, rews, enc_next,
                            state, env.get_state(), done)
            else:
                agent.store(obs, actions, rews, next_obs,
                            state, env.get_state(), done)

            agent.train()
            obs = next_obs
            ep_reward   += float(rews.mean())
            ep_tracking  = float(info['tracking_rate'])

        agent.decay_noise()
        rewards.append(ep_reward)
        trackings.append(ep_tracking)
        successes.append(1.0 if ep_tracking >= 2/3 else 0.0)
        losses.append(
            float(agent.losses_actor[-1] + agent.losses_critic[-1])
            if agent.losses_actor else 0.0
        )
        noises.append(float(agent.noise_std))

        if ep % 50 == 0:
            print(f"    ep {ep:4d} | track={np.mean(trackings[-50:]):.2f} | "
                  f"SR={np.mean(successes[-50:])*100:.1f}% | σ={agent.noise_std:.3f}",
                  flush=True)

    return {'rewards': to_py(rewards), 'task': to_py(trackings),
            'success': to_py(successes), 'losses': to_py(losses),
            'noise': to_py(noises)}


def run_mappo(n_episodes, seed, use_bilstm=False,
              hist_len=6, hidden_dim=32):
    """Train MAPPO on UAV Formation with MLP or BiLSTM encoder."""
    label = 'BiLSTM' if use_bilstm else 'MLP'
    print(f"\n  MAPPO-{label} | Formation | seed={seed}", flush=True)

    env = UAVFormationEnv(n_agents=4, world_size=30.0, max_steps=300,
                          seed=seed)

    obs_size = hidden_dim * 2 if use_bilstm else env.obs_size

    agent = MAPPO(
        n_agents=env.n_agents, obs_size=obs_size,
        action_size=env.action_size, state_size=env.state_size,
        gamma=0.99, gae_lambda=0.95, clip_eps=0.2,
        ppo_epochs=4, batch_size=64, lr_actor=3e-4, lr_critic=5e-4,
        rollout_len=128, seed=seed
    )

    encoders = None
    hist_buf = None
    if use_bilstm:
        encoders = [BiLSTM(env.obs_size, hidden_dim, hidden_dim * 2,
                           hist_len, lr=3e-4, seed=seed + i + 40)
                    for i in range(env.n_agents)]
        hist_buf = HistoryBuffer(env.n_agents, env.obs_size, hist_len)

    rewards, form_errors, successes, losses = [], [], [], []
    rollout_step = 0

    for ep in range(1, n_episodes + 1):
        obs = env.reset()
        if hist_buf:
            hist_buf.reset()
        done = False
        ep_reward = ep_form = 0.0

        while not done:
            state = env.get_state()
            value = agent.get_value(state)

            if use_bilstm:
                hist_buf.update(obs)
                enc_obs = [encoders[i].encode(hist_buf.get_agent(i))[0]
                           for i in range(env.n_agents)]
                actions, log_probs = agent.select_actions(enc_obs)
            else:
                actions, log_probs = agent.select_actions(obs)
                enc_obs = obs

            next_obs, rews, done, info = env.step(actions)

            agent.store(enc_obs, actions, log_probs, rews,
                        value, state, done)
            rollout_step += 1

            if rollout_step % agent.rollout_len == 0 or done:
                next_state = env.get_state()
                agent.train(last_state=next_state if not done else None)
                rollout_step = 0

            obs = next_obs
            ep_reward += float(rews.mean())
            ep_form    = float(info['formation_error'])

        rewards.append(ep_reward)
        form_errors.append(ep_form)
        successes.append(1.0 if ep_form < 2.5 else 0.0)
        losses.append(
            float(agent.losses_actor[-1] + agent.losses_critic[-1])
            if agent.losses_actor else 0.0
        )

        if ep % 50 == 0:
            print(f"    ep {ep:4d} | form_err={np.mean(form_errors[-50:]):.2f} | "
                  f"SR={np.mean(successes[-50:])*100:.1f}%",
                  flush=True)

    return {'rewards': to_py(rewards), 'task': to_py(form_errors),
            'success': to_py(successes), 'losses': to_py(losses)}


# ── Entry point ────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--n_episodes', type=int, default=200)
    parser.add_argument('--seed',       type=int, default=42)
    parser.add_argument('--hist_len',   type=int, default=6)
    parser.add_argument('--hidden_dim', type=int, default=32)
    args = parser.parse_args()

    np.random.seed(args.seed)

    print("\n" + "="*60)
    print("  BiLSTM vs MLP — Comparative Training")
    print(f"  Episodes: {args.n_episodes}  Seed: {args.seed}")
    print(f"  BiLSTM: H={args.hist_len}, hidden={args.hidden_dim}")
    print("="*60)

    results = {}

    # ── QMIX ──────────────────────────────────────────────────────────
    results['qmix'] = {
        'mlp':    run_qmix(args.n_episodes, args.seed, use_bilstm=False,
                           hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'bilstm': run_qmix(args.n_episodes, args.seed, use_bilstm=True,
                           hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'env': 'UAV Coverage', 'task_label': 'Coverage Rate',
        'lower_better': False
    }

    # ── MADDPG ────────────────────────────────────────────────────────
    results['maddpg'] = {
        'mlp':    run_maddpg(args.n_episodes, args.seed, use_bilstm=False,
                             hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'bilstm': run_maddpg(args.n_episodes, args.seed, use_bilstm=True,
                             hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'env': 'UAV Target Tracking', 'task_label': 'Tracking Rate',
        'lower_better': False
    }

    # ── MAPPO ─────────────────────────────────────────────────────────
    results['mappo'] = {
        'mlp':    run_mappo(args.n_episodes, args.seed, use_bilstm=False,
                            hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'bilstm': run_mappo(args.n_episodes, args.seed, use_bilstm=True,
                            hist_len=args.hist_len, hidden_dim=args.hidden_dim),
        'env': 'UAV Formation Flying', 'task_label': 'Formation Error',
        'lower_better': True
    }

    os.makedirs('results', exist_ok=True)
    out_path = f'results/bilstm_results_seed{args.seed}.json'
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✓ Done. Results saved to {out_path}")
    print("  Run: python plot_results.py  to regenerate all figures")
