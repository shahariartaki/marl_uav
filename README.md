# MARL UAV Swarm Control — Complete Research Codebase

> **"Multi-Agent Reinforcement Learning for Autonomous UAV Swarm Control:
> Implementation, Deep Empirical Analysis, and a Novel Research Agenda"**

Pure NumPy implementation of QMIX, MADDPG, MAPPO, and BiLSTM for UAV swarm control.
**Zero framework dependencies** — only `numpy` and `matplotlib` required.

---

## 📁 Project Structure

```
marl_uav/
│
├── envs/                        # UAV simulation environments
│   ├── uav_coverage.py          # Grid-based surveillance (QMIX)
│   ├── uav_tracking.py          # Continuous target tracking (MADDPG)
│   └── uav_formation.py         # Formation flying (MAPPO)
│
├── algorithms/                  # MARL algorithm implementations
│   ├── qmix.py                  # QMIX with monotonic mixing network
│   ├── maddpg.py                # MADDPG with centralised critics
│   └── mappo.py                 # MAPPO with shared critic + GAE
│
├── utils/                       # Shared infrastructure
│   ├── nn.py                    # MLP + Adam optimiser (pure NumPy)
│   ├── replay_buffer.py         # Off-policy + on-policy buffers
│   └── bilstm.py                # BiLSTM encoder + history buffer
│
├── train.py                     # Main training runner (MLP variants)
├── train_bilstm.py              # BiLSTM vs MLP comparison runner
├── plot_results.py              # Generate all 24 figures
│
└── results/
    ├── training_results.json    # MLP training data
    ├── bilstm_results.json      # BiLSTM vs MLP comparison data
    └── plots/                   # All 24 generated figures
```

---

## 🚀 Quick Start

### Requirements
```bash
pip install numpy matplotlib
```

### Run MLP training (QMIX + MADDPG + MAPPO)
```bash
python train.py
```
Trains 400 episodes per algorithm. Results saved to `results/training_results.json`.

### Run BiLSTM vs MLP comparison
```bash
python train_bilstm.py
```
Runs 6 experiments (MLP vs BiLSTM × 3 algorithms). Results saved to `results/bilstm_results.json`.

### Generate all plots
```bash
python plot_results.py
```
Generates all 24 figures in `results/plots/`.

### Multi-seed experiments (for Q1 publication)
```bash
for seed in 0 1 2 3 4; do
    python train.py --seed $seed --n_episodes 400
done
```

---

## 🧠 Algorithms

### QMIX (Value-Based)
- **File**: `algorithms/qmix.py`
- **Task**: UAV Coverage (discrete grid, 8×8, 3 targets)
- **Key**: Monotonic mixing network (∂Q_tot/∂Q_i ≥ 0)
- **Exploration**: ε-greedy (ε: 1.0 → 0.05)
- **Buffer**: Replay buffer (capacity 50K, batch 64)

### MADDPG (Policy-Based, Off-Policy)
- **File**: `algorithms/maddpg.py`
- **Task**: UAV Target Tracking (continuous 2D, 3 targets)
- **Key**: Deterministic actors + centralised critics, Polyak τ=0.01
- **Exploration**: Gaussian noise (σ: 0.3 → 0.02)
- **Buffer**: Replay buffer (capacity 100K, batch 128)

### MAPPO (Policy-Based, On-Policy)
- **File**: `algorithms/mappo.py`
- **Task**: UAV Formation Flying (diamond formation + goal nav)
- **Key**: Shared V(s) critic, GAE (γ=0.99, λ=0.95), PPO clip ε=0.2
- **Rollout**: 128 steps, 4 PPO epochs, batch 64

### BiLSTM Encoder
- **File**: `utils/bilstm.py`
- **Architecture**: Forward LSTM + Backward LSTM → concat → linear projection
- **History**: H=6 timestep rolling buffer per agent
- **Hidden dim**: d_h=32, output dim: 64

---

## 🌍 Environments

| Environment | Agents | Action Space | Obs Size | State Size | Task |
|-------------|--------|--------------|----------|------------|------|
| UAV Coverage | 3 | Discrete (5) | 147 | 18 | Cover 4 targets on 10×10 grid |
| UAV Tracking | 4 | Continuous (2D) | 18 | 28 | Track 3 moving targets |
| UAV Formation | 4 | Continuous (2D) | 20 | 26 | Diamond formation + goal nav |

---

## 📊 Key Results

### MLP Baselines (120 episodes)
| Algorithm | Task Metric | Success Rate | NPI |
|-----------|-------------|--------------|-----|
| QMIX | Coverage: 51.7% | 15.0% | 0.113 |
| MADDPG | Tracking: 0.0% | 0.0% | −0.039 |
| MAPPO | Form. Error: 12.99 | 0.0% | 0.085 |

### BiLSTM vs MLP (80 episodes)
| Setting | MLP | BiLSTM | Winner |
|---------|-----|--------|--------|
| QMIX Coverage | 35.0% | 28.3% | **MLP +23.5%** |
| MADDPG NPI | −0.181 | −0.085 | **BiLSTM +53%** |
| MAPPO Reward | −1.11 | +1.34 | **BiLSTM +221%** |
| MAPPO Form. Error | 11.58 | 13.44 | **MLP −16% error** |

### 14 Empirical Findings
See paper for full analysis. Key findings:
- **F1**: 3-phase learning structure (inflections: QMIX ep.48, MAPPO ep.70, MADDPG ep.110)
- **F3**: Reward-task decoupling — MADDPG r=0.11, MAPPO r=0.08
- **F4**: MAPPO variance collapse 79.4% Q1→Q4
- **F8**: Non-Stationarity Index (NSI) first quantified in MARL UAV training
- **F10**: MADDPG collapses beyond N=8 agents; MAPPO retains 49% at N=20

---

## 📈 Generated Figures (24 total)

| Fig | Description |
|-----|-------------|
| 01–07 | Original training results (learning curves, metrics, losses, dashboard) |
| 08 | Three-phase learning structure |
| 09 | Exploration efficiency analysis |
| 10 | Reward-task metric correlation |
| 11 | Stability and resilience analysis |
| 12 | Sample efficiency curves |
| 13 | Loss-performance coupling |
| 14 | Holistic algorithm comparison |
| 15 | Non-Stationarity Index (NSI) |
| 16 | Credit assignment and role specialisation |
| 17 | Scalability projection (N=2 to N=20) |
| 18 | Curriculum learning simulation |
| 19 | Reward shaping sensitivity analysis |
| 20 | Research roadmap diagram |
| 21 | Algorithm decision framework |
| 22 | BiLSTM vs MLP learning curves |
| 23 | BiLSTM comprehensive dashboard |
| 24 | BiLSTM architecture comparison |

---

## 🎯 Target Journal

**IEEE Robotics and Automation Letters (RA-L)**
- Impact Factor: 6.27 (Q1)
- Acceptance rate: ~30%
- Submission: https://ras.papercept.net

See `Q1_Journal_Submission_Guide.docx` for full strategy.

---

## 📚 Citation

If you use this code, please cite:

```bibtex
@article{your_paper_2025,
  title={Multi-Agent Reinforcement Learning for Autonomous UAV Swarm Control:
         Implementation, Deep Empirical Analysis, and a Novel Research Agenda},
  author={Your Name},
  journal={IEEE Robotics and Automation Letters},
  year={2025},
  note={Under Review}
}

@article{ekechi2025survey,
  title={A Survey on UAV Control with Multi-Agent Reinforcement Learning},
  author={Ekechi, Chijioke C. and Elfouly, Tarek and Alouani, Ali and Khattab, Tamer},
  journal={Drones},
  volume={9},
  number={7},
  pages={484},
  year={2025}
}
```

---

## 🔧 Extending the Code

### Add a new environment
```python
# Create envs/uav_your_task.py
class UAVYourTaskEnv:
    def __init__(self, n_agents, ...):
        self.obs_size = ...    # per-agent observation size
        self.state_size = ...  # global state size
        self.N_ACTIONS = ...   # for discrete; or self.action_size for continuous

    def reset(self): ...       # returns list of obs per agent
    def step(self, actions): ...  # returns obs, rewards, done, info
    def get_state(self): ...   # returns global state vector
```

### Add BiLSTM to any algorithm
```python
from utils.bilstm import BiLSTM, HistoryBuffer

# Wrap any algorithm with BiLSTM encoder
bilstm = [BiLSTM(obs_size, hidden_dim=32, output_dim=64, history_len=6)
          for _ in range(n_agents)]
history = HistoryBuffer(n_agents, obs_size, history_len=6)

# In training loop:
history.update(obs)
encoded_obs = [bilstm[i].encode(history.get_agent(i))[0] for i in range(n_agents)]
actions = agent.select_actions(encoded_obs)  # use encoded obs instead of raw
```

### Run with more seeds
```python
import subprocess
for seed in range(5):
    subprocess.run(['python', 'train.py', f'--seed={seed}'])
```

---

## ⚡ Performance Notes

- All code runs on **CPU only** (pure NumPy)
- 400 episodes ≈ 15–30 min on modern CPU
- For GPU acceleration: replace NumPy ops with PyTorch tensors
- Memory usage: ~200MB peak for all 3 algorithms simultaneously

---

## 📄 License

MIT License — free to use, modify, and distribute with attribution.
