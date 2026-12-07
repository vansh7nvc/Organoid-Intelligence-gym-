<div align="center">

# 🧠 OrganoidEnv

**An Open, Ablatable Spiking Reinforcement Learning Testbed & Interactive 3D Neural Workbench**

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24922148.svg)](https://doi.org/10.5281/zenodo.24922148)
[![Release](https://img.shields.io/github/v/release/vansh7nvc/Organoid-Intelligence-gym-?color=0ea5e9&label=Release)](https://github.com/vansh7nvc/Organoid-Intelligence-gym-/releases/tag/v1.2.3)
[![CI Status](https://github.com/vansh7nvc/Organoid-Intelligence-gym-/actions/workflows/ci.yml/badge.svg)](https://github.com/vansh7nvc/Organoid-Intelligence-gym-/actions/workflows/ci.yml)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/vansh7nvc/Organoid-Intelligence-gym-/blob/main/notebooks/colab_gpu_training.ipynb)
[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Brian2](https://img.shields.io/badge/Brian2-v2.8%2B-FF6F00)](https://brian2.readthedocs.io/)
[![Gymnasium](https://img.shields.io/badge/Gymnasium-v0.29%2B-008080)](https://gymnasium.farama.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-v2.0%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-22c55e.svg)](LICENSE)

<p>
  <a href="#-live-closed-loop-demo">Live Demo</a> &nbsp;•&nbsp;
  <a href="#-system-architecture">Architecture</a> &nbsp;•&nbsp;
  <a href="#-environment-specification">Environment</a> &nbsp;•&nbsp;
  <a href="#-biophysical--homeostatic-mechanisms">Biophysics</a> &nbsp;•&nbsp;
  <a href="#-interactive-3d-web-workbench">3D Workbench</a> &nbsp;•&nbsp;
  <a href="#-quick-start-docker--testing">Quick Start</a> &nbsp;•&nbsp;
  <a href="#-citation">Citation</a>
</p>

</div>

---

## ✨ At a Glance

| ⚡ C99 Accelerated Kernel | 🧬 500-Neuron Connectome | 🔬 Single-Flag Ablations | 🌐 3D WebGL Workbench |
| :--- | :--- | :--- | :--- |
| Native `_snn_kernel.c` with lazy trace decay; **$191.3\times$ speedup** over pure Brian2 ($|\Delta v| \le 1.42 \times 10^{-14}\text{ mV}$) | **80% RS Excitatory / 20% FS Inhibitory** (Dale's Law) across Encoder, Core, Ring, and 4 Motor Lobes | Toggle metabolism ($E$), GAR stabilizer, dual-trace plasticity, and pruning independently | Real-time **FastAPI + WebSocket + Three.js** 3D connectome, spike raster, and live parameter probes |

> **OrganoidEnv** is a fast, deterministic, Gymnasium-compatible closed-loop spiking neural network (SNN) testbed designed for studying how metabolic exhaustion, global homeostatic regulation, and multi-timescale synaptic plasticity shape closed-loop reinforcement learning.

---

## 🎬 Live Closed-Loop Demo

<div align="center">
  <img src="docs/assets/organoidenv_demo.gif" width="92%" alt="OrganoidEnv Closed-Loop 3D Connectome, 2D Arena, Spike Raster, and Energy Fatigue Demo">
  <br>
  <sub>
    <b>Stage-4 Closed-Loop Episode (100 ms control steps)</b> — Simultaneous 3D 500-neuron connectome activity, 2D obstacle arena, 500-neuron spike raster, and population firing rate vs. energy reserve <i>E(t)</i>.
    <br>
    🎥 Full recording: <a href="docs/assets/organoidenv_demo.mp4"><code>docs/assets/organoidenv_demo.mp4</code></a>
  </sub>
</div>

---

## 🏗 System Architecture

```mermaid
flowchart LR
    classDef env fill:#0f172a,stroke:#38bdf8,stroke-width:1.5px,color:#f8fafc
    classDef ctrl fill:#1e1b4b,stroke:#a78bfa,stroke-width:1.5px,color:#f8fafc
    classDef snn fill:#064e3b,stroke:#34d399,stroke-width:1.5px,color:#f8fafc
    classDef reg fill:#451a03,stroke:#f59e0b,stroke-width:1.5px,color:#f8fafc

    subgraph ENV["2D Navigation Environment ([0, 1]^2)"]
        Arena["Cursor, Target & Obstacles<br/>Stages 1-4 + 5 Topologies"]
        Obs["21D Observation Vector<br/>10D Neural + 11D Spatial/Prox/Vel"]
        Rew["Reward Signal R_t<br/>Goal +50 | Shaping | Collision -15"]
    end
    class Arena,Obs,Rew env

    subgraph CTRL["Outer RL Controller (D3QN / PPO / Manual)"]
        Agent["Policy Network<br/>(NoisyNet + PER + HER / Heuristic)"]
        Act["Discrete Action a_t in {0..7}<br/>8 Cardinal & Diagonal Drives"]
    end
    class Agent,Act ctrl

    subgraph SNN["500-Neuron Organoid-Inspired SNN (C99 Kernel, dt = 0.1 ms)"]
        Enc["Top-k Sparse Encoder (0-255)<br/>256 RS Exc, k=26 active (~10.2%)"]
        Hid["Hidden Core (256-299)<br/>44 Recurrent RS Exc"]
        Inh["FS Inhibitory Ring (300-399)<br/>100 Fast-Spiking Interneurons"]
        Mot["4 Motor Lobes (400-499)<br/>Up / Down / Left / Right (4x25)"]
    end
    class Enc,Hid,Inh,Mot snn

    subgraph REG["Biophysical & Homeostatic Mechanisms"]
        Met["Energy-Fatigue Variable E in [-0.1, 1.0]<br/>K_ATP Clamp + Analytic Ceiling 12 Hz"]
        GAR["Tri-State GAR (100 ms Window)<br/>Coma Kick (<50) | Seizure Clamp (>5000)"]
        Plast["Presynaptic Dual-Trace Plasticity<br/>tau1 = 100 ms, tau2 = 2500 ms"]
    end
    class Met,GAR,Plast reg

    Arena --> Obs
    Obs -->|"21D State"| Agent
    Obs -->|"Top-k Drive"| Enc
    Agent --> Act
    Act -->|"Quadrant Current"| Mot
    Enc --> Hid
    Hid <--> Inh
    Hid --> Mot
    Mot -->|"dx, dy = 0.05*(N_pos - N_neg)"| Arena
    Arena --> Rew
    Rew -->|"TD Error"| Agent
    Rew -->|"Reward Modulation"| Plast
    Plast -.->|"Delta w"| SNN
    Met -.->|"Spike Cost Delta_E"| SNN
    GAR -.->|"Activity Guardrail"| SNN
```

---

## 🧩 Environment Specification

### 1. Observation Space — `Box(low=-1, high=2, shape=(21,), dtype=float32)`

| Slice | Dims | Signal | Range | Description |
| :--- | :---: | :--- | :---: | :--- |
| `obs[0:10]` | `10` | **Neural Readout** | `[0, 2]` | Normalized population firing-rate channels from the SNN |
| `obs[10:12]` | `2` | **Cursor Position** | `[0, 1]` | Current `(x, y)` coordinates inside the normalized 2D arena |
| `obs[12:14]` | `2` | **Target Position** | `[0, 1]` | Active goal `(tx, ty)` coordinates |
| `obs[14]` | `1` | **Context Flag** | `{0, 1}` | Active target index for dual-target context switching |
| `obs[15:19]` | `4` | **Proximity Sensors** | `[0, 1]` | North, South, West, and East obstacle distance sensors |
| `obs[19:21]` | `2` | **Cursor Velocity** | `[-1, 1]` | Instantaneous `(vx, vy)` displacement components |

### 2. Action Space — `Discrete(8)`

Each action injects depolarizing drive into the corresponding motor quadrant(s), and net cursor displacement is computed directly from motor spike counts over the `100 ms` control window:

$$\Delta x = 0.05\,(N_{\mathrm{right}} - N_{\mathrm{left}}), \qquad \Delta y = 0.05\,(N_{\mathrm{up}} - N_{\mathrm{down}})$$

| Action ID | Direction | Motor Lobes Stimulated |
| :---: | :--- | :--- |
| `0` / `1` / `2` / `3` | **Cardinal**: `Up` / `Down` / `Left` / `Right` | Single target quadrant (`25` RS neurons) |
| `4` / `5` / `6` / `7` | **Diagonal**: `Up-Right` / `Up-Left` / `Down-Right` / `Down-Left` | Paired orthogonal quadrants (`50` RS neurons) |

### 3. 500-Neuron Compartmental Anatomy

| Compartment | Neuron Indices | Count | Cell Type | Functional Role |
| :--- | :---: | :---: | :--- | :--- |
| **Sparse Encoder** | `0–255` | `256` | Regular-Spiking (RS) Exc | Top-$k$ ($k=26$, $\approx 10.2\%$ active) sensory expansion |
| **Hidden Core** | `256–299` | `44` | Regular-Spiking (RS) Exc | Recurrent spatiotemporal state integration |
| **Inhibitory Ring** | `300–399` | `100` | Fast-Spiking (FS) Inh | Recurrent E/I feedback & seizure suppression |
| **Motor Quadrants** | `400–499` | `100` | Regular-Spiking (RS) Exc | `4 × 25` readout clusters (`Up`, `Down`, `Left`, `Right`) |

### 4. Curriculum Stages, Topologies & Reward Shaping

| Stage | Goal Radius | Arena Configuration |
| :---: | :---: | :--- |
| **Stage 1** | `0.15` | Open arena (basic sensorimotor alignment) |
| **Stage 2** | `0.10` | Static circular (`pos=[0.5, 0.5], r=0.15`) + rectangular (`[0.2, 0.3, 0.4, 0.8]`) obstacles |
| **Stage 3** | `0.10` | Dual-target context switching (`[0.8, 0.8]` $\leftrightarrow$ `[0.2, 0.2]`) |
| **Stage 4** | `0.05` | Full-precision navigation + 5 evaluation topologies (`T0_nominal` through `T4_tight_corridor`) |

<details>
<summary><b>Reward Shaping Breakdown (click to expand)</b></summary>

| Signal | Value | Trigger Condition |
| :--- | :---: | :--- |
| **Goal Reached** | `+50.0` | `dist < goal_radius` |
| **Proximity Bonus** | `+5.0` / `+1.0` | `dist < 0.15` / `dist < 0.30` |
| **Potential Progress** | `10.0 * (0.99 * (-dist) - (-prev_dist))` | Every step (dense shaping) |
| **Waypoints & Exploration** | `+5.0` / `+0.5` / `+1.0` | Halfway waypoint / newly visited grid cell / near-obstacle clearance |
| **Step / Wall / Collision** | `-0.05` / `-3.0` / `-15.0` | Per step / arena boundary contact / obstacle impact |

</details>

---

## 🔬 Biophysical & Homeostatic Mechanisms

1. **Energy-Constrained Izhikevich Neurons ($E$)**
   $$\frac{dv}{dt} = \mathbb{I}[E>0]\!\left(0.04v^2 + 5v + 140 - u + I\right) + \mathbb{I}[E\le 0]\!\left(\frac{-80 - v}{0.5\text{ ms}}\right), \qquad \frac{dE}{dt} = \frac{1 - E}{\tau_{\mathrm{rec}}}$$
   Each spike ($v \ge 30\text{ mV}$, $E > 0$) deducts $\Delta_E = 0.1$ ($\tau_{\mathrm{rec,exc}} = 1000\text{ ms}$, $\tau_{\mathrm{rec,inh}} = 500\text{ ms}$), establishing an analytic steady-state firing ceiling $f_{\max} = 1 / (\Delta_E \tau_{\mathrm{rec}})$ ($10.0\text{ Hz}$ Exc, $20.0\text{ Hz}$ Inh, $12.0\text{ Hz}$ population-weighted).

2. **Tri-State Global Activity Regulator (GAR)**
   Monitors population spikes $N_{\mathrm{recent}}$ over a $100\text{ ms}$ sliding window:
   - **NaN / Inf Guard**: Automatic state sanitization and reset.
   - **Coma Kick** ($N_{\mathrm{recent}} < 50$, $<1.0\text{ Hz}$): Injects $5.0 \cdot \mathcal{U}(0, 1)$ exploratory background current.
   - **Seizure Clamp** ($N_{\mathrm{recent}} > 5000$, $>100.0\text{ Hz}$): Silences excitatory drive and potentiates FS inhibition.

3. **Presynaptic Dual-Trace Three-Factor Plasticity**
   $$\Delta w_{ij} = \eta_{\mathrm{DA}}\, R_t \left(\mathrm{Trace1}_{ij} + 0.5\,\mathrm{Trace2}_{ij}\right), \qquad \tau_1 = 100\text{ ms}, \quad \tau_2 = 2500\text{ ms}$$

4. **Native C99 Integration Kernel (`_snn_kernel.c`)**
   Compiles automatically on Linux, Windows, and macOS with lazy exponential trace decay, matching Brian2 subthreshold integration within $1.42 \times 10^{-14}\text{ mV}$ at $\sim 191\times$ speedup.

### Single-Flag Ablation Controls

| Flag | Default | Mechanism Controlled |
| :--- | :---: | :--- |
| `use_metabolism` | `True` | Energy-fatigue variable $E \in [-0.1, 1.0]$ and $\mathrm{K}_{\mathrm{ATP}}$ hyperpolarizing clamp |
| `use_stabilizer` | `True` | Tri-state Global Activity Regulator (Coma Kick & Seizure Clamp) |
| `use_plasticity` | `True` | Reward-modulated three-factor synaptic updates ($\Delta w$) |
| `use_dual_trace` | `True` | Fast ($100\text{ ms}$) + slow ($2500\text{ ms}$) eligibility traces |
| `use_pruning` | `True` | Periodic weak-weight synaptic pruning |

---

## 🌐 Interactive 3D Web Workbench

Launch the browser-based **3D Organoid Workbench** (`organoid_rl/platform/`) powered by **FastAPI + WebSocket + Three.js + Motion**:

```bash
pip install -e ".[platform]"
python scripts/launch_platform.py --port 8000
```

- **3D Cortical Organoid Connectome (`Three.js` WebGL)**: Real-time 500-neuron 3D orbital visualization driven via WebSocket (`/api/ws/sim`) with `OrbitControls` and compartment spike flashes.
- **Live Single-Flag Ablations & Probes**: Toggle any biophysical flag, adjust $\Delta_E$, switch curriculum stages (`1–4`) or topologies (`T0–T4`) in real time, or inject `+25` directional probes.
- **Multi-Session Architecture**: Isolated per-user `SimulationSession` instances managed by a thread-safe `SessionManager` (`max_sessions=32`, TTL eviction) with non-blocking `asyncio.to_thread` stepping.

---

## 🚀 Quick Start, Docker & Testing

### 1. Local Installation

```bash
git clone https://github.com/vansh7nvc/Organoid-Intelligence-gym-.git
cd Organoid-Intelligence-gym-
pip install -e ".[dev,platform]"
```

### 2. Python Gymnasium API

```python
from organoid_rl import OrganoidEnv

env = OrganoidEnv(
    use_metabolism=True,   # Energy-fatigue variable E
    use_stabilizer=True,   # Tri-state Global Activity Regulator (GAR)
    use_plasticity=True,   # Presynaptic dual-trace three-factor rule
    use_dual_trace=True,   # 100 ms + 2500 ms traces
    use_pruning=True,      # Periodic weak-weight pruning
    seed=42,
)

obs, info = env.reset(seed=42)
for _ in range(80):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    if terminated or truncated:
        obs, info = env.reset(options={"preserve_weights": True})
```

### 3. Docker & Reproducibility Verification

```bash
# Launch interactive 3D platform in Docker (http://127.0.0.1:8000)
docker compose up platform

# Run full headless reproducibility & test suite in Docker
docker compose --profile verify run reproduce

# Or verify locally:
pytest tests/ -v
python scripts/verify_reproducibility.py
```

---

## 📁 Repository Structure

```text
Organoid-Intelligence-gym-/
├── organoid_rl/
│   ├── environment/               # OrganoidEnv, C99 kernel (_snn_kernel.c), GAR, neurons, rewards
│   ├── agents/                    # D3QN (NoisyNet + PER + HER), MLP-DQN, SB3 PPO, Random
│   ├── platform/                  # Multi-session FastAPI + WebSocket server & Three.js + Motion UI
│   └── utils/                     # Deterministic 12-key checkpointing & seeding
├── scripts/
│   ├── launch_platform.py         # Launch interactive 3D workbench (http://127.0.0.1:8000)
│   ├── run_benchmarks_parallel.py # Parallel multi-seed benchmark & ablation runner
│   ├── run_stability_sweep.py     # 4-mode 2D stability phase sweep
│   ├── analyze_benchmarks.py      # Non-parametric IQM, bootstrap CIs, FDR, branching, Fano
│   ├── generate_demo_video.py     # Generates docs/assets/organoidenv_demo.{gif,mp4}
│   └── verify_reproducibility.py  # Determinism, C99 kernel & multi-session isolation checks
├── results/benchmarks/            # Cached benchmark CSVs, telemetry, sweeps, stats_summary.json
├── tests/                         # Unit, biophysical, adversarial, and platform API test suites
├── docs/
│   ├── assets/                    # Demo GIF & MP4 video
│   ├── architecture_flow.mmd      # Architecture Mermaid source
│   └── architecture_flow.tex      # Architecture TikZ source
├── examples/                      # Quickstart, evaluation, and ablation examples
├── .zenodo.json                   # Zenodo archival metadata
├── CITATION.cff                   # Machine-readable citation metadata
├── Dockerfile & docker-compose.yml# Containerized platform & reproducible test runner
├── pyproject.toml                 # Package metadata & optional extras
└── README.md
```

---

## 📚 Citation

If you use **OrganoidEnv** in your research, please cite it using the Zenodo archive:

```bibtex
@software{sharma_organoidenv_2026,
  author       = {Sharma, Vansh and Jain, Priyanshi},
  title        = {{OrganoidEnv: An Open, Ablatable Spiking Testbed for Studying Metabolic and Homeostatic Constraints in Organoid-Inspired Closed-Loop Reinforcement Learning}},
  year         = {2026},
  version      = {v1.2.3},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.24922148},
  url          = {https://doi.org/10.5281/zenodo.24922148}
}
```

---

## 📄 License

Distributed under the **MIT License**. See [`LICENSE`](LICENSE) for details.
