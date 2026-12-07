---
title: 'OrganoidEnv: An Open, Ablatable Spiking Testbed for Studying Metabolic and Homeostatic Constraints in Organoid-Inspired Closed-Loop Reinforcement Learning'
tags:
  - Python
  - C
  - reinforcement learning
  - spiking neural networks
  - computational neuroscience
  - organoid intelligence
  - brian2
  - gymnasium
authors:
  - name: Vansh Sharma
    orcid: 0009-0000-4805-8816
    corresponding: true
    affiliation: 1
  - name: Priyanshi Jain
    affiliation: 1
affiliations:
  - name: School of Engineering & Technology, Vivekananda Institute of Professional Studies - Technical Campus, AU-Block (Outer Ring Road), Pitampura, Delhi-110034, India
    index: 1
date: 7 December 2026
bibliography: paper.bib
---

# Summary

**OrganoidEnv** is an open-source, deterministic, Gymnasium-compatible [@towers2024gymnasium] reinforcement learning (RL) testbed designed to study how metabolic exhaustion, global homeostatic regulation, and multi-timescale synaptic plasticity govern closed-loop spiking neural networks (SNNs). The environment couples a 500-neuron organoid-inspired recurrent spiking network—respecting Dale's law with an 80% regular-spiking (RS) excitatory / 20% fast-spiking (FS) inhibitory split [@izhikevich2003simple]—to a continuous 2D navigation arena across four curriculum stages and five obstacle topologies.

To make multi-seed RL ablation studies computationally practical, `OrganoidEnv` pairs a Brian2 [@stimberg2019brian] reference backend with a native C99 integration kernel (`_snn_kernel.c`) that uses lazy exponential trace decay to achieve a $191.3\times$ speedup over pure Brian2 while matching subthreshold membrane integration within $|\Delta v| \le 1.42 \times 10^{-14}\text{ mV}$. Beyond headless benchmarking, the package includes an interactive **3D Neuro-RL Workbench** built on FastAPI, WebSockets, and Three.js, enabling researchers to inspect 3D connectome activity, spike rasters, and energy reserves while toggling biophysical mechanisms in real time.

# Statement of Need

Biological neural cultures and brain organoids operating in closed-loop environments—such as *in vitro* closed-loop stimulation experiments [@kagan2022vitro]—must maintain stable firing regimes under strict metabolic budgets, avoiding both quiescent collapse ("coma") and runaway hyperexcitability ("seizure"). In contrast, standard RL benchmarks typically abstract away biophysical constraints, making it difficult to isolate how individual homeostatic or metabolic mechanisms affect closed-loop control, sample efficiency, and stability.

`OrganoidEnv` bridges this gap by providing a fast, reproducible, **single-flag-ablatable** testbed. Researchers can independently enable or disable metabolic fatigue, global activity stabilization, reward-modulated plasticity, dual eligibility traces, and synaptic pruning without modifying environment code or reward definitions, enabling controlled ablation studies and phase-stability sweeps across random seeds and hardware platforms.

# State of the Field

General-purpose spiking simulators such as Brian2 [@stimberg2019brian] offer expressive equation-based modeling for computational neuroscience, while Gymnasium [@towers2024gymnasium] and PyTorch [@paszke2019pytorch] standardize RL environment interfaces and policy training. However, integrating equation-level SNN dynamics into closed-loop RL benchmarks often incurs prohibitive simulation overhead when running long horizons or multi-seed hyperparameter sweeps, and rarely exposes standardized, orthogonal toggles for organoid-inspired metabolic exhaustion and tri-state homeostatic guardrails. `OrganoidEnv` builds directly on Brian2 and Gymnasium while supplying a drop-in C99 kernel, deterministic 12-key checkpointing, and a multi-session 3D web workbench tailored specifically for biophysical RL ablations.

# Software Design

`OrganoidEnv` follows a modular architecture separating the biophysical SNN substrate, the 2D navigation task, RL agents, and the interactive visualization platform:

- **Compartmental SNN Substrate (`organoid_rl/environment/`)**: Models 500 Izhikevich neurons partitioned into a 256-neuron Top-$k$ sparse sensory encoder ($k=26$), a 44-neuron recurrent hidden core, a 100-neuron FS inhibitory ring, and four 25-neuron directional motor lobes (`Up`, `Down`, `Left`, `Right`).
- **Biophysical & Homeostatic Mechanisms**:
  1. *Energy-Fatigue Variable ($E \in [-0.1, 1.0]$)*: Deducts $\Delta_E = 0.1$ per spike with $\mathrm{K}_{\mathrm{ATP}}$-like hyperpolarizing exhaustion clamp and exponential recovery ($\tau_{\mathrm{rec,exc}} = 1000\text{ ms}$, $\tau_{\mathrm{rec,inh}} = 500\text{ ms}$), establishing an analytic population ceiling of $12.0\text{ Hz}$.
  2. *Tri-State Global Activity Regulator (GAR)*: Monitors $100\text{ ms}$ spike counts to sanitize NaN/Inf states, inject exploratory drive during quiescence ($<50$ spikes / $100\text{ ms}$), and clamp runaway excitation ($>5000$ spikes / $100\text{ ms}$).
  3. *Presynaptic Dual-Trace Plasticity*: Combines fast ($\tau_1 = 100\text{ ms}$) and slow ($\tau_2 = 2500\text{ ms}$) eligibility traces modulated by scalar step reward $R_t$.
- **Single-Flag Ablation API**: All core mechanisms are controlled independently via constructor flags (`use_metabolism`, `use_stabilizer`, `use_plasticity`, `use_dual_trace`, `use_pruning`) on `OrganoidEnv`, exposing a 21D `float32` observation vector (10D neural rates + 11D spatial/proximity/velocity state) and `Discrete(8)` motor actions.
- **Interactive 3D Workbench & Reproducibility (`organoid_rl/platform/`, `scripts/`)**: A multi-session FastAPI + WebSocket server (`SessionManager` with LRU/TTL eviction) streams real-time 500-neuron spikes and telemetry to a Three.js WebGL interface. Headless scripts support parallel multi-seed benchmarking, 2D stability phase sweeps, non-parametric statistical analysis, Docker execution, and automated verification (`pytest` + `verify_reproducibility.py`).

# Research Impact Statement

`OrganoidEnv` provides an immediately usable, reproducible software testbed for researchers working at the intersection of computational neuroscience, neuromorphic engineering, and reinforcement learning. By packaging an exact C99-accelerated spiking simulator (`191.3x` faster than pure Brian2 with $|\Delta v| \le 1.42 \times 10^{-14}\text{ mV}$ agreement), deterministic 12-key checkpointing, and orthogonal single-flag biophysical ablations into a standard Gymnasium interface, the package lowers the barrier to running controlled multi-seed ablation studies on homeostatic and metabolic constraints. The software is archived on Zenodo (`10.5281/zenodo.24922148`), verified continuously across Linux and Windows in GitHub Actions CI, and includes an interactive 3D workbench and Google Colab notebook for teaching, prototyping, and exploratory analysis.

# AI Usage Disclosure

Generative AI coding assistants were used during software development, documentation drafting, and preparation of this manuscript to accelerate boilerplate implementation, refactoring, and formatting. All generated code, mathematical equations, C99 numerical kernels, and manuscript statements were independently reviewed, executed, and verified by the authors against the Brian2 reference simulator, automated `pytest` suites, and deterministic reproducibility checks.

# Acknowledgements

We thank the open-source communities behind Brian2, Gymnasium, PyTorch, and FastAPI for providing the foundational tooling upon which `OrganoidEnv` is built.

# References
