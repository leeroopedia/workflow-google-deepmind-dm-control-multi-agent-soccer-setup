# Multi-Agent Soccer Setup with dm_control

> Configure and run physics-based multi-agent soccer environments using DeepMind's dm_control, with customizable teams, walker types, and game rules.

## Overview

### What is this?

This project provides a ready-to-use workflow for setting up the multi-agent soccer environment from [dm_control](https://github.com/google-deepmind/dm_control). It lets you create physics-simulated soccer games where teams of AI agents learn to coordinate, compete, and score goals in a MuJoCo-powered 3D environment.

### Why use this?

Setting up a multi-agent soccer environment from scratch requires understanding dm_control's Composer framework, walker configurations, pitch scaling, observation spaces, and reward structures. This workflow encapsulates all of that into clear, modular scripts so you can go from zero to a running multi-agent soccer game with a single command.

### When to use this?

Use this workflow when you need:

- A **multi-agent competitive RL environment** for studying emergent team coordination
- A **physics-based testbed** for multi-agent reinforcement learning algorithms
- A **configurable soccer simulator** with different agent morphologies and game rules
- A **benchmarking environment** for self-play or population-based training

**Example use cases:**

- Training multi-agent policies via competitive self-play
- Studying emergent coordination behaviors in team sports
- Benchmarking MARL algorithms (MAPPO, QMIX, etc.) on a continuous control task
- Comparing locomotion strategies across walker morphologies (BoxHead vs. Ant vs. Humanoid)

---

## Quick Start

### Prerequisites

- Python 3.10+
- MuJoCo 3.x (installed automatically with `dm_control`)
- A display server or `MUJOCO_GL=egl` / `MUJOCO_GL=osmesa` for headless rendering

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-google-deepmind-dm-control-multi-agent-soccer-setup.git
cd workflow-google-deepmind-dm-control-multi-agent-soccer-setup
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run a 2v2 soccer game with BoxHead walkers and random agents
python scripts/run_soccer.py

# Run a 1v1 game with Ant walkers
python scripts/run_soccer.py --team-size 1 --walker-type ANT

# Inspect the environment's observation and action spaces
python scripts/inspect_env.py --team-size 2 --walker-type BOXHEAD

# Launch the interactive viewer (requires display)
python scripts/visualize.py --team-size 2 --walker-type BOXHEAD
```

---

## Project Structure

```
workflow-google-deepmind-dm-control-multi-agent-soccer-setup/
├── README.md
├── requirements.txt
├── config/
│   ├── __init__.py
│   └── default.py              # Default environment parameters
├── src/
│   ├── __init__.py
│   ├── environment/
│   │   ├── __init__.py
│   │   ├── builder.py          # Environment construction logic
│   │   └── wrappers.py         # Logging and monitoring wrappers
│   ├── agents/
│   │   ├── __init__.py
│   │   └── random_agent.py     # Random baseline agent
│   └── utils/
│       ├── __init__.py
│       └── observation_utils.py # Observation inspection helpers
├── scripts/
│   ├── run_soccer.py           # Main entry point: run an episode
│   ├── inspect_env.py          # Inspect specs and observations
│   └── visualize.py            # Interactive viewer
└── .gitignore
```

**Why this structure?** Multi-agent RL projects typically separate environment configuration from agent logic. The `src/environment/` module handles building and wrapping the dm_control soccer env, while `src/agents/` provides baseline policies. The `scripts/` directory offers clear entry points for the three main activities: running episodes, inspecting the environment, and visualization.

---

## Configuration

All environment parameters are defined in `config/default.py` and can be overridden via command-line arguments.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `team_size` | Number of players per team (1-11) | `2` |
| `walker_type` | Agent morphology: `BOXHEAD`, `ANT`, or `HUMANOID` | `BOXHEAD` |
| `time_limit` | Episode duration in seconds | `45.0` |
| `terminate_on_goal` | End episode when a goal is scored | `True` |
| `disable_walker_contacts` | Disable physical collisions between players | `False` |
| `enable_field_box` | Confine ball within pitch boundaries | `False` |
| `keep_aspect_ratio` | Maintain constant pitch proportions when scaling | `False` |
| `random_seed` | Random seed for reproducibility | `None` |

### Walker Types

| Type | Description | Action Dim | Simulation Speed |
|------|-------------|------------|------------------|
| `BOXHEAD` | Spherical rolling agent with head | ~3 | Fastest |
| `ANT` | Quadruped walker | ~8 | Moderate |
| `HUMANOID` | Bipedal humanoid with jersey | ~56 | Slowest |

---

## Detailed Usage

### Step-by-Step Guide

#### 1. Choose Walker Type and Team Size

Select the agent morphology and team configuration. BoxHead is recommended for fast prototyping; Humanoid for realistic play.

```bash
# Quick 1v1 with simple agents
python scripts/run_soccer.py --team-size 1 --walker-type BOXHEAD

# Full 3v3 with humanoid agents
python scripts/run_soccer.py --team-size 3 --walker-type HUMANOID
```

#### 2. Configure Game Rules

Control episode termination, collision physics, and field boundaries.

```bash
# Continuous play (no termination on goal)
python scripts/run_soccer.py --no-terminate-on-goal

# Disable player collisions for training stability
python scripts/run_soccer.py --disable-walker-contacts

# Enable field box to keep ball in bounds
python scripts/run_soccer.py --enable-field-box
```

#### 3. Inspect the Environment

Understand the observation and action spaces before training.

```bash
python scripts/inspect_env.py --team-size 2 --walker-type BOXHEAD
```

This prints per-player action specs, observation specs (names, shapes, dtypes), and a sample observation.

#### 4. Run Episodes

Run episodes with random agents and observe the reward structure.

```bash
# Run 5 episodes, printing per-step rewards
python scripts/run_soccer.py --num-episodes 5

# Set a specific random seed
python scripts/run_soccer.py --seed 42
```

#### 5. Visualize

Launch the interactive dm_control viewer to observe agent behavior.

```bash
python scripts/visualize.py --team-size 2 --walker-type BOXHEAD
```

### Advanced Options

```bash
# Full flag reference
python scripts/run_soccer.py --help
```

Environment variables:

| Variable | Description |
|----------|-------------|
| `MUJOCO_GL` | Rendering backend: `glfw` (default), `egl` (headless GPU), `osmesa` (headless CPU) |

---

## Understanding the Reward Structure

The soccer environment uses **sparse rewards**:

| Event | Home Team Reward | Away Team Reward |
|-------|-----------------|-----------------|
| Home team scores | `+1` | `-1` |
| Away team scores | `-1` | `+1` |
| No goal | `0` | `0` |

All players on the same team receive the same reward. In `MultiturnTask` mode (continuous play), positions reset after a goal but the episode continues.

---

## Understanding Per-Player Observations

Each player receives **egocentric observations** relative to their own position and orientation:

| Category | Contents |
|----------|----------|
| **Proprioceptive** | Joint positions, joint velocities |
| **Ball** | Relative position, velocity, angular velocity |
| **Teammates** | Relative positions and velocities of each teammate |
| **Opponents** | Relative positions and velocities of each opponent |
| **Arena** | Goal positions, field boundary distances |
| **Statistics** | Velocity toward ball, score differential, team spread |

The observation dimensionality scales with team size (more players = more teammate/opponent observations).

---

## Development

### Running Tests

```bash
python -m pytest tests/ -v
```

### Code Style

This project follows PEP 8. Format with:

```bash
python -m black src/ scripts/
python -m isort src/ scripts/
```

---

## References

- [dm_control repository](https://github.com/google-deepmind/dm_control)
- [Soccer environment README](https://github.com/google-deepmind/dm_control/blob/main/dm_control/locomotion/soccer/README.md)
- [Emergent Coordination through Competition (Liu et al., 2019)](https://arxiv.org/abs/1902.07151)
- [From Motor Control to Team Play in Simulated Humanoid Football (Liu et al., 2021)](https://arxiv.org/abs/2105.12196)
- [MuJoCo physics engine](https://mujoco.org/)

---

## License

This project is licensed under the Apache License 2.0. See the [dm_control license](https://github.com/google-deepmind/dm_control/blob/main/LICENSE) for the underlying framework.
