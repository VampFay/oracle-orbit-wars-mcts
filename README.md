# ORACLE — Orbit Wars Agent

[![CI](https://github.com/VampFay/oracle-orbit-wars-mcts/actions/workflows/ci.yml/badge.svg)](https://github.com/VampFay/oracle-orbit-wars-mcts/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.11 | 3.12](https://img.shields.io/badge/Python-3.11%20%7C%203.12-3776AB.svg)](pyproject.toml)

ORACLE is a self-contained Python agent for Kaggle's **Orbit Wars** competition. In 2-player games, it runs bounded search (`beam_search` with an MCTS fallback and a strict `mcts_time_budget`) over full-turn heuristic plans; in 4-player free-for-all (FFA) games, it switches to an FFA-aware heuristic with defensive sandbagging when leading and survival mode when behind.

## Decision Loop

```mermaid
flowchart LR
    Obs["Observation<br/>(planets, fleets, comets)"] --> Cache["Intercept Cache<br/>(orbital projection & sun-path)"]
    Cache --> Mode{"2P vs. 4P FFA"}
    Mode -->|"2P (turns 30..450, use_mcts=True)"| Search["2P Deterministic Portfolio Beam Search / Beam Search<br/>(heuristic opponent model)"]
    Mode -->|"4P FFA"| FFA{"Ship Share Check"}
    FFA -->|"Share >= ffa_sandbag_share"| Sandbag["4P FFA Sandbagging<br/>(passive defense)"]
    FFA -->|"Share < ffa_survival_share"| Survive["4P Survival Mode<br/>(defend & expand)"]
    FFA -->|"Balanced FFA"| Heuristic["FFA Heuristic<br/>(counter-punch, comets, leader bias)"]
    Search --> Action["Sanitized Kaggle Action"]
    Sandbag --> Action
    Survive --> Action
    Heuristic --> Action
```

## Key Capabilities

- **ETA-aware defense:** computes incoming fleet ETAs and production-before-impact to send just-in-time reinforcements only on net deficits.
- **Counter-punching:** tracks newly launched enemy fleets and strikes weakened source planets.
- **Race-denial expansion:** prioritizes contested neutral planets and orbiting targets.
- **Safer grouped attacks & greedy fallback:** synchronizes multi-source launches only when combined arrivals clear target defenses, falling back to single-planet tactical captures.
- **Comet interception:** targets active visible comets via `comets.paths` and reserves ships near spawn windows (`50, 150, 250, 350, 450`).
- **Endgame sweep:** converts banked surplus ships into captures after turn 440.
- **Per-turn & cross-game cache hygiene:** reuses orbital intercept geometry within a turn and clears all state via `reset_state()`.

## Fixed-Seed Results

Measured locally with `oracle-orbit-wars/eval_oracle.py` (local benchmarks are not a guarantee of live leaderboard Elo):

| Seed Range | Candidate vs Starter | Candidate vs Random | Candidate vs Baseline |
| :--- | :--- | :--- | :--- |
| `0..39` | `27W / 13L` (`67.5%`) | `10W / 0L` (`100.0%`) | `29W / 11L` (`72.5%`) |
| `40..69` | `25W / 5L` (`83.3%`) | `10W / 0L` (`100.0%`) | `26W / 4L` (`86.7%`) |

See [docs/UPGRADE_PLAN.md](docs/UPGRADE_PLAN.md) for the full implementation notes and optimization roadmap.

## Repository Layout

```text
.
├── .github/workflows/ci.yml   # Lint & unit-test CI (Python 3.11, 3.12)
├── docs/UPGRADE_PLAN.md       # Architecture & upgrade notes
├── oracle-orbit-wars/
│   ├── main.py                # Standalone Kaggle submission agent
│   ├── arena_oracle.py        # Local Elo-style 2P/4P arena
│   ├── eval_oracle.py         # Fixed-seed evaluator
│   ├── tune_oracle.py         # Deterministic random parameter tuner
│   ├── test_agent.py          # Kaggle environment smoke script
│   ├── replays/               # Optional opening-book replays (empty by default)
│   └── requirements.txt
├── tests/
│   └── test_heuristics.py     # Pure-Python unit tests (no Kaggle runtime needed)
├── pyproject.toml             # Ruff & pytest configuration
└── LICENSE
```

## Quick Start

```bash
git clone https://github.com/VampFay/oracle-orbit-wars-mcts.git
cd oracle-orbit-wars-mcts

python -m venv .venv
source .venv/bin/activate
pip install -r oracle-orbit-wars/requirements.txt ruff pytest
```

## Lint & Unit Tests

Run Ruff and the deterministic unit tests from the repository root (no Kaggle server required):

```bash
ruff check .
pytest -v
```

## Reproducible Arena Benchmarks

Run from `oracle-orbit-wars/` with `kaggle-environments` installed:

```bash
cd oracle-orbit-wars

# Quick smoke check (20 games vs starter, 10 games vs random)
python test_agent.py

# Fixed-seed evaluation
python eval_oracle.py --agent main.py --games 40 --seed-start 0
python eval_oracle.py --agent main.py --baseline path/to/baseline_main.py --games 40

# 2P and 4P FFA local Elo arena benchmarks
python arena_oracle.py --agents main.py starter --players 2 --games 40 --shuffle
python arena_oracle.py --agents main.py starter starter starter --players 4 --games 40 --shuffle

# Deterministic parameter sweep (runs pure heuristic mode)
python tune_oracle.py --iterations 30 --games 30
```

## Submit to Kaggle

The submission source of truth is `oracle-orbit-wars/main.py`:

```bash
zip -j /tmp/oracle_submission.zip oracle-orbit-wars/main.py
kaggle competitions submit orbit-wars -f /tmp/oracle_submission.zip -m "ORACLE bounded search agent"
```

## Why Portfolio Beam Search over Vanilla MCTS

Orbit Wars has continuous launch angles and simultaneous turns under a strict per-turn clock. Deterministic portfolio beam search (`width=6`, `depth=8`, `0.40s` monotonic budget) evaluates 8 diverse heuristic strategy portfolios per ply against a self-play heuristic opponent model, reaching 16 simulated turns deep with zero rollout variance—outperforming naive UCB1 MCTS under tight turn budgets.
