# Soccer Scouting & Valuation System

## Overview

This project builds a data-driven scouting and valuation system designed to support transfer decision-making for a top football club. Using historical player performance data, the system evaluates players based on their current reliability, future upside, and fair market value. The project is built incrementally, starting with clean data foundations and gradually adding logic and modeling.

---

## Project Goal

The goal of this project is to create a realistic scouting framework that helps clubs decide whether to prioritize immediate performance, long-term development, or value-balanced transfer opportunities when signing players.

---

## Scouting Modes

The system supports two primary transfer strategies.

### Win Now Mode (Immediate Impact)

This mode is designed for situations where a club needs players who can contribute immediately with low risk.

The model focuses on:
- Consistent minutes played
- Strong per-90 performance
- Efficiency and discipline
- Age near peak performance
- Strength of the current league

Outputs:
- Readiness score
- Fair transfer fee estimate
- Value gap (over- or under-priced)

This mode answers the question:
> If we spend a large transfer fee, are we actually getting that level of performance?

---

### Next Star Mode (High-Upside Prospects)

This mode is focused on talent identification and long-term planning.

The model focuses on:
- Age-adjusted performance
- Year-over-year improvement
- Strong per-90 impact in limited minutes
- Similarity to players who successfully progressed to higher levels

Outputs:
- Progression probability
- Upside score
- Projected future value range

This mode answers the question:
> If we sign this player now, how likely are they to become a top-level contributor in the future?

---

## Player Evaluation Framework

Instead of ranking players with a single score, the system evaluates each player across three dimensions:

| Dimension | Meaning |
|---------|--------|
| Readiness | Immediate impact and reliability |
| Upside | Growth and breakout potential |
| Fair Value | Price relative to performance and risk |

This allows clubs to identify safe signings, value signings, and high-upside prospects depending on their strategic needs.

---

## Data Scope

- Data source: FBref
- Leagues: Big 5 European leagues
- Seasons: 2022–2023, 2023–2024, 2024–2025
- Unit of analysis: One row per player per league per season
- Goalkeepers are excluded in the current version

The core dataset is stored as:

`data/processed/player_season_master.csv`

---

## If QA or Python crashes with exit code 139 (segfault)

Exit code 139 usually means a segfault in native code (e.g. numpy/pandas binaries). **For a clean env rebuild (conda or venv + pip)** with exact commands, see **[docs/REBUILD_ENV.md](docs/REBUILD_ENV.md)**.

Otherwise try in order:

**1. Minimal repro (confirm environment):**
```bash
python src/debug_env_numpy_pandas.py
```
If this crashes, the issue is the Python/numpy/pandas stack, not the QA logic.

**2. Reinstall numpy/pandas (pip):**
```bash
pip uninstall -y numpy pandas pyarrow
pip install --no-cache-dir -U numpy pandas
pip install --no-cache-dir -U pyarrow
```

**3. Or, if using conda:**
```bash
conda install -y numpy pandas pyarrow
```

**4. Run QA in safe mode (avoids C parser and some heavy ops):**
```bash
python src/qa_league_translation_v0.py --safe
```
Safe mode uses the Python CSV engine and loop-based logic so QA can still produce the factor table, spot checks, and stability output.
