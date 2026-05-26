# Spatial Epidemiological Simulation Engine

An agent-based epidemic simulation that models disease spread through a population with spatial dynamics, social networks, and intervention strategies.

## Features

- **5000+ agents** with individual characteristics (age, location, social connections)
- **SEIRD model** (Susceptible-Exposed-Infected-Recovered-Dead)
- **Age-stratified** mortality and transmission rates
- **Social network** with realistic multi-layer structure (households, workplaces, community)
- **Spatial dynamics** with movement patterns and proximity-based transmission
- **Multiple intervention strategies**: lockdowns, mask mandates, vaccination campaigns, contact tracing, quarantine, travel restrictions
- **Three comparison scenarios**: uncontrolled spread, moderate intervention, aggressive intervention
- **Epidemic curves**, R(t) tracking, spatial heatmaps, scenario comparison charts
- **Stochastic simulation** with reproducible random seed support

## Quick Start

```bash
pip install -r requirements.txt
python main.py
```

Output plots are saved to `output/`.

## Project Structure

```
epidemic_sim/
  __init__.py         - Package init
  agent.py            - Agent model with SEIRD health states
  disease.py          - Disease parameters, viral load curves, variant support
  world.py            - Spatial grid world with locations and movement
  network.py          - Social network generation (households, workplaces, community)
  interventions.py    - Intervention strategies and scheduling
  simulation.py       - Main simulation engine with time stepping
  analytics.py        - Visualization and analysis tools
  main.py             - Scenario definitions and runner
main.py               - Entry point
requirements.txt      - Dependencies
```

## Scenarios

1. **No Intervention** - Uncontrolled epidemic spread
2. **Moderate Intervention** - Mask mandate (60% compliance), vaccination (50/day), partial lockdown, contact tracing
3. **Aggressive Intervention** - Mask mandate (90%), mass vaccination (150/day), strict lockdown, intensive contact tracing, travel restrictions

## Requirements

- Python 3.10+
- numpy
- matplotlib
- networkx
