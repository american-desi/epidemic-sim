"""Run multiple epidemic scenarios comparing interventions."""

from __future__ import annotations

import os
import time

from .disease import DiseaseParams
from .interventions import InterventionPlan
from .simulation import Simulation
from .analytics import (
    plot_epidemic_curves,
    plot_new_cases,
    plot_rt,
    plot_spatial_heatmaps,
    plot_comparison_summary,
    print_summary_table,
)


def create_no_intervention_scenario(seed: int = 42) -> Simulation:
    """Scenario 1: No interventions at all."""
    return Simulation(
        num_agents=5000,
        grid_size=100,
        disease=DiseaseParams(),
        intervention_plan=InterventionPlan(),
        initial_infections=10,
        seed=seed,
        label="No Intervention",
    )


def create_moderate_intervention_scenario(seed: int = 42) -> Simulation:
    """Scenario 2: Moderate interventions.

    - Mask mandate at day 20 with 60% compliance
    - Vaccination starting day 30, 50 doses/day, elderly priority
    - Partial lockdown day 25-60 at 40% level
    - Contact tracing from day 20, 40% probability
    """
    plan = InterventionPlan(
        lockdowns=[(25, 60, 0.4)],
        mask_mandates=[(20, 0.6)],
        vaccination_campaigns=[(30, 50, True)],
        contact_tracing=[(20, 0.4, 10)],
        travel_restrictions=[],
    )
    return Simulation(
        num_agents=5000,
        grid_size=100,
        disease=DiseaseParams(),
        intervention_plan=plan,
        initial_infections=10,
        seed=seed,
        label="Moderate Intervention",
    )


def create_aggressive_intervention_scenario(seed: int = 42) -> Simulation:
    """Scenario 3: Aggressive interventions.

    - Mask mandate at day 10 with 90% compliance
    - Vaccination starting day 15, 150 doses/day, elderly priority
    - Strict lockdown day 10-50 at 80% level
    - Contact tracing from day 10, 80% probability, 14-day quarantine
    - Travel restrictions day 10-60 at 70% reduction
    """
    plan = InterventionPlan(
        lockdowns=[(10, 50, 0.8)],
        mask_mandates=[(10, 0.9)],
        vaccination_campaigns=[(15, 150, True)],
        contact_tracing=[(10, 0.8, 14)],
        travel_restrictions=[(10, 60, 0.7)],
    )
    return Simulation(
        num_agents=5000,
        grid_size=100,
        disease=DiseaseParams(),
        intervention_plan=plan,
        initial_infections=10,
        seed=seed,
        label="Aggressive Intervention",
    )


def run_all_scenarios(output_dir: str = "output"):
    """Run all three scenarios and generate comparative analytics."""
    os.makedirs(output_dir, exist_ok=True)

    print("=" * 60)
    print("  SPATIAL EPIDEMIOLOGICAL SIMULATION ENGINE")
    print("=" * 60)
    print()

    seed = 42
    num_days = 180

    # Create scenarios
    scenarios = [
        create_no_intervention_scenario(seed),
        create_moderate_intervention_scenario(seed),
        create_aggressive_intervention_scenario(seed),
    ]

    # Print network stats for the first scenario
    net_stats = scenarios[0].network.get_network_stats()
    print(f"Population: {scenarios[0].pop.num_agents} agents")
    print(f"Network: {net_stats['edges']} edges, "
          f"mean degree {net_stats['mean_degree']:.1f}, "
          f"max degree {net_stats['max_degree']}")
    print(f"Disease: {scenarios[0].disease.name} (R0={scenarios[0].disease.r0})")
    print(f"Simulation: {num_days} days, seed={seed}")
    print()

    # Run each scenario
    total_start = time.time()
    for sim in scenarios:
        print(f"Running: {sim.label}...")
        t0 = time.time()
        sim.run(num_days, verbose=True)
        elapsed = time.time() - t0
        print(f"  Completed in {elapsed:.1f}s")
        print()

    total_elapsed = time.time() - total_start
    print(f"All scenarios completed in {total_elapsed:.1f}s")
    print()

    # Generate plots
    print("Generating analytics plots...")
    plot_epidemic_curves(scenarios, os.path.join(output_dir, "epidemic_curves.png"))
    plot_new_cases(scenarios, os.path.join(output_dir, "new_cases.png"))
    plot_rt(scenarios, os.path.join(output_dir, "r_effective.png"))
    plot_comparison_summary(scenarios, os.path.join(output_dir, "comparison_summary.png"))

    # Spatial heatmaps for each scenario
    for sim in scenarios:
        safe_name = sim.label.lower().replace(" ", "_")
        plot_spatial_heatmaps(sim, os.path.join(output_dir, f"spatial_{safe_name}.png"))

    # Print summary table
    print_summary_table(scenarios)

    print(f"\nAll output saved to: {os.path.abspath(output_dir)}/")
