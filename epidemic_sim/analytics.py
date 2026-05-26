"""Analytics: epidemic curves, R(t) tracking, heatmaps, and network visualization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import ListedColormap

from .agent import HealthState
from .simulation import Simulation, DailyStats


def plot_epidemic_curves(simulations: list[Simulation], output_path: str = "epidemic_curves.png"):
    """Plot SEIRD curves for multiple simulation scenarios side by side."""
    n = len(simulations)
    fig, axes = plt.subplots(1, n, figsize=(7 * n, 5), squeeze=False)

    for col, sim in enumerate(simulations):
        ax = axes[0, col]
        history = sim.history
        days = [s.day for s in history]
        ax.plot(days, [s.susceptible for s in history], label="Susceptible", color="#3498db", linewidth=1.5)
        ax.plot(days, [s.exposed for s in history], label="Exposed", color="#f39c12", linewidth=1.5)
        ax.plot(days, [s.infected for s in history], label="Infected", color="#e74c3c", linewidth=2)
        ax.plot(days, [s.recovered for s in history], label="Recovered", color="#2ecc71", linewidth=1.5)
        ax.plot(days, [s.dead for s in history], label="Dead", color="#2c3e50", linewidth=1.5)
        ax.set_title(sim.label, fontsize=12, fontweight="bold")
        ax.set_xlabel("Day")
        ax.set_ylabel("Population Count")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

    fig.suptitle("Epidemic Curves (SEIRD)", fontsize=14, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_new_cases(simulations: list[Simulation], output_path: str = "new_cases.png"):
    """Plot daily new infections and deaths."""
    n = len(simulations)
    fig, axes = plt.subplots(2, n, figsize=(7 * n, 8), squeeze=False)

    for col, sim in enumerate(simulations):
        history = sim.history
        days = [s.day for s in history]

        ax_inf = axes[0, col]
        ax_inf.bar(days, [s.new_infections for s in history],
                   color="#e74c3c", alpha=0.7, label="New Infections")
        # 7-day moving average
        if len(days) >= 7:
            vals = np.array([s.new_infections for s in history], dtype=float)
            ma = np.convolve(vals, np.ones(7) / 7, mode="valid")
            ax_inf.plot(days[6:], ma, color="#c0392b", linewidth=2, label="7-day avg")
        ax_inf.set_title(f"{sim.label}\nDaily New Infections", fontsize=11, fontweight="bold")
        ax_inf.set_ylabel("Count")
        ax_inf.legend(fontsize=8)
        ax_inf.grid(True, alpha=0.3)

        ax_d = axes[1, col]
        ax_d.bar(days, [s.new_deaths for s in history],
                 color="#2c3e50", alpha=0.7, label="New Deaths")
        if len(days) >= 7:
            vals = np.array([s.new_deaths for s in history], dtype=float)
            ma = np.convolve(vals, np.ones(7) / 7, mode="valid")
            ax_d.plot(days[6:], ma, color="#1a252f", linewidth=2, label="7-day avg")
        ax_d.set_title("Daily Deaths", fontsize=11)
        ax_d.set_xlabel("Day")
        ax_d.set_ylabel("Count")
        ax_d.legend(fontsize=8)
        ax_d.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_rt(simulations: list[Simulation], output_path: str = "r_effective.png"):
    """Plot effective reproduction number R(t) over time."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = ["#e74c3c", "#3498db", "#2ecc71", "#9b59b6", "#f39c12"]

    for i, sim in enumerate(simulations):
        history = sim.history
        days = [s.day for s in history]
        rt = [s.r_effective for s in history]
        # Smooth R(t)
        if len(rt) >= 7:
            rt_smooth = np.convolve(rt, np.ones(7) / 7, mode="valid")
            ax.plot(days[6:], rt_smooth, label=sim.label,
                    color=colors[i % len(colors)], linewidth=2)
        else:
            ax.plot(days, rt, label=sim.label,
                    color=colors[i % len(colors)], linewidth=2)

    ax.axhline(y=1.0, color="black", linestyle="--", alpha=0.5, label="R(t) = 1")
    ax.set_title("Effective Reproduction Number R(t)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Day")
    ax.set_ylabel("R(t)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_spatial_heatmaps(sim: Simulation, output_path: str = "spatial_heatmap.png"):
    """Plot spatial heatmaps of infected agents at various time points."""
    snapshots = sim.spatial_snapshots
    if not snapshots:
        return

    # Select up to 6 snapshots evenly spaced
    indices = np.linspace(0, len(snapshots) - 1, min(6, len(snapshots)), dtype=int)
    selected = [snapshots[i] for i in indices]

    n = len(selected)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 5 * rows), squeeze=False)

    gs = sim.world.grid_size
    state_colors = {
        HealthState.SUSCEPTIBLE: "#3498db",
        HealthState.EXPOSED: "#f39c12",
        HealthState.INFECTED: "#e74c3c",
        HealthState.RECOVERED: "#2ecc71",
        HealthState.DEAD: "#2c3e50",
    }

    for idx, (day, x, y, states) in enumerate(selected):
        r, c = divmod(idx, cols)
        ax = axes[r, c]

        alive = states != HealthState.DEAD
        for state, color in state_colors.items():
            mask = (states == state) & alive
            if mask.any():
                ax.scatter(x[mask], y[mask], c=color, s=1, alpha=0.3, rasterized=True)

        # Overlay infected more prominently
        infected_mask = states == HealthState.INFECTED
        if infected_mask.any():
            ax.scatter(x[infected_mask], y[infected_mask],
                       c="#e74c3c", s=4, alpha=0.8, rasterized=True)

        ax.set_xlim(0, gs)
        ax.set_ylim(0, gs)
        ax.set_title(f"Day {day}", fontsize=10, fontweight="bold")
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)

    # Hide unused axes
    for idx in range(n, rows * cols):
        r, c = divmod(idx, cols)
        axes[r, c].set_visible(False)

    fig.suptitle(f"Spatial Distribution: {sim.label}", fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_comparison_summary(simulations: list[Simulation], output_path: str = "comparison_summary.png"):
    """Plot a summary comparison bar chart across scenarios."""
    labels = [sim.label for sim in simulations]
    total_infected = []
    total_dead = []
    peak_infected = []
    peak_day = []

    for sim in simulations:
        h = sim.history
        total_infected.append(h[-1].recovered + h[-1].dead)
        total_dead.append(h[-1].dead)
        peak_i = max(s.infected for s in h)
        peak_infected.append(peak_i)
        peak_day.append(next(s.day for s in h if s.infected == peak_i))

    x = np.arange(len(labels))
    width = 0.25

    fig, ax1 = plt.subplots(figsize=(10, 6))

    bars1 = ax1.bar(x - width, total_infected, width, label="Total Infected",
                    color="#e74c3c", alpha=0.8)
    bars2 = ax1.bar(x, total_dead, width, label="Total Dead",
                    color="#2c3e50", alpha=0.8)
    bars3 = ax1.bar(x + width, peak_infected, width, label="Peak Infected",
                    color="#f39c12", alpha=0.8)

    ax1.set_xlabel("Scenario")
    ax1.set_ylabel("Count")
    ax1.set_title("Scenario Comparison Summary", fontsize=13, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9)
    ax1.legend()
    ax1.grid(True, alpha=0.3, axis="y")

    # Add value labels on bars
    for bars in [bars1, bars2, bars3]:
        for bar in bars:
            height = bar.get_height()
            if height > 0:
                ax1.annotate(f"{int(height)}",
                             xy=(bar.get_x() + bar.get_width() / 2, height),
                             xytext=(0, 3), textcoords="offset points",
                             ha="center", va="bottom", fontsize=8)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def print_summary_table(simulations: list[Simulation]):
    """Print a summary table to the console."""
    print("\n" + "=" * 90)
    print(f"{'Scenario':<30} {'Total Inf':>10} {'Total Dead':>11} "
          f"{'Peak Inf':>10} {'Peak Day':>9} {'Final R(t)':>10}")
    print("-" * 90)

    for sim in simulations:
        h = sim.history
        total_inf = h[-1].recovered + h[-1].dead
        total_dead = h[-1].dead
        peak_inf = max(s.infected for s in h)
        peak_d = next(s.day for s in h if s.infected == peak_inf)
        final_rt = h[-1].r_effective

        print(f"{sim.label:<30} {total_inf:>10,} {total_dead:>11,} "
              f"{peak_inf:>10,} {peak_d:>9} {final_rt:>10.2f}")

    print("=" * 90)
