"""Individual agents with health states and personal characteristics."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


class HealthState(enum.IntEnum):
    """SEIRD health states."""
    SUSCEPTIBLE = 0
    EXPOSED = 1
    INFECTED = 2
    RECOVERED = 3
    DEAD = 4


@dataclass
class Agent:
    """An individual in the simulation.

    Attributes:
        agent_id: Unique identifier.
        age: Age in years.
        x: Grid x-coordinate of current location.
        y: Grid y-coordinate of current location.
        home_x: Grid x-coordinate of home.
        home_y: Grid y-coordinate of home.
        state: Current SEIRD health state.
        days_in_state: How many days spent in current state.
        vaccinated: Whether agent has been vaccinated.
        wears_mask: Whether agent currently wears a mask.
        quarantined: Whether agent is in quarantine.
        household_id: Household cluster identifier.
        workplace_id: Workplace identifier (-1 if none).
        contacts: List of agent IDs this agent is connected to.
        viral_load: Current viral load (0.0 - 1.0).
        symptom_severity: 0.0 (asymptomatic) to 1.0 (severe).
    """
    agent_id: int
    age: int
    x: float
    y: float
    home_x: float = 0.0
    home_y: float = 0.0
    state: HealthState = HealthState.SUSCEPTIBLE
    days_in_state: int = 0
    vaccinated: bool = False
    wears_mask: bool = False
    quarantined: bool = False
    household_id: int = -1
    workplace_id: int = -1
    contacts: list[int] = field(default_factory=list)
    viral_load: float = 0.0
    symptom_severity: float = 0.0

    def is_infectious(self) -> bool:
        return self.state == HealthState.INFECTED

    def is_alive(self) -> bool:
        return self.state != HealthState.DEAD

    def can_be_infected(self) -> bool:
        return self.state == HealthState.SUSCEPTIBLE


class AgentPopulation:
    """Manages vectorised agent data for fast simulation.

    Stores agent attributes in numpy arrays for efficient bulk operations
    while keeping an Agent list for bookkeeping.
    """

    def __init__(self, num_agents: int, grid_size: int, rng: np.random.Generator):
        self.num_agents = num_agents
        self.grid_size = grid_size
        self.rng = rng

        # Age distribution roughly matching a developed country
        self.ages = self._generate_ages()

        # Positions
        self.x = rng.uniform(0, grid_size, size=num_agents).astype(np.float32)
        self.y = rng.uniform(0, grid_size, size=num_agents).astype(np.float32)
        self.home_x = self.x.copy()
        self.home_y = self.y.copy()

        # Health states
        self.states = np.full(num_agents, HealthState.SUSCEPTIBLE, dtype=np.int8)
        self.days_in_state = np.zeros(num_agents, dtype=np.int16)
        self.viral_load = np.zeros(num_agents, dtype=np.float32)
        self.symptom_severity = np.zeros(num_agents, dtype=np.float32)

        # Attributes
        self.vaccinated = np.zeros(num_agents, dtype=bool)
        self.wears_mask = np.zeros(num_agents, dtype=bool)
        self.quarantined = np.zeros(num_agents, dtype=bool)

        # Group IDs
        self.household_id = np.full(num_agents, -1, dtype=np.int32)
        self.workplace_id = np.full(num_agents, -1, dtype=np.int32)

        # Contact lists (kept as Python lists for variable-length)
        self.contacts: list[list[int]] = [[] for _ in range(num_agents)]

    def _generate_ages(self) -> np.ndarray:
        """Generate realistic age distribution."""
        # Mixture: children(0-17), young adults(18-34), adults(35-64), elderly(65+)
        weights = [0.20, 0.25, 0.35, 0.20]
        ranges = [(0, 18), (18, 35), (35, 65), (65, 95)]
        ages = np.empty(self.num_agents, dtype=np.int8)
        idx = 0
        for (lo, hi), w in zip(ranges, weights):
            count = int(self.num_agents * w)
            if idx + count > self.num_agents:
                count = self.num_agents - idx
            ages[idx:idx + count] = self.rng.integers(lo, hi, size=count)
            idx += count
        # Fill remainder
        if idx < self.num_agents:
            ages[idx:] = self.rng.integers(0, 95, size=self.num_agents - idx)
        self.rng.shuffle(ages)
        return ages

    def seed_infections(self, count: int):
        """Seed initial infections in random susceptible agents."""
        susceptible = np.where(self.states == HealthState.SUSCEPTIBLE)[0]
        if len(susceptible) < count:
            count = len(susceptible)
        chosen = self.rng.choice(susceptible, size=count, replace=False)
        self.states[chosen] = HealthState.INFECTED
        self.days_in_state[chosen] = 0
        self.viral_load[chosen] = 0.5
        self.symptom_severity[chosen] = self.rng.uniform(0.1, 0.8, size=count).astype(np.float32)

    def alive_mask(self) -> np.ndarray:
        return self.states != HealthState.DEAD

    def infectious_mask(self) -> np.ndarray:
        return self.states == HealthState.INFECTED

    def susceptible_mask(self) -> np.ndarray:
        return self.states == HealthState.SUSCEPTIBLE
