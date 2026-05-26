"""Spatial grid world with locations and movement patterns."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field

import numpy as np

from .agent import AgentPopulation, HealthState


class LocationType(enum.IntEnum):
    HOME = 0
    WORKPLACE = 1
    SCHOOL = 2
    HOSPITAL = 3
    STORE = 4


@dataclass
class Location:
    """A point of interest on the grid."""
    loc_id: int
    loc_type: LocationType
    x: float
    y: float
    capacity: int = 50


class World:
    """Spatial grid world managing locations and agent movement."""

    def __init__(self, grid_size: int, rng: np.random.Generator):
        self.grid_size = grid_size
        self.rng = rng
        self.locations: list[Location] = []
        self._build_locations()

    def _build_locations(self):
        """Create a set of locations spread across the grid."""
        gs = self.grid_size
        loc_id = 0

        # Workplaces
        n_workplaces = max(10, gs // 5)
        for _ in range(n_workplaces):
            self.locations.append(Location(
                loc_id=loc_id,
                loc_type=LocationType.WORKPLACE,
                x=self.rng.uniform(0, gs),
                y=self.rng.uniform(0, gs),
                capacity=100,
            ))
            loc_id += 1

        # Schools
        n_schools = max(4, gs // 10)
        for _ in range(n_schools):
            self.locations.append(Location(
                loc_id=loc_id,
                loc_type=LocationType.SCHOOL,
                x=self.rng.uniform(0, gs),
                y=self.rng.uniform(0, gs),
                capacity=200,
            ))
            loc_id += 1

        # Hospitals
        n_hospitals = max(2, gs // 20)
        for _ in range(n_hospitals):
            self.locations.append(Location(
                loc_id=loc_id,
                loc_type=LocationType.HOSPITAL,
                x=self.rng.uniform(0, gs),
                y=self.rng.uniform(0, gs),
                capacity=150,
            ))
            loc_id += 1

        # Stores / gathering places
        n_stores = max(8, gs // 6)
        for _ in range(n_stores):
            self.locations.append(Location(
                loc_id=loc_id,
                loc_type=LocationType.STORE,
                x=self.rng.uniform(0, gs),
                y=self.rng.uniform(0, gs),
                capacity=60,
            ))
            loc_id += 1

    def get_locations_by_type(self, loc_type: LocationType) -> list[Location]:
        return [loc for loc in self.locations if loc.loc_type == loc_type]

    def assign_workplaces(self, pop: AgentPopulation):
        """Assign working-age agents to workplaces."""
        workplaces = self.get_locations_by_type(LocationType.WORKPLACE)
        if not workplaces:
            return
        working_age = np.where((pop.ages >= 18) & (pop.ages < 65))[0]
        wp_ids = self.rng.integers(0, len(workplaces), size=len(working_age))
        pop.workplace_id[working_age] = wp_ids

    def move_agents(self, pop: AgentPopulation, lockdown_level: float = 0.0):
        """Move agents for one time step.

        During daytime, agents move toward workplaces/schools/stores.
        lockdown_level in [0, 1] reduces movement probability.

        For performance we do vectorised movement.
        """
        alive = pop.alive_mask()
        quarantined = pop.quarantined
        can_move = alive & ~quarantined

        # Probability of moving away from home
        move_prob = max(0.0, 0.7 * (1.0 - lockdown_level))

        movers = can_move & (self.rng.random(pop.num_agents) < move_prob)

        # Those who move go to a random offset near a workplace/store
        if movers.any():
            n_movers = movers.sum()
            # Random displacement from home
            dx = self.rng.normal(0, self.grid_size * 0.1, size=n_movers).astype(np.float32)
            dy = self.rng.normal(0, self.grid_size * 0.1, size=n_movers).astype(np.float32)
            pop.x[movers] = np.clip(pop.home_x[movers] + dx, 0, self.grid_size - 1)
            pop.y[movers] = np.clip(pop.home_y[movers] + dy, 0, self.grid_size - 1)

        # Non-movers return home
        stay = can_move & ~movers
        pop.x[stay] = pop.home_x[stay]
        pop.y[stay] = pop.home_y[stay]
