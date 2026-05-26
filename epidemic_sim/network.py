"""Social network generation with household clusters and workplace connections."""

from __future__ import annotations

import numpy as np
import networkx as nx

from .agent import AgentPopulation


class SocialNetwork:
    """Builds and manages the social contact network.

    Combines three layers:
    1. Household contacts (fully connected within household)
    2. Workplace / school contacts (subset of coworkers)
    3. Random community contacts (small-world structure)
    """

    def __init__(self, pop: AgentPopulation, rng: np.random.Generator):
        self.pop = pop
        self.rng = rng
        self.graph = nx.Graph()
        self.graph.add_nodes_from(range(pop.num_agents))

    def build_all(self, avg_household_size: float = 3.5,
                  workplace_contacts: int = 5,
                  community_contacts: int = 4):
        """Build the full multi-layer social network."""
        self._build_households(avg_household_size)
        self._build_workplace_contacts(workplace_contacts)
        self._build_community_contacts(community_contacts)
        self._sync_contacts_to_pop()

    def _build_households(self, avg_size: float):
        """Assign agents to households and create fully-connected clusters."""
        n = self.pop.num_agents
        household_id = 0
        idx = 0
        indices = self.rng.permutation(n)

        while idx < n:
            # Household size drawn from Poisson-ish distribution
            size = max(1, int(self.rng.poisson(avg_size - 1)) + 1)
            size = min(size, n - idx, 8)  # cap at 8
            members = indices[idx:idx + size]

            # Assign household
            self.pop.household_id[members] = household_id

            # Place household members near each other
            cx, cy = self.pop.home_x[members[0]], self.pop.home_y[members[0]]
            for m in members[1:]:
                self.pop.home_x[m] = cx + self.rng.normal(0, 0.5)
                self.pop.home_y[m] = cy + self.rng.normal(0, 0.5)
                self.pop.x[m] = self.pop.home_x[m]
                self.pop.y[m] = self.pop.home_y[m]

            # Fully connect household
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    self.graph.add_edge(int(members[i]), int(members[j]),
                                        layer="household")

            household_id += 1
            idx += size

    def _build_workplace_contacts(self, max_contacts: int):
        """Connect coworkers within the same workplace."""
        # Group agents by workplace
        workplaces: dict[int, list[int]] = {}
        for i in range(self.pop.num_agents):
            wp = int(self.pop.workplace_id[i])
            if wp >= 0:
                workplaces.setdefault(wp, []).append(i)

        for wp_id, members in workplaces.items():
            if len(members) <= 1:
                continue
            members_arr = np.array(members)
            for m in members:
                n_contacts = min(max_contacts, len(members) - 1)
                others = members_arr[members_arr != m]
                chosen = self.rng.choice(others, size=n_contacts, replace=False)
                for c in chosen:
                    self.graph.add_edge(m, int(c), layer="workplace")

    def _build_community_contacts(self, avg_contacts: int):
        """Add random community contacts with distance bias (small-world-ish).

        Uses spatial proximity: closer agents are more likely to connect.
        """
        n = self.pop.num_agents
        for i in range(n):
            n_contacts = self.rng.poisson(avg_contacts)
            if n_contacts == 0:
                continue
            n_contacts = min(n_contacts, 10)

            # Pick candidates weighted by inverse distance (approximate)
            # For performance, sample a pool then pick closest
            pool_size = min(50, n - 1)
            pool = self.rng.choice(
                np.delete(np.arange(n), i), size=pool_size, replace=False
            )
            dx = self.pop.home_x[pool] - self.pop.home_x[i]
            dy = self.pop.home_y[pool] - self.pop.home_y[i]
            dist = np.sqrt(dx * dx + dy * dy) + 0.1
            weights = 1.0 / dist
            weights /= weights.sum()

            chosen = self.rng.choice(
                pool, size=min(n_contacts, pool_size), replace=False, p=weights
            )
            for c in chosen:
                self.graph.add_edge(i, int(c), layer="community")

    def _sync_contacts_to_pop(self):
        """Copy adjacency info from graph to population contact lists."""
        for i in range(self.pop.num_agents):
            self.pop.contacts[i] = list(self.graph.neighbors(i))

    def get_network_stats(self) -> dict:
        """Return basic network statistics."""
        degrees = [d for _, d in self.graph.degree()]
        return {
            "nodes": self.graph.number_of_nodes(),
            "edges": self.graph.number_of_edges(),
            "mean_degree": np.mean(degrees),
            "max_degree": max(degrees) if degrees else 0,
            "components": nx.number_connected_components(self.graph),
        }
