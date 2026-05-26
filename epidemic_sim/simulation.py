"""Main simulation engine with time stepping and event processing."""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .agent import AgentPopulation, HealthState
from .disease import DiseaseParams
from .world import World
from .network import SocialNetwork
from .interventions import InterventionPlan, InterventionManager


@dataclass
class DailyStats:
    """Statistics collected each simulation day."""
    day: int = 0
    susceptible: int = 0
    exposed: int = 0
    infected: int = 0
    recovered: int = 0
    dead: int = 0
    new_infections: int = 0
    new_deaths: int = 0
    r_effective: float = 0.0
    vaccinated: int = 0
    quarantined: int = 0


class Simulation:
    """Core epidemic simulation engine.

    Coordinates the population, disease model, world, network,
    and interventions to step through time.
    """

    def __init__(
        self,
        num_agents: int = 5000,
        grid_size: int = 100,
        disease: DiseaseParams | None = None,
        intervention_plan: InterventionPlan | None = None,
        initial_infections: int = 10,
        seed: int = 42,
        label: str = "Simulation",
    ):
        self.label = label
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.disease = disease or DiseaseParams()
        self.intervention_plan = intervention_plan or InterventionPlan()

        # Build population
        self.pop = AgentPopulation(num_agents, grid_size, self.rng)

        # Build world
        self.world = World(grid_size, self.rng)
        self.world.assign_workplaces(self.pop)

        # Build social network
        self.network = SocialNetwork(self.pop, self.rng)
        self.network.build_all(
            avg_household_size=3.5,
            workplace_contacts=5,
            community_contacts=4,
        )

        # Seed initial infections
        self.pop.seed_infections(initial_infections)

        # Intervention manager
        self.intervention_mgr = InterventionManager(self.intervention_plan, self.rng)

        # Tracking
        self.day = 0
        self.history: list[DailyStats] = []
        self._secondary_infections: dict[int, int] = {}  # infected_agent -> count

        # Spatial history for heatmaps (sampled periodically)
        self.spatial_snapshots: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []

    def run(self, num_days: int, verbose: bool = False) -> list[DailyStats]:
        """Run the simulation for a number of days."""
        t0 = time.time()
        for d in range(num_days):
            self.day = d
            stats = self._step()
            self.history.append(stats)

            # Save spatial snapshot every 10 days
            if d % 10 == 0:
                self.spatial_snapshots.append((
                    d,
                    self.pop.x.copy(),
                    self.pop.y.copy(),
                    self.pop.states.copy(),
                ))

            if verbose and d % 20 == 0:
                elapsed = time.time() - t0
                print(
                    f"  [{self.label}] Day {d:3d}: "
                    f"S={stats.susceptible} E={stats.exposed} "
                    f"I={stats.infected} R={stats.recovered} "
                    f"D={stats.dead} R(t)={stats.r_effective:.2f} "
                    f"[{elapsed:.1f}s]"
                )

            # Early termination if no more infections possible
            if stats.infected == 0 and stats.exposed == 0:
                if verbose:
                    print(f"  [{self.label}] Epidemic ended at day {d}.")
                break

        return self.history

    def _step(self):
        """Execute one simulation day."""
        pop = self.pop
        disease = self.disease

        # 1. Apply interventions
        self.intervention_mgr.apply_all(pop, self.day)
        lockdown_level = self.intervention_mgr.get_lockdown_level(self.day)

        # 2. Move agents
        self.world.move_agents(pop, lockdown_level)

        # 3. Transmission (network + spatial proximity)
        new_infections = self._process_transmission()

        # 4. Disease progression
        new_deaths = self._process_progression()

        # 5. Collect stats
        stats = self._collect_stats(new_infections, new_deaths)
        return stats

    def _process_transmission(self) -> int:
        """Process disease transmission via network contacts and proximity."""
        pop = self.pop
        disease = self.disease
        new_infections = 0

        infectious = np.where(pop.infectious_mask())[0]
        if len(infectious) == 0:
            return 0

        susceptible_set = set(np.where(pop.susceptible_mask())[0].tolist())

        for inf_idx in infectious:
            if pop.quarantined[inf_idx]:
                # Quarantined agents have reduced contacts (household only)
                contacts = [c for c in pop.contacts[inf_idx]
                            if pop.household_id[c] == pop.household_id[inf_idx]]
            else:
                contacts = pop.contacts[inf_idx]

            viral_load = disease.viral_load_curve(int(pop.days_in_state[inf_idx]))
            pop.viral_load[inf_idx] = viral_load

            for contact_id in contacts:
                if contact_id not in susceptible_set:
                    continue

                p = disease.effective_transmission_prob(
                    viral_load=viral_load,
                    source_masked=bool(pop.wears_mask[inf_idx]),
                    target_masked=bool(pop.wears_mask[contact_id]),
                    target_vaccinated=bool(pop.vaccinated[contact_id]),
                )

                if self.rng.random() < p:
                    pop.states[contact_id] = HealthState.EXPOSED
                    pop.days_in_state[contact_id] = 0
                    susceptible_set.discard(contact_id)
                    new_infections += 1

                    # Track for R(t)
                    key = int(inf_idx)
                    self._secondary_infections[key] = (
                        self._secondary_infections.get(key, 0) + 1
                    )

        # Also model spatial proximity transmission for non-quarantined
        new_infections += self._proximity_transmission(infectious, susceptible_set)

        return new_infections

    def _proximity_transmission(self, infectious: np.ndarray,
                                susceptible_set: set) -> int:
        """Transmission based on spatial proximity (not in contact list)."""
        if len(infectious) == 0 or len(susceptible_set) == 0:
            return 0

        pop = self.pop
        disease = self.disease
        new_infections = 0

        # For performance: only check a sample of susceptible agents
        susceptible_arr = np.array(list(susceptible_set))
        if len(susceptible_arr) > 500:
            sample = self.rng.choice(susceptible_arr, size=500, replace=False)
        else:
            sample = susceptible_arr

        # Non-quarantined infectious
        non_q_inf = infectious[~pop.quarantined[infectious]]
        if len(non_q_inf) == 0:
            return 0

        # Vectorised distance check
        for s_idx in sample:
            dx = pop.x[non_q_inf] - pop.x[s_idx]
            dy = pop.y[non_q_inf] - pop.y[s_idx]
            dist_sq = dx * dx + dy * dy
            close = non_q_inf[dist_sq < 4.0]  # within ~2 grid units

            for inf_idx in close:
                if int(s_idx) not in susceptible_set:
                    break
                viral_load = pop.viral_load[inf_idx]
                p = disease.effective_transmission_prob(
                    viral_load=viral_load * 0.3,  # reduced for casual contact
                    source_masked=bool(pop.wears_mask[inf_idx]),
                    target_masked=bool(pop.wears_mask[s_idx]),
                    target_vaccinated=bool(pop.vaccinated[s_idx]),
                )
                if self.rng.random() < p:
                    pop.states[s_idx] = HealthState.EXPOSED
                    pop.days_in_state[s_idx] = 0
                    susceptible_set.discard(int(s_idx))
                    new_infections += 1
                    key = int(inf_idx)
                    self._secondary_infections[key] = (
                        self._secondary_infections.get(key, 0) + 1
                    )
                    break  # agent can only be infected once

        return new_infections

    def _process_progression(self) -> int:
        """Progress disease states: E->I, I->R/D."""
        pop = self.pop
        disease = self.disease
        new_deaths = 0

        # Increment days in state for non-dead
        alive = pop.alive_mask()
        pop.days_in_state[alive] += 1

        # Exposed -> Infected
        exposed = np.where(pop.states == HealthState.EXPOSED)[0]
        for idx in exposed:
            incubation = max(1, int(self.rng.normal(disease.incubation_days, 1.5)))
            if pop.days_in_state[idx] >= incubation:
                pop.states[idx] = HealthState.INFECTED
                pop.days_in_state[idx] = 0
                # Assign symptom severity
                if self.rng.random() < disease.asymptomatic_fraction:
                    pop.symptom_severity[idx] = self.rng.uniform(0.0, 0.2)
                else:
                    pop.symptom_severity[idx] = self.rng.uniform(0.2, 1.0)

        # Infected -> Recovered or Dead
        infected = np.where(pop.states == HealthState.INFECTED)[0]
        for idx in infected:
            infectious_period = max(3, int(self.rng.normal(disease.infectious_days, 2.0)))
            if pop.days_in_state[idx] >= infectious_period:
                age = int(pop.ages[idx])
                mortality = disease.get_mortality_rate(age)
                # Severity increases mortality
                mortality *= (1.0 + pop.symptom_severity[idx] * 2.0)
                # Vaccination reduces mortality
                if pop.vaccinated[idx]:
                    mortality *= 0.2

                if self.rng.random() < mortality:
                    pop.states[idx] = HealthState.DEAD
                    new_deaths += 1
                else:
                    pop.states[idx] = HealthState.RECOVERED

                pop.days_in_state[idx] = 0
                pop.viral_load[idx] = 0.0
                pop.quarantined[idx] = False

        return new_deaths

    def _collect_stats(self, new_infections: int, new_deaths: int) -> DailyStats:
        """Collect daily statistics."""
        pop = self.pop

        # Compute R(t) from recent secondary infections
        recently_recovered = np.where(
            (pop.states == HealthState.RECOVERED)
            & (pop.days_in_state < 3)
        )[0]
        if len(recently_recovered) > 0:
            r_vals = [self._secondary_infections.get(int(i), 0)
                      for i in recently_recovered]
            r_eff = float(np.mean(r_vals)) if r_vals else 0.0
        else:
            r_eff = self.history[-1].r_effective if self.history else self.disease.r0

        return DailyStats(
            day=self.day,
            susceptible=int((pop.states == HealthState.SUSCEPTIBLE).sum()),
            exposed=int((pop.states == HealthState.EXPOSED).sum()),
            infected=int((pop.states == HealthState.INFECTED).sum()),
            recovered=int((pop.states == HealthState.RECOVERED).sum()),
            dead=int((pop.states == HealthState.DEAD).sum()),
            new_infections=new_infections,
            new_deaths=new_deaths,
            r_effective=r_eff,
            vaccinated=self.intervention_mgr.vaccinated_count,
            quarantined=int(pop.quarantined.sum()),
        )
