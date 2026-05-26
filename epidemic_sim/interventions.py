"""Intervention strategies: lockdown, masks, vaccination, contact tracing, quarantine."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .agent import AgentPopulation, HealthState


@dataclass
class InterventionPlan:
    """Defines when and how interventions are applied.

    Each intervention has a trigger (day or threshold) and parameters.
    """
    # Lockdown: (start_day, end_day, level 0-1)
    lockdowns: list[tuple[int, int, float]] = field(default_factory=list)

    # Mask mandate: (start_day, compliance_fraction)
    mask_mandates: list[tuple[int, float]] = field(default_factory=list)

    # Vaccination campaign: (start_day, daily_doses, prioritize_elderly)
    vaccination_campaigns: list[tuple[int, int, bool]] = field(default_factory=list)

    # Contact tracing: (start_day, tracing_probability, quarantine_days)
    contact_tracing: list[tuple[int, float, int]] = field(default_factory=list)

    # Travel restriction: (start_day, end_day, movement_reduction)
    travel_restrictions: list[tuple[int, int, float]] = field(default_factory=list)


class InterventionManager:
    """Applies interventions to the population at each time step."""

    def __init__(self, plan: InterventionPlan, rng: np.random.Generator):
        self.plan = plan
        self.rng = rng
        self.vaccinated_count = 0
        self.quarantine_end: dict[int, int] = {}  # agent_id -> day quarantine ends

    def get_lockdown_level(self, day: int) -> float:
        """Return the current lockdown level (0 = none, 1 = full)."""
        level = 0.0
        for start, end, lv in self.plan.lockdowns:
            if start <= day <= end:
                level = max(level, lv)
        for start, end, reduction in self.plan.travel_restrictions:
            if start <= day <= end:
                level = max(level, reduction)
        return level

    def apply_mask_mandates(self, pop: AgentPopulation, day: int):
        """Apply mask mandates based on compliance fraction."""
        for start, compliance in self.plan.mask_mandates:
            if day == start:
                # Each agent has `compliance` probability of wearing a mask
                pop.wears_mask = self.rng.random(pop.num_agents) < compliance

    def apply_vaccination(self, pop: AgentPopulation, day: int):
        """Run vaccination campaign for this day."""
        for start, daily_doses, prioritize_elderly in self.plan.vaccination_campaigns:
            if day < start:
                continue
            # Find eligible: alive, susceptible or recovered, not yet vaccinated
            eligible = (
                (pop.states != HealthState.DEAD)
                & ~pop.vaccinated
            )
            eligible_indices = np.where(eligible)[0]
            if len(eligible_indices) == 0:
                continue

            doses_today = min(daily_doses, len(eligible_indices))

            if prioritize_elderly:
                # Sort eligible by age descending, vaccinate oldest first
                ages = pop.ages[eligible_indices]
                order = np.argsort(-ages)
                chosen = eligible_indices[order[:doses_today]]
            else:
                chosen = self.rng.choice(eligible_indices, size=doses_today, replace=False)

            pop.vaccinated[chosen] = True
            self.vaccinated_count += doses_today

    def apply_contact_tracing(self, pop: AgentPopulation, day: int):
        """Trace contacts of newly symptomatic individuals and quarantine them."""
        for start, trace_prob, q_days in self.plan.contact_tracing:
            if day < start:
                continue

            # Find newly symptomatic (infected with severity > 0.3, day 2-3)
            symptomatic = np.where(
                (pop.states == HealthState.INFECTED)
                & (pop.symptom_severity > 0.3)
                & (pop.days_in_state >= 2)
                & (pop.days_in_state <= 3)
                & ~pop.quarantined
            )[0]

            for agent_idx in symptomatic:
                # Quarantine the symptomatic agent
                pop.quarantined[agent_idx] = True
                self.quarantine_end[int(agent_idx)] = day + q_days

                # Trace contacts
                for contact_id in pop.contacts[agent_idx]:
                    if self.rng.random() < trace_prob:
                        if pop.states[contact_id] != HealthState.DEAD:
                            pop.quarantined[contact_id] = True
                            self.quarantine_end[contact_id] = day + q_days

    def release_quarantined(self, pop: AgentPopulation, day: int):
        """Release agents whose quarantine period has ended."""
        to_remove = []
        for agent_id, end_day in self.quarantine_end.items():
            if day >= end_day:
                pop.quarantined[agent_id] = False
                to_remove.append(agent_id)
        for aid in to_remove:
            del self.quarantine_end[aid]

    def apply_all(self, pop: AgentPopulation, day: int):
        """Apply all interventions for this day."""
        self.apply_mask_mandates(pop, day)
        self.apply_vaccination(pop, day)
        self.apply_contact_tracing(pop, day)
        self.release_quarantined(pop, day)
