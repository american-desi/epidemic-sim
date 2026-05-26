"""Disease parameters and variant support."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class DiseaseParams:
    """Parameters defining a disease and its behaviour.

    Attributes:
        name: Human-readable name.
        r0: Basic reproduction number.
        incubation_days: Mean days from exposure to infectiousness.
        infectious_days: Mean days of infectiousness.
        mortality_by_age: Dict mapping (min_age, max_age) to mortality rate.
        transmission_prob: Per-contact probability of transmission.
        vaccine_efficacy: Reduction in susceptibility after vaccination.
        mask_reduction: Reduction factor when either party wears a mask.
        asymptomatic_fraction: Fraction of infections that are asymptomatic.
    """
    name: str = "COVID-like"
    r0: float = 2.8
    incubation_days: float = 5.0
    infectious_days: float = 10.0
    mortality_by_age: dict = field(default_factory=lambda: {
        (0, 10): 0.0001,
        (10, 20): 0.0002,
        (20, 30): 0.001,
        (30, 40): 0.002,
        (40, 50): 0.004,
        (50, 60): 0.013,
        (60, 70): 0.036,
        (70, 80): 0.08,
        (80, 100): 0.148,
    })
    transmission_prob: float = 0.05
    vaccine_efficacy: float = 0.80
    mask_reduction: float = 0.50
    asymptomatic_fraction: float = 0.35

    def get_mortality_rate(self, age: int) -> float:
        """Return mortality rate for a given age."""
        for (lo, hi), rate in self.mortality_by_age.items():
            if lo <= age < hi:
                return rate
        return 0.05  # fallback for very old ages

    def viral_load_curve(self, days_infected: int) -> float:
        """Model viral load over the course of infection.

        Peaks around day 3-5 then declines.
        """
        peak_day = min(self.infectious_days * 0.35, 5.0)
        if days_infected <= peak_day:
            return min(1.0, days_infected / max(peak_day, 1.0))
        else:
            remaining = self.infectious_days - peak_day
            if remaining <= 0:
                return 0.0
            decline = (days_infected - peak_day) / remaining
            return max(0.0, 1.0 - decline)

    def effective_transmission_prob(
        self,
        viral_load: float,
        source_masked: bool,
        target_masked: bool,
        target_vaccinated: bool,
    ) -> float:
        """Compute effective per-contact transmission probability."""
        p = self.transmission_prob * viral_load
        if source_masked:
            p *= (1.0 - self.mask_reduction)
        if target_masked:
            p *= (1.0 - self.mask_reduction)
        if target_vaccinated:
            p *= (1.0 - self.vaccine_efficacy)
        return p


@dataclass
class Variant(DiseaseParams):
    """A disease variant with modified parameters."""
    parent_name: str = "COVID-like"

    @classmethod
    def create_delta_like(cls) -> "Variant":
        return cls(
            name="Delta-like",
            r0=5.0,
            incubation_days=4.0,
            infectious_days=10.0,
            transmission_prob=0.08,
            vaccine_efficacy=0.65,
            asymptomatic_fraction=0.25,
        )

    @classmethod
    def create_omicron_like(cls) -> "Variant":
        return cls(
            name="Omicron-like",
            r0=9.0,
            incubation_days=3.0,
            infectious_days=7.0,
            transmission_prob=0.10,
            vaccine_efficacy=0.45,
            mask_reduction=0.40,
            asymptomatic_fraction=0.50,
            mortality_by_age={
                (0, 10): 0.00005,
                (10, 20): 0.0001,
                (20, 30): 0.0005,
                (30, 40): 0.001,
                (40, 50): 0.002,
                (50, 60): 0.006,
                (60, 70): 0.018,
                (70, 80): 0.04,
                (80, 100): 0.08,
            },
        )
