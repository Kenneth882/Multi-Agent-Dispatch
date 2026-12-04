"""Per-driver preferences for the self-interested (Level 2) auction.

Every driver gets a DriverProfile when the fleet is created. The profiles are
drawn from the simulation seed on a random stream of their own, so:

  * the same seed always gives the same profiles, and
  * drawing them does not disturb driver starting positions, which keeps a
    self-interested run paired with the cooperative baseline on the same seed.

Matchers that do not model preferences simply ignore Driver.profile.

The default ranges in FleetPreferences are modelling assumptions, not values
estimated from TLC data.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Optional

import numpy as np

Cell = tuple[int, int]

# Keeps the profile stream separate from the stream that places drivers.
_PROFILE_STREAM = 0x70726F66  # "prof"


@dataclass(frozen=True)
class DriverProfile:
    """What one driver wants. Dollar amounts are in the same units as fares."""
    cost_per_cell: float        # dollars the driver charges itself per pickup cell
    home: Cell                  # the driver's starting cell
    home_bonus: float           # dollars added for a trip ending near home
    home_radius: int            # "near home" means within this many cells (Manhattan)
    provider: Optional[str]     # "uber" or "lyft" only; None takes both
    min_fare: float             # the driver will not bid on a fare below this

    def serves(self, provider: str) -> bool:
        return self.provider is None or self.provider == provider

    def ends_near_home(self, dropoff: Cell) -> bool:
        distance = abs(dropoff[0] - self.home[0]) + abs(dropoff[1] - self.home[1])
        return distance <= self.home_radius


@dataclass(frozen=True)
class FleetPreferences:
    """How profiles are spread across the fleet.

    Each range is (low, high) and every driver draws uniformly from it; set
    low == high to give the whole fleet one value. The two shares are the
    fractions of single-platform drivers; the rest take both.
    """
    cost_per_cell: tuple[float, float] = (1.0, 3.0)
    min_fare: tuple[float, float] = (5.0, 10.0)
    home_bonus: tuple[float, float] = (0.0, 5.0)
    home_radius: int = 2
    uber_only_share: float = 0.3
    lyft_only_share: float = 0.1

    def __post_init__(self):
        for name in ("cost_per_cell", "min_fare", "home_bonus"):
            low, high = getattr(self, name)
            if not (isfinite(low) and isfinite(high) and 0 <= low <= high):
                raise ValueError(f"{name} must be a (low, high) range with 0 <= low <= high")
        if self.home_radius < 0:
            raise ValueError("home_radius must be nonnegative")
        shares = (self.uber_only_share, self.lyft_only_share)
        if min(shares) < 0 or sum(shares) > 1:
            raise ValueError("provider shares must be nonnegative and sum to at most 1")


def assign_profiles(
    homes: list[Cell], seed: int, preferences: FleetPreferences = FleetPreferences(),
) -> list[DriverProfile]:
    """Draw one profile per driver, in fleet order, from the simulation seed.

    Each driver consumes the same number of draws, so a smaller fleet on the
    same seed is a prefix of a larger one.
    """
    rng = np.random.default_rng([_PROFILE_STREAM, seed])
    profiles = []
    for home in homes:
        cost, min_fare, bonus = (
            round(float(rng.uniform(low, high)), 2)
            for low, high in (
                preferences.cost_per_cell, preferences.min_fare, preferences.home_bonus,
            )
        )
        pick = float(rng.random())
        if pick < preferences.uber_only_share:
            provider = "uber"
        elif pick < preferences.uber_only_share + preferences.lyft_only_share:
            provider = "lyft"
        else:
            provider = None
        profiles.append(DriverProfile(
            cost_per_cell=cost, home=home, home_bonus=bonus,
            home_radius=preferences.home_radius, provider=provider, min_fare=min_fare,
        ))
    return profiles
