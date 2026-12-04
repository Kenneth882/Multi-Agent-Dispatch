"""Per-driver preference profiles are seeded, reproducible and leave the baseline alone."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.driver_preferences import DriverProfile, FleetPreferences, assign_profiles
from env.matching_env import MatchingEnv, SimConfig, make_synthetic_trips
from matching import AgentAuctionMatcher, GreedyMatcher


def fleet(seed, n_drivers=40, **config):
    env = MatchingEnv(GreedyMatcher(), SimConfig(n_drivers=n_drivers, **config), seed)
    env.reset()
    drivers = list(env.drivers.values())
    assert len(drivers) == n_drivers
    return drivers


def test_every_driver_gets_a_profile_inside_the_configured_ranges():
    preferences = FleetPreferences()
    for driver in fleet(42, 200):
        profile = driver.profile
        assert profile.home == driver.position
        assert preferences.cost_per_cell[0] <= profile.cost_per_cell <= preferences.cost_per_cell[1]
        assert preferences.min_fare[0] <= profile.min_fare <= preferences.min_fare[1]
        assert preferences.home_bonus[0] <= profile.home_bonus <= preferences.home_bonus[1]
        assert profile.home_radius == preferences.home_radius
        assert profile.provider in {None, "uber", "lyft"}


def test_profiles_depend_only_on_the_seed():
    profiles = lambda seed, n=40: [d.profile for d in fleet(seed, n)]
    assert profiles(42) == profiles(42)
    assert profiles(42) != profiles(43)
    assert profiles(42, 10) == profiles(42, 40)[:10]

    env = MatchingEnv(GreedyMatcher(), SimConfig(n_drivers=40), 42)
    env.run(5)
    assert [d.profile for d in env.drivers.values()] == profiles(42)


def test_fleet_differs_between_drivers_and_mixes_providers():
    profiles = [d.profile for d in fleet(42, 200)]
    assert len({p.cost_per_cell for p in profiles}) > 50
    shares = {name: sum(p.provider == name for p in profiles) / 200 for name in ("uber", "lyft", None)}
    assert shares["uber"] == pytest.approx(0.3, abs=0.1)
    assert shares["lyft"] == pytest.approx(0.1, abs=0.07)
    assert shares[None] == pytest.approx(0.6, abs=0.1)


def test_preferences_do_not_change_positions_or_a_cooperative_run():
    """The cooperative baseline is identical whatever the fleet's preferences are."""
    other = FleetPreferences(cost_per_cell=(9, 9), min_fare=(50, 50), uber_only_share=1, lyft_only_share=0)
    assert [d.position for d in fleet(7)] == [d.position for d in fleet(7, driver_preferences=other)]

    trips = make_synthetic_trips(n=60, seed=7, duration_seconds=1800)
    runs = [
        MatchingEnv(AgentAuctionMatcher(), SimConfig(n_drivers=15, **config), 7, trips).run(30)
        for config in ({}, {"driver_preferences": other})
    ]
    assert runs[0].metrics["n_assignments"] > 0
    assert runs[0].events == runs[1].events


def test_fleet_preferences_can_pin_the_whole_fleet():
    pinned = FleetPreferences(
        cost_per_cell=(2, 2), min_fare=(8, 8), home_bonus=(0, 0), home_radius=1,
        uber_only_share=0, lyft_only_share=1,
    )
    profiles = assign_profiles([(0, 0), (4, 5)], seed=1, preferences=pinned)
    assert profiles == [
        DriverProfile(2.0, (0, 0), 0.0, 1, "lyft", 8.0),
        DriverProfile(2.0, (4, 5), 0.0, 1, "lyft", 8.0),
    ]


def test_profile_helpers():
    profile = DriverProfile(2.0, (4, 4), 3.0, 2, "uber", 8.0)
    assert profile.serves("uber") and not profile.serves("lyft")
    assert DriverProfile(2.0, (4, 4), 3.0, 2, None, 8.0).serves("lyft")
    assert profile.ends_near_home((4, 6)) and profile.ends_near_home((5, 5))
    assert not profile.ends_near_home((6, 5))


@pytest.mark.parametrize("bad", [
    {"cost_per_cell": (3, 1)}, {"min_fare": (-1, 5)}, {"home_radius": -1},
    {"uber_only_share": 0.8, "lyft_only_share": 0.3}, {"lyft_only_share": -0.1},
])
def test_invalid_fleet_preferences_are_rejected(bad):
    with pytest.raises(ValueError):
        FleetPreferences(**bad)
