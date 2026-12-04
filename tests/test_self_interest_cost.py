"""Measuring the cost of self-interest: paired runs, per-preference checks, new metrics."""

import random
import sys
from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.driver_preferences import DriverProfile, FleetPreferences
from env.matching_env import Driver, MatchingContext, MatchingEnv, PassengerRequest, SimConfig
from experiments import compare_matchers as comparison
from matching.agent_auction import AgentAuctionMatcher, YourTurn

# Preferences that never stop a driver from bidding; each test changes one of them.
EASY = dict(
    cost_per_cell=(0, 0), min_fare=(0, 0), home_bonus=(0, 0), uber_only_share=0, lyft_only_share=0,
)


def priced_trips(n=400, seed=5, duration_seconds=3600):
    rng = np.random.default_rng(seed)
    cell = lambda: rng.integers(0, 10, n)
    return pd.DataFrame({
        "request_time_seconds": np.sort(rng.integers(0, duration_seconds, n)),
        "pickup_row": cell(), "pickup_col": cell(), "dropoff_row": cell(), "dropoff_col": cell(),
        "provider": rng.choice(["uber", "lyft"], n, p=[0.7, 0.3]),
        "base_passenger_fare": rng.uniform(3, 30, n).round(2),
    })


def simulate(strategy="self_interested", trips=None, fleet=20, **preferences):
    config = SimConfig(
        n_drivers=fleet, request_timeout=600,
        driver_preferences=FleetPreferences(**{**EASY, **preferences}),
    )
    matcher = AgentAuctionMatcher(strategy=strategy, max_pickup_distance=6)
    env = MatchingEnv(matcher, config, 9, priced_trips() if trips is None else trips)
    return env, matcher, env.run(70)


def assigned(env):
    return [r for r in env.requests.values() if r.assigned_driver_id is not None]


# One test per preference

def test_provider_restricted_fleet_never_gets_the_other_providers_requests():
    env, matcher, _ = simulate(uber_only_share=1)
    lyft = {r.id for r in env.requests.values() if r.provider == "lyft"}
    assert lyft and assigned(env)
    assert not lyft & matcher.requests_bid_on
    assert {r.provider for r in assigned(env)} == {"uber"}
    # The cooperative fleet, with the same profiles, serves both.
    baseline, _, _ = simulate("cooperative", uber_only_share=1)
    assert {r.provider for r in assigned(baseline)} == {"uber", "lyft"}


def test_mixed_fleet_only_gives_requests_to_drivers_who_serve_that_provider():
    env, _, _ = simulate(uber_only_share=0.4, lyft_only_share=0.4)
    kinds = Counter(env.drivers[r.assigned_driver_id].profile.provider for r in assigned(env))
    assert kinds["uber"] and kinds["lyft"] and kinds[None]
    for request in assigned(env):
        assert env.drivers[request.assigned_driver_id].profile.serves(request.provider)


def test_fare_below_the_minimum_gets_no_bid():
    env, matcher, _ = simulate(min_fare=(15, 15))
    cheap = {r.id for r in env.requests.values() if r.fare < 15}
    assert cheap and assigned(env)
    assert not cheap & matcher.requests_bid_on
    assert all(r.fare >= 15 for r in assigned(env))
    baseline, _, _ = simulate("cooperative", min_fare=(15, 15))
    assert any(r.fare < 15 for r in assigned(baseline))


def test_pickup_cost_keeps_drivers_from_unprofitable_pickups():
    env, _, result = simulate(cost_per_cell=(4, 4))
    distance = {
        e["request_id"]: MatchingContext.manhattan_distance(e["driver_position"], e["pickup"])
        for e in result.events if e["event"] == "assignment"
    }
    assert max(distance.values()) > 0
    for request in assigned(env):
        assert request.fare > 4 * distance[request.id]
    # At no cost the same fleet accepts pickups it would lose money on at $4 a cell.
    free, _, free_result = simulate(cost_per_cell=(0, 0))
    assert any(
        free.requests[e["request_id"]].fare
        <= 4 * MatchingContext.manhattan_distance(e["driver_position"], e["pickup"])
        for e in free_result.events if e["event"] == "assignment"
    )


def test_home_bonus_draws_trips_that_end_near_home():
    def share_ending_near_home(**preferences):
        env, _, _ = simulate(home_radius=2, **preferences)
        ends = [env.drivers[r.assigned_driver_id].profile.ends_near_home(r.dropoff) for r in assigned(env)]
        return sum(ends) / len(ends)

    assert share_ending_near_home(home_bonus=(25, 25)) > share_ending_near_home(home_bonus=(0, 0))


# Neutral preferences reproduce Level 1

def neutral_case(rng):
    cells = lambda n: [(rng.randrange(10), rng.randrange(10)) for _ in range(n)]
    drivers = [
        Driver(f"d{i}", cell, profile=DriverProfile(1.0, cell, 0.0, 0, None, 0.0))
        for i, cell in enumerate(cells(rng.randint(1, 8)))
    ]
    requests = [
        PassengerRequest(f"r{i}", rng.choice(["uber", "lyft"]), cell, cell, 0)
        for i, cell in enumerate(cells(rng.randint(1, 8)))
    ]
    # One auction, so there is a single shared reward to price the fares at.
    options = {
        "n_regions": 1, "cross_region": False,
        "max_pickup_distance": rng.choice([None, 2, 5]), "max_iterations": rng.choice([4, 10_000]),
    }
    return drivers, requests, options


@pytest.mark.parametrize("seed", range(6))
def test_neutral_preferences_reproduce_level_1_exactly(seed):
    """A driver that charges 1 per cell, with no bonus, floor or provider limit,
    values a request at fare - distance. Level 1 values it at reward - distance,
    so with every fare equal to the reward the two auctions must be identical,
    message for message."""
    rng = random.Random(seed)
    totals = Counter()
    for _ in range(150):
        drivers, requests, options = neutral_case(rng)
        context = lambda: MatchingContext(60, {}, {}, SimConfig())

        def run(strategy, priced):
            matcher = AgentAuctionMatcher(strategy=strategy, **options)
            stats = context()
            return matcher.match(drivers, priced, stats), matcher.last_messages, dict(stats.matcher_metrics)

        _, messages, _ = run("cooperative", requests)
        rewards = {e.message.reward for e in messages if isinstance(e.message, YourTurn)}
        if not rewards:
            continue  # nobody was within the pickup cutoff
        (reward,) = rewards
        priced = [replace(r, fare=reward) for r in requests]
        level_1 = run("cooperative", priced)
        assert run("self_interested", priced) == level_1
        totals.update(type(e.message).__name__ for e in level_1[1])
        totals["assignments"] += len(level_1[0])
    # Guard against a vacuous comparison.
    for kind in ("assignments", "Bid", "Outbid", "Pass", "Award"):
        assert totals[kind] > 0, kind


# Metrics

def test_driver_earnings_total_and_spread():
    trips = pd.DataFrame([
        {"request_time_seconds": 0, "pickup_row": 0, "pickup_col": 0, "dropoff_row": 0,
         "dropoff_col": 1, "provider": "uber", "base_passenger_fare": fare}
        for fare in (12.5, 7.5)
    ])

    class OneDriverTakesAll:
        def match(self, drivers, requests, context):
            mine = [d for d in drivers if d.id == "d0"]
            return [(mine[0].id, min(requests, key=lambda r: r.id).id)] if mine and requests else []

    metrics = MatchingEnv(OneDriverTakesAll(), SimConfig(n_drivers=2), 1, trips).run(60).metrics
    assert metrics["n_completed"] == 2
    assert metrics["total_driver_earnings"] == 20.0
    assert metrics["avg_driver_earnings"] == 10.0
    assert metrics["driver_earnings_std"] == 10.0
    assert (metrics["driver_earnings_min"], metrics["driver_earnings_max"]) == (0.0, 20.0)
    assert metrics["driver_earnings_gini"] == pytest.approx(0.5)


def test_earnings_without_fares_are_zero_with_no_spread_to_report():
    env, _, result = simulate("cooperative", trips=priced_trips().drop(columns="base_passenger_fare"))
    assert result.metrics["n_completed"] > 0
    assert result.metrics["total_driver_earnings"] == 0.0
    assert np.isnan(result.metrics["driver_earnings_gini"])


def test_runner_reports_requests_without_a_bid_for_the_paired_auctions():
    trips = pd.DataFrame([
        {"request_time_seconds": 0, "pickup_row": row, "pickup_col": 0, "dropoff_row": row,
         "dropoff_col": 1, "provider": "uber", "base_passenger_fare": fare}
        for row, fare in ((0, 40.0), (9, 1.0))  # no default profile accepts a $1 fare
    ])
    config = SimConfig(n_drivers=6)
    run = lambda algorithm: comparison.run_matcher(algorithm, None, config, 42, trips, 30, False)
    cooperative, selfish = run("agent_auction"), run("agent_auction_selfish")
    assert cooperative["n_requests_without_bid"] == 0
    assert selfish["n_requests_without_bid"] == 1
    assert (cooperative["n_completed"], selfish["n_completed"]) == (2, 1)
    assert (cooperative["total_driver_earnings"], selfish["total_driver_earnings"]) == (41.0, 40.0)
    assert "n_requests_without_bid" not in run("greedy")


def test_cli_runs_the_selfish_auction_beside_its_baseline(tmp_path):
    trips = priced_trips(120, 3, 1200).assign(
        request_datetime=lambda d: pd.Timestamp("2023-01-18 11:00") + pd.to_timedelta(d["request_time_seconds"], unit="s"),
        PULocationID=lambda d: d["pickup_row"] * 10 + d["pickup_col"] + 1,
        DOLocationID=lambda d: d["dropoff_row"] * 10 + d["dropoff_col"] + 1,
    )
    scenario = tmp_path / "priced.parquet"
    trips.to_parquet(scenario, index=False)
    zones = tmp_path / "zones.json"
    zones.write_text(pd.Series({r * 10 + c + 1: [r, c] for r in range(10) for c in range(10)}).to_json())
    comparison.main([
        "--scenarios", str(scenario), "--zone-map", str(zones),
        "--algorithms", "agent_auction", "agent_auction_selfish",
        "--fleet-sizes", "10", "--sampling-rates", "100", "--seeds", "42", "--pickup-cutoffs", "4",
        "--duration-minutes", "30", "--no-memory", "--output-dir", str(tmp_path / "out"),
    ])
    rows = pd.read_csv(tmp_path / "out" / "metrics.csv").set_index("algorithm")
    assert list(rows.index) == ["agent_auction", "agent_auction_selfish"]
    assert rows["n_requests_total"].nunique() == 1
    assert rows.loc["agent_auction_selfish", "n_requests_without_bid"] > rows.loc["agent_auction", "n_requests_without_bid"]
    assert (rows["total_driver_earnings"] > 0).all()
    table = (tmp_path / "out" / "comparison.md").read_text()
    assert "Selfish agent auction" in table and "Requests with no bid" in table
    assert (tmp_path / "out" / "scenario_1_comparison.png").exists()


# Breakdown by preference

def test_breakdown_variants_switch_on_one_preference_and_keep_each_drivers_draws():
    from env.driver_preferences import assign_profiles
    from experiments.self_interest_breakdown import VARIANTS

    homes = [(i % 10, i // 10) for i in range(60)]
    fleets = {name: assign_profiles(homes, 42, preferences) for name, (_, preferences, _) in VARIANTS.items()}
    assert fleets["all"] == fleets["cooperative"]
    on = {"min_fare": {"min_fare"}, "home_bonus": {"home_bonus"}, "provider": {"provider"}, "core": set()}
    for name, active in on.items():
        for profile, full in zip(fleets[name], fleets["all"]):
            assert profile.cost_per_cell == full.cost_per_cell
            assert profile.min_fare == (full.min_fare if "min_fare" in active else 0)
            assert profile.home_bonus == (full.home_bonus if "home_bonus" in active else 0)
            assert profile.provider == (full.provider if "provider" in active else None)


def test_breakdown_summary_compares_each_variant_with_the_cooperative_run():
    from experiments.self_interest_breakdown import summarize

    rows = [
        {"scenario": "s", "fleet_size": 1, "sampling_percent": 1, "seed": seed, "pickup_cutoff_cells": "3",
         "variant": variant, "n_requests_total": 10, "n_completed": completed, "n_expired": 10 - completed,
         "n_requests_without_bid": 10 - completed, "total_driver_earnings": 10.0 * completed,
         "avg_wait_seconds": 60.0, "driver_earnings_gini": 0.5}
        for seed, pair in ((1, (10, 8)), (2, (6, 6)))
        for variant, completed in zip(("cooperative", "core"), pair)
    ]
    summary = summarize(pd.DataFrame(rows)).set_index("variant")
    assert summary.loc["core", "n_completed"] == 14
    assert summary.loc["core", "completed_change_percent"] == pytest.approx(-12.5)
    assert (summary.loc["core", "runs_with_fewer_completed"], summary.loc["core", "runs"]) == (1, 2)
