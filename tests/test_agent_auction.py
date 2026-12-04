"""AgentAuctionMatcher must reproduce RegionalBiddingMatcher's auction exactly."""

import random
import sys
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from config.paths import PROCESSED_DIR, ZONE_GRID_MAP
from env.matching_env import (
    Driver, MatchingContext, MatchingEnv, PassengerRequest, SimConfig,
    load_trips_for_simulation, make_synthetic_trips,
)
from experiments.compare_matchers import sample_requests
from matching import RegionalBiddingMatcher
from matching.agent_auction import (
    BROKER, AgentAuctionMatcher, Award, Bid, CallForBids, CrossAward, Eligibility,
    Leftovers, Outbid, Pass, YourTurn,
)


def run(matcher, driver_positions, request_positions):
    drivers = [Driver(f"d{i}", pos) for i, pos in enumerate(driver_positions)]
    requests = [PassengerRequest(f"r{i}", "test", pos, pos, 0) for i, pos in enumerate(request_positions)]
    context = MatchingContext(60, {}, {}, SimConfig())
    result = matcher.match(drivers, requests, context)
    return result, dict(context.matcher_metrics), context.candidate_pairs_considered


def assert_same(driver_positions, request_positions, **options):
    expected = run(RegionalBiddingMatcher(**options), driver_positions, request_positions)
    actual = run(AgentAuctionMatcher(**options), driver_positions, request_positions)
    assert actual == expected, (driver_positions, request_positions, options)
    return actual


def random_case(rng):
    # A small span crowds the cells, which produces ties and price wars. More
    # than ten IDs exercises string ordering (d10 sorts before d2).
    span = rng.choice([2, 4, 10])

    def cells():
        return [(rng.randrange(span), rng.randrange(span)) for _ in range(rng.randrange(0, 26))]

    options = {
        "n_regions": rng.choice([1, 2, 3, 5, 10]),
        "cross_region": rng.random() < 0.7,
        "max_pickup_distance": rng.choice([None, 0, 1, 3, 18]),
        "epsilon": rng.choice([0.1, 0.3, 0.5, 2.0]),
        "max_iterations": rng.choice([1, 2, 7, 25, 10_000]),
    }
    return cells(), cells(), options


@pytest.mark.parametrize("seed", range(8))
def test_random_inputs_match_reference(seed):
    rng = random.Random(seed)
    totals = Counter()
    for _ in range(150):
        drivers, requests, options = random_case(rng)
        _, metrics, _ = assert_same(drivers, requests, **options)
        totals.update(metrics)
    # Guard against a vacuous comparison: every auction behavior was exercised.
    for key in ("regional_bids", "regional_displacements", "regional_iteration_limit_hits",
                "regional_cross_assignments", "regional_communication_events"):
        assert totals[key] > 0, key


@pytest.mark.parametrize(("drivers", "requests", "options"), [
    ([], [(0, 0)], {}),
    ([(0, 0)], [], {}),
    ([(0, 0)], [(9, 9)], {"cross_region": False}),
    ([(0, 0)], [(9, 9)], {"max_pickup_distance": 0}),
    ([(0, 1), (0, 2)], [(0, 2), (0, 0)], {"cross_region": False, "max_pickup_distance": 1}),
    ([(0, 4), (1, 4)], [(0, 4), (1, 5)], {"max_pickup_distance": 1}),
    ([(0, 0)] * 12, [(0, 0)] * 12, {}),
])
def test_edge_cases_match_reference(drivers, requests, options):
    assert_same(drivers, requests, **options)


def simulate(matcher, trips, fleet, seed, steps):
    env = MatchingEnv(matcher, SimConfig(n_drivers=fleet, request_timeout=600), seed, trips)
    return env.run(steps)


@pytest.mark.parametrize("options", [
    {},
    {"cross_region": False},
    {"n_regions": 3, "max_pickup_distance": 3},
    {"max_iterations": 3},
])
def test_full_simulation_matches_reference(options):
    trips = make_synthetic_trips(n=600, seed=11, duration_seconds=3600)
    expected = simulate(RegionalBiddingMatcher(**options), trips, 25, 7, 75)
    actual = simulate(AgentAuctionMatcher(**options), trips, 25, 7, 75)
    assert expected.metrics["n_assignments"] > 0
    assert actual.events == expected.events
    assert actual.metrics == expected.metrics


@pytest.mark.parametrize("window", ["midday", "peak"])
@pytest.mark.parametrize("cross_region", [False, True])
def test_tlc_scenario_matches_reference(window, cross_region):
    scenario = PROCESSED_DIR / "scenarios" / f"{window}.parquet"
    if not scenario.exists() or not ZONE_GRID_MAP.exists():
        pytest.skip("January 18 scenario exports are not available")
    source = load_trips_for_simulation(scenario, ZONE_GRID_MAP, sim_duration_seconds=180 * 60)
    trips = sample_requests(source, 2, 42)
    options = {"cross_region": cross_region, "max_pickup_distance": 3}
    expected = simulate(RegionalBiddingMatcher(**options), trips, 20, 42, 180)
    actual = simulate(AgentAuctionMatcher(**options), trips, 20, 42, 180)
    assert actual.events == expected.events
    assert actual.metrics == expected.metrics


def kind(name):
    return name.split(":")[0]


def test_messages_follow_the_protocol():
    matcher = AgentAuctionMatcher(max_pickup_distance=1)
    result, _, _ = run(matcher, [(0, 4), (1, 4)], [(0, 4), (1, 5)])
    assert result == [("d0", "r0"), ("d1", "r1")]

    routes = {(kind(e.sender), kind(e.recipient), type(e.message)) for e in matcher.last_messages}
    expected = set()
    for auctioneer in ("region", "broker"):
        expected |= {(auctioneer, "driver", m) for m in (CallForBids, YourTurn, Award)}
        expected |= {("driver", auctioneer, m) for m in (Eligibility, Bid)}
    expected |= {("region", "broker", Leftovers), ("broker", "region", CrossAward)}
    expected.add(("driver", "region", Pass))  # d1 is priced out of r0 locally
    assert routes == expected

    # d1 is in region (0, 0) and r1 in region (0, 1), so both hear of the award.
    told = [e.recipient for e in matcher.last_messages if isinstance(e.message, CrossAward)]
    assert told == ["region:0,0", "region:0,1"]


def test_drivers_are_outbid_and_pass_by_message():
    matcher = AgentAuctionMatcher(cross_region=False)
    run(matcher, [(0, 0), (0, 0), (0, 0)], [(0, 0), (0, 1)])
    assert matcher.message_counts[Outbid.__name__] > 0
    assert matcher.message_counts[Pass.__name__] > 0


def test_strict_local_sends_nothing_to_a_broker_or_across_regions():
    rng = random.Random(3)
    cells = lambda: [(rng.randrange(10), rng.randrange(10)) for _ in range(20)]
    drivers, requests = cells(), cells()
    matcher = AgentAuctionMatcher(cross_region=False)
    run(matcher, drivers, requests)
    assert matcher.last_messages
    home = {f"driver:d{i}": f"region:{r // 5},{c // 5}" for i, (r, c) in enumerate(drivers)}
    for envelope in matcher.last_messages:
        assert BROKER not in (envelope.sender, envelope.recipient)
        driver, region = sorted((envelope.sender, envelope.recipient))
        assert home[driver] == region
        if isinstance(envelope.message, CallForBids):
            for request in envelope.message.requests:
                row, col = request.pickup
                assert region == f"region:{row // 5},{col // 5}"


def test_message_totals_accumulate_while_last_messages_resets():
    matcher = AgentAuctionMatcher()
    run(matcher, [(0, 0)], [(0, 0)])
    first = len(matcher.last_messages)
    run(matcher, [(0, 0)], [(0, 0)])
    assert len(matcher.last_messages) == first
    assert sum(matcher.message_counts.values()) == 2 * first
    run(matcher, [], [])
    assert matcher.last_messages == []


@pytest.mark.parametrize("options", [
    {"n_regions": 0}, {"max_pickup_distance": -1}, {"epsilon": 0}, {"max_iterations": 0},
])
def test_invalid_configuration(options):
    with pytest.raises(ValueError):
        AgentAuctionMatcher(**options)


def test_call_for_bids_carries_fare_dropoff_and_provider():
    request = PassengerRequest("r0", "lyft", (0, 0), (3, 4), 0, fare=21.5)
    matcher = AgentAuctionMatcher()
    matcher.match([Driver("d0", (0, 0))], [request], MatchingContext(60, {}, {}, SimConfig()))
    offered = {
        info for e in matcher.last_messages if isinstance(e.message, CallForBids)
        for info in e.message.requests
    }
    assert [(i.id, i.pickup, i.dropoff, i.provider, i.fare) for i in offered] == [
        ("r0", (0, 0), (3, 4), "lyft", 21.5),
    ]
