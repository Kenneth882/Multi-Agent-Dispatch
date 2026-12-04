"""Self-interested drivers bid their own value; the cooperative rule stays the default."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from env.driver_preferences import DriverProfile
from env.matching_env import Driver, MatchingContext, MatchingEnv, PassengerRequest, SimConfig
from matching.agent_auction import AgentAuctionMatcher, Bid, Outbid, Pass


def driver(id_, position, *, cost=1.0, bonus=0.0, radius=0, provider=None, min_fare=0.0, home=(9, 9)):
    profile = DriverProfile(cost, home, bonus, radius, provider, min_fare)
    return Driver(id_, position, profile=profile)


def request(id_, pickup, fare, *, dropoff=(0, 0), provider="uber"):
    return PassengerRequest(id_, provider, pickup, dropoff, 0, fare=fare)


def match(drivers, requests, strategy="self_interested", **options):
    matcher = AgentAuctionMatcher(strategy=strategy, **options)
    result = matcher.match(drivers, requests, MatchingContext(60, {}, {}, SimConfig()))
    return result, matcher


def test_driver_follows_the_money_where_the_cooperative_driver_takes_the_nearest():
    drivers = [driver("d0", (0, 0), cost=2.0)]
    requests = [request("near", (0, 1), 8.0), request("far", (0, 4), 30.0)]
    assert match(drivers, requests, "cooperative")[0] == [("d0", "near")]
    assert match(drivers, requests)[0] == [("d0", "far")]  # 30 - 8 beats 8 - 2


def test_pickup_cost_still_counts():
    drivers = [driver("d0", (0, 0), cost=3.0)]
    requests = [request("near", (0, 1), 10.0), request("far", (0, 4), 12.0)]
    assert match(drivers, requests)[0] == [("d0", "near")]  # 10 - 3 beats 12 - 12


def test_home_bonus_tips_the_choice():
    requests = [request("away", (0, 0), 10.0, dropoff=(0, 4)), request("home", (0, 0), 9.0, dropoff=(4, 3))]
    plain = [driver("d0", (0, 0), home=(4, 4), radius=1, bonus=0.0)]
    homesick = [driver("d0", (0, 0), home=(4, 4), radius=1, bonus=2.0)]
    assert match(plain, requests)[0] == [("d0", "away")]
    assert match(homesick, requests)[0] == [("d0", "home")]


@pytest.mark.parametrize(("profile", "fare", "provider"), [
    ({"provider": "lyft"}, 20.0, "uber"),    # wrong provider
    ({"min_fare": 10.0}, 9.99, "uber"),      # under the minimum fare
    ({}, None, "uber"),                      # no fare to value
])
def test_unwanted_requests_are_dropped_before_bidding(profile, fare, provider):
    drivers = [driver("d0", (0, 0), **profile)]
    requests = [request("r0", (0, 0), fare, provider=provider)]
    assert match(drivers, requests, "cooperative")[0] == [("d0", "r0")]
    result, matcher = match(drivers, requests)
    assert result == []
    # Dropped at the call for bids, so the driver is never given a turn.
    assert matcher.message_counts["YourTurn"] == 0
    assert matcher.message_counts[Bid.__name__] == matcher.message_counts[Pass.__name__] == 0


def test_driver_passes_when_nothing_has_positive_surplus():
    drivers = [driver("d0", (0, 0), cost=3.0)]
    requests = [request("r0", (0, 2), 6.0)]  # worth 6 - 6 = 0 to the driver
    assert match(drivers, requests, "cooperative")[0] == [("d0", "r0")]
    result, matcher = match(drivers, requests)
    assert result == []
    assert matcher.message_counts[Pass.__name__] == 1
    assert matcher.message_counts[Bid.__name__] == 0


def test_bid_uses_the_second_best_gap_and_the_higher_value_wins():
    # d0 values r0 at 20, d1 at 12. Each bids its value over idling plus epsilon,
    # so r0 goes to 20.5 and d1, priced out, passes.
    drivers = [driver("d0", (0, 0), cost=0.0), driver("d1", (0, 0), cost=8.0 / 3)]
    requests = [request("r0", (0, 3), 20.0)]
    result, matcher = match(drivers, requests, cross_region=False)
    assert result == [("d0", "r0")]
    bids = [e.message for e in matcher.last_messages if isinstance(e.message, Bid)]
    assert [(b.request_id, b.increment) for b in bids] == [("r0", 20.5)]
    assert matcher.message_counts[Pass.__name__] == 1

    # With two requests the increment is the gap to the driver's second choice.
    requests = [request("r0", (0, 0), 20.0), request("r1", (0, 0), 14.0)]
    _, matcher = match([driver("d0", (0, 0))], requests, cross_region=False)
    bids = [e.message for e in matcher.last_messages if isinstance(e.message, Bid)]
    assert [(b.request_id, b.increment) for b in bids] == [("r0", 6.5)]


def test_a_driver_who_values_the_request_more_outbids_the_first_bidder():
    # d0 bids first and values r0 at 20 - 2 * 3 = 14; d1 values it at 20 and takes it.
    drivers = [driver("d0", (0, 3), cost=2.0), driver("d1", (0, 0), cost=2.0)]
    result, matcher = match(drivers, [request("r0", (0, 0), 20.0)], cross_region=False)
    assert result == [("d1", "r0")]
    assert matcher.message_counts[Outbid.__name__] == 1
    outbid = [e.recipient for e in matcher.last_messages if isinstance(e.message, Outbid)]
    assert outbid == ["driver:d0"]


def test_drivers_split_requests_instead_of_fighting_over_the_best_one():
    drivers = [driver("d0", (0, 0)), driver("d1", (0, 0))]
    requests = [request("big", (0, 0), 30.0), request("small", (0, 0), 12.0)]
    result, _ = match(drivers, requests, cross_region=False)
    assert result == [("d0", "big"), ("d1", "small")]


def test_broker_auction_uses_the_same_rule():
    # d0 is in region (0, 0); the only request is across the boundary.
    drivers = [driver("d0", (0, 4), cost=2.0)]
    assert match(drivers, [request("r0", (0, 5), 10.0)])[0] == [("d0", "r0")]
    assert match(drivers, [request("r0", (0, 5), 1.5)])[0] == []


def test_strategy_is_opt_in_and_validated():
    assert AgentAuctionMatcher().strategy == "cooperative"
    with pytest.raises(ValueError, match="strategy"):
        AgentAuctionMatcher(strategy="greedy")
    with pytest.raises(ValueError, match="profile"):
        match([Driver("d0", (0, 0))], [request("r0", (0, 0), 10.0)])


def priced_trips(n, seed, duration_seconds):
    rng = np.random.default_rng(seed)
    cell = lambda: rng.integers(0, 10, n)
    return pd.DataFrame({
        "request_time_seconds": np.sort(rng.integers(0, duration_seconds, n)),
        "pickup_row": cell(), "pickup_col": cell(), "dropoff_row": cell(), "dropoff_col": cell(),
        "provider": rng.choice(["uber", "lyft"], n, p=[0.8, 0.2]),
        "base_passenger_fare": rng.uniform(3, 30, n).round(2),
    })


def test_full_simulation_is_reproducible_and_respects_every_profile():
    trips = priced_trips(400, 5, 3600)
    config = SimConfig(n_drivers=20, request_timeout=600)
    run = lambda strategy: MatchingEnv(
        AgentAuctionMatcher(strategy=strategy, max_pickup_distance=5), config, 9, trips,
    )
    env = run("self_interested")
    result = env.run(70)
    assert result.events == run("self_interested").run(70).events

    assigned = [r for r in env.requests.values() if r.assigned_driver_id is not None]
    assert assigned
    for req in assigned:
        profile = env.drivers[req.assigned_driver_id].profile
        assert profile.serves(req.provider)
        assert req.fare >= profile.min_fare

    # Same seed, same fleet and demand: the cooperative run is the paired baseline.
    cooperative = run("cooperative").run(70)
    assert result.metrics["n_assignments"] < cooperative.metrics["n_assignments"]
