"""The regional auction split into driver, region and broker agents.

AgentAuctionMatcher reproduces RegionalBiddingMatcher(mode="auction"), but each
participant is a separate agent that only learns what arrives in its messages.
Messages are delivered in memory, first in first out, within one process.

With strategy="self_interested" the drivers stop bidding for the fleet and bid
on what each request is worth to them (see SelfInterestedDriverAgent). The
auctioneers and the messages are the same in both cases.
"""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from typing import Callable, Optional

from matching.base import BaseMatcher
from matching.regional_bidding import RegionalBiddingMatcher

Region = tuple[int, int]


# Messages

@dataclass(frozen=True)
class RequestInfo:
    """What a driver is told about a request; drivers see nothing else."""
    id: str
    pickup: tuple[int, int]
    dropoff: tuple[int, int]
    provider: str
    fare: float | None = None


@dataclass(frozen=True)
class CallForBids:
    requests: tuple[RequestInfo, ...]


@dataclass(frozen=True)
class Eligibility:
    max_distance: Optional[int]  # None: no request within the pickup cutoff


@dataclass(frozen=True)
class YourTurn:
    reward: float
    prices: tuple[tuple[str, float], ...]  # requests not listed cost 0


@dataclass(frozen=True)
class Bid:
    request_id: str
    increment: float


@dataclass(frozen=True)
class Pass:
    pass


@dataclass(frozen=True)
class Outbid:
    request_id: str


@dataclass(frozen=True)
class Award:
    request_id: str


@dataclass(frozen=True)
class Leftovers:
    region: Region
    driver_ids: tuple[str, ...]
    requests: tuple[RequestInfo, ...]


@dataclass(frozen=True)
class CrossAward:
    driver_id: str
    request_id: str


@dataclass(frozen=True)
class Envelope:
    sender: str
    recipient: str
    message: object


class MessageBus:
    """Deliver messages between agents in the order they were sent."""

    def __init__(self):
        self.agents = {}
        self.log: list[Envelope] = []
        self._queue: deque[Envelope] = deque()

    def register(self, agent):
        self.agents[agent.name] = agent

    def send(self, sender: str, recipient: str, message: object):
        envelope = Envelope(sender, recipient, message)
        self.log.append(envelope)
        self._queue.append(envelope)

    def run(self):
        """Deliver until no messages are in flight."""
        while self._queue:
            envelope = self._queue.popleft()
            self.agents[envelope.recipient].receive(envelope.sender, envelope.message)


# Agents

def driver_name(driver_id: str) -> str:
    return f"driver:{driver_id}"


def region_name(region: Region) -> str:
    return f"region:{region[0]},{region[1]}"


BROKER = "broker"


class DriverAgent:
    """Knows its own position and prices nothing but its own surplus.

    This is the cooperative driver: it bids the auctioneer's shared reward less
    its pickup distance, so every driver wants every request it can reach.
    """

    def __init__(self, driver, bus: MessageBus, pickup_distance: Callable,
                 max_pickup_distance: Optional[int], epsilon: float):
        self.name = driver_name(driver.id)
        self.driver = driver
        self.bus = bus
        self.pickup_distance = pickup_distance
        self.max_pickup_distance = max_pickup_distance
        self.epsilon = epsilon
        self.choices: list[tuple[str, int]] = []
        self.award: Optional[str] = None

    def receive(self, sender: str, message: object):
        if isinstance(message, CallForBids):
            self.choices = []
            for request in message.requests:
                distance = self.pickup_distance(self.driver, request)
                within_cutoff = self.max_pickup_distance is None or distance <= self.max_pickup_distance
                if within_cutoff and self._wants(request, distance):
                    self.choices.append((request.id, distance))
            farthest = max((distance for _, distance in self.choices), default=None)
            self.bus.send(self.name, sender, Eligibility(farthest))
        elif isinstance(message, YourTurn):
            self.bus.send(self.name, sender, self._decide(message.reward, dict(message.prices)))
        elif isinstance(message, Award):
            self.award = message.request_id
        elif isinstance(message, Outbid):
            pass  # the auctioneer queues this driver and sends a new turn
        else:
            raise TypeError(f"{self.name} cannot handle {type(message).__name__}")

    def _decide(self, reward, prices):
        best_request, best, second = None, 0.0, 0.0  # idle is a free outside option
        for request_id, distance in self.choices:
            surplus = self._surplus(reward, request_id, distance, prices.get(request_id, 0.0))
            if surplus > best:
                best_request, best, second = request_id, surplus, best
            elif surplus > second:
                second = surplus
        if best_request is None:
            return Pass()
        return Bid(best_request, best - second + self.epsilon)

    def _wants(self, request: RequestInfo, distance: int) -> bool:
        return True

    def _surplus(self, reward: float, request_id: str, distance: int, price: float) -> float:
        return reward - distance - price


class SelfInterestedDriverAgent(DriverAgent):
    """Bids what a request is worth to this driver, not to the fleet.

    value = fare - cost_per_cell * pickup distance + home bonus if the trip ends
    near home. Requests from a provider the driver does not serve, under its
    minimum fare, or with no known fare are dropped before bidding. The shared
    reward in YourTurn is ignored, so a request nobody values above its price
    goes unassigned.
    """

    def __init__(self, driver, *args, **kwargs):
        if driver.profile is None:
            raise ValueError(f"driver {driver.id} has no profile to bid from")
        super().__init__(driver, *args, **kwargs)
        self.profile = driver.profile
        self.values: dict[str, float] = {}

    def receive(self, sender: str, message: object):
        if isinstance(message, CallForBids):
            self.values = {}
        super().receive(sender, message)

    def _wants(self, request: RequestInfo, distance: int) -> bool:
        profile = self.profile
        if request.fare is None or request.fare < profile.min_fare:
            return False
        if not profile.serves(request.provider):
            return False
        bonus = profile.home_bonus if profile.ends_near_home(request.dropoff) else 0.0
        self.values[request.id] = request.fare - profile.cost_per_cell * distance + bonus
        return True

    def _surplus(self, reward: float, request_id: str, distance: int, price: float) -> float:
        return self.values[request_id] - price


DRIVER_STRATEGIES = {
    "cooperative": DriverAgent,
    "self_interested": SelfInterestedDriverAgent,
}


class _Auction:
    """Prices, ownership and turn order for one sequential auction.

    The owner is a RegionAgent or the BrokerAgent. offers maps each driver ID to
    the requests it is invited to bid on, in the order drivers take turns.
    """

    def __init__(self, owner, offers: dict[str, tuple[RequestInfo, ...]],
                 n_requests: int, on_close: Callable[[list[tuple[str, str]]], None]):
        self.owner = owner
        self.offers = offers
        self.n_requests = n_requests
        self.on_close = on_close
        self.replies: dict[str, Optional[int]] = {}
        self.prices: dict[str, float] = {}
        self.owners: dict[str, str] = {}
        self.queue: deque[str] = deque()
        self.reward = 0.0
        self.turns = 0
        self.bidder: Optional[str] = None

    def open(self):
        for driver_id, requests in self.offers.items():
            self._send(driver_id, CallForBids(requests))

    def handle(self, sender: str, message: object):
        driver_id = sender.removeprefix("driver:")
        if isinstance(message, Eligibility):
            self.replies[driver_id] = message.max_distance
            if len(self.replies) == len(self.offers):
                self._start_bidding()
            return
        if driver_id != self.bidder:
            raise RuntimeError(f"{sender} replied out of turn")
        if isinstance(message, Bid):
            self._accept(driver_id, message)
        self._next_turn()

    def _start_bidding(self):
        eligible = [d for d in self.offers if self.replies[d] is not None]
        if not eligible:
            self.on_close([])
            return
        k = min(len(eligible), self.n_requests)
        max_distance = max(self.replies[d] for d in eligible)
        self.reward = 1 + k * (max_distance + self.owner.epsilon)
        self.queue = deque(eligible)
        self._next_turn()

    def _accept(self, driver_id: str, bid: Bid):
        request_id = bid.request_id
        self.prices[request_id] = self.prices.get(request_id, 0.0) + bid.increment
        if request_id in self.owners:
            displaced = self.owners[request_id]
            self.queue.append(displaced)
            self.owner.stats["regional_displacements"] += 1
            self._send(displaced, Outbid(request_id))
        self.owners[request_id] = driver_id
        self.owner.stats["regional_bids"] += 1

    def _next_turn(self):
        if self.queue and self.turns < self.owner.max_iterations:
            self.turns += 1
            self.bidder = self.queue.popleft()
            self.owner.stats["regional_auction_rounds"] += 1
            self._send(self.bidder, YourTurn(self.reward, tuple(self.prices.items())))
            return
        self.bidder = None
        if self.queue:
            self.owner.stats["regional_iteration_limit_hits"] += 1
        awards = [(driver_id, request_id) for request_id, driver_id in self.owners.items()]
        for driver_id, request_id in awards:
            self._send(driver_id, Award(request_id))
        self.on_close(awards)

    def _send(self, driver_id: str, message: object):
        self.owner.bus.send(self.owner.name, driver_name(driver_id), message)


class _Auctioneer:
    def __init__(self, name: str, bus: MessageBus, stats: Counter, epsilon: float, max_iterations: int):
        self.name = name
        self.bus = bus
        self.stats = stats
        self.epsilon = epsilon
        self.max_iterations = max_iterations
        self.auction: Optional[_Auction] = None


class RegionAgent(_Auctioneer):
    """Auction the requests in one region among the drivers standing in it."""

    def __init__(self, region: Region, driver_ids: list[str], requests: list[RequestInfo],
                 cross_region: bool, **auctioneer):
        super().__init__(region_name(region), **auctioneer)
        self.region = region
        self.driver_ids = driver_ids
        self.requests = requests
        self.cross_region = cross_region
        self.awards: list[tuple[str, str]] = []  # pairs whose driver is in this region

    def start(self):
        if not self.driver_ids or not self.requests:
            self._close([])
            return
        offered = tuple(self.requests)
        self.auction = _Auction(
            self, {d: offered for d in self.driver_ids}, len(self.requests), self._close,
        )
        self.auction.open()

    def receive(self, sender: str, message: object):
        if isinstance(message, CrossAward):
            if message.driver_id in self.driver_ids:
                self.awards.append((message.driver_id, message.request_id))
        else:
            self.auction.handle(sender, message)

    def _close(self, awards):
        self.awards = list(awards)
        if not self.cross_region:
            return
        taken_drivers = {d for d, _ in awards}
        taken_requests = {r for _, r in awards}
        self.bus.send(self.name, BROKER, Leftovers(
            self.region,
            tuple(d for d in self.driver_ids if d not in taken_drivers),
            tuple(r for r in self.requests if r.id not in taken_requests),
        ))


class BrokerAgent(_Auctioneer):
    """Auction what the regions could not place, across region boundaries only."""

    def __init__(self, n_regions_reporting: int, **auctioneer):
        super().__init__(BROKER, **auctioneer)
        self.n_regions_reporting = n_regions_reporting
        self.reports: list[Leftovers] = []
        self.driver_regions: dict[str, Region] = {}
        self.request_regions: dict[str, Region] = {}

    def receive(self, sender: str, message: object):
        if not isinstance(message, Leftovers):
            self.auction.handle(sender, message)
            return
        self.reports.append(message)
        if len(self.reports) == self.n_regions_reporting:
            self._open_auction()

    def _open_auction(self):
        requests = {}
        for report in self.reports:
            self.driver_regions.update((d, report.region) for d in report.driver_ids)
            for request in report.requests:
                requests[request.id] = request
                self.request_regions[request.id] = report.region
        participants = set(self.driver_regions.values()) | set(self.request_regions.values())
        if not self.driver_regions or not requests or len(participants) < 2:
            return
        # Modeled counter shared with the reference: one submission per region.
        self.stats["regional_communication_events"] += len(participants)
        ordered = [requests[r] for r in sorted(requests)]
        offers = {
            d: tuple(r for r in ordered if self.request_regions[r.id] != self.driver_regions[d])
            for d in sorted(self.driver_regions)
        }
        self.auction = _Auction(self, offers, len(ordered), self._close)
        self.auction.open()

    def _close(self, awards):
        for driver_id, request_id in awards:
            for region in (self.driver_regions[driver_id], self.request_regions[request_id]):
                self.bus.send(self.name, region_name(region), CrossAward(driver_id, request_id))
                self.stats["regional_communication_events"] += 1


# Matcher

class AgentAuctionMatcher(BaseMatcher):
    """Run the regional auction as message-passing agents.

    strategy picks how drivers bid: "cooperative" (the default) matches
    RegionalBiddingMatcher exactly; "self_interested" has each driver bid from
    its own profile, which needs drivers created by MatchingEnv.
    """

    def __init__(
        self, n_regions: int = 2, cross_region: bool = True, max_pickup_distance=None,
        *, epsilon: float = 0.5, max_iterations: int = 10_000, strategy: str = "cooperative",
    ):
        if strategy not in DRIVER_STRATEGIES:
            raise ValueError(f"strategy must be one of {sorted(DRIVER_STRATEGIES)}")
        self.strategy = strategy
        # The reference validates the options and defines the region boundaries.
        self.settings = RegionalBiddingMatcher(
            n_regions, cross_region, max_pickup_distance,
            epsilon=epsilon, max_iterations=max_iterations,
        )
        self.last_messages: list[Envelope] = []
        # Both of these accumulate over the matcher's lifetime, so use a fresh
        # matcher for each simulation run.
        self.message_counts: Counter[str] = Counter()
        self.requests_bid_on: set[str] = set()  # IDs that drew at least one Bid

    def match(self, eligible_drivers, waiting_requests, context):
        stats = Counter({
            "regional_bids": 0,
            "regional_auction_rounds": 0,
            "regional_displacements": 0,
            "regional_iteration_limit_hits": 0,
            "regional_cross_assignments": 0,
            "regional_communication_events": 0,
        })
        self.last_messages = []
        if not eligible_drivers or not waiting_requests:
            context.matcher_metrics.update(stats)
            return []

        settings = self.settings
        grid_size = context.config.grid_size
        bus = MessageBus()
        driver_regions = {}
        drivers_by_region = defaultdict(list)
        requests_by_region = defaultdict(list)
        for driver in sorted(eligible_drivers, key=lambda d: d.id):
            region = settings._region(driver.position, grid_size)
            driver_regions[driver.id] = region
            drivers_by_region[region].append(driver.id)
            bus.register(DRIVER_STRATEGIES[self.strategy](
                driver, bus, context.pickup_distance,
                settings.max_pickup_distance, settings.epsilon,
            ))
        request_regions = {}
        for request in sorted(waiting_requests, key=lambda r: r.id):
            region = settings._region(request.pickup, grid_size)
            request_regions[request.id] = region
            requests_by_region[region].append(RequestInfo(
                request.id, request.pickup, request.dropoff, request.provider, request.fare,
            ))

        auctioneer = {
            "bus": bus, "stats": stats,
            "epsilon": settings.epsilon, "max_iterations": settings.max_iterations,
        }
        regions = [
            RegionAgent(
                region, drivers_by_region.get(region, []), requests_by_region.get(region, []),
                settings.cross_region, **auctioneer,
            )
            for region in sorted(set(drivers_by_region) | set(requests_by_region))
        ]
        for region in regions:
            bus.register(region)
        if settings.cross_region:
            bus.register(BrokerAgent(len(regions), **auctioneer))
        for region in regions:
            region.start()
        bus.run()

        assignments = sorted(pair for region in regions for pair in region.awards)
        stats["regional_cross_assignments"] = sum(
            driver_regions[d] != request_regions[r] for d, r in assignments
        )
        context.matcher_metrics.update(stats)
        self.last_messages = bus.log
        self.message_counts.update(type(e.message).__name__ for e in bus.log)
        self.requests_bid_on.update(
            e.message.request_id for e in bus.log if isinstance(e.message, Bid)
        )
        return assignments
