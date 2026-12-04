"""Break the cost of self-interested drivers down by preference.

Every variant runs the same seeded fleet on the same sampled demand as the
cooperative agent auction. "core" is the self-interested rule on its own: each
driver bids fare minus its pickup cost, with no minimum fare, home bonus or
provider restriction. The next three variants switch on one preference each,
and "all" is the full default profile used by agent_auction_selfish.

Profiles draw a fixed number of random values per driver, so a driver keeps the
same pickup cost, minimum fare, bonus and provider draw in every variant; a
variant only decides which of them take effect.
"""

import argparse
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import PROCESSED_DIR, RESULTS_DIR, ZONE_GRID_MAP
from env.driver_preferences import FleetPreferences
from env.matching_env import SimConfig, load_trips_for_simulation
from experiments.compare_matchers import GRID_SIZE, parse_cutoff, run_matcher, sample_requests

DEFAULT = FleetPreferences()
CORE = replace(DEFAULT, min_fare=(0, 0), home_bonus=(0, 0), uber_only_share=0, lyft_only_share=0)
# variant -> (algorithm, fleet preferences, label)
VARIANTS = {
    "cooperative": ("agent_auction", DEFAULT, "Cooperative"),
    "core": ("agent_auction_selfish", CORE, "Fare minus pickup cost"),
    "min_fare": ("agent_auction_selfish", replace(CORE, min_fare=DEFAULT.min_fare), "+ minimum fare"),
    "home_bonus": ("agent_auction_selfish", replace(CORE, home_bonus=DEFAULT.home_bonus), "+ home bonus"),
    "provider": ("agent_auction_selfish", replace(
        CORE, uber_only_share=DEFAULT.uber_only_share, lyft_only_share=DEFAULT.lyft_only_share,
    ), "+ provider restriction"),
    "all": ("agent_auction_selfish", DEFAULT, "All preferences"),
}
KEYS = ["scenario", "fleet_size", "sampling_percent", "seed", "pickup_cutoff_cells"]
TOTALS = {
    "n_completed": "Completed", "n_expired": "Expired",
    "n_requests_without_bid": "Never bid on", "total_driver_earnings": "Earnings ($)",
}
MEANS = {"avg_wait_seconds": "Avg wait (s)", "driver_earnings_gini": "Earnings Gini"}


def summarize(results):
    """One row per cutoff and variant: totals over the grid and means of per-run averages."""
    order = [v for v in VARIANTS if v in set(results["variant"])]
    grouped = results.groupby(["pickup_cutoff_cells", "variant"], sort=False)
    summary = grouped[list(TOTALS)].sum().join(grouped[list(MEANS)].mean())
    summary.insert(0, "n_requests", grouped["n_requests_total"].sum())
    baseline = summary.xs("cooperative", level="variant")["n_completed"]
    cutoffs = summary.index.get_level_values("pickup_cutoff_cells")
    summary["completed_change_percent"] = (
        100 * (summary["n_completed"] / baseline.reindex(cutoffs).to_numpy() - 1)
    )
    wide = results.pivot_table(index=KEYS, columns="variant", values="n_completed")
    fewer = wide.lt(wide["cooperative"], axis=0).groupby("pickup_cutoff_cells").sum().stack()
    summary["runs_with_fewer_completed"] = fewer.reindex(summary.index).to_numpy()
    summary["runs"] = grouped.size()
    cutoff_order = list(dict.fromkeys(cutoffs))
    return summary.reindex(pd.MultiIndex.from_product(
        [cutoff_order, order], names=summary.index.names,
    )).reset_index()


def write_outputs(results, output):
    results.to_csv(output / "metrics.csv", index=False, float_format="%.9g")
    summary = summarize(results)
    summary.to_csv(output / "summary.csv", index=False, float_format="%.9g")

    headings = ["Cutoff (cells)", "Drivers bid on", *TOTALS.values(), *MEANS.values(),
                "Completed vs cooperative", "Runs with fewer completed"]
    lines = [
        "# Cost of self-interest by preference", "",
        "Totals are over every run in the grid; wait and Gini are means of per-run values.",
        "Each selfish variant is paired with the cooperative run on the same seed, fleet and demand.", "",
        "| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |",
    ]
    for row in summary.to_dict("records"):
        cooperative = row["variant"] == "cooperative"
        lines.append("| " + " | ".join([
            str(row["pickup_cutoff_cells"]), VARIANTS[row["variant"]][2],
            *(f"{row[key]:,.0f}" for key in TOTALS),
            f"{row['avg_wait_seconds']:.1f}", f"{row['driver_earnings_gini']:.3f}",
            "—" if cooperative else f"{row['completed_change_percent']:+.1f}%",
            "—" if cooperative else f"{row['runs_with_fewer_completed']:.0f} of {row['runs']}",
        ]) + " |")
    (output / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    selfish = summary[summary["variant"] != "cooperative"]
    chart = selfish.pivot(index="variant", columns="pickup_cutoff_cells", values="completed_change_percent")
    chart = chart.reindex([v for v in VARIANTS if v in chart.index])
    chart.index = [VARIANTS[v][2] for v in chart.index]
    chart.columns = [f"Pickup cutoff {c} cells" for c in chart.columns]
    figure, ax = plt.subplots(figsize=(9, 4.5), layout="constrained")
    chart.plot.bar(ax=ax, rot=0, width=0.75)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Completed trips vs cooperative (%)")
    ax.set_title("Cost of self-interest by preference")
    ax.grid(axis="y", alpha=0.25)
    ax.tick_params(axis="x", labelsize=8)
    figure.savefig(output / "completed_by_preference.png", dpi=150)
    plt.close(figure)
    return summary


def main(argv=None):
    scenarios = PROCESSED_DIR / "scenarios"
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--scenarios", nargs="+", type=Path,
                        default=[scenarios / "midday.parquet", scenarios / "peak.parquet"])
    parser.add_argument("--zone-map", type=Path, default=ZONE_GRID_MAP)
    parser.add_argument("--variants", nargs="+", choices=list(VARIANTS), default=list(VARIANTS))
    parser.add_argument("--fleet-sizes", nargs="+", type=int, default=[20, 40])
    parser.add_argument("--sampling-rates", nargs="+", type=float, default=[1, 2, 5])
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--pickup-cutoffs", nargs="+", type=parse_cutoff, default=[3, 18])
    parser.add_argument("--duration-minutes", type=int, default=180)
    parser.add_argument("--timeout-seconds", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "self_interest_breakdown")
    args = parser.parse_args(argv)
    if "cooperative" not in args.variants:
        parser.error("--variants must include cooperative, the baseline")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for scenario in args.scenarios:
        source = load_trips_for_simulation(
            scenario, args.zone_map, sim_duration_seconds=args.duration_minutes * 60,
        )
        for rate, seed in product(args.sampling_rates, args.seeds):
            trips = sample_requests(source, rate, seed)
            for fleet, cutoff, variant in product(args.fleet_sizes, args.pickup_cutoffs, args.variants):
                algorithm, preferences, _ = VARIANTS[variant]
                config = SimConfig(
                    grid_size=GRID_SIZE, n_drivers=fleet, timestep=60,
                    request_timeout=args.timeout_seconds, driver_preferences=preferences,
                )
                rows.append({
                    "scenario": scenario.stem, "variant": variant, "algorithm": algorithm,
                    "fleet_size": fleet, "sampling_percent": rate, "seed": seed,
                    "pickup_cutoff_cells": "none" if cutoff is None else str(cutoff),
                    "duration_minutes": args.duration_minutes,
                    "request_timeout_seconds": args.timeout_seconds,
                    **run_matcher(algorithm, cutoff, config, seed, trips, args.duration_minutes, False),
                })
    write_outputs(pd.DataFrame(rows), args.output_dir)
    print(f"Saved {len(rows)} runs to {args.output_dir}")


if __name__ == "__main__":
    main()
