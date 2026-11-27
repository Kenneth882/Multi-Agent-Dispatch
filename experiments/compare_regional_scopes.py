"""Pair local-only and broker regional matcher runs and summarize the trade-off."""

import argparse
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config.paths import RESULTS_DIR

PAIR_KEYS = ["scenario", "fleet_size", "sampling_percent", "seed", "pickup_cutoff_cells"]
SETTING_KEYS = [key for key in PAIR_KEYS if key != "seed"]
# Settings that must be identical on both sides for a pair to be a fair comparison.
SHARED_SETTINGS = [
    "grid_size", "duration_minutes", "timestep_seconds", "request_timeout_seconds",
    "n_requests_total", "regional_mode", "regional_n_regions", "regional_epsilon",
    "regional_max_iterations",
]
METRICS = {
    "n_completed": "Completed trips",
    "n_expired": "Expired requests",
    "avg_request_to_pickup_seconds": "Request to pickup (s)",
    "avg_pickup_distance_cells": "Pickup distance (cells)",
    "vehicle_utilization": "Driver utilization (%)",
    "candidate_pairs_considered": "Candidate pairs",
    "total_matching_execution_seconds": "Matching wall time (ms)",
    "peak_matching_memory_bytes": "Peak traced memory (KiB)",
    "regional_cross_assignments": "Cross-region assignments",
    "regional_communication_events": "Communication events",
    "regional_iteration_limit_hits": "Iteration limit hits",
}
SCALES = {
    "vehicle_utilization": 100,
    "total_matching_execution_seconds": 1000,
    "peak_matching_memory_bytes": 1 / 1024,
}
SCOPES = ("local", "broker")
COLORS = {"broker": "#257de0", "local": "#f47230"}


def regional_rows(frame, scope):
    """Select regional rows of one scope and normalize the pairing keys."""
    rows = frame[frame["algorithm"] == "regional"].copy()
    if rows.empty:
        raise ValueError(f"No regional rows in the {scope} results")
    expected = scope == "broker"
    cross = rows["regional_cross_region"].astype(str).str.lower().map({"true": True, "false": False})
    if cross.isna().any() or (cross != expected).any():
        raise ValueError(f"{scope} results contain rows with regional_cross_region != {expected}")
    rows["pickup_cutoff_cells"] = rows["pickup_cutoff_cells"].astype(str)
    rows["sampling_percent"] = rows["sampling_percent"].astype(float)
    if rows.duplicated(PAIR_KEYS).any():
        raise ValueError(f"{scope} results contain duplicate runs for the same pairing key")
    return rows


def pair_runs(local, broker):
    """Return one row per (setting, seed) with ``<metric>_local`` and ``<metric>_broker`` columns."""
    local, broker = regional_rows(local, "local"), regional_rows(broker, "broker")
    paired = local.merge(broker, on=PAIR_KEYS, how="outer", suffixes=("_local", "_broker"), indicator=True)
    unmatched = paired[paired["_merge"] != "both"]
    if not unmatched.empty:
        missing = unmatched[PAIR_KEYS + ["_merge"]].to_string(index=False)
        raise ValueError(f"Runs without a partner (left_only = local, right_only = broker):\n{missing}")
    for column in SHARED_SETTINGS:
        if f"{column}_local" in paired and (paired[f"{column}_local"] != paired[f"{column}_broker"]).any():
            raise ValueError(f"Paired runs differ in {column}")
    return paired.drop(columns="_merge").sort_values(PAIR_KEYS, kind="stable").reset_index(drop=True)


def summarize(paired):
    """Average over seeds; ``<metric>_diff`` is local minus broker (negative = local is lower)."""
    frame = paired.copy()
    for metric in METRICS:
        frame[f"{metric}_diff"] = frame[f"{metric}_local"] - frame[f"{metric}_broker"]
    grouped = frame.groupby(SETTING_KEYS, sort=False)
    summary = grouped.size().rename("n_seeds").to_frame()
    for metric in METRICS:
        for side in (*SCOPES, "diff"):
            summary[f"{metric}_{side}_mean"] = grouped[f"{metric}_{side}"].mean()
    for side in (*SCOPES, "diff"):
        summary[f"n_completed_{side}_std"] = grouped[f"n_completed_{side}"].std(ddof=1)
    return summary.reset_index()


def _format(metric, value):
    if pd.isna(value):
        return "—"
    value *= SCALES.get(metric, 1)
    return f"{value:.0f}" if abs(value) >= 1000 else f"{value:.2f}" if value % 1 else f"{value:.0f}"


def _setting(row):
    return f"{row['fleet_size']} / {row['sampling_percent']:g}% / {row['pickup_cutoff_cells']}"


def write_markdown(summary, path):
    lines = [
        "# Regional matcher: local-only vs. broker",
        "",
        "Means over seeds. Setting = fleet / sampled demand / pickup cutoff (cells).",
        "Diff = local − broker, so a negative trip diff is trips local-only loses.",
        "± is the sample standard deviation of completed trips across seeds.",
        "",
    ]
    service = [m for m in METRICS if not m.startswith("regional_") and m not in (
        "candidate_pairs_considered", "total_matching_execution_seconds", "peak_matching_memory_bytes")]
    cost = [m for m in METRICS if m not in service]
    for scenario, rows in summary.groupby("scenario", sort=False):
        lines += [f"## {scenario}", "", "### Service", ""]
        headings = ["Setting", "Seeds"] + [f"{METRICS[m]} L / B / diff" for m in service]
        lines += ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
        for row in rows.to_dict("records"):
            cells = [_setting(row), str(row["n_seeds"])]
            for metric in service:
                local, broker, diff = (_format(metric, row[f"{metric}_{s}_mean"]) for s in (*SCOPES, "diff"))
                if metric == "n_completed":
                    local += f" ± {row['n_completed_local_std']:.1f}"
                    broker += f" ± {row['n_completed_broker_std']:.1f}"
                cells.append(f"{local} / {broker} / {diff}")
            lines.append("| " + " | ".join(cells) + " |")
        lines += ["", "### Cost and coordination", ""]
        headings = ["Setting"] + [f"{METRICS[m]} L / B" for m in cost]
        lines += ["| " + " | ".join(headings) + " |", "| " + " | ".join(["---"] * len(headings)) + " |"]
        for row in rows.to_dict("records"):
            cells = [_setting(row)] + [
                " / ".join(_format(m, row[f"{m}_{s}_mean"]) for s in SCOPES) for m in cost
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def _bar_panel(ax, rows, metric, title, sides=SCOPES, errors=False):
    labels = [f"{r['fleet_size']} / {r['sampling_percent']:g}%\n{r['pickup_cutoff_cells']} cells"
              for r in rows.to_dict("records")]
    width = 0.8 / len(sides)
    positions = range(len(rows))
    for offset, side in enumerate(sides):
        values = rows[f"{metric}_{side}_mean"] * SCALES.get(metric, 1)
        err = rows.get(f"{metric}_{side}_std") if errors else None
        ax.bar([p + (offset - (len(sides) - 1) / 2) * width for p in positions], values,
               width=width * 0.92, color=COLORS[side], label=side.capitalize(),
               yerr=err, capsize=2, error_kw={"elinewidth": 1, "ecolor": "#444444"})
    ax.set_xticks(list(positions), labels, fontsize=7)
    ax.set_title(title, fontsize=10, loc="left")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)


def write_charts(summary, output):
    scenarios = list(summary["scenario"].unique())
    figure, axes = plt.subplots(2, len(scenarios), figsize=(7 * len(scenarios), 8),
                                layout="constrained", squeeze=False)
    figure.suptitle("Regional matcher: local-only vs. broker (means over seeds; whiskers = ±1 sd)")
    for col, scenario in enumerate(scenarios):
        rows = summary[summary["scenario"] == scenario]
        _bar_panel(axes[0, col], rows, "n_completed", f"{scenario} · completed trips", errors=True)
        _bar_panel(axes[1, col], rows, "avg_request_to_pickup_seconds", f"{scenario} · request to pickup (s)")
    axes[0, 0].legend(frameon=False)
    figure.supxlabel("Fleet size / sampled demand · pickup cutoff")
    figure.savefig(output / "local_vs_broker_service.png", dpi=150)
    plt.close(figure)

    figure, axes = plt.subplots(2, len(scenarios), figsize=(7 * len(scenarios), 8),
                                layout="constrained", squeeze=False)
    figure.suptitle("Broker coordination cost vs. trips local-only loses (means over seeds)")
    for col, scenario in enumerate(scenarios):
        rows = summary[summary["scenario"] == scenario].copy()
        rows["trips_lost_broker_mean"] = -rows["n_completed_diff_mean"]
        _bar_panel(axes[0, col], rows, "trips_lost", f"{scenario} · trips lost by local-only (broker − local)",
                   sides=("broker",))
        _bar_panel(axes[1, col], rows, "regional_communication_events",
                   f"{scenario} · broker communication events", sides=("broker",))
        axes[0, col].axhline(0, color="#666666", linewidth=0.8)
    figure.supxlabel("Fleet size / sampled demand · pickup cutoff")
    figure.savefig(output / "local_vs_broker_coordination.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local", type=Path, default=RESULTS_DIR / "regional_local" / "metrics.csv")
    parser.add_argument("--broker", type=Path, default=RESULTS_DIR / "matcher_followup" / "metrics.csv")
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR / "regional_local")
    args = parser.parse_args(argv)
    paired = pair_runs(pd.read_csv(args.local), pd.read_csv(args.broker))
    summary = summarize(paired)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.output_dir / "local_vs_broker_summary.csv", index=False, float_format="%.9g")
    write_markdown(summary, args.output_dir / "local_vs_broker.md")
    write_charts(summary, args.output_dir)
    print(f"Paired {len(paired)} runs into {len(summary)} settings; saved to {args.output_dir}")


if __name__ == "__main__":
    main()
