import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments import compare_regional_scopes as scopes


def fake_rows(cross_region, completed, algorithm="regional"):
    rows = []
    for seed, trips in zip((42, 43), completed):
        row = {
            "scenario": "midday", "algorithm": algorithm, "fleet_size": 20, "sampling_percent": 1,
            "seed": seed, "pickup_cutoff_cells": 3, "regional_cross_region": cross_region,
            "n_requests_total": 10, "grid_size": 10, "duration_minutes": 5,
            "timestep_seconds": 60, "request_timeout_seconds": 600, "regional_mode": "auction",
            "regional_n_regions": 2, "regional_epsilon": 0.5, "regional_max_iterations": 100,
        }
        row.update({metric: 0 for metric in scopes.METRICS})
        row["n_completed"] = trips
        row["regional_communication_events"] = 0 if not cross_region else 12
        rows.append(row)
    return rows


def write_csv(path, rows):
    pd.DataFrame(rows).to_csv(path, index=False)
    return pd.read_csv(path)


def test_pairs_by_key_and_averages_over_seeds(tmp_path):
    local = write_csv(tmp_path / "local.csv", fake_rows(False, [7, 9]))
    # Broker file also holds other algorithms, as the four-way comparison does; they must be ignored.
    broker = write_csv(tmp_path / "broker.csv", fake_rows(True, [8, 10]) + fake_rows("", [99, 99], "greedy"))
    paired = scopes.pair_runs(local, broker)
    assert list(paired["seed"]) == [42, 43]
    assert list(paired["n_completed_local"]) == [7, 9]
    assert list(paired["n_completed_broker"]) == [8, 10]

    summary = scopes.summarize(paired)
    assert len(summary) == 1
    row = summary.iloc[0]
    assert row["n_seeds"] == 2
    assert row["n_completed_local_mean"] == 8
    assert row["n_completed_broker_mean"] == 9
    assert row["n_completed_diff_mean"] == -1
    assert row["n_completed_local_std"] == pytest.approx(2 ** 0.5)
    assert row["regional_communication_events_broker_mean"] == 12


def test_rejects_unpaired_runs_and_mismatched_settings(tmp_path):
    local = write_csv(tmp_path / "local.csv", fake_rows(False, [7, 9])[:1])
    broker = write_csv(tmp_path / "broker.csv", fake_rows(True, [8, 10]))
    with pytest.raises(ValueError, match="without a partner"):
        scopes.pair_runs(local, broker)

    changed = fake_rows(False, [7, 9])
    for row in changed:
        row["n_requests_total"] = 11
    with pytest.raises(ValueError, match="n_requests_total"):
        scopes.pair_runs(write_csv(tmp_path / "local2.csv", changed), broker)


def test_rejects_swapped_scopes(tmp_path):
    local = write_csv(tmp_path / "local.csv", fake_rows(False, [7, 9]))
    with pytest.raises(ValueError, match="broker results"):
        scopes.pair_runs(local, local)


def test_main_writes_all_outputs(tmp_path):
    write_csv(tmp_path / "local.csv", fake_rows(False, [7, 9]))
    write_csv(tmp_path / "broker.csv", fake_rows(True, [8, 10]))
    scopes.main(["--local", str(tmp_path / "local.csv"), "--broker", str(tmp_path / "broker.csv"),
                 "--output-dir", str(tmp_path / "out")])
    names = {path.name for path in (tmp_path / "out").iterdir()}
    assert {"local_vs_broker_summary.csv", "local_vs_broker.md",
            "local_vs_broker_service.png", "local_vs_broker_coordination.png"} <= names
