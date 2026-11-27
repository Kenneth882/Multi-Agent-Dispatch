"""
tests/test_scenario_loader.py
------------------------------
Unit tests for env.matching_env.load_scenario (Uber/Lyft scenario loader).

No TLC files required — each test writes a tiny scenario parquet and zone map
into pytest's tmp_path.

Run from project root:
    pytest tests/test_scenario_loader.py -v
"""
import json
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from env.matching_env import (
    SCENARIO_COLUMNS,
    MatchingEnv,
    SimConfig,
    load_scenario,
)
from matching.greedy import GreedyMatcher

ZONE_MAP = {"4": [2, 5], "12": [0, 2], "43": [5, 5], "153": [9, 9]}


def _write_scenario(tmp_path, rows):
    df = pd.DataFrame(rows, columns=[
        "request_datetime", "PULocationID", "DOLocationID", "provider", "wait_seconds",
    ])
    df["request_datetime"] = pd.to_datetime(df["request_datetime"])
    path = tmp_path / "scenario.parquet"
    df.to_parquet(path, index=False)
    zmap = tmp_path / "zone_grid_map.json"
    zmap.write_text(json.dumps(ZONE_MAP))
    return path, zmap


@pytest.fixture
def scenario(tmp_path):
    rows = [
        ("2023-01-18 11:00:30", 4, 12, "Uber", 120.0),
        ("2023-01-18 11:02:00", 43, 153, "Lyft", 300.0),
        ("2023-01-18 11:01:00", 12, 43, "Uber", 60.0),   # out of order on purpose
        ("2023-01-18 11:05:00", 999, 4, "Uber", 90.0),   # unmapped pickup zone
    ]
    return _write_scenario(tmp_path, rows)


def test_columns_and_grid_mapping(scenario):
    path, zmap = scenario
    df = load_scenario(path, zone_map_path=zmap)
    assert list(df.columns) == SCENARIO_COLUMNS
    first = df.iloc[0]
    assert (first.pickup_row, first.pickup_col) == (2, 5)
    assert (first.dropoff_row, first.dropoff_col) == (0, 2)


def test_times_relative_to_hour_and_sorted(scenario):
    path, zmap = scenario
    df = load_scenario(path, zone_map_path=zmap)
    assert df["request_time_seconds"].tolist() == [30, 60, 120]


def test_unmapped_zones_dropped(scenario):
    path, zmap = scenario
    assert len(load_scenario(path, zone_map_path=zmap)) == 3


def test_provider_and_real_wait_kept(scenario):
    path, zmap = scenario
    df = load_scenario(path, zone_map_path=zmap)
    assert df["provider"].tolist() == ["Uber", "Uber", "Lyft"]
    assert df["real_wait_seconds"].tolist() == [120.0, 60.0, 300.0]


def test_explicit_sim_start(scenario):
    path, zmap = scenario
    df = load_scenario(path, zone_map_path=zmap,
                       sim_start=pd.Timestamp("2023-01-18 11:01:00"))
    assert df["request_time_seconds"].tolist() == [0, 0, 60]  # earlier clipped to 0


def test_max_requests(scenario):
    path, zmap = scenario
    assert len(load_scenario(path, zone_map_path=zmap, max_requests=2)) == 2


def test_sampling_reproducible_and_seed_dependent(tmp_path):
    rows = [(f"2023-01-18 11:{m:02d}:00", 4, 12, "Uber", 60.0) for m in range(60)]
    path, zmap = _write_scenario(tmp_path, rows)
    a = load_scenario(path, sample_frac=0.25, seed=1, zone_map_path=zmap)
    b = load_scenario(path, sample_frac=0.25, seed=1, zone_map_path=zmap)
    c = load_scenario(path, sample_frac=0.25, seed=2, zone_map_path=zmap)
    assert len(a) == 15
    pd.testing.assert_frame_equal(a, b)
    assert not a["request_time_seconds"].equals(c["request_time_seconds"])


@pytest.mark.parametrize("frac", [0, -0.1, 1.5])
def test_bad_sample_frac(scenario, frac):
    path, zmap = scenario
    with pytest.raises(ValueError):
        load_scenario(path, sample_frac=frac, zone_map_path=zmap)


def test_missing_files(tmp_path, scenario):
    path, zmap = scenario
    with pytest.raises(FileNotFoundError):
        load_scenario(tmp_path / "nope.parquet", zone_map_path=zmap)
    with pytest.raises(FileNotFoundError):
        load_scenario(path, zone_map_path=tmp_path / "nope.json")


def test_empty_result_has_columns(tmp_path):
    path, zmap = _write_scenario(tmp_path, [("2023-01-18 11:00:00", 999, 998, "Uber", 1.0)])
    df = load_scenario(path, zone_map_path=zmap)
    assert df.empty and list(df.columns) == SCENARIO_COLUMNS


def test_feeds_matching_env(scenario):
    path, zmap = scenario
    trips = load_scenario(path, zone_map_path=zmap)
    env = MatchingEnv(GreedyMatcher(), config=SimConfig(n_drivers=3, request_timeout=600),
                      seed=0, trips_df=trips)
    result = env.run(n_steps=60)
    m = env.metrics()
    assert m["n_requests_total"] == 3
    assert {r.provider for r in env.requests.values()} == {"Uber", "Lyft"}
    assert result is not None
