"""Build a BenchmarkData from data/processed/ only (no raw zip, no data/interim).

`benchmark.load_benchmark_data` needs `data/raw/ESA-MissionN/channels.csv` and
`data/interim/anomalies_missionN.csv`. Neither survives a fresh checkout (raw/interim are
gitignored), but everything the walk-forward engine actually uses can be rebuilt from the
processed parquet files:

* target channels  <- `channel_types.parquet` (`is_target`)
* events           <- contiguous runs of equal `category_code` per channel in `labels_long`
* channel groups   <- left empty (only subsystem-aware models need them; the copulas and
                      most detectors do not)

Reconstructed events differ from the official CSV by a handful of runs (a few annotations
that touch on the resampled grid are merged), so numbers may differ in the third decimal;
use `scripts/copula_failure_analysis.py --validate` to compare against logged runs.
"""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from esa_adb.benchmark import BenchmarkData
from esa_adb.config import load_mission_config

_CODE_TO_CATEGORY = {1: "anomaly", 2: "rare nominal event", 3: "communication gap", 4: "invalid segment"}
_STEP_SECONDS = {1: 30, 2: 18}


def load_from_processed(mission: int, config_dir: str = "configs") -> BenchmarkData:
    config = load_mission_config(Path(config_dir) / f"mission{mission}.yaml")
    proc = Path(config.processed_dir)
    types = pl.read_parquet(proc / "channel_types.parquet")
    target_channels = types.filter(pl.col("is_target"))["channel"].to_list()

    labels_long = pl.concat([pl.read_parquet(f) for f in sorted(glob.glob(str(proc / "labels_long" / "*.parquet")))])
    step = _STEP_SECONDS[mission]
    lab = labels_long.filter(pl.col("channel").is_in(target_channels)).sort(["channel", "time"])
    lab = lab.with_columns(
        pl.col("time").diff().dt.total_seconds().over("channel").alias("_dt"),
        pl.col("category_code").shift().over("channel").alias("_prev"),
    )
    new_run = pl.col("_dt").is_null() | (pl.col("_dt") > step) | (pl.col("_prev") != pl.col("category_code"))
    lab = lab.with_columns(new_run.cast(pl.Int64).cum_sum().alias("ID"))
    events = (
        lab.group_by("ID")
        .agg(
            pl.col("channel").first().alias("Channel"),
            pl.col("category_code").first().alias("category_code"),
            pl.col("time").min().alias("StartTime"),
            pl.col("time").max().alias("EndTime"),
        )
        .with_columns(pl.col("category_code").replace_strict(_CODE_TO_CATEGORY, return_dtype=pl.Utf8).alias("Category"))
        .sort(["Channel", "StartTime"])
    )

    lf = pl.scan_parquet(str(proc / "chunks" / "*.parquet"))
    return BenchmarkData(
        config=config, mission=mission, lf=lf, labels_long=labels_long, events=events,
        target_channels=target_channels, channel_groups={}, input_channels=list(target_channels),
    )
