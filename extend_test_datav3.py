"""Build or extend v3 through the last observable next-day BTC close.

Run: .venv/bin/python extend_test_datav3.py
An existing daily snapshot is reused. When prices extend, only newly observed
dates are appended. Training/validation dates follow notebook 03.
"""
import argparse
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import chaindl
import numpy as np
import pandas as pd
import requests

from extend_test_data import DAY, price_features, read_daily
from run_boruta import CHARTS, daily_indicator
from src.config import DATA
from src.data import load_split

RAW = DATA / "raw" / "indicators_v3.csv"
PROCESSED = DATA / "processed" / "indicators_v3"
FIRST_DAY = pd.Timestamp("2017-12-31", tz="UTC")

GLASS = {
    "active_address_count": "addresses.ActiveCount",
    "new_address_count": "addresses.NewNonZeroCount",
    "mining_difficulty": "mining.DifficultyLatest",
    "mean_block_size": "blockchain.BlockSizeMean",
    "mean_block_interval": "blockchain.BlockIntervalMean",
    "mean_transaction_fee": "fees.VolumeMean",
    "mean_transaction_size": "transactions.SizeMean",
    "total_transfer_volume": "transactions.TransfersVolumeSum",
    "transaction_rate": "transactions.Rate",
    "utxos_created": "blockchain.UtxoCreatedCount",
}
# Keep one feature per chart: the v2 momentum chart also supplied STH-MVRV.
CHECK = {name: spec for name, spec in CHARTS.items() if name != "sth_mvrv"}
# Two named traces indicate a dimensionless ratio (first divided by second).
LOOK = {
    "puell_multiple": ("puell-multiple", ["Puell Multiple"]),
    "pi_cycle_ratio": ("pi-cycle-top-indicator", ["Price 111DMA", "Price 350DMAx2"]),
    "price_to_200_week_ma": ("200-week-moving-average-heatmap", ["BTC Price", "200 Week Moving Average"]),
    "reserve_risk": ("reserve-risk", ["Reserve Risk"]),
    "coin_days_destroyed": ("coin-days-destroyed-cdd", ["CDD (raw data)"]),
    "miner_fee_share": ("bitcoin-miner-revenue-fees-vs-rewards", ["Miner Fees %"]),
    "fear_greed_score": ("bitcoin-fear-and-greed-index", ["Fear & Greed Score"]),
    "network_hash_rate": ("bitcoin-hashrate-chart", ["Hash Rate Daily Values"]),
    "circulating_supply": ("bitcoin-circulating-supply", ["Circulating Supply"]),
    "price_to_two_year_ma": ("bitcoin-investor-tool", ["BTC Price", "2 Year Moving Average"]),
}
FEATURES = [*GLASS, *CHECK, *LOOK]


def chart_catalog():
    rows = []
    for name, chart in GLASS.items():
        rows.append((name, "Glassnode", f"https://studio.glassnode.com/charts/{chart}?a=BTC", chart))
    for name, (chart, names, neutral) in CHECK.items():
        slug = chart.split("/")[-1]
        url = f"https://charts.checkonchain.com/btconchain/{chart}/{slug}_light.html"
        definition = " + ".join(names)
        if neutral:
            definition += f" - {neutral}"
        if name == "futures_oi_change_7d":
            definition += " (7-calendar-day fractional change)"
        rows.append((name, "Checkonchain", url, definition))
    for name, (slug, names) in LOOK.items():
        rows.append((name, "Look Into Bitcoin", f"https://www.lookintobitcoin.com/charts/{slug}/",
                     " / ".join(names)))
    catalog = pd.DataFrame(rows, columns=["feature", "source", "chart_url", "series_or_formula"])
    if (not catalog.feature.is_unique or not catalog.chart_url.is_unique or
            catalog.groupby("source").size().tolist() != [10, 10, 10]):
        raise ValueError("Expected ten distinct charts from each of the three sources")
    return catalog


def daily_series(series):
    series = pd.to_numeric(series, errors="raise").astype(float)
    series.index = pd.to_datetime(series.index, format="mixed", utc=True).normalize()
    series = series.sort_index().replace([np.inf, -np.inf], np.nan)
    if not series.index.is_unique:
        raise ValueError(f"Duplicate daily observations in {series.name}")
    return series


def look_series(slug, names, session):
    url = f"https://www.lookintobitcoin.com/api/chart-data/charts/{slug}"
    response = session.get(url, timeout=60)
    response.raise_for_status()
    traces = response.json()["data"]
    series = []
    for name in names:
        matches = [t for t in traces if t.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"{slug}: expected exactly one trace named {name}")
        x, y = matches[0]["x"], matches[0]["y"]
        if len(y) > len(x):
            raise ValueError(f"{slug}: values without dates")
        # The chart appends dates beyond its final value to extend the x-axis.
        series.append(daily_series(pd.Series(y, index=x[:len(y)], name=name)))
    if len(series) == 1:
        return series[0]
    return series[0].div(series[1].replace(0, np.nan))


def download(start, end):
    session = requests.Session()
    check_cache = DATA / "raw" / "checkonchain_chaindl.csv"
    saved = read_daily(check_cache) if check_cache.exists() else pd.DataFrame()
    data = {}
    for row in chart_catalog().itertuples(index=False):
        name = row.feature
        print(f"Reading {row.source}: {name}", flush=True)
        if name in GLASS:
            frame = chaindl.scraper.glassnode._download(row.chart_url, include_price=False)
            if frame.shape[1] != 1:
                raise ValueError(f"Expected one BTC series for {name}")
            values = daily_series(frame.iloc[:, 0])
        elif name in LOOK:
            values = look_series(*LOOK[name], session)
        elif name in saved and saved.index.min() <= start and saved.index.max() >= end:
            values = saved[name]
        else:
            url = row.chart_url.replace("charts.checkonchain", "charts-cdn.checkonchain")
            response = session.get(url, timeout=90)
            response.raise_for_status()
            values = daily_indicator(response.text, name)
        data[name] = values.loc[start:end]
    return pd.DataFrame(data).reindex(pd.date_range(start, end, name="date"))


def atomic_csv(frame, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as f:
        try:
            frame.to_csv(f, **kwargs)
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    price = price_features(read_daily(DATA / "cleaned" / "price_cleaned.csv"))
    last_signal = price.target.last_valid_index()
    last_observation = last_signal - DAY
    catalog = chart_catalog()
    raw_changed = False
    if RAW.exists():
        raw = read_daily(RAW)
        if list(raw.columns) != FEATURES or not raw.index.is_unique:
            raise ValueError("Saved v3 snapshot schema does not match its chart catalog")
        if raw.index.max() < last_observation:
            raw = pd.concat([raw, download(raw.index.max() + DAY, last_observation)])
            raw_changed = True
    else:
        raw = download(FIRST_DAY, last_observation)
        raw_changed = True
    # Shifting the timestamps makes the last observed value available on t+1.
    lagged = raw.asfreq("D").shift(freq=DAY)
    updates = {}
    for split in ("train", "validation", "test"):
        base = load_split("baseline", split)
        if split == "test":
            dates = pd.date_range(base.index.min(), last_signal, name="date")
            base = price.reindex(index=dates, columns=base.columns)
            base["target"] = base.target.astype(int)
        merged = base.drop(columns="target").join(lagged, validate="one_to_one").assign(target=base.target)
        if split == "train":
            merged = merged.dropna()
        if merged.empty or not np.isfinite(merged).all().all():
            missing = merged.isna().sum()
            raise ValueError(f"{split}: incomplete observations: {missing[missing.gt(0)].to_dict()}")
        if merged[FEATURES].T.duplicated().any() or merged[FEATURES].nunique().min() < 2:
            raise ValueError(f"{split}: duplicate or constant indicator")
        path = PROCESSED / f"{split}.csv"
        if path.exists():
            frozen = read_daily(path)
            pd.testing.assert_frame_equal(frozen, merged.loc[frozen.index], check_freq=False,
                                          check_exact=False, rtol=1e-9, atol=1e-12)
            if not frozen.index.equals(merged.index):
                updates[path] = merged
        else:
            updates[path] = merged
        print(f"{split}: {len(merged)} signals {merged.index[0].date()} to {merged.index[-1].date()}")
    if raw_changed:
        atomic_csv(raw, RAW, index_label="date")
    catalog_path = PROCESSED / "chart_catalog.csv"
    if not catalog_path.exists() or not pd.read_csv(catalog_path).equals(catalog):
        atomic_csv(catalog, catalog_path, index=False)
    for path, frame in updates.items():
        atomic_csv(frame, path, index_label="date")
    print(f"Last realized BTC close: {(last_signal + DAY).date()}")


if __name__ == "__main__":
    main()
