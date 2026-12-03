"""Extend all three notebook test splits through the latest known BTC close.

Run after the original notebooks and run_boruta.py. Keeps the existing training,
validation, and test observations. Requires curl and network for new indicators.
"""
import argparse
import json
from pathlib import Path
import subprocess
from urllib.parse import urlencode

import numpy as np
import pandas as pd

from run_boruta import CHARTS, SNAPSHOT, download_indicators
from src.config import DATA, REPORTS
from src.data import load_split

DAY = pd.Timedelta(days=1)
METRICS = {"AdrActCnt": "active_addresses", "CapMVRVCur": "mvrv", "FeeTotNtv": "transaction_fees",
           "HashRate": "hash_rate", "TxCnt": "transaction_count"}


def read_daily(path):
    frame = pd.read_csv(path, index_col="date")
    frame.index = pd.to_datetime(frame.index, utc=True)
    return frame.sort_index()


def coinmetrics(chain, end):
    if chain.index[-1] >= end:
        return chain
    start = chain.index[-1]
    query = urlencode({"assets": "btc", "metrics": ",".join(METRICS), "frequency": "1d",
                       "start_time": str(start.date()), "end_time": str(end.date()), "page_size": 10000})
    url = "https://community-api.coinmetrics.io/v4/timeseries/asset-metrics?" + query
    rows = json.loads(subprocess.check_output(
        ["curl", "-fsSL", "--retry", "2", "--max-time", "90", url]))["data"]
    fresh = pd.DataFrame(rows).rename(columns=METRICS)
    fresh.index = pd.to_datetime(fresh.pop("time"), utc=True).rename("date")
    fresh = fresh[chain.columns].astype(float)
    # Compare the boundary day; the original GitHub export rounded MVRV.
    np.testing.assert_allclose(chain.loc[start], fresh.loc[start], rtol=1e-6)
    return pd.concat([chain, fresh.loc[start + DAY:]]).asfreq("D")


def price_features(price):
    price = price.asfreq("D").copy()
    close = price.close
    for days in (1, 7, 30):
        price[f"return_{days}d"] = close.pct_change(days, fill_method=None)
    for days in (7, 30):
        price[f"ma_{days}d"] = close.rolling(days).mean()
        price[f"volatility_{days}d"] = price.return_1d.rolling(days).std()
    for lag in (1, 2):
        price[f"return_lag_{lag}"] = price.return_1d.shift(lag)
    price["price_range"] = (price.high - price.low) / price.open
    tomorrow = close.shift(-1)
    price["target"] = tomorrow.gt(close).astype(int).where(tomorrow.notna() & close.notna())
    return price


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chart-dir", type=Path, help="Reuse previously downloaded Checkonchain chart HTML")
    args = parser.parse_args()
    price = price_features(read_daily(DATA / "cleaned" / "price_cleaned.csv"))
    last_signal = price.target.last_valid_index()
    old = {kind: load_split(kind, "test") for kind in ("baseline", "enhanced", "boruta")}
    selected = pd.read_csv(REPORTS / "boruta_ranking.csv").query("selected").feature.tolist()
    chain_path = DATA / "cleaned" / "onchain_cleaned.csv"
    chain = coinmetrics(read_daily(chain_path), last_signal)
    raw = read_daily(SNAPSHOT)
    if raw.index[-1] < last_signal:
        fresh = download_indicators(args.chart_dir)
        raw = pd.concat([raw, fresh.loc[raw.index[-1] + DAY:last_signal]])
    chain_features = chain.asfreq("D").copy()
    for col in ("active_addresses", "transaction_count", "hash_rate", "transaction_fees"):
        chain_features[f"{col}_change_7d"] = chain_features[col].pct_change(7, fill_method=None)
    lagged = raw[list(CHARTS)].asfreq("D").shift(1)
    built = {"baseline": price, "enhanced": price.join(chain_features.shift(1)),
             "boruta": price.join(lagged[selected])}

    dates = pd.date_range(old["baseline"].index[0], last_signal, name="date")
    # All comparisons must cover every day, including transaction costs at the seam.
    if not np.isfinite(lagged.reindex(dates)).all().all():
        raise ValueError("Incomplete Checkonchain test observations")
    extended = {}
    for kind, history in old.items():
        frame = built[kind].reindex(index=dates, columns=history.columns)
        if not np.isfinite(frame).all().all():
            raise ValueError(f"Incomplete {kind} test observations")
        frame["target"] = frame.target.astype(int)
        pd.testing.assert_frame_equal(history, frame.loc[history.index], check_freq=False,
                                      check_exact=False, rtol=1e-8, atol=1e-10)
        extended[kind] = frame.loc[history.index[-1] + DAY:]

    def append_new(path, frame):
        if not frame.empty:
            frame.to_csv(path, mode="a", header=False)

    append_new(SNAPSHOT, raw.loc[read_daily(SNAPSHOT).index[-1] + DAY:])
    append_new(chain_path, chain.loc[read_daily(chain_path).index[-1] + DAY:])
    raw_chain = DATA / "raw" / "onchain_raw.csv"
    if read_daily(raw_chain).dropna().index[-1] < chain.index[-1]:
        chain.to_csv(raw_chain, date_format="%Y-%m-%d")
    for kind, new_rows in extended.items():
        append_new(DATA / "processed" / kind / "test.csv", new_rows)
    print(f"Prepared {len(dates)} consecutive signals through {last_signal.date()}; "
          f"last realized close {(last_signal + DAY).date()}.")


if __name__ == "__main__":
    main()
