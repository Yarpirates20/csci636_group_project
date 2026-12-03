"""Select five Checkonchain features for next-day BTC direction.

Run from the project environment: python run_boruta.py
Repeat with the same downloaded observations: python run_boruta.py --reuse-data
Download all eleven indicators with chaindl: python run_boruta.py --chaindl
The baseline splits come from notebooks/02_data_cleaning and 03_feature_engineering.
"""
import argparse
import base64
import json
import re
import subprocess

import numpy as np
import pandas as pd
from boruta import BorutaPy
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import TimeSeriesSplit

from src.config import CV_SPLITS, DATA, REPORTS, SEED
from src.data import load_split

# Each entry identifies one chart and its exact Plotly trace(s). Checkonchain
# clips its two-colour traces at a common baseline (one for ratios, zero for
# signed series). Adding the halves and subtracting the baseline restores it.
CHARTS = {
    "sth_mvrv": ("unrealised/mvrv_momentum_sth", ("STH-MVRV Ratio",), 0),
    "sth_sopr": ("realised/sthsopr_indicator", ("STH-SOPR > 1", "STH-SOPR < 1"), 1),
    "sth_realised_pl_log_ratio": ("realised/realisedpnl_ratio_sth",
        ("Realised Profit/Loss Ratio (+ve)", "Realised Profit/Loss Ratio (-ve)"), 0),
    "sth_mvrv_momentum": ("unrealised/mvrv_momentum_sth",
                          ("Positive Momentum", "Negative Momentum"), 0),
    "sth_bollinger_oscillator": ("unrealised/sthmvrv_bollingerbands", ("Oscillator",), 0),
    "sth_cost_basis_usd": ("unrealised/sthcostbasis_delta", ("STH Cost Basis",), 0),
    "sell_side_risk_ratio": ("realised/sellsideriskratio_all", ("ALL Sell-side Risk Ratio",), 0),
    "btc_capital_rotation": ("capitalrotation/capitalrotation_netposchange", ("Bitcoin",), 0),
    "futures_oi_change_7d": ("derivatives/derivatives_futures_oi_byexchange_0",
                            ("Aggregate Total",), 0),
    "sth_mvrv_zscore": ("unrealised/mvrv_sth_zscore", ("STH-MVRV Z-Score",), 0),
    "futures_funding_rate": ("derivatives/derivatives_futures_fundingrate",
                             ("Funding Rate (+ve)", "Funding Rate (-ve)"), 0),
}
SNAPSHOT = DATA / "raw" / "checkonchain_daily.csv"
OUTPUT = DATA / "processed" / "boruta"
PLOT_START = re.compile(r'Plotly\.newPlot\(\s*"[^"]+"\s*,\s*(?=\[)')


def trace_series(trace):
    values = trace["y"]
    if isinstance(values, dict):
        dtype = np.dtype(values["dtype"]).newbyteorder("<")
        if dtype.kind not in "fiu":
            raise ValueError(f"Unexpected numeric encoding: {dtype}")
        values = np.frombuffer(base64.b64decode(values["bdata"], validate=True), dtype=dtype)
    dates = pd.to_datetime(trace["x"], utc=True, format="ISO8601", errors="raise")
    series = pd.Series(values, index=dates, dtype=float).sort_index()
    if series.index.has_duplicates:
        # The live OI trace can have two quotes for the current timestamp.
        # Treat ambiguous observations as missing before calendar operations.
        counts = series.groupby(level=0).nunique(dropna=False)
        series.loc[counts[counts.gt(1)].index] = np.nan
        series = series[~series.index.duplicated()]
    return series


def daily_indicator(html, feature):
    _, names, neutral = CHARTS[feature]
    match = PLOT_START.search(html)
    if match is None:
        raise ValueError(f"No Plotly observations found for {feature}")
    traces, _ = json.JSONDecoder().raw_decode(html, match.end())
    parts = []
    for name in names:
        matches = [t for t in traces if t.get("name") == name]
        if len(matches) != 1:
            raise ValueError(f"{feature}: expected one trace named {name!r}, found {len(matches)}")
        parts.append(trace_series(matches[0]))
    series = parts[0]
    if len(parts) == 2:
        other = parts[1]
        if not series.index.equals(other.index):
            raise ValueError(f"Trace dates differ for {feature}")
        if (series.lt(neutral) | other.gt(neutral) |
                (series.gt(neutral) & other.lt(neutral))).any():
            raise ValueError(f"Unexpected split-trace baseline for {feature}")
        series = series + other - neutral

    # Reindex before computing changes or lags so a missing day stays missing.
    days = series.index.normalize()
    daily = series[~days.duplicated(keep="last")].copy()
    daily.index = daily.index.normalize()
    daily = daily.asfreq("D").replace([np.inf, -np.inf], np.nan)
    if feature == "futures_oi_change_7d":
        daily = daily.where(daily.gt(0)).pct_change(7, fill_method=None)
    return daily.rename(feature)


def download_indicators(chart_dir=None):
    indicators = []
    charts = {}
    for feature, (chart, _, _) in CHARTS.items():
        slug = chart.split("/")[-1]
        url = f"https://charts-cdn.checkonchain.com/btconchain/{chart}/{slug}_light.html"
        print(f"Reading {feature}", flush=True)
        if chart_dir is not None:
            charts[url] = (chart_dir / f"{slug}.html").read_text()
        elif url not in charts:
            charts[url] = subprocess.check_output(
                ["curl", "--fail", "--silent", "--show-error", "--location",
                 "--retry", "2", "--max-time", "90", url], encoding="utf-8")
        indicators.append(daily_indicator(charts[url], feature))
    daily = pd.concat(indicators, axis=1).sort_index().loc["2017-12-31":]
    daily.index.name = "date"
    return daily


def collect():
    daily = download_indicators()
    price_dates = pd.read_csv(DATA / "cleaned" / "price_cleaned.csv", usecols=["date"])
    daily = daily.loc[:pd.to_datetime(price_dates["date"], utc=True).max()]
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    daily.to_csv(SNAPSHOT)
    return daily


def replace_with_chaindl(daily):
    """Use chaindl's Checkonchain reader on the CDN page containing the Plotly traces."""
    import chaindl

    charts = {}
    checks = []
    for feature, (chart, names, neutral) in CHARTS.items():
        if chart not in charts:
            slug = chart.split("/")[-1]
            url = f"https://charts-cdn.checkonchain.com/btconchain/{chart}/{slug}_light.html"
            # chaindl.download dispatches only the wrapper hostname. Use the
            # same package reader directly for Checkonchain's embedded CDN URL.
            print(f"chaindl: {url}", flush=True)
            frame = chaindl.scraper.checkonchain._download(url)
            charts[chart] = frame.rename(columns=lambda name: name.replace(r"\u002f", "/"))
        frame = charts[chart]
        series = frame[names[0]].copy()
        if len(names) == 2:
            series = series + frame[names[1]] - neutral
        series.index = pd.to_datetime(series.index, utc=True)
        series = series.sort_index().asfreq("D").replace([np.inf, -np.inf], np.nan)
        if feature == "futures_oi_change_7d":
            series = series.where(series.gt(0)).pct_change(7, fill_method=None)
        old = daily[feature].copy()
        new = series.reindex(daily.index)
        shared = old.notna() & new.notna()
        if not shared.any():
            raise ValueError(f"No comparable source data for {feature}")
        checks.append({"feature": feature, "overlapping_days": int(shared.sum()),
                       "changed_values": int((~np.isclose(old[shared], new[shared],
                                                          rtol=1e-10, atol=1e-12)).sum()),
                       "missing_only_in_chaindl": int((old.notna() & new.isna()).sum()),
                       "added_by_chaindl": int((old.isna() & new.notna()).sum()),
                       "max_absolute_difference": (old[shared] - new[shared]).abs().max()})
        daily[feature] = new
    return pd.DataFrame(checks)


def forest():
    return RandomForestClassifier(n_estimators=200, max_depth=5, class_weight="balanced",
                                  random_state=SEED, n_jobs=2)


def rank_training(train, features=CHARTS):
    x, y = train[list(features)], train["target"]
    selector = BorutaPy(forest(), n_estimators=200, max_iter=100, random_state=SEED)
    selector.fit(x.to_numpy(), y.to_numpy())

    # Boruta tests relevance, but does not order confirmed features or promise
    # five winners. Within each evidence group, rank by held-out AUC decrease
    # when the feature is shuffled. Purge one day at every fold boundary.
    scores = []
    for fit, evaluate in TimeSeriesSplit(n_splits=CV_SPLITS, gap=1).split(x):
        model = forest().fit(x.iloc[fit], y.iloc[fit])
        perm = permutation_importance(model, x.iloc[evaluate], y.iloc[evaluate],
                                      scoring="roc_auc", n_repeats=10, random_state=SEED)
        scores.append(perm.importances_mean)
    status = np.select([selector.support_, selector.support_weak_],
                       ["confirmed", "tentative"], default="rejected")
    ranking = pd.DataFrame({
        "feature": x.columns, "boruta_status": pd.Categorical(status, ordered=True,
                                categories=["confirmed", "tentative", "rejected"]),
        "boruta_rank": selector.ranking_, "mean_permutation_auc_decrease": np.mean(scores, axis=0),
    }).sort_values(["boruta_status", "mean_permutation_auc_decrease", "feature"],
                   ascending=[True, False, True], ignore_index=True)
    ranking["selected"] = ranking.index < 5
    return ranking


def join_split(split, lagged):
    baseline = load_split("baseline", split)
    return baseline.join(lagged, how="left", validate="one_to_one").dropna()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reuse-data", action="store_true",
                        help="Read the existing daily CSV snapshot instead of downloading charts.")
    parser.add_argument("--chaindl", action="store_true",
                        help="Download all eleven features using chaindl and compare with the saved snapshot.")
    args = parser.parse_args()
    report_dir, split_dir = REPORTS, OUTPUT
    if args.reuse_data or args.chaindl:
        daily = pd.read_csv(SNAPSHOT, index_col="date", parse_dates=["date"])[list(CHARTS)]
    else:
        daily = collect()
    if args.chaindl:
        report_dir = REPORTS / "chaindl"
        split_dir = DATA / "processed" / "boruta_chaindl"
        checks = replace_with_chaindl(daily)
        report_dir.mkdir(parents=True, exist_ok=True)
        checks.to_csv(report_dir / "indicator_comparison.csv", index=False)
        daily.to_csv(SNAPSHOT.with_name("checkonchain_chaindl.csv"))
    lagged = daily.replace([np.inf, -np.inf], np.nan).sort_index().asfreq("D").shift(1)
    train = join_split("train", lagged)
    if train.empty or train.index.max() > pd.Timestamp("2024-12-30", tz="UTC"):
        raise ValueError("Expected complete training observations through at most 2024-12-30")
    print(f"Selecting from {len(train)} complete training days, "
          f"{train.index.min().date()} through {train.index.max().date()}", flush=True)
    ranking = rank_training(train)
    selected = ranking.loc[ranking["selected"], "feature"].tolist()
    report_dir.mkdir(parents=True, exist_ok=True)
    ranking.to_csv(report_dir / "boruta_ranking.csv", index=False)
    print(ranking.to_string(index=False), flush=True)

    # Materialize notebook-compatible files only after locking the five names.
    # All models can be compared on the same complete-case dates.
    split_dir.mkdir(parents=True, exist_ok=True)
    for split in ("train", "validation", "test"):
        frame = train if split == "train" else join_split(split, lagged)
        price_cols = [c for c in frame if c not in CHARTS and c != "target"]
        frame[price_cols + selected + ["target"]].to_csv(split_dir / f"{split}.csv")
        print(f"{split}: {len(frame)} rows")


if __name__ == "__main__":
    main()
