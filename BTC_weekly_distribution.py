"""
Bitcoin weekly return distribution

Weekly return = (close - open) / open * 100, measured on each 1W candle.

Top panel: histogram on a log count axis, so the rare tail weeks stay visible
next to the crowded -5%..+5% middle. Up weeks in green, down weeks in red-orange.
Bottom panel: tail comparison - how many weeks moved more than X% up vs X% down.
If the right tail is heavier, the up bars are taller at the large thresholds.

Usage:
    python BTC_weekly_distribution.py             # save and display both periods
    python BTC_weekly_distribution.py --no-show   # save both without opening windows
    python BTC_weekly_distribution.py --start-date YYYY-MM-DD --end-date YYYY-MM-DD --output chart.png
"""

import argparse
from datetime import date
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from scipy.stats import gaussian_kde, kurtosis, skew

DEFAULT_START = date(2016, 12, 1)
DEFAULT_END = date(2026, 12, 2)
DEFAULT_OUTPUT = Path("btc_weekly_returns_distribution.png")
BIN_WIDTH = 2                     # percent per bar
TAIL_THRESHOLDS = [5, 10, 15, 20, 25, 30]   # percent, for the tail comparison panel

# Up/down colors chosen to stay distinguishable for red-green colorblind readers
UP = "#1B9E77"
DOWN = "#C2410C"
LINE = "#1F5FBF"
INK = "#333333"
MUTED = "#666666"
GRID = "#E5E5E5"


def save_weekly_chart(candles, start_date, end_date, output):
    # A weekly candle is complete 7 days after it opens.
    df = candles[(candles["time"] >= pd.Timestamp(start_date)) &
            (candles["time"] + pd.Timedelta(days=7) <= pd.Timestamp(end_date))].copy()
    if len(df) < 2:
        raise ValueError("The selected period must contain at least two complete weekly candles.")

    # Weekly return from candle open to candle close, in percent
    df["return_pct"] = (df["close"] - df["open"]) / df["open"] * 100
    returns = df["return_pct"]

    # ---------- Summary stats ----------
    n_weeks = len(returns)
    pct_up = (returns > 0).mean() * 100
    mean_ret = returns.mean()
    median_ret = returns.median()
    std_ret = returns.std()
    skewness = skew(returns)
    excess_kurt = kurtosis(returns)    # 0 for a normal distribution
    best = df.loc[returns.idxmax()]
    worst = df.loc[returns.idxmin()]

    up_tail = [(returns > t).sum() for t in TAIL_THRESHOLDS]
    down_tail = [(returns < -t).sum() for t in TAIL_THRESHOLDS]

    print(f"Weeks analysed: {n_weeks}  ({df['time'].min():%Y-%m-%d} to {df['time'].max():%Y-%m-%d})")
    print(f"Up weeks: {pct_up:.1f}%   Down weeks: {100 - pct_up:.1f}%")
    print(f"Mean: {mean_ret:.2f}%   Median: {median_ret:.2f}%   Std dev: {std_ret:.2f}%")
    print(f"Skewness: {skewness:+.2f} (>0 = right tail heavier)   Excess kurtosis: {excess_kurt:.2f}")
    print(f"Best week:  {best['return_pct']:+.2f}% (week of {best['time']:%Y-%m-%d})")
    print(f"Worst week: {worst['return_pct']:+.2f}% (week of {worst['time']:%Y-%m-%d})")
    print("Tail counts (weeks beyond +X% vs below -X%):")
    for t, u, d in zip(TAIL_THRESHOLDS, up_tail, down_tail):
        print(f"  {t:>2}%: up {u:>3}  down {d:>3}")

    # ---------- Build bins that split exactly at 0% ----------
    # This keeps every bar fully positive or fully negative, so the color is honest.
    low = np.floor(returns.min() / BIN_WIDTH) * BIN_WIDTH
    high = np.ceil(returns.max() / BIN_WIDTH) * BIN_WIDTH
    bins = np.arange(low, high + BIN_WIDTH, BIN_WIDTH)

    counts, edges = np.histogram(returns, bins=bins)
    lefts = edges[:-1]
    colors = [UP if left >= 0 else DOWN for left in lefts]

    # ---------- Figure ----------
    fig, (ax, ax_tail) = plt.subplots(
        2, 1, figsize=(13, 11), gridspec_kw={"height_ratios": [3, 2], "hspace": 0.38}
    )
    fig.suptitle(
        f"Bitcoin weekly returns, {start_date:%b %Y} – {end_date:%b %Y}",
        fontsize=15, fontweight="bold", x=0.01, ha="left", y=0.985,
    )

    # ---------- Panel 1: histogram on a log count axis ----------
    ax.bar(
        lefts, counts, width=BIN_WIDTH, align="edge", color=colors,
        edgecolor="white", linewidth=1.5, zorder=2,
    )

    # Smoothed distribution (KDE), scaled to the same count axis
    kde = gaussian_kde(returns)
    x = np.linspace(low, high, 500)
    y = kde(x) * n_weeks * BIN_WIDTH
    y[y < 0.8] = np.nan               # hide the curve below the log axis floor instead of diving off it
    ax.plot(x, y, color=LINE, linewidth=2, zorder=3, label="Smoothed distribution (KDE)")

    ax.axvline(0, color=INK, linewidth=1, zorder=4)
    ax.axvline(mean_ret, color=LINE, linewidth=1.2, linestyle="--", zorder=4,
               label=f"Mean {mean_ret:+.2f}%")

    # Log scale lets single tail weeks show up next to 100+ week bars in the middle
    ax.set_yscale("log")
    ax.set_ylim(0.8, counts.max() * 4)
    ax.yaxis.set_major_locator(mticker.FixedLocator([1, 2, 5, 10, 20, 50, 100]))
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:.0f}"))
    ax.yaxis.set_minor_locator(mticker.NullLocator())

    ax.set_title("Distribution of weekly returns (count axis is log scale)",
                 fontsize=12, loc="left", color=INK, pad=10)
    ax.set_xlabel("Weekly return (%)", fontsize=11)
    ax.set_ylabel("Number of weeks (log scale)", fontsize=11)
    ax.xaxis.set_major_locator(mticker.MultipleLocator(5))
    ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:+.0f}%" if v else "0%"))
    ax.set_xlim(low - 1, high + 1)
    ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)

    handles = [
        Patch(color=UP, label=f"Up weeks ({(returns > 0).sum()})"),
        Patch(color=DOWN, label=f"Down weeks ({(returns <= 0).sum()})"),
    ] + ax.get_legend_handles_labels()[0]
    ax.legend(handles=handles, loc="upper right", frameon=False, fontsize=10.5)

    stats_text = (
        f"Weeks:     {n_weeks}\n"
        f"Up weeks:  {pct_up:.1f}%\n"
        f"Mean:      {mean_ret:+.2f}%\n"
        f"Median:    {median_ret:+.2f}%\n"
        f"Std dev:   {std_ret:.2f}%\n"
        f"Skewness:  {skewness:+.2f}\n"
        f"Best:  {best['return_pct']:+.1f}% ({best['time']:%b %Y})\n"
        f"Worst: {worst['return_pct']:+.1f}% ({worst['time']:%b %Y})"
    )
    ax.text(
        0.012, 0.97, stats_text, transform=ax.transAxes, va="top", fontsize=10,
        family="monospace", color=INK,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="white", edgecolor="#CCCCCC"),
        zorder=5,
    )

    # ---------- Panel 2: tail comparison ----------
    pos = np.arange(len(TAIL_THRESHOLDS))
    w = 0.38
    bars_up = ax_tail.bar(pos - w / 2 - 0.01, up_tail, width=w, color=UP, zorder=2,
                          label="Up more than +X%")
    bars_dn = ax_tail.bar(pos + w / 2 + 0.01, down_tail, width=w, color=DOWN, zorder=2,
                          label="Down more than -X%")
    ax_tail.bar_label(bars_up, padding=3, fontsize=10, color=INK)
    ax_tail.bar_label(bars_dn, padding=3, fontsize=10, color=INK)


    def tail_label(t, u, d):
        ratio = f"{u / d:.1f}x more up" if d else "no down weeks"
        return f"±{t}%\n{ratio}"


    ax_tail.set_xticks(pos)
    ax_tail.set_xticklabels([tail_label(t, u, d) for t, u, d in zip(TAIL_THRESHOLDS, up_tail, down_tail)],
                            fontsize=10, color=INK)
    ax_tail.set_title("Tail comparison: weeks that moved more than X% in each direction",
                      fontsize=12, loc="left", color=INK, pad=10)
    ax_tail.set_xlabel("Threshold X", fontsize=11)
    ax_tail.set_ylabel("Number of weeks", fontsize=11)
    ax_tail.set_ylim(0, max(max(up_tail), max(down_tail)) * 1.15)
    ax_tail.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
    ax_tail.spines[["top", "right"]].set_visible(False)
    ax_tail.legend(loc="upper right", frameon=False, fontsize=10.5)

    fig.text(0.01, 0.008,
             "Source: BTCUSD 1W candles (TradingView export). Return = (close - open) / open. "
             "Only complete weeks included.",
             fontsize=9, color=MUTED)

    fig.subplots_adjust(left=0.07, right=0.98, top=0.92, bottom=0.08)
    output = output.expanduser()
    if not output.suffix:
        output = output.with_suffix(".png")
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150)
    print(f"Saved chart to {output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description="Save both Bitcoin weekly return charts. Supply dates or an output path to select a single chart.")
    parser.add_argument("csv_path", nargs="?", default="data/CRYPTO_BTCUSD_1W.csv",
                        help="Input weekly candle CSV (default: %(default)s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="Save the chart to this path, e.g. chart.png or chart.svg")
    parser.add_argument("--no-show", action="store_true", help="Save without opening a chart window")
    parser.add_argument("--start-date", type=date.fromisoformat,
                        help="Earliest candle opening date, YYYY-MM-DD (default: 2016-12-01)")
    parser.add_argument("--end-date", type=date.fromisoformat,
                        help="Include weeks completed by this date, YYYY-MM-DD (default: 2026-12-02)")
    args = parser.parse_args()
    if args.no_show:
        plt.switch_backend("Agg")

    candles = pd.read_csv(args.csv_path, usecols=["time", "open", "close"])
    candles["time"] = pd.to_datetime(candles["time"])

    if args.output or args.start_date or args.end_date:
        charts = [(args.start_date or DEFAULT_START, args.end_date or DEFAULT_END,
                   args.output or DEFAULT_OUTPUT)]
    else:
        charts = [
            (DEFAULT_START, DEFAULT_END, DEFAULT_OUTPUT),
            (date(2016, 9, 1), date(2025, 9, 30), Path("btc_weekly_2025.png")),
        ]

    for start_date, end_date, output in charts:
        save_weekly_chart(candles, start_date, end_date, output)
    if not args.no_show:
        plt.show()


if __name__ == "__main__":
    main()
