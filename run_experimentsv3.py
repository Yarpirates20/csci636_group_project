"""Run extend_test_datav3.py first, then python run_experimentsv3.py.

Use --split validation for development. Test uses pre-2026 observations only
for fitting, including the v2 early-stopping and ensemble-weight procedure.
Features are selected once per run using only the original training split.
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from extend_test_datav3 import FEATURES, PROCESSED, atomic_csv, read_daily
from run_boruta import rank_training
from run_experimentsv2 import DAY, STARTING_USD, fit_models, performance
from src.config import REPORTS, THRESHOLD
from src.data import load_next_return
from src.metrics import backtest

OUT = REPORTS / "experiments_v3"


def evaluate(split, train, validation, evaluation, selected):
    # Preserve the notebook price-feature ordering in every comparison.
    price = [c for c in train.columns if c not in FEATURES and c != "target"]
    designs = {"price_only": price, "all_30": price + FEATURES,
               "selected_5": price + selected, "five_only": selected}
    market = load_next_return().reindex(evaluation.index)
    if market.isna().any() or not market.index.equals(pd.date_range(market.index[0], market.index[-1])):
        raise ValueError("A continuous daily benchmark is required")
    np.testing.assert_array_equal(market.gt(0).astype(int), evaluation.target)
    realized = market.shift(freq=DAY)
    daily = pd.DataFrame({"BuyHold": realized})
    rows = [{"split": split, "dataset": "benchmark", "model": "BuyHold",
             **performance(realized, realized)}]
    predictions = {}
    for kind, columns in designs.items():
        print(f"{split}: fitting {kind}", flush=True)
        fields = columns + ["target"]
        probs = fit_models(train[fields], validation[fields], evaluation[fields], split == "test",
                           lstm_only=kind == "five_only")
        predictions[kind] = probs
        for name, p in probs.items():
            if not p.index.equals(evaluation.index) or not np.isfinite(p).all():
                raise ValueError(f"Incomplete {kind} {name} predictions")
            returns = backtest(p, market).shift(freq=DAY)
            daily[f"{kind}_{name}"] = returns
            direction = p.gt(THRESHOLD)
            rows.append({"split": split, "dataset": kind, "model": name,
                         "auc": roc_auc_score(evaluation.target, p),
                         "accuracy": accuracy_score(evaluation.target, direction),
                         "f1": f1_score(evaluation.target, direction),
                         **performance(returns, realized)})
    results = pd.DataFrame(rows)
    atomic_csv(results, OUT / f"results_{split}.csv", index=False)
    atomic_csv(daily, OUT / f"daily_returns_{split}.csv", index_label="realization_date")
    atomic_csv(pd.concat(predictions, axis=1), OUT / f"probabilities_{split}.csv", index_label="signal_date")
    plot_equity(daily, split)
    print(results.loc[results.model.isin(["BuyHold", "Ensemble"]) | results.dataset.eq("five_only"),
                      ["dataset", "model", "total_return", "ending_value_usd", "sharpe"]].to_string(index=False))


def plot_equity(daily, split):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    series = {"BuyHold": "Buy and hold", "price_only_Ensemble": "Price only",
              "all_30_Ensemble": "All 30", "selected_5_Ensemble": "Selected 5 + price",
              "five_only_LSTM": "5 only · LSTM"}
    start = daily.index[0] - DAY
    returns = pd.concat([pd.DataFrame(0.0, index=[start], columns=list(series)), daily[list(series)]])
    equity = (1 + returns).cumprod() * STARTING_USD
    fig = Figure(figsize=(10, 4.7), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for column, label in series.items():
        ax.plot(equity.index, equity[column], label=label)
    ax.set_title(f"Bitcoin strategies, {start:%b %d} – {daily.index[-1]:%b %d, %Y}", loc="left")
    ax.set_ylabel(f"Value of ${STARTING_USD:,}")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:,.0f}"))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.08), ncol=5, frameon=False)
    fig.savefig(OUT / f"equity_{split}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    args = parser.parse_args()
    train = read_daily(PROCESSED / "train.csv")
    validation = read_daily(PROCESSED / "validation.csv")
    if train.index[-1] + DAY >= validation.index[0]:
        raise ValueError("Training labels overlap validation")
    ranking = rank_training(train, FEATURES)
    selected = ranking.loc[ranking.selected, "feature"].tolist()
    atomic_csv(ranking, OUT / "boruta_ranking.csv", index=False)
    print(ranking.head(5).to_string(index=False), flush=True)
    splits = ["validation", "test"] if args.split == "both" else [args.split]
    for split in splits:
        evaluation = validation if split == "validation" else read_daily(PROCESSED / "test.csv")
        evaluate(split, train, validation, evaluation, selected)


if __name__ == "__main__":
    main()
