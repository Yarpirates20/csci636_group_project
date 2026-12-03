"""Compare all eleven Checkonchain features with the five frozen by run_boruta.

python run_experimentsv2.py runs validation and test; --split validation runs
validation alone. extend_test_data.py updates the test inputs. When the test
extends past the v1 archive, refit v1 on its original pre-test data and check
the overlapping returns. Extended test reports use the test_extended suffix.
Daily CSVs use realization dates (one calendar day after the signal).
"""
import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from run_boruta import CHARTS, SNAPSHOT, join_split
from src.config import REPORTS, THRESHOLD
from src.data import load_next_return, load_split, make_X
from src.metrics import backtest
from src.models import LOGREG_GRID, RF_GRID, TorchLSTM, build_logreg, build_rf
from src.selection import walk_forward_select

OUT = REPORTS / "experiments_v2"
DAY = pd.Timedelta(days=1)
STARTING_USD = 1000


def datasets(split, lagged, selected, boruta_kind="boruta"):
    all_features = join_split(split, lagged)
    boruta = load_split(boruta_kind, split)
    # Fail if the frozen splits and the current daily snapshot disagree.
    pd.testing.assert_frame_equal(boruta, all_features[boruta.columns], check_exact=False)
    price = load_split("baseline", split).loc[boruta.index]
    enhanced = load_split("enhanced", split).loc[boruta.index]
    if list(boruta.columns.difference(price.columns).sort_values()) != sorted(selected):
        raise ValueError("Boruta split features differ from the saved selection")
    if not (price.target.equals(enhanced.target) and price.target.equals(boruta.target)):
        raise ValueError("Inconsistent target labels across feature sets")
    return {"price_matched": price, "enhanced_matched": enhanced,
            "checkonchain_11": all_features, "boruta_5": boruta}


def fit_models(train, validation, evaluation, final, lstm_only=False):
    xtr, ytr = make_X(train), train.target
    if final:
        xva, yva = make_X(validation), validation.target
        fit_x = pd.concat([xtr, xva])
        fit_y = pd.concat([ytr, yva])
        lstm_train, early_stop = (xtr, ytr), (xva, yva)
    else:
        fit_x, fit_y = xtr, ytr
        lstm_train = (xtr.iloc[:-365], ytr.iloc[:-365])
        early_stop = (xtr.iloc[-365:], ytr.iloc[-365:])

    eval_x = make_X(evaluation)
    if fit_x.index.max() + DAY >= eval_x.index.min():
        raise ValueError("Last fitting target overlaps the evaluation period")
    probs = pd.DataFrame(index=eval_x.index)
    lstm = TorchLSTM().fit(*lstm_train, *early_stop)
    lstm_probs = lstm.predict_proba(eval_x, history=fit_x)
    if lstm_only:
        if not lstm_probs.index.equals(eval_x.index) or lstm_probs.isna().any():
            raise ValueError("Incomplete LSTM predictions")
        return lstm_probs.to_frame("LSTM")
    aucs = []
    for name, builder, grid in [("LogReg", build_logreg, LOGREG_GRID),
                                ("RandForest", build_rf, RF_GRID)]:
        params, auc = walk_forward_select(builder, grid, fit_x, fit_y)
        model = builder(**params).fit(fit_x, fit_y)
        probs[name] = model.predict_proba(eval_x)[:, 1]
        aucs.append(auc)

    early_p = lstm.predict_proba(early_stop[0], history=lstm_train[0])
    aucs.append(roc_auc_score(early_stop[1].loc[early_p.index], early_p))
    probs["LSTM"] = lstm_probs
    weights = np.maximum(np.asarray(aucs) - 0.5, 0)
    if not weights.any():
        weights = np.ones(3)
    probs["Ensemble"] = np.average(probs, axis=1, weights=weights)
    if probs.isna().any().any():
        raise ValueError("Incomplete predictions")
    return probs


def performance(returns, benchmark):
    """All returns are net decimals indexed by the realized close date."""
    if not returns.index.equals(benchmark.index) or returns.isna().any():
        raise ValueError("Strategy and benchmark must have returns on the same days")
    equity = (1 + returns).cumprod()
    benchmark_equity = (1 + benchmark).cumprod()
    ahead = equity.gt(benchmark_equity + 1e-12)
    initial = pd.Series([1.0], index=[returns.index[0] - DAY])
    wealth = pd.concat([initial, equity])
    monthly = (1 + returns).resample("MS").prod() - 1
    bh_monthly = (1 + benchmark).resample("MS").prod() - 1

    # Best nonempty close-to-close interval, including an entry at initial NAV.
    previous_low = wealth.cummin().shift().iloc[1:]
    gains = equity / previous_low - 1
    end = gains.idxmax()
    start = wealth.loc[wealth.index < end].idxmin()
    sd = returns.std(ddof=1)
    return {
        "days": len(returns), "total_return": equity.iloc[-1] - 1,
        "ending_value_usd": STARTING_USD * equity.iloc[-1],
        "max_drawdown": (wealth / wealth.cummax() - 1).min(),
        "days_ahead_bh": int(ahead.sum()), "fraction_days_ahead_bh": ahead.mean(),
        "months_beating_bh": int(monthly.gt(bh_monthly + 1e-12).sum()), "months": len(monthly),
        "sharpe": np.sqrt(365) * returns.mean() / sd if sd > 0 else np.nan,
        "best_month": monthly.idxmax().strftime("%Y-%m"), "best_month_return": monthly.max(),
        "best_period_start": start.date(), "best_period_end": end.date(),
        "best_period_return": gains.loc[end],
    }


def evaluate(split, train, validation, evaluation, next_return, output_dir=OUT):
    final = split == "test"
    tag = "final" if final else "dev"
    target = evaluation["price_matched"].target
    archived = pd.read_csv(REPORTS / f"daily_returns_{tag}.csv", parse_dates=["date"],
                           index_col="date")
    archived_p = pd.read_csv(REPORTS / f"probabilities_{tag}.csv", header=[0, 1],
                             index_col=0, parse_dates=True)
    bh = next_return.loc[target.index]
    if not target.index[:len(archived)].equals(archived.index) or not archived_p.index.equals(archived.index):
        raise ValueError("The v1 archive must cover the same opening evaluation dates")
    np.testing.assert_allclose(archived.BuyHold, bh.loc[archived.index], rtol=0, atol=1e-12)
    if not target.index.equals(pd.date_range(target.index.min(), target.index.max(), freq="D")):
        raise ValueError("Missing evaluation days would invalidate the buy-and-hold comparison")

    daily = pd.DataFrame({"BuyHold": bh})
    predictions = {}
    for kind in ["baseline", "enhanced"]:
        if archived.index.equals(target.index):
            predictions[f"v1_{kind}"] = archived_p[kind]
        else:
            if not final:
                raise ValueError("Only the test window can extend past the original archive")
            print(f"Reproducing full-history v1 {kind} for the extended test", flush=True)
            predictions[f"v1_{kind}"] = fit_models(load_split(kind, "train"),
                load_split(kind, "validation"), load_split(kind, "test").loc[target.index], True)
    for kind, frame in train.items():
        print(f"{split}: fitting {kind} ({len(frame)} training rows)", flush=True)
        predictions[kind] = fit_models(frame, validation[kind], evaluation[kind], final)

    realized_bh = bh.shift(freq=DAY)
    rows = [{"split": split, "dataset": "benchmark", "model": "BuyHold",
             **performance(realized_bh, realized_bh)}]
    for kind, probs in predictions.items():
        for model, p in probs.items():
            r = backtest(p, next_return)
            if kind.startswith("v1_"):
                saved = archived[f"{kind[3:]}_{model}"]
                np.testing.assert_allclose(r.loc[saved.index], saved, rtol=0, atol=1e-12)
            daily[f"{kind}_{model}"] = r
            pred = p > THRESHOLD
            rows.append({"split": split, "dataset": kind, "model": model,
                         "accuracy": accuracy_score(target, pred), "f1": f1_score(target, pred),
                         "auc": roc_auc_score(target, p), **performance(r.shift(freq=DAY), realized_bh)})
    daily.index += DAY
    output_tag = "test_extended" if final else split
    previous_file = output_dir / "daily_returns_test.csv"
    if final and previous_file.exists():
        previous = pd.read_csv(previous_file, index_col=0, parse_dates=True)
        np.testing.assert_allclose(daily.loc[previous.index, previous.columns], previous,
                                   rtol=0, atol=1e-12)
    daily.to_csv(output_dir / f"daily_returns_{output_tag}.csv", index_label="realization_date")
    pd.concat(predictions, axis=1).to_csv(output_dir / f"probabilities_{output_tag}.csv", index_label="signal_date")
    return pd.DataFrame(rows)


def save_comparisons(results, split, output_dir=OUT):
    """Pair each model with the same model in the comparison dataset."""
    columns = ["total_return", "ending_value_usd", "max_drawdown", "days_ahead_bh", "fraction_days_ahead_bh",
               "sharpe", "best_month_return", "best_period_return", "auc"]
    deltas = []
    for kind in ["checkonchain_11", "boruta_5"]:
        comparisons = ["v1_baseline", "v1_enhanced", "price_matched", "enhanced_matched"]
        if kind == "boruta_5":
            comparisons.append("checkonchain_11")
        current = results.loc[results.dataset == kind].set_index("model")
        for reference in comparisons:
            other = results.loc[results.dataset == reference].set_index("model")
            delta = (current[columns] - other[columns]).add_suffix("_delta")
            deltas.append(delta.assign(dataset=kind, reference=reference))
    pd.concat(deltas).to_csv(output_dir / f"differences_{split}.csv")


def plot_equity(split, output_dir=OUT):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.ticker import StrMethodFormatter

    daily = pd.read_csv(output_dir / f"daily_returns_{split}.csv", index_col=0, parse_dates=True)
    start = daily.index[0] - DAY
    equity = pd.concat([pd.DataFrame(0.0, index=[start], columns=daily.columns), daily])
    equity = STARTING_USD * (1 + equity).cumprod()
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    FigureCanvasAgg(fig)
    ax = fig.subplots()
    for column, label, color, style in [
        ("BuyHold", "Buy and hold", "#525252", "--"),
        ("v1_baseline_Ensemble", "v1 price only", "#8c6d31", ":"),
        ("v1_enhanced_Ensemble", "v1 enhanced", "#8c65a3", "-."),
        ("checkonchain_11_Ensemble", "All 11", "#0868ac", "-"),
        ("boruta_5_Ensemble", "Selected 5", "#d35400", "-"),
    ]:
        ax.plot(equity.index, equity[column], label=label, color=color, linestyle=style)
    ax.set_title(f"Bitcoin ensemble performance, {start:%b %d} – {daily.index[-1]:%b %d, %Y}", loc="left")
    ax.set_ylabel(f"Value of ${STARTING_USD:,} at the starting close")
    ax.yaxis.set_major_formatter(StrMethodFormatter("${x:.0f}"))
    ax.grid(axis="y", alpha=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.09), ncol=5, frameon=False)
    fig.savefig(output_dir / f"equity_{split}.png", dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test", "both"], default="both")
    parser.add_argument("--chaindl", action="store_true", help="Use the separate chaindl Boruta run.")
    parser.add_argument("--lstm-five-only", action="store_true",
                        help="Fit the LSTM on exactly the five selected indicators, excluding price features.")
    args = parser.parse_args()
    output_dir = OUT.parent / "experiments_v2_chaindl" if args.chaindl else OUT
    ranking_dir = REPORTS / "chaindl" if args.chaindl else REPORTS
    snapshot = SNAPSHOT.with_name("checkonchain_chaindl.csv") if args.chaindl else SNAPSHOT
    boruta_kind = "boruta_chaindl" if args.chaindl else "boruta"
    raw = pd.read_csv(snapshot, index_col="date", parse_dates=["date"])
    lagged = raw[list(CHARTS)].replace([np.inf, -np.inf], np.nan).sort_index().asfreq("D").shift(1)
    ranking = pd.read_csv(ranking_dir / "boruta_ranking.csv")
    selected = ranking.loc[ranking["selected"], "feature"].tolist()
    if len(set(selected)) != 5:
        raise ValueError("Expected five distinct frozen features from run_boruta.py")
    train = datasets("train", lagged, selected, boruta_kind)
    validation = datasets("validation", lagged, selected, boruta_kind)
    next_return = load_next_return()
    output_dir.mkdir(parents=True, exist_ok=True)
    for split in (["validation", "test"] if args.split == "both" else [args.split]):
        evaluation = validation if split == "validation" else datasets("test", lagged, selected, boruta_kind)
        if args.lstm_five_only:
            cols = selected + ["target"]
            frame = evaluation["boruta_5"][cols]
            p = fit_models(train["boruta_5"][cols], validation["boruta_5"][cols], frame,
                           split == "test", lstm_only=True)["LSTM"]
            daily = pd.DataFrame({"probability_up": p, "net_return": backtest(p, next_return),
                                  "buy_hold_return": next_return.loc[p.index]})
            daily.index += DAY
            daily.to_csv(output_dir / f"lstm_five_only_daily_{split}.csv", index_label="realization_date")
            metrics = performance(daily.net_return, daily.buy_hold_return)
            pred = p > THRESHOLD
            metrics.update(accuracy=accuracy_score(frame.target, pred), f1=f1_score(frame.target, pred),
                           auc=roc_auc_score(frame.target, p))
            result = pd.DataFrame([metrics])
            result.to_csv(output_dir / f"lstm_five_only_{split}.csv", index=False)
            print(split, result.to_string(index=False), flush=True)
            continue
        results = evaluate(split, train, validation, evaluation, next_return, output_dir)
        output_tag = "test_extended" if split == "test" else split
        results.to_csv(output_dir / f"results_{output_tag}.csv", index=False)
        save_comparisons(results, output_tag, output_dir)
        plot_equity(output_tag, output_dir)
        print(results[results.model.isin(["Ensemble", "BuyHold"])].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
