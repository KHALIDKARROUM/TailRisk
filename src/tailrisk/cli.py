"""Portfolio risk forecasts and backtests."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from tailrisk.data import DEFAULT_CACHE, PORTFOLIOS, download_prices, load_prices
from tailrisk.models import MODELS

FORECASTS = Path("data/forecasts.parquet")
RESULTS = Path("results")


def _write(frame: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / name, index=False, float_format="%.6g", lineterminator="\n")


def cmd_data(args: argparse.Namespace) -> None:
    prices = download_prices(end=args.end)
    print(f"{len(prices):,} days, {prices.index[0]:%Y-%m-%d} to {prices.index[-1]:%Y-%m-%d}")
    print(f"cached in {DEFAULT_CACHE}")


def cmd_backtest(args: argparse.Namespace) -> None:
    from tailrisk.backtest import run_backtest
    from tailrisk.evaluation import evaluate

    forecasts = run_backtest(load_prices(), n_jobs=args.jobs)
    FORECASTS.parent.mkdir(exist_ok=True)
    forecasts.to_parquet(FORECASTS)
    result = evaluate(forecasts)
    _write(result.summary, "summary.csv")
    _write(result.crises, "crises.csv")
    _write(result.pairwise, "pairwise.csv")
    shown = [
        "portfolio",
        "model",
        "breaches",
        "expected",
        "kupiec_p",
        "red",
        "avg_capital",
        "mcs_p",
    ]
    print(result.summary[shown].round(3).to_string(index=False))


def cmd_robustness(args: argparse.Namespace) -> None:
    from tailrisk.robustness import run_robustness

    table = run_robustness(load_prices(), pd.read_parquet(FORECASTS), n_jobs=args.jobs)
    _write(table, "robustness.csv")
    print(table.round(3).to_string(index=False))


def cmd_report(args: argparse.Namespace) -> None:
    from tailrisk.report import build_report

    for path in build_report(pd.read_parquet(FORECASTS), RESULTS, Path("docs")):
        print(f"wrote {path.as_posix()}")


def parse_weights(text: str) -> dict[str, float]:
    """``balanced`` or ``SPY=0.6,TLT=0.4``."""
    if text in PORTFOLIOS:
        return PORTFOLIOS[text]
    try:
        pairs = [item.split("=") for item in text.split(",")]
        weights = {ticker.strip().upper(): float(value) for ticker, value in pairs}
    except ValueError:
        raise SystemExit(
            f"cannot read weights {text!r}: use SPY=0.6,TLT=0.4 or one of {', '.join(PORTFOLIOS)}"
        ) from None
    if len(weights) != len(pairs):
        raise SystemExit("each asset may appear only once")
    return weights


def cmd_today(args: argparse.Namespace) -> None:
    from tailrisk.snapshot import take_snapshot

    try:
        snap = take_snapshot(load_prices(), parse_weights(args.weights))
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"\nRisk for the next trading day, data to {snap.as_of:%Y-%m-%d}")
    print(f"Portfolio value {args.value:,.0f}\n")
    table = (snap.forecasts * args.value).rename(index=MODELS)
    table.columns = ["VaR 99%", "VaR 97.5%", "ES 97.5%"]
    print(table.map("{:,.0f}".format).to_string())
    print("\nWhere the risk comes from")
    print(snap.contributions.sort_values(ascending=False).map("{:.1%}".format).to_string())
    print("\nThe same weights in past crises")
    stress = snap.stress.set_axis(["Total return", "Max drawdown", "Worst day"], axis=1)
    print(stress.map("{:.1%}".format).to_string())


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tailrisk", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("data", help="download and cache prices")
    p.add_argument("--end", help="exclusive end date, YYYY-MM-DD (default: today)")
    p.set_defaults(run=cmd_data)

    for name, run, text in (
        ("backtest", cmd_backtest, "walk every model forward and score it"),
        ("robustness", cmd_robustness, "re-run with other seeds, windows and inputs"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--jobs", type=int, help="worker processes (default: CPU count minus 4)")
        p.set_defaults(run=run)

    p = sub.add_parser("report", help="build the charts and the dashboard")
    p.set_defaults(run=cmd_report)

    p = sub.add_parser("today", help="risk of a portfolio for the next trading day")
    p.add_argument("--weights", default="balanced", help="SPY=0.6,TLT=0.4 or a preset name")
    p.add_argument("--value", type=float, default=1_000_000, help="portfolio value")
    p.set_defaults(run=cmd_today)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
