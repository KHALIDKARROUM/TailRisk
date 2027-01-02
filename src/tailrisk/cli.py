"""Risk forecasts and backtests for Moroccan market risks."""

from __future__ import annotations

import argparse
import sys
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from tailrisk.data import (
    BOOKS,
    CACHE,
    MOROCCO_ASSETS,
    US_ASSETS,
    download_markets,
    load_markets,
)

if TYPE_CHECKING:
    from tailrisk.snapshot import Snapshot

FORECASTS = Path("data/forecasts.parquet")
RESULTS = Path("results")
OLD_AFTER = 14  # days; the official Brent price alone can be a week late


def _write(frame: pd.DataFrame, name: str) -> None:
    RESULTS.mkdir(exist_ok=True)
    frame.to_csv(RESULTS / name, index=False, float_format="%.6g", lineterminator="\n")


def cmd_data(args: argparse.Namespace) -> None:
    with warnings.catch_warnings():
        warnings.showwarning = lambda text, *_: print(f"note: {text}", file=sys.stderr)
        updated, failed = download_markets(end=args.end)
    for name, prices in updated.items():
        first, last = prices.index[0], prices.index[-1]
        print(f"{name:8} {len(prices):,} days, {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    if updated:
        print(f"cached in {CACHE.as_posix()}/")
    lines = []
    for name, reason in failed.items():
        if (CACHE / f"{name}.parquet").exists():
            last = load_markets([name])[name].index[-1]
            kept = f"The prices saved earlier are kept, to {last:%Y-%m-%d}."
        else:
            kept = "No prices were saved earlier, so its positions cannot be measured yet."
        lines.append(f"{name:8} not updated: {reason}. {kept}")
    if lines:
        raise SystemExit("\n".join(lines))


def cmd_backtest(args: argparse.Namespace) -> None:
    from tailrisk.backtest import run_backtest
    from tailrisk.evaluation import evaluate

    forecasts = run_backtest(load_markets(), n_jobs=args.jobs)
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

    table = run_robustness(load_markets(), pd.read_parquet(FORECASTS), n_jobs=args.jobs)
    _write(table, "robustness.csv")
    print(table.round(3).to_string(index=False))


def cmd_horizons(args: argparse.Namespace) -> None:
    from tailrisk.horizon import run_horizons

    table = run_horizons(load_markets(), pd.read_parquet(FORECASTS), n_jobs=args.jobs)
    _write(table, "horizons.csv")
    print(table.round(3).to_string(index=False))


def cmd_report(args: argparse.Namespace) -> None:
    from tailrisk.report import build_report

    for path in build_report(pd.read_parquet(FORECASTS), RESULTS, Path("docs")):
        print(f"wrote {path.as_posix()}")


def parse_position(text: str) -> tuple[str, str, Mapping[str, float]]:
    """``oil_bill`` or ``USD=-0.4,BRENT=-0.6`` to (market, currency, weights)."""
    if text in BOOKS:
        book = BOOKS[text]
        return book.market, book.currency, book.weights
    try:
        pairs = [item.split("=") for item in text.split(",")]
        weights = {asset.strip().upper(): float(value) for asset, value in pairs}
    except ValueError:
        raise SystemExit(
            f"cannot read {text!r}: use one of {', '.join(BOOKS)} or USD=-0.4,BRENT=-0.6"
        ) from None
    if len(weights) != len(pairs):
        raise SystemExit("each asset may appear only once")
    if set(weights) <= set(MOROCCO_ASSETS):
        return "morocco", "MAD", weights
    if set(weights) <= set(US_ASSETS):
        return "us", "USD", weights
    raise SystemExit(
        f"use assets from one market only: {', '.join(MOROCCO_ASSETS)} (dirhams) "
        f"or {', '.join(US_ASSETS)} (dollars)"
    )


def percent(text: str) -> float:
    """``50`` or ``50%`` to 0.5."""
    share = float(text.strip().removesuffix("%")) / 100
    if not 0 <= share <= 1:
        raise argparse.ArgumentTypeError("must be between 0 and 100")
    return share


def _print_cover(snap: Snapshot, cover: float, value: float) -> None:
    """The bill with and without cover. The rest is the same bill, only smaller, so it scales."""

    def compare(without: pd.Series) -> pd.DataFrame:
        return pd.DataFrame({"Without": without, "With": without * (1 - cover)})

    def risk(column: str) -> pd.DataFrame:
        next_day = pd.Series({"Next day": snap.forecasts.loc["ensemble", column]})
        return compare(pd.concat([next_day, snap.periods[column]]) * value)

    print(f"\nWith {100 * cover:g}% of the bill covered at today's price")
    table = pd.concat({"VaR 99%": risk("var99"), "ES 97.5%": risk("es975")}, axis=1)
    print(table.map("{:,.0f}".format).to_string())
    print("\nTotal gain in past crises")
    print(compare(snap.stress["total_gain"]).map("{:.1%}".format).to_string())
    print("Cover removes the gains too. Its cost is not included: compare with your bank's price.")


def tested_as(weights: Mapping[str, float]) -> str | None:
    """The name under which this position was tested, if it was."""
    return next((name for name, book in BOOKS.items() if book.weights == weights), None)


def track_record(weights: Mapping[str, float]) -> pd.DataFrame | None:
    """How the 30 and 90 day limits did in the backtest, if this position was tested."""
    name, path = tested_as(weights), RESULTS / "horizons.csv"
    if name is None or not path.exists():
        return None
    table = pd.read_csv(path)
    mine = (table["portfolio"] == name) & (table["method"] == "gjr_paths")
    return table[mine].set_index("horizon")


def too_low(record: pd.DataFrame) -> list[str]:
    """The horizons whose 99% limit was broken too often to be bad luck."""
    return list(record.index[(record["var99_p"] < 0.05) & (record["var99_breach_rate"] > 0.01)])


def cmd_today(args: argparse.Namespace) -> None:
    from tailrisk.models import MODELS
    from tailrisk.snapshot import take_snapshot

    market, currency, weights = parse_position(args.position)
    if args.cover is not None and max(weights.values()) >= 0:
        raise SystemExit("--cover is for bills: every weight must be negative")
    try:
        snap = take_snapshot(load_markets([market])[market], weights)
    except ValueError as error:
        raise SystemExit(str(error)) from None
    print(f"\nRisk for the next trading day, data to {snap.as_of:%Y-%m-%d}")
    age = (pd.Timestamp.now() - snap.as_of).days
    if age > OLD_AFTER:
        print(f"These prices are {age} days old. Run `tailrisk data` to update them.")
    print(f"Position value {args.value:,.0f} {currency}\n")

    def amounts(table: pd.DataFrame) -> pd.DataFrame:
        names = ["VaR 99%", "VaR 97.5%", "ES 97.5%"]
        return (table * args.value).set_axis(names, axis=1).map("{:,.0f}".format)

    print(amounts(snap.forecasts.rename(index=MODELS)).to_string())
    print("\nOver a longer period, if nothing is done meanwhile")
    periods, record = amounts(snap.periods), track_record(weights)
    if record is None:
        print(periods.to_string())
        print("These limits were not tested on this position.")
    else:
        rate = record["var99_breach_rate"]
        print(periods.assign(**{"VaR 99% broken": rate.map("{:.1%}".format)}).to_string())
        print("The last column is the past test. It should be close to 1%.")
        failed = too_low(record)
        if failed:
            print(
                f"Warning: too low in the past over {' and '.join(failed)}. Losses can be larger."
            )
    if len(weights) > 1:
        print("\nWhere the risk comes from")
        print(snap.contributions.sort_values(ascending=False).map("{:.1%}".format).to_string())
    print("\nThe same position in past crises")
    stress = snap.stress.set_axis(["Total gain", "Worst point", "Worst day"], axis=1)
    print(stress.map("{:.1%}".format).to_string())
    if args.cover is not None:
        _print_cover(snap, args.cover, args.value)


def cmd_app(args: argparse.Namespace) -> None:
    from tailrisk.app import serve

    serve(args.port, open_browser=not args.no_browser)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="tailrisk", description=__doc__)
    sub = parser.add_subparsers(required=True)

    p = sub.add_parser("data", help="download and cache prices")
    p.add_argument("--end", help="exclusive end date, YYYY-MM-DD (default: today)")
    p.set_defaults(run=cmd_data)

    for name, run, text in (
        ("backtest", cmd_backtest, "walk every model forward and score it"),
        ("robustness", cmd_robustness, "re-run with other seeds, windows and inputs"),
        ("horizons", cmd_horizons, "test the risk over 30 and 90 days"),
    ):
        p = sub.add_parser(name, help=text)
        p.add_argument("--jobs", type=int, help="worker processes (default: CPU count minus 4)")
        p.set_defaults(run=run)

    p = sub.add_parser("report", help="build the charts and the dashboard")
    p.set_defaults(run=cmd_report)

    p = sub.add_parser("today", help="risk of a position for the next trading day")
    p.add_argument(
        "position",
        nargs="?",
        default="dollar_bill",
        help=f"{', '.join(BOOKS)}, or a mix such as USD=-0.4,BRENT=-0.6",
    )
    p.add_argument("--value", type=float, default=1_000_000, help="value of the position")
    p.add_argument("--cover", type=percent, help="share of a bill covered, in percent, such as 50")
    p.set_defaults(run=cmd_today)

    p = sub.add_parser("app", help="see the risk of a position in the browser")
    p.add_argument("--port", type=int, default=8765, help="(default: 8765)")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.set_defaults(run=cmd_app)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
