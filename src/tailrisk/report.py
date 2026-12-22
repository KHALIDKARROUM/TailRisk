"""Charts for the README and a self-contained interactive dashboard."""

from __future__ import annotations

import json
from importlib.resources import files
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter
from scipy.stats import binom

from tailrisk.backtest import select
from tailrisk.data import PORTFOLIOS
from tailrisk.evaluation import CRISES, ZONE_WINDOW, rolling_breaches
from tailrisk.models import MODELS

PORTFOLIO_LABELS = {
    "equity": "US equity",
    "balanced": "60/40",
    "multi_asset": "Multi-asset",
}
INK, MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, GRAY, CRITICAL = "#257de0", "#f47230", "#b8b8b8", "#dc3c3d"
STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"],
    "font.size": 10,
    "text.color": INK,
    "axes.edgecolor": GRID,
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.titlelocation": "left",
    "axes.titleweight": "bold",
    "axes.titlesize": 11,
    "axes.grid": True,
    "axes.axisbelow": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "figure.facecolor": SURFACE,
    "axes.facecolor": SURFACE,
    "savefig.dpi": 160,
}


def crisis_chart(forecasts: pd.DataFrame, path: Path) -> None:
    """How the common bank default and the ensemble behaved in the two worst crises."""
    slow, fast = (select(forecasts, "equity", m) for m in ("hist_sim", "ensemble"))
    windows = (
        ("2008-07-01", "2009-06-30", "2008 financial crisis"),
        ("2020-01-02", "2020-12-31", "COVID-19 crash and recovery"),
    )
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), sharey=True)
        for ax, (first, last, title) in zip(axes, windows, strict=True):
            s, f = slow.loc[first:last], fast.loc[first:last]
            ax.vlines(s.index, 0, -s["loss"], color=GRAY, linewidth=1, label="Daily return")
            ax.plot(s.index, -s["var99"], color=ORANGE, lw=2, label="Historical simulation limit")
            ax.plot(f.index, -f["var99"], color=BLUE, lw=2, label="Ensemble limit")
            for frame, color in ((s, ORANGE), (f, BLUE)):
                hit = frame[frame["loss"] > frame["var99"]]
                ax.scatter(
                    hit.index,
                    -hit["var99"],
                    s=42,
                    color=color,
                    edgecolor=SURFACE,
                    linewidth=1.5,
                    zorder=5,
                )
            counts = [int((x["loss"] > x["var99"]).sum()) for x in (s, f)]
            ax.set_title(title, pad=24)
            ax.text(
                0,
                1.03,
                f"Breaches: {counts[0]} historical simulation, {counts[1]} ensemble, "
                f"{len(s) * 0.01:.1f} expected",
                transform=ax.transAxes,
                color=MUTED,
            )
            ax.xaxis.set_major_locator(mdates.MonthLocator(interval=2))
            ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(ax.xaxis.get_major_locator()))
            ax.grid(axis="x", visible=False)
        axes[0].yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncols=3, frameon=False)
        fig.tight_layout(rect=(0, 0.06, 1, 1))
        fig.savefig(path)
        plt.close(fig)


def breach_chart(summary: pd.DataFrame, path: Path) -> None:
    """Breach rate of every model against the 1% target and its sampling band."""
    with plt.rc_context(STYLE):
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), sharey=True, sharex=True)
        order = list(MODELS)[::-1]
        for ax, (portfolio, label) in zip(axes, PORTFOLIO_LABELS.items(), strict=True):
            block = summary[summary["portfolio"] == portfolio].set_index("model").loc[order]
            n = int(block["days"].iloc[0])
            band = binom.ppf([0.025, 0.975], n, 0.01) / n
            ax.axvspan(*band, color="#efefef", lw=0)
            ax.axvline(0.01, color=MUTED, lw=1.5, ls=(0, (6, 4)))
            inside = block["breach_rate"].between(*band).to_numpy()
            y = np.arange(len(order))
            ax.scatter(block["breach_rate"][inside], y[inside], s=64, color=BLUE, zorder=3)
            ax.scatter(
                block["breach_rate"][~inside],
                y[~inside],
                s=64,
                facecolor=SURFACE,
                edgecolor=ORANGE,
                linewidth=2,
                zorder=3,
            )
            ax.set_yticks(y, [MODELS[m] for m in order], color=INK)
            ax.set_title(label)
            ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=1))
            ax.set_xlim(0.005, 0.025)
            ax.grid(axis="x", visible=False)
        axes[1].set_xlabel(
            "Share of days with a loss beyond the 99% VaR. Dashed line: 1% target. "
            "Shaded: 95% sampling range.\n"
            "Filled: inside the range. Hollow: outside."
        )
        fig.tight_layout()
        fig.savefig(path)
        plt.close(fig)


def dashboard_data(forecasts: pd.DataFrame, summary: pd.DataFrame) -> dict:
    """Everything the page needs. Losses and limits are integers in basis points."""

    def bp(values: pd.Series) -> list[int]:
        return np.rint(values.to_numpy() * 1e4).astype(int).tolist()

    portfolios = {}
    for name, weights in PORTFOLIOS.items():
        models = {}
        for model in MODELS:
            f = select(forecasts, name, model)
            hit = f["loss"] > f["var99"]
            models[model] = {
                "var": bp(f["var99"]),
                "hits": np.flatnonzero(hit).tolist(),
                "rolling": rolling_breaches(hit).tolist(),
            }
        portfolios[name] = {
            "label": PORTFOLIO_LABELS[name],
            "weights": weights,
            "loss": bp(f["loss"]),
            "models": models,
        }
    columns = [
        "portfolio",
        "model",
        "breaches",
        "expected",
        "kupiec_p",
        "independence_p",
        "es_p",
        "red",
        "avg_capital",
        "fz_loss",
        "mcs_p",
    ]
    return {
        "dates": [d.strftime("%Y-%m-%d") for d in f.index],
        "zoneWindow": ZONE_WINDOW,
        "models": MODELS,
        "periods": CRISES,
        "portfolios": portfolios,
        "summary": json.loads(summary[columns].to_json(orient="records", double_precision=9)),
    }


def build_report(forecasts: pd.DataFrame, results: Path, docs: Path) -> list[Path]:
    summary = pd.read_csv(results / "summary.csv")
    images = docs / "img"
    images.mkdir(parents=True, exist_ok=True)
    crisis_chart(forecasts, images / "crises.png")
    breach_chart(summary, images / "breach_rates.png")
    template = files("tailrisk").joinpath("dashboard.html").read_text(encoding="utf-8")
    payload = json.dumps(dashboard_data(forecasts, summary), separators=(",", ":"))
    page = docs / "index.html"
    page.write_text(template.replace("__DATA__", payload), encoding="utf-8", newline="\n")
    return [images / "crises.png", images / "breach_rates.png", page]
