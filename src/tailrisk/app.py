"""Today's risk in the browser: pick a position, see the figures, update the prices.

A small server for this computer only. The page is ``app.html``. Every figure comes from
``take_snapshot``, as in ``tailrisk today``, and amounts are only scaled in the page.
"""

from __future__ import annotations

import contextlib
import json
import multiprocessing
import os
import signal
import threading
import urllib.request
import warnings
import webbrowser
from collections.abc import Callable, Mapping
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pandas as pd

from tailrisk.cli import OLD_AFTER, RESULTS, parse_position, tested_as, too_low, track_record
from tailrisk.data import (
    BOOKS,
    CACHE,
    MARKETS,
    MOROCCO_ASSETS,
    US_ASSETS,
    asset_returns,
    download_markets,
    load_markets,
    portfolio_returns,
)

PORT = 8765
NAME = "TailRisk"
MARKET_NAMES = {"morocco": "Morocco", "us": "United States"}


def _rows(table: pd.DataFrame, key: str = "name") -> list[dict]:
    return json.loads(table.rename_axis(key).reset_index().to_json(orient="records"))


def _daily_record(weights: Mapping[str, float]) -> dict | None:
    """How the one-day limit did in the backtest, if this position was tested."""
    name, path = tested_as(weights), RESULTS / "summary.csv"
    if name is None or not path.exists():
        return None
    table = pd.read_csv(path)
    row = table[(table["portfolio"] == name) & (table["model"] == "ensemble")].iloc[0]
    return {
        "breaches": int(row["breaches"]),
        "expected": float(row["expected"]),
        "days": int(row["days"]),
        "too_low": bool(row["kupiec_p"] < 0.05 and row["breaches"] > row["expected"]),
    }


def measure(position: str) -> dict:
    """Everything the page shows for a position, as shares of its value."""
    from tailrisk.evaluation import CRISES  # slow to load, and only the workers need them
    from tailrisk.models import MODELS
    from tailrisk.snapshot import take_snapshot

    market, currency, weights = parse_position(position)
    prices = load_markets([market])[market]
    snap = take_snapshot(prices, weights)
    record = track_record(weights)
    periods = _rows(snap.periods)
    for row in periods:
        row["broken"] = None if record is None else float(record["var99_breach_rate"][row["name"]])
        row["too_low"] = record is not None and row["name"] in too_low(record)
    stress = _rows(snap.stress)
    for row in stress:
        row["first"], row["last"] = CRISES[row["name"]]
    gains = portfolio_returns(asset_returns(prices), weights)
    names = MOROCCO_ASSETS | US_ASSETS
    return {
        "currency": currency,
        "bill": max(weights.values()) < 0,
        "as_of": f"{snap.as_of:%Y-%m-%d}",
        "models": _rows(snap.forecasts.rename(index=MODELS)),
        "daily_record": _daily_record(weights),
        "periods": periods,
        "contributions": [
            {"name": names[asset], "share": share} for asset, share in snap.contributions.items()
        ],
        "stress": stress,
        "dates": [f"{day:%Y-%m-%d}" for day in gains.index],
        "gains": gains.round(6).tolist(),
        "prices": [
            {"name": names[asset], "values": prices[asset].iloc[1:].round(4).tolist()}
            for asset in weights
        ],
    }


def update_prices() -> list[dict]:
    """Download each market, and say in one line what happened to it."""
    with warnings.catch_warnings(record=True) as notes:
        warnings.simplefilter("always", UserWarning)
        updated, failed = download_markets()
    lines = [
        {"ok": True, "text": f"{MARKET_NAMES[name]}: updated to {prices.index[-1]:%d %b %Y}."}
        for name, prices in updated.items()
    ]
    for name, reason in failed.items():
        kept = (
            "The prices saved earlier are kept." if _version(name) else "No prices are saved yet."
        )
        text = f"{MARKET_NAMES[name]}: not updated. {reason[:1].upper()}{reason[1:]}. {kept}"
        lines.append({"ok": False, "text": text})
    ours = [note for note in notes if note.category is UserWarning]
    return lines + [{"ok": True, "text": f"Note: {note.message}"} for note in ours]


def _changed(folder: Path, pattern: str) -> int:
    """When these files last changed. Zero without any."""
    return max((path.stat().st_mtime_ns for path in folder.glob(pattern)), default=0)


def _version(market: str) -> int:
    """Changes whenever the saved prices do. Zero without prices."""
    return _changed(CACHE, f"{market}.parquet")


def _key(market: str, weights: Mapping[str, float]) -> tuple:
    """The same position, prices, past tests and code always give the same figures."""
    code = _changed(Path(__file__).parent, "*.py")
    return tuple(sorted(weights.items())), _version(market), _changed(RESULTS, "*.csv"), code


def _file(key: tuple) -> Path:
    """One file for each usual position, and one for the last mix."""
    return CACHE / "app" / f"{tested_as(dict(key[0])) or 'mix'}.json"


def read_saved(key: tuple) -> dict | None:
    """The figures of an earlier visit, unless something has changed since."""
    try:
        saved = json.loads(_file(key).read_text(encoding="utf-8"))
        return saved["figures"] if saved["key"] == repr(key) else None
    except (OSError, ValueError, KeyError, TypeError):  # absent or damaged: calculate again
        return None


def measure_and_save(position: str, key: tuple) -> dict:
    """A calculation takes many seconds, so its figures are kept for the next visit."""
    figures = measure(position)
    with contextlib.suppress(OSError):  # a comfort, never a reason to fail
        _file(key).parent.mkdir(exist_ok=True)
        _file(key).write_text(json.dumps({"key": repr(key), "figures": figures}), encoding="utf-8")
    return figures


def _start_worker() -> None:
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # Ctrl+C stops the server, which stops the workers


def worker_pool() -> Executor:
    """Separate processes: several forecasts at once in one process can crash LightGBM."""
    workers = min(len(BOOKS), max(2, (os.cpu_count() or 2) - 1))
    return ProcessPoolExecutor(
        workers, mp_context=multiprocessing.get_context("spawn"), initializer=_start_worker
    )


class Desk:
    """Runs each calculation once for given prices, and remembers the result."""

    def __init__(self, new_pool: Callable[[], Executor] = worker_pool) -> None:
        self._new_pool, self._pool = new_pool, new_pool()
        self._lock = threading.Lock()
        self._jobs: dict[tuple, Future] = {}

    def _job(self, key: tuple, task: Callable, *args: Any, keep: bool = True) -> Future:
        """The running job, the finished one if it is worth keeping, or else a new one."""
        with self._lock:
            job = self._jobs.get(key)
            if job is None or (job.done() and (not keep or job.exception())):
                try:
                    job = self._pool.submit(task, *args)
                except BrokenProcessPool:  # a worker died: start again with new ones
                    self._pool = self._new_pool()
                    job = self._pool.submit(task, *args)
                self._jobs[key] = job
            return job

    def _run(self, key: tuple, task: Callable, *args: Any, keep: bool = True) -> Any:
        try:
            return self._job(key, task, *args, keep=keep).result()
        except BrokenProcessPool:  # a second chance, with new workers
            return self._job(key, task, *args, keep=keep).result()

    def risk(self, position: str) -> dict:
        """The position asked for, then the usual ones in the background, to have them ready.

        Not all at once: they would slow down the one that the reader is waiting for.
        """
        market, _, weights = parse_position(position)
        key = _key(market, weights)
        figures = read_saved(key) or self._run(key, measure_and_save, position, key)
        for name, book in BOOKS.items():
            key = _key(book.market, book.weights)
            if _version(book.market) and not read_saved(key):
                self._job(key, measure_and_save, name, key)
        return figures

    def update(self) -> list[dict]:
        """Two clicks, or two open pages, share one download."""
        return self._run(("update",), update_prices, keep=False)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


def status() -> dict:
    """The positions to choose from, and how recent the saved prices are."""
    markets = {}
    for name in MARKETS:
        last = load_markets([name])[name].index[-1] if _version(name) else None
        markets[name] = last and {
            "as_of": f"{last:%Y-%m-%d}",
            "old": (pd.Timestamp.now() - last).days > OLD_AFTER,
        }
    books = [
        {
            "id": name,
            "label": book.label,
            "market": book.market,
            "currency": book.currency,
            "meaning": book.meaning,
        }
        for name, book in BOOKS.items()
    ]
    return {"books": books, "markets": markets}


class Handler(BaseHTTPRequestHandler):
    server: Server
    server_version = NAME

    def _send(self, code: int, body: bytes, kind: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", f"{kind}; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _answer(self, make: Callable[[], object]) -> None:
        try:
            code, content = 200, make()
        except (SystemExit, ValueError) as error:  # what the command line would have printed
            code, content = 400, {"error": str(error)}
        except Exception as error:
            code, content = 500, {"error": f"the calculation failed ({type(error).__name__})"}
        self._send(code, json.dumps(content).encode(), "application/json")

    def _is_local(self) -> bool:
        """Refuse a web site that points its own name at this computer."""
        port = self.server.server_port
        if self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}"):
            return True
        self._send(403, b"this page only answers on this computer", "text/plain")
        return False

    def do_GET(self) -> None:
        if not self._is_local():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            page = files("tailrisk").joinpath("app.html").read_bytes()
            self._send(200, page, "text/html")
        elif url.path == "/api/status":
            self._answer(status)
        elif url.path == "/api/risk":
            position = parse_qs(url.query).get("position", [""])[0]
            self._answer(lambda: self.server.desk.risk(position))
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self) -> None:
        if not self._is_local():
            return
        # Another web site cannot add this header without permission, which is never given.
        if self.path == "/api/update" and self.headers.get("X-TailRisk"):
            self._answer(self.server.desk.update)
        else:
            self._send(403, b"refused", "text/plain")

    def log_message(self, *_: object) -> None:
        """Keep the window quiet."""


class Server(ThreadingHTTPServer):
    daemon_threads = True
    # On Windows this option would let two servers share a port, each answering at random.
    allow_reuse_address = os.name != "nt"

    def __init__(self, port: int, desk: Desk) -> None:
        super().__init__(("127.0.0.1", port), Handler)
        self.desk = desk


def _already_open(url: str) -> bool:
    try:
        with urllib.request.urlopen(url, timeout=3) as answer:
            return answer.headers.get("Server", "").startswith(NAME)
    except OSError:
        return False


def serve(port: int = PORT, open_browser: bool = True) -> None:
    url = f"http://127.0.0.1:{port}/"
    desk = Desk()
    try:
        server = Server(port, desk)
    except OSError:
        desk.close()
        if not _already_open(url):
            raise SystemExit(f"port {port} is busy. Try another one: --port {port + 1}") from None
        print(f"TailRisk is already open at {url}")
        if open_browser:
            webbrowser.open(url)
        return
    print(f"TailRisk is open at {url}\nTo stop it, press Ctrl+C or close this window.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("stopped")
    finally:
        server.server_close()
        desk.close()
