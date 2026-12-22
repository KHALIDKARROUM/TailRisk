import json
import re

import matplotlib.image
import numpy as np
import pandas as pd
import pytest

from tailrisk.data import BOOKS
from tailrisk.evaluation import evaluate
from tailrisk.models import MODELS
from tailrisk.report import build_report


@pytest.fixture(scope="module")
def forecasts():
    rng = np.random.default_rng(0)
    frames = {}
    for portfolio, book in BOOKS.items():
        # The two markets do not share a calendar.
        first = "2007-12-03" if book.market == "us" else "2007-11-19"
        index = pd.bdate_range(first, "2026-12-18", name="date")[::3]
        loss = rng.standard_t(5, len(index)) / 100
        for model in MODELS:
            scale = rng.uniform(0.9, 1.1, len(index))
            frames[portfolio, model] = pd.DataFrame(
                {
                    "var99": 0.030 * scale,
                    "var975": 0.024 * scale,
                    "es975": 0.032 * scale,
                    "loss": loss,
                },
                index=index,
            )
    return pd.concat(frames, names=["portfolio", "model", "date"])


def test_evaluation_and_dashboard_agree(forecasts, tmp_path):
    result = evaluate(forecasts)
    assert len(result.summary) == len(BOOKS) * len(MODELS)
    assert result.summary[["kupiec_p", "independence_p", "es_p", "mcs_p"]].notna().all().all()
    np.testing.assert_allclose(result.summary[["green", "yellow", "red"]].sum(axis=1), 1)

    result.summary.to_csv(tmp_path / "summary.csv", index=False)
    crises, rates, page = build_report(forecasts, tmp_path, tmp_path / "docs")
    assert matplotlib.image.imread(crises).size and matplotlib.image.imread(rates).size
    html = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r'type="application/json">(.*?)</script>', html, re.S)[1])
    for row in result.summary.itertuples():
        book = data["portfolios"][row.portfolio]
        model = book["models"][row.model]
        assert len(model["hits"]) == row.breaches
        assert len(model["var"]) == len(book["dates"]) == row.days
