import re

import pytest

from tailrisk.cli import main


@pytest.fixture
def run(tmp_path, monkeypatch, prices, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "data").mkdir()
    prices.to_parquet("data/us.parquet")

    def today(*args):
        main(["today", *args])
        return capsys.readouterr().out

    return today


def covered_risk(out):
    """Rows of VaR without and with cover, then ES without and with cover."""
    lines = out.split("covered at today's price")[1].splitlines()
    rows = [line for line in lines if re.match(r"(Next day|30 days|90 days) ", line)]
    return [[float(x.replace(",", "")) for x in row.split()[2:]] for row in rows]


@pytest.mark.parametrize(("text", "left"), [("50", 0.5), ("30%", 0.7), ("0", 1), ("100", 0)])
def test_the_rest_of_the_bill_keeps_its_risk(run, text, left):
    out = run("SPY=-1", "--cover", text, "--value", "1e9")
    assert f"With {text.removesuffix('%')}% of the bill covered" in out
    table = covered_risk(out)
    assert len(table) == 3
    for var, var_left, es, es_left in table:
        assert var_left == pytest.approx(left * var, abs=1)
        assert es_left == pytest.approx(left * es, abs=1)


def test_the_first_column_is_the_risk_shown_above(run):
    out = run("SPY=-1", "--cover", "50")
    above, below = out.split("covered at today's price")
    for name, row in zip(("Ensemble", "30 days", "90 days"), covered_risk(out), strict=True):
        shown = re.search(rf"^{name} +([\d,]+) +[\d,]+ +([\d,]+)", above, re.M)
        assert [float(x.replace(",", "")) for x in shown.groups()] == [row[0], row[2]]
    assert "cost is not included" in below


def test_nothing_changes_without_cover(run):
    plain = run("SPY=-1")
    assert "covered" not in plain
    assert run("SPY=-1", "--cover", "30").startswith(plain)


@pytest.mark.parametrize("position", ["SPY=1", "SPY=-0.5,GLD=0.5"])
def test_only_bills_can_be_covered(run, position):
    with pytest.raises(SystemExit, match="every weight must be negative"):
        run(position, "--cover", "50")


@pytest.mark.parametrize("text", ["120", "-10", "nan", "half"])
def test_a_bad_percentage_is_refused(run, text, capsys):
    with pytest.raises(SystemExit):
        run("SPY=-1", f"--cover={text}")
    assert "--cover" in capsys.readouterr().err


def test_a_mix_is_announced_as_too_low(run):
    assert "can be too low" in run("SPY=-0.4,GLD=-0.6")
    assert "can be too low" not in run("SPY=-1")
