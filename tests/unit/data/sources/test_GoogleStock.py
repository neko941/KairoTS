from __future__ import annotations

import math
from pathlib import Path

import pytest


def test_google_stock_dates_trading_days_and_computes_log_returns(
    workspace_tmp_path: Path,
) -> None:
    from kairots.data.sources.GoogleStock import GoogleStock

    raw = workspace_tmp_path / "GoogleStock"
    raw.mkdir()
    channels = GoogleStock.Config().input_channels
    lines = [",".join(channels)] + [
        ",".join([str(price)] * len(channels)) for price in (100.0, 110.0, 99.0)
    ]
    (raw / "stock_data.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    prices = GoogleStock.load(config=GoogleStock.Config(raw_path=str(raw)))
    ((_, frame),) = prices.clients
    assert frame.get_column("date").to_list() == [0, 1, 2]
    assert frame.get_column("Close").to_list() == [100.0, 110.0, 99.0]
    returns = GoogleStock.load(
        config=GoogleStock.Config(raw_path=str(raw), returns=True)
    )
    ((_, frame),) = returns.clients
    assert frame.get_column("date").to_list() == [0, 1]
    assert frame.get_column("Volume").to_list() == pytest.approx(
        [math.log(1.1), math.log(0.9)]
    )
