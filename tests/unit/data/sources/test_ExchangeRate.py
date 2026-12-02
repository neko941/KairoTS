from __future__ import annotations

from pathlib import Path

import polars as pl


def test_exchange_rate_reads_eight_tslib_columns(workspace_tmp_path: Path) -> None:
    from kairots.data.sources.ExchangeRate import ExchangeRate

    path = workspace_tmp_path / "exchange_rate.csv"
    path.write_text("date,0,1,2,3,4,5,6,OT\n1990/1/1 0:00,1,2,3,4,5,6,7,8\n")
    source = ExchangeRate.load(
        config=ExchangeRate.Config(raw_path=str(workspace_tmp_path))
    )
    assert source.input_channels == ("0", "1", "2", "3", "4", "5", "6", "OT")
    assert source.clients[0][1].height == 1
    assert source.clients[0][1].schema["date"] == pl.Datetime("us")
