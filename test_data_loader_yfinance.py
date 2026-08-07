"""Prueba determinista del formato CSV multinivel exportado por yfinance."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from data_loader import read_ohlcv_file, validate_ohlcv


def test_yfinance_multilevel_csv() -> None:
    content = """Price,Close,High,Low,Open,Volume
Ticker,SPY,SPY,SPY,SPY,SPY
Date,,,,,
2024-01-02,100.0,101.0,99.0,99.5,1000000
2024-01-03,101.0,102.0,100.0,100.5,1100000
"""
    with TemporaryDirectory() as tmp_dir:
        path = Path(tmp_dir) / "SPY.csv"
        path.write_text(content, encoding="utf-8")

        raw = read_ohlcv_file(path)
        clean, reports = validate_ohlcv(raw, path.name)

    assert list(raw.columns[:7]) == [
        "datetime", "symbol", "open", "high", "low", "close", "volume"
    ]
    assert raw["symbol"].tolist() == ["SPY", "SPY"]
    assert raw["datetime"].dt.strftime("%Y-%m-%d").tolist() == [
        "2024-01-02", "2024-01-03"
    ]
    assert len(clean) == 2
    assert reports[0].invalid_ohlc_rows == 0


if __name__ == "__main__":
    test_yfinance_multilevel_csv()
    print("OK: formato yfinance leído correctamente.")
