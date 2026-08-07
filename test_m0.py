"""Pruebas deterministas mínimas para el control M0."""

import pandas as pd

from indicators import add_sma_features
from signals import BASELINE_MODEL, add_baseline_signals


def test_m0_signals_equal_crosses() -> None:
    close = [10, 9, 8, 9, 10, 11, 10, 9, 8, 9, 10]
    frame = pd.DataFrame({
        "datetime": pd.date_range("2025-01-01", periods=len(close), freq="D"),
        "symbol": "TEST",
        "open": close,
        "high": [x + 0.5 for x in close],
        "low": [x - 0.5 for x in close],
        "close": close,
        "volume": 1_000,
    })
    features = add_sma_features(frame, fast_length=2, slow_length=3)
    signaled = add_baseline_signals(features)

    assert signaled["model"].eq(BASELINE_MODEL).all()
    assert signaled["long_signal"].equals(signaled["bullish_cross"])
    assert signaled["short_signal"].equals(signaled["bearish_cross"])
    assert signaled["confirmation_window"].eq(0).all()
    assert signaled["z_threshold"].isna().all()


if __name__ == "__main__":
    test_m0_signals_equal_crosses()
    print("Validación M0: OK")
