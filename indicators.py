"""Indicadores comunes para los cuatro modelos Z-score."""

from __future__ import annotations

import numpy as np
import pandas as pd


REQUIRED_OHLCV = {"datetime", "symbol", "open", "high", "low", "close", "volume"}


def _validate_lengths(fast: int, slow: int) -> None:
    if fast < 2 or slow < 2:
        raise ValueError("Las longitudes SMA deben ser al menos 2.")
    if fast >= slow:
        raise ValueError("La SMA rápida debe ser menor que la SMA lenta.")


def add_sma_features(
    frame: pd.DataFrame,
    fast_length: int,
    slow_length: int,
) -> pd.DataFrame:
    """Agrega SMA, distancias y expansión por símbolo sin mezclar activos."""
    _validate_lengths(fast_length, slow_length)

    missing = REQUIRED_OHLCV - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas requeridas: {sorted(missing)}")

    out = frame.sort_values(["symbol", "datetime"]).copy()
    grouped_close = out.groupby("symbol", sort=False)["close"]

    out["sma_fast"] = grouped_close.transform(
        lambda s: s.rolling(fast_length, min_periods=fast_length).mean()
    )
    out["sma_slow"] = grouped_close.transform(
        lambda s: s.rolling(slow_length, min_periods=slow_length).mean()
    )

    denominator = out["sma_slow"].where(out["sma_slow"].abs() > 0)
    out["distance_pct"] = 100.0 * (out["sma_fast"] - out["sma_slow"]) / denominator
    out["distance_abs"] = out["distance_pct"].abs()
    out["distance_expansion"] = out.groupby("symbol", sort=False)["distance_abs"].diff()

    out["price_vs_slow_pct"] = 100.0 * (out["close"] - out["sma_slow"]) / denominator

    previous_distance = out.groupby("symbol", sort=False)["distance_pct"].shift(1)
    out["bullish_cross"] = (out["distance_pct"] > 0) & (previous_distance <= 0)
    out["bearish_cross"] = (out["distance_pct"] < 0) & (previous_distance >= 0)

    out["direction"] = np.select(
        [out["distance_pct"] > 0, out["distance_pct"] < 0],
        [1, -1],
        default=0,
    ).astype("int8")

    out["fast_length"] = int(fast_length)
    out["slow_length"] = int(slow_length)
    return out


def build_indicator_grid(
    frame: pd.DataFrame,
    sma_pairs: tuple[tuple[int, int], ...],
) -> dict[tuple[int, int], pd.DataFrame]:
    """Calcula cada par SMA de forma independiente para evitar contaminación."""
    return {
        (fast, slow): add_sma_features(frame, fast, slow)
        for fast, slow in sma_pairs
    }
