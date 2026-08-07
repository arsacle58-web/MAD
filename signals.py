"""Generación de señales para M0 y los cuatro modelos Z-score."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


BASELINE_MODEL = "ma_crossover"

SUPPORTED_MODELS = (
    "price_vs_slow",
    "signed_distance",
    "absolute_distance",
    "distance_expansion",
)


@dataclass(frozen=True)
class SignalSpec:
    confirmation_window: int = 5
    threshold: float = 0.5

    def __post_init__(self) -> None:
        if self.confirmation_window < 1:
            raise ValueError("confirmation_window debe ser al menos 1.")
        if self.threshold <= 0:
            raise ValueError("threshold debe ser positivo.")


def _recent_cross_flags(group: pd.DataFrame, window: int) -> tuple[pd.Series, pd.Series]:
    recent_bull = group["bullish_cross"].astype("int8").rolling(window, min_periods=1).max().astype(bool)
    recent_bear = group["bearish_cross"].astype("int8").rolling(window, min_periods=1).max().astype(bool)
    return recent_bull, recent_bear


def _crosses_above(series: pd.Series, level: float) -> pd.Series:
    return (series > level) & (series.shift(1) <= level)


def _crosses_below(series: pd.Series, level: float) -> pd.Series:
    return (series < level) & (series.shift(1) >= level)


def add_model_signals(frame: pd.DataFrame, model: str, spec: SignalSpec) -> pd.DataFrame:
    """Crea una señal única por episodio de cruce y columnas de auditoría."""
    if model not in SUPPORTED_MODELS:
        raise ValueError(f"Modelo no soportado: {model}.")

    z_col = f"z_{model}"
    required = {
        "symbol", "datetime", "distance_pct", "distance_abs",
        "distance_expansion", "bullish_cross", "bearish_cross", z_col,
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas para señales: {sorted(missing)}")

    out = frame.sort_values(["symbol", "datetime"]).copy()
    out["model"] = model
    out["z_threshold"] = float(spec.threshold)
    out["confirmation_window"] = int(spec.confirmation_window)
    out["recent_bullish_cross"] = False
    out["recent_bearish_cross"] = False
    out["z_trigger_long"] = False
    out["z_trigger_short"] = False
    out["raw_long_candidate"] = False
    out["raw_short_candidate"] = False
    out["opportunity_side"] = 0
    out["long_signal"] = False
    out["short_signal"] = False
    out["signal_reason"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out["bars_since_cross"] = pd.Series(pd.NA, index=out.index, dtype="Int64")

    for _, group in out.groupby("symbol", sort=False):
        idx = group.index
        recent_bull, recent_bear = _recent_cross_flags(group, spec.confirmation_window)
        z = group[z_col]

        if model in ("price_vs_slow", "signed_distance"):
            trigger_long = _crosses_above(z, spec.threshold)
            trigger_short = _crosses_below(z, -spec.threshold)
            raw_long = recent_bull & (group["distance_pct"] > 0) & trigger_long
            raw_short = recent_bear & (group["distance_pct"] < 0) & trigger_short
        else:
            expansion = group["distance_expansion"] > 0
            trigger_long = _crosses_above(z, spec.threshold)
            trigger_short = trigger_long.copy()  # mismo umbral positivo; la dirección viene de distance_pct
            raw_long = recent_bull & (group["distance_pct"] > 0) & expansion & trigger_long
            raw_short = recent_bear & (group["distance_pct"] < 0) & expansion & trigger_short

        long_signal = pd.Series(False, index=idx)
        short_signal = pd.Series(False, index=idx)
        opportunity_side = pd.Series(0, index=idx, dtype="int8")
        active_side = 0
        signaled = False
        last_cross_pos: int | None = None

        for pos, row_index in enumerate(idx):
            if bool(group.at[row_index, "bullish_cross"]):
                active_side, signaled, last_cross_pos = 1, False, pos
            elif bool(group.at[row_index, "bearish_cross"]):
                active_side, signaled, last_cross_pos = -1, False, pos

            if last_cross_pos is not None:
                age = pos - last_cross_pos
                out.at[row_index, "bars_since_cross"] = age
                if age >= spec.confirmation_window:
                    active_side = 0

            opportunity_side.at[row_index] = active_side
            if not signaled and active_side == 1 and bool(raw_long.loc[row_index]):
                long_signal.at[row_index] = True
                signaled = True
            elif not signaled and active_side == -1 and bool(raw_short.loc[row_index]):
                short_signal.at[row_index] = True
                signaled = True

        out.loc[idx, "recent_bullish_cross"] = recent_bull.to_numpy()
        out.loc[idx, "recent_bearish_cross"] = recent_bear.to_numpy()
        out.loc[idx, "z_trigger_long"] = trigger_long.to_numpy()
        out.loc[idx, "z_trigger_short"] = trigger_short.to_numpy()
        out.loc[idx, "raw_long_candidate"] = raw_long.to_numpy()
        out.loc[idx, "raw_short_candidate"] = raw_short.to_numpy()
        out.loc[idx, "opportunity_side"] = opportunity_side.to_numpy()
        out.loc[idx, "long_signal"] = long_signal.to_numpy()
        out.loc[idx, "short_signal"] = short_signal.to_numpy()

    out.loc[out["long_signal"], "signal_reason"] = f"{model}:z_cross_long"
    out.loc[out["short_signal"], "signal_reason"] = f"{model}:z_cross_short"
    out["signal_side"] = np.select(
        [out["long_signal"], out["short_signal"]], [1, -1], default=0
    ).astype("int8")
    return out


def add_baseline_signals(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Genera M0 como control puro del cruce de medias.

    No usa Z-score, umbral ni ventana de confirmación. La señal aparece
    exactamente en la vela del cruce confirmado; el backtest la ejecuta
    en la apertura siguiente, igual que los demás modelos.
    """
    required = {
        "symbol", "datetime", "distance_pct", "bullish_cross",
        "bearish_cross", "fast_length", "slow_length",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas para M0: {sorted(missing)}")

    out = frame.sort_values(["symbol", "datetime"]).copy()
    out["model"] = BASELINE_MODEL
    out["z_threshold"] = np.nan
    out["confirmation_window"] = 0
    out["recent_bullish_cross"] = out["bullish_cross"].astype(bool)
    out["recent_bearish_cross"] = out["bearish_cross"].astype(bool)
    out["z_trigger_long"] = False
    out["z_trigger_short"] = False
    out["raw_long_candidate"] = out["bullish_cross"].astype(bool)
    out["raw_short_candidate"] = out["bearish_cross"].astype(bool)
    out["opportunity_side"] = 0
    out["long_signal"] = out["bullish_cross"].astype(bool)
    out["short_signal"] = out["bearish_cross"].astype(bool)
    out["signal_reason"] = pd.Series(pd.NA, index=out.index, dtype="string")
    out.loc[out["long_signal"], "signal_reason"] = "ma_crossover:bullish_cross"
    out.loc[out["short_signal"], "signal_reason"] = "ma_crossover:bearish_cross"
    out["bars_since_cross"] = pd.Series(pd.NA, index=out.index, dtype="Int64")
    out.loc[out["long_signal"] | out["short_signal"], "bars_since_cross"] = 0
    out["signal_side"] = np.select(
        [out["long_signal"], out["short_signal"]], [1, -1], default=0
    ).astype("int8")
    return out
