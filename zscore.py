"""Núcleo auditable de Z-score exclusivo para los cuatro modelos."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ZScoreSpec:
    lookback: int = 100
    ddof: int = 0
    epsilon: float = 1e-12

    def __post_init__(self) -> None:
        if self.lookback < 2:
            raise ValueError("lookback debe ser al menos 2.")
        if self.ddof < 0 or self.ddof >= self.lookback:
            raise ValueError("ddof debe estar entre 0 y lookback-1.")
        if self.epsilon <= 0:
            raise ValueError("epsilon debe ser positivo.")


MODEL_SOURCE_COLUMNS = {
    "price_vs_slow": "price_vs_slow_pct",
    "signed_distance": "distance_pct",
    "absolute_distance": "distance_abs",
    "distance_expansion": "distance_expansion",
}


def exclusive_zscore_series(
    series: pd.Series,
    spec: ZScoreSpec,
) -> pd.DataFrame:
    """
    Calcula Z_t contra [t-lookback, ..., t-1].

    La observación actual nunca participa en su media ni desviación.
    No rellena periodos insuficientes con cero: conserva NaN para evitar señales falsas.
    """
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    history = values.shift(1)

    mean_exclusive = history.rolling(
        window=spec.lookback,
        min_periods=spec.lookback,
    ).mean()
    std_exclusive = history.rolling(
        window=spec.lookback,
        min_periods=spec.lookback,
    ).std(ddof=spec.ddof)

    valid_std = std_exclusive > spec.epsilon
    z = pd.Series(np.nan, index=values.index, dtype="float64")
    valid = values.notna() & mean_exclusive.notna() & valid_std
    z.loc[valid] = (values.loc[valid] - mean_exclusive.loc[valid]) / std_exclusive.loc[valid]

    return pd.DataFrame(
        {
            "z_source": values,
            "z_mean_exclusive": mean_exclusive,
            "z_std_exclusive": std_exclusive,
            "z_value": z,
            "z_valid": valid,
            "z_zero_variance": mean_exclusive.notna() & ~valid_std,
        },
        index=series.index,
    )


def add_model_zscore(
    frame: pd.DataFrame,
    model: str,
    spec: ZScoreSpec,
) -> pd.DataFrame:
    """Añade columnas auditables del modelo Z indicado, separadas por símbolo."""
    if model not in MODEL_SOURCE_COLUMNS:
        raise ValueError(
            f"Modelo desconocido: {model}. Opciones: {sorted(MODEL_SOURCE_COLUMNS)}"
        )

    source_column = MODEL_SOURCE_COLUMNS[model]
    if source_column not in frame.columns:
        raise ValueError(f"Falta la columna fuente '{source_column}'.")
    if "symbol" not in frame.columns or "datetime" not in frame.columns:
        raise ValueError("Se requieren las columnas 'symbol' y 'datetime'.")

    out = frame.sort_values(["symbol", "datetime"]).copy()
    pieces: list[pd.DataFrame] = []

    for _, group in out.groupby("symbol", sort=False, group_keys=False):
        calc = exclusive_zscore_series(group[source_column], spec)
        calc.index = group.index
        pieces.append(calc)

    audit = pd.concat(pieces).sort_index()
    prefix = f"z_{model}"
    audit = audit.rename(
        columns={
            "z_source": f"{prefix}_source",
            "z_mean_exclusive": f"{prefix}_mean_exclusive",
            "z_std_exclusive": f"{prefix}_std_exclusive",
            "z_value": prefix,
            "z_valid": f"{prefix}_valid",
            "z_zero_variance": f"{prefix}_zero_variance",
        }
    )

    return out.join(audit)


def add_all_model_zscores(
    frame: pd.DataFrame,
    spec: ZScoreSpec,
) -> pd.DataFrame:
    out = frame.copy()
    for model in MODEL_SOURCE_COLUMNS:
        out = add_model_zscore(out, model, spec)
    return out


def validate_exclusive_window() -> None:
    """Prueba determinista: valida que el valor actual no contamine el benchmark."""
    base = pd.Series([1.0, 2.0, 3.0, 4.0, 100.0])
    spec = ZScoreSpec(lookback=4, ddof=0)
    result = exclusive_zscore_series(base, spec)

    expected_mean = 2.5
    expected_std = float(np.std([1.0, 2.0, 3.0, 4.0], ddof=0))
    expected_z = (100.0 - expected_mean) / expected_std

    assert np.isclose(result.loc[4, "z_mean_exclusive"], expected_mean)
    assert np.isclose(result.loc[4, "z_std_exclusive"], expected_std)
    assert np.isclose(result.loc[4, "z_value"], expected_z)


if __name__ == "__main__":
    validate_exclusive_window()
    print("Validación de ventana exclusiva: OK")
