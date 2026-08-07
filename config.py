"""Configuración central para el experimento Grid de cruces SMA y filtros Z-score."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final


PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parent
DEFAULT_DATA_DIR: Final[Path] = PROJECT_ROOT / "12_activos"
DEFAULT_OUTPUT_DIR: Final[Path] = PROJECT_ROOT / "results"


@dataclass(frozen=True)
class DataConfig:
    """Parámetros de lectura y validación de los archivos OHLCV."""

    data_dir: Path = DEFAULT_DATA_DIR
    file_patterns: tuple[str, ...] = ("*.csv", "*.txt", "*.tsv")
    datetime_column: str = "datetime"
    symbol_column: str = "symbol"
    date_format: str = "%d/%m/%Y %H:%M"
    expected_columns: tuple[str, ...] = (
        "datetime",
        "symbol",
        "open",
        "high",
        "low",
        "close",
        "volume",
    )
    minimum_rows_per_symbol: int = 250
    allow_zero_volume: bool = True
    ohlc_tolerance: float = 1e-10


@dataclass(frozen=True)
class GridConfig:
    """Matriz experimental: M0 sin Z + 4 modelos Z x 4 pares SMA."""

    sma_pairs: tuple[tuple[int, int], ...] = (
        (10, 30),
        (20, 50),
        (30, 100),
        (50, 200),
    )
    baseline_model: str = "ma_crossover"
    z_models: tuple[str, ...] = (
        "price_vs_slow",
        "signed_distance",
        "absolute_distance",
        "distance_expansion",
    )
    z_lookback: int = 100
    z_ddof: int = 0
    z_epsilon: float = 1e-12

    # Ventana dinámica = ceil(media rápida / 2), limitada entre 5 y 20 velas.
    confirmation_window_fraction: float = 0.50
    confirmation_window_min: int = 5
    confirmation_window_max: int = 20

    initial_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            "price_vs_slow": 0.5,
            "signed_distance": 0.5,
            "absolute_distance": 0.5,
            "distance_expansion": 1.0,
        }
    )

    def confirmation_window_for(self, fast_length: int) -> int:
        """Calcula la ventana dinámica de confirmación para una SMA rápida."""
        if fast_length < 1:
            raise ValueError("fast_length debe ser al menos 1.")
        raw_window = math.ceil(fast_length * self.confirmation_window_fraction)
        return min(
            self.confirmation_window_max,
            max(self.confirmation_window_min, raw_window),
        )

    @property
    def models(self) -> tuple[str, ...]:
        """Todos los modelos del experimento, incluyendo el control M0."""
        return (self.baseline_model, *self.z_models)

    @property
    def combinations(self) -> tuple[tuple[str, int, int], ...]:
        return tuple(
            (model, fast, slow)
            for model in self.models
            for fast, slow in self.sma_pairs
        )


@dataclass(frozen=True)
class SplitConfig:
    train_fraction: float = 0.50
    validation_fraction: float = 0.25
    test_fraction: float = 0.25

    def __post_init__(self) -> None:
        total = self.train_fraction + self.validation_fraction + self.test_fraction
        if abs(total - 1.0) > 1e-12:
            raise ValueError("Las fracciones train/validation/test deben sumar 1.0.")


DATA_CONFIG = DataConfig()
GRID_CONFIG = GridConfig()
SPLIT_CONFIG = SplitConfig()
