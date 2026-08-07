"""Carga eficiente y validación auditable de archivos OHLCV diarios."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

from config import DATA_CONFIG, DataConfig


@dataclass
class DataQualityRecord:
    file: str
    symbol: str
    rows_read: int
    rows_valid: int
    first_datetime: str | None
    last_datetime: str | None
    missing_values: int
    duplicate_rows: int
    invalid_ohlc_rows: int
    nonpositive_price_rows: int
    negative_volume_rows: int
    zero_volume_rows: int
    irregular_gap_count: int
    status: str
    notes: str = ""


class DataValidationError(ValueError):
    """Error estructural que impide usar un archivo con seguridad."""


def _detect_separator(path: Path) -> str:
    """Detecta coma, tabulador o punto y coma usando una muestra pequeña."""
    sample = path.read_text(encoding="utf-8-sig", errors="replace")[:8192]
    counts = {",": sample.count(","), "\t": sample.count("\t"), ";": sample.count(";")}
    separator = max(counts, key=counts.get)
    if counts[separator] == 0:
        raise DataValidationError(f"No se pudo detectar separador en {path.name}.")
    return separator


def discover_files(config: DataConfig = DATA_CONFIG) -> list[Path]:
    data_dir = Path(config.data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(
            f"No existe la carpeta de datos: {data_dir}. "
            "Cree o copie allí la carpeta '12_activos'."
        )

    files: list[Path] = []
    for pattern in config.file_patterns:
        files.extend(data_dir.glob(pattern))

    files = sorted({p.resolve() for p in files if p.is_file()})
    if not files:
        raise FileNotFoundError(f"No se encontraron archivos compatibles en {data_dir}.")
    return files


def _normalize_columns(columns: Iterable[str]) -> list[str]:
    return [str(col).strip().lower() for col in columns]


def _is_yfinance_multilevel_export(path: Path, sep: str) -> bool:
    """Detecta el CSV de yfinance exportado desde un DataFrame con MultiIndex.

    Ese formato comienza con tres filas de metadatos, por ejemplo::

        Price,Close,High,Low,Open,Volume
        Ticker,SPY,SPY,SPY,SPY,SPY
        Date,,,,,

    Los precios ya vienen autoajustados cuando fueron descargados con
    ``auto_adjust=True``; esta función solo identifica la estructura.
    """
    with path.open("r", encoding="utf-8-sig", errors="replace") as handle:
        first_lines = [handle.readline().strip() for _ in range(3)]

    if len(first_lines) < 3:
        return False

    first_cells = [cell.strip().lower() for cell in first_lines[0].split(sep)]
    second_cells = [cell.strip().lower() for cell in first_lines[1].split(sep)]
    third_cells = [cell.strip().lower() for cell in first_lines[2].split(sep)]

    return (
        bool(first_cells)
        and first_cells[0] == "price"
        and bool(second_cells)
        and second_cells[0] == "ticker"
        and bool(third_cells)
        and third_cells[0] == "date"
    )


def _read_raw_ohlcv(path: Path, sep: str, config: DataConfig) -> pd.DataFrame:
    """Lee tanto el formato histórico del proyecto como el CSV de yfinance."""
    if _is_yfinance_multilevel_export(path, sep):
        # Conserva la primera fila como encabezado y omite las filas Ticker/Date.
        frame = pd.read_csv(
            path,
            sep=sep,
            encoding="utf-8-sig",
            low_memory=False,
            skiprows=[1, 2],
        )
        frame.columns = _normalize_columns(frame.columns)
        frame = frame.rename(columns={"price": config.datetime_column})

        # En estos archivos cada CSV contiene un único ticker. Se deriva del nombre
        # para no depender de la fila de metadatos descartada.
        frame[config.symbol_column] = path.stem.upper()
        return frame

    frame = pd.read_csv(
        path,
        sep=sep,
        encoding="utf-8-sig",
        low_memory=False,
        dtype={config.symbol_column: "string"},
    )
    frame.columns = _normalize_columns(frame.columns)
    return frame


def read_ohlcv_file(path: Path, config: DataConfig = DATA_CONFIG) -> pd.DataFrame:
    sep = _detect_separator(path)
    frame = _read_raw_ohlcv(path, sep, config)

    missing_columns = sorted(set(config.expected_columns) - set(frame.columns))
    if missing_columns:
        raise DataValidationError(
            f"{path.name}: faltan columnas obligatorias: {missing_columns}."
        )

    frame = frame.loc[:, list(config.expected_columns)].copy()

    # Los archivos pueden venir como DD/MM/YYYY HH:MM o YYYY-MM-DD HH:MM:SS.
    # Para este experimento diario se conserva únicamente la fecha.
    raw_datetime = (
        frame[config.datetime_column]
        .astype("string")
        .str.replace("\ufeff", "", regex=False)
        .str.strip()
        .str.strip('"')
    )

    iso_date = raw_datetime.str.extract(
        r"(?P<date>\d{4}-\d{1,2}-\d{1,2})", expand=True
    )["date"]
    dmy_date = raw_datetime.str.extract(
        r"(?P<date>\d{1,2}/\d{1,2}/\d{4})", expand=True
    )["date"]

    parsed_iso = pd.to_datetime(iso_date, format="%Y-%m-%d", errors="coerce")
    parsed_dmy = pd.to_datetime(dmy_date, format="%d/%m/%Y", errors="coerce")

    frame[config.datetime_column] = parsed_iso.fillna(parsed_dmy).dt.normalize()

    numeric_columns = ["open", "high", "low", "close", "volume"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")

    frame[config.symbol_column] = frame[config.symbol_column].astype("string").str.strip()
    frame["source_file"] = path.name
    return frame


def validate_ohlcv(
    frame: pd.DataFrame,
    source_name: str,
    config: DataConfig = DATA_CONFIG,
) -> tuple[pd.DataFrame, list[DataQualityRecord]]:
    """Valida sin ocultar errores; devuelve filas utilizables y reporte por símbolo."""
    df = frame.copy()
    reports: list[DataQualityRecord] = []

    symbols = df[config.symbol_column].dropna().unique().tolist()
    if not symbols:
        symbols = ["<MISSING_SYMBOL>"]

    valid_parts: list[pd.DataFrame] = []

    for symbol in symbols:
        part = df[df[config.symbol_column].eq(symbol)].copy()
        rows_read = len(part)

        missing_mask = part[list(config.expected_columns)].isna().any(axis=1)
        duplicate_mask = part.duplicated(
            subset=[config.datetime_column, config.symbol_column], keep="first"
        )

        prices = part[["open", "high", "low", "close"]]
        nonpositive_mask = prices.le(0).any(axis=1)
        # Los OHLC autoajustados pueden diferir por ~1e-14 debido a precisión
        # de punto flotante. La tolerancia evita descartar velas válidas sin
        # ocultar inconsistencias económicas reales.
        upper_reference = part[["open", "close", "low"]].max(axis=1)
        lower_reference = part[["open", "close", "high"]].min(axis=1)
        invalid_ohlc_mask = (
            (part["high"] + config.ohlc_tolerance < upper_reference)
            | (part["low"] - config.ohlc_tolerance > lower_reference)
        )
        negative_volume_mask = part["volume"] < 0
        zero_volume_mask = part["volume"] == 0

        hard_invalid = (
            missing_mask
            | duplicate_mask
            | nonpositive_mask
            | invalid_ohlc_mask
            | negative_volume_mask
        )

        clean = part.loc[~hard_invalid].copy()
        clean = clean.sort_values(config.datetime_column).reset_index(drop=True)

        # En datos diarios no marcamos fines de semana/feriados como faltantes.
        # Solo señalamos saltos excepcionalmente largos (>10 días calendario).
        gaps = clean[config.datetime_column].diff().dt.total_seconds().div(86400)
        irregular_gap_count = int((gaps > 10).sum())

        notes: list[str] = []
        if len(clean) < config.minimum_rows_per_symbol:
            notes.append(
                f"Historial corto: {len(clean)} filas; mínimo recomendado "
                f"{config.minimum_rows_per_symbol}."
            )
        if zero_volume_mask.any() and not config.allow_zero_volume:
            notes.append("Se detectó volumen cero y la configuración no lo permite.")
        if irregular_gap_count:
            notes.append(f"Saltos temporales >10 días: {irregular_gap_count}.")

        status = "OK" if not notes and not hard_invalid.any() else "REVIEW"

        reports.append(
            DataQualityRecord(
                file=source_name,
                symbol=str(symbol),
                rows_read=rows_read,
                rows_valid=len(clean),
                first_datetime=(
                    clean[config.datetime_column].min().isoformat()
                    if not clean.empty
                    else None
                ),
                last_datetime=(
                    clean[config.datetime_column].max().isoformat()
                    if not clean.empty
                    else None
                ),
                missing_values=int(part[list(config.expected_columns)].isna().sum().sum()),
                duplicate_rows=int(duplicate_mask.sum()),
                invalid_ohlc_rows=int(invalid_ohlc_mask.sum()),
                nonpositive_price_rows=int(nonpositive_mask.sum()),
                negative_volume_rows=int(negative_volume_mask.sum()),
                zero_volume_rows=int(zero_volume_mask.sum()),
                irregular_gap_count=irregular_gap_count,
                status=status,
                notes=" ".join(notes),
            )
        )

        if not clean.empty:
            valid_parts.append(clean)

    valid = (
        pd.concat(valid_parts, ignore_index=True)
        if valid_parts
        else pd.DataFrame(columns=df.columns)
    )
    return valid, reports


def load_all_assets(
    config: DataConfig = DATA_CONFIG,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Carga todos los archivos y devuelve datos limpios + reporte de calidad."""
    all_data: list[pd.DataFrame] = []
    all_reports: list[DataQualityRecord] = []

    for path in discover_files(config):
        try:
            raw = read_ohlcv_file(path, config)
            clean, reports = validate_ohlcv(raw, path.name, config)
            all_data.append(clean)
            all_reports.extend(reports)
        except Exception as exc:
            all_reports.append(
                DataQualityRecord(
                    file=path.name,
                    symbol="<FILE_ERROR>",
                    rows_read=0,
                    rows_valid=0,
                    first_datetime=None,
                    last_datetime=None,
                    missing_values=0,
                    duplicate_rows=0,
                    invalid_ohlc_rows=0,
                    nonpositive_price_rows=0,
                    negative_volume_rows=0,
                    zero_volume_rows=0,
                    irregular_gap_count=0,
                    status="ERROR",
                    notes=str(exc),
                )
            )

    data = pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()
    if not data.empty:
        data = data.sort_values([config.symbol_column, config.datetime_column]).reset_index(drop=True)
        data["volume"] = data["volume"].astype("float64")

    quality = pd.DataFrame([asdict(record) for record in all_reports])
    return data, quality
