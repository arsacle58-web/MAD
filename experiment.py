"""Orquestador Grid: M0 + 4 modelos Z x 4 pares SMA x activos x 3 segmentos."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtest import ExecutionSpec, run_backtest
from config import DATA_CONFIG, DEFAULT_OUTPUT_DIR, GRID_CONFIG, SPLIT_CONFIG
from data_loader import load_all_assets
from indicators import add_sma_features
from metrics import calculate_metrics
from signals import BASELINE_MODEL, SignalSpec, add_baseline_signals, add_model_signals
from zscore import ZScoreSpec, add_model_zscore


def split_symbol_frame(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    frame = frame.sort_values("datetime").reset_index(drop=True)
    n = len(frame)
    train_end = int(n * SPLIT_CONFIG.train_fraction)
    validation_end = train_end + int(n * SPLIT_CONFIG.validation_fraction)
    return {
        "train": frame.iloc[:train_end].copy(),
        "validation": frame.iloc[train_end:validation_end].copy(),
        "test": frame.iloc[validation_end:].copy(),
    }


def build_segment_signals(
    model_source: pd.DataFrame,
    model: str,
    sig_spec: SignalSpec | None,
) -> dict[str, pd.DataFrame]:
    """Genera señales reiniciando su estado en cada tramo temporal.

    ``model_source`` ya debe contener los indicadores y, para modelos Z, el
    Z-score calculado con todo el historial causal disponible.
    """
    out: dict[str, pd.DataFrame] = {}
    for segment, source_segment in split_symbol_frame(model_source).items():
        if model == BASELINE_MODEL:
            signaled = add_baseline_signals(source_segment)
        else:
            if sig_spec is None:
                raise ValueError("sig_spec es obligatorio para modelos Z.")
            signaled = add_model_signals(source_segment, model, sig_spec)
        signaled["segment"] = segment
        out[segment] = signaled
    return out


def _diagnose_segment(
    frame: pd.DataFrame,
    *,
    symbol: str,
    segment: str,
    model: str,
    fast: int,
    slow: int,
    trades_count: int,
    confirmation_window: int,
) -> dict[str, object]:
    sma_ready = frame["sma_fast"].notna() & frame["sma_slow"].notna()
    ma_crosses = int(frame["bullish_cross"].sum() + frame["bearish_cross"].sum())
    signals = int(frame["long_signal"].sum() + frame["short_signal"].sum())

    if model == BASELINE_MODEL:
        z_valid_rows = 0
        opportunities = ma_crosses
        z_triggers = 0
        raw_candidates = ma_crosses
        if int(sma_ready.sum()) == 0:
            reason = "insufficient_sma_warmup"
        elif ma_crosses == 0:
            reason = "no_moving_average_crosses"
        elif signals == 0:
            reason = "baseline_crosses_not_signaled"
        elif trades_count == 0:
            reason = "signals_not_executed_or_segment_boundary"
        else:
            reason = "ok"
    else:
        z_col = f"z_{model}"
        z_valid_col = f"{z_col}_valid"
        z_valid = frame[z_valid_col].fillna(False).astype(bool)
        z_valid_rows = int(z_valid.sum())
        opportunities = int((frame["opportunity_side"] != 0).sum())
        z_triggers = int(frame["z_trigger_long"].sum() + frame["z_trigger_short"].sum())
        raw_candidates = int(frame["raw_long_candidate"].sum() + frame["raw_short_candidate"].sum())

        if int(sma_ready.sum()) == 0:
            reason = "insufficient_sma_warmup"
        elif z_valid_rows == 0:
            reason = "insufficient_zscore_warmup"
        elif ma_crosses == 0:
            reason = "no_moving_average_crosses"
        elif z_triggers == 0:
            reason = "no_z_threshold_crosses"
        elif raw_candidates == 0:
            reason = "z_crosses_outside_confirmation_window_or_wrong_direction"
        elif signals == 0:
            reason = "candidates_blocked_by_single_signal_state"
        elif trades_count == 0:
            reason = "signals_not_executed_or_segment_boundary"
        else:
            reason = "ok"

    return {
        "symbol": symbol,
        "segment": segment,
        "model": model,
        "fast_length": fast,
        "slow_length": slow,
        "configuration_id": f"{model}__sma_{fast}_{slow}",
        "confirmation_window": int(confirmation_window),
        "rows": int(len(frame)),
        "sma_ready_rows": int(sma_ready.sum()),
        "z_valid_rows": z_valid_rows,
        "bullish_crosses": int(frame["bullish_cross"].sum()),
        "bearish_crosses": int(frame["bearish_cross"].sum()),
        "active_opportunity_rows": opportunities,
        "z_threshold_crosses": z_triggers,
        "raw_candidates": raw_candidates,
        "signals": signals,
        "trades": int(trades_count),
        "zero_result_reason": reason,
    }


def run_grid(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    execution_spec: ExecutionSpec | None = None,
) -> dict[str, pd.DataFrame]:
    output_dir.mkdir(parents=True, exist_ok=True)
    execution_spec = execution_spec or ExecutionSpec()

    print("[INFO] M0 usa cruce puro, sin Z-score ni ventana de confirmación.")
    print("[INFO] Ventanas dinámicas de confirmación para modelos Z:")
    for fast, slow in GRID_CONFIG.sma_pairs:
        print(f"  SMA {fast}/{slow}: {GRID_CONFIG.confirmation_window_for(fast)} velas")

    import data_loader as _data_loader

    print(f"[INFO] data_loader cargado desde: {_data_loader.__file__}")
    print(f"[INFO] carpeta de datos: {DATA_CONFIG.data_dir.resolve()}")

    data, quality = load_all_assets(DATA_CONFIG)
    quality.to_csv(output_dir / "data_quality_report.csv", index=False)

    if not quality.empty:
        print("[INFO] Resumen de calidad:")
        print(quality[["file", "symbol", "rows_read", "rows_valid", "status", "notes"]].to_string(index=False))

    if data.empty:
        details = "\n".join(
            f"- {row.file}: {row.status} | {row.notes}"
            for row in quality.itertuples(index=False)
        ) if not quality.empty else "- No se generó reporte de calidad."
        raise RuntimeError(
            "No hay datos válidos para ejecutar el Grid.\n"
            f"Módulo usado: {_data_loader.__file__}\n"
            f"Carpeta usada: {DATA_CONFIG.data_dir.resolve()}\n"
            f"Detalle:\n{details}"
        )

    all_signals: list[pd.DataFrame] = []
    all_trades: list[pd.DataFrame] = []
    all_equity: list[pd.DataFrame] = []
    metric_rows: list[dict[str, object]] = []
    diagnostic_rows: list[dict[str, object]] = []

    z_spec = ZScoreSpec(
        lookback=GRID_CONFIG.z_lookback,
        ddof=GRID_CONFIG.z_ddof,
        epsilon=GRID_CONFIG.z_epsilon,
    )

    for symbol, symbol_data in data.groupby("symbol", sort=False):
        for fast, slow in GRID_CONFIG.sma_pairs:
            confirmation_window = GRID_CONFIG.confirmation_window_for(fast)
            features = add_sma_features(symbol_data, fast, slow)
            for model in GRID_CONFIG.models:
                configuration_id = f"{model}__sma_{fast}_{slow}"

                # Los indicadores (y el Z-score, cuando aplica) se calculan sobre el
                # historial completo para conservar un warm-up causal. El estado de
                # señales, en cambio, se reinicia dentro de cada segmento para evitar
                # heredar cruces/oportunidades desde train a validation o test.
                if model == GRID_CONFIG.baseline_model:
                    model_source = features
                    sig_spec = None
                    model_confirmation_window = 0
                else:
                    model_source = add_model_zscore(features, model, z_spec)
                    sig_spec = SignalSpec(
                        confirmation_window=confirmation_window,
                        threshold=GRID_CONFIG.initial_thresholds[model],
                    )
                    model_confirmation_window = confirmation_window

                for segment, segment_frame in build_segment_signals(
                    model_source, model, sig_spec
                ).items():
                    segment_frame["configuration_id"] = configuration_id
                    signal_rows = segment_frame.loc[segment_frame["signal_side"] != 0].copy()
                    if not signal_rows.empty:
                        all_signals.append(signal_rows)

                    trades, equity = run_backtest(segment_frame, execution_spec)
                    if not trades.empty:
                        trades["segment"] = segment
                        trades["configuration_id"] = configuration_id
                        all_trades.append(trades)
                    if not equity.empty:
                        equity["segment"] = segment
                        equity["configuration_id"] = configuration_id
                        all_equity.append(equity)

                    diagnostic_rows.append(_diagnose_segment(
                        segment_frame,
                        symbol=str(symbol),
                        segment=segment,
                        model=model,
                        fast=fast,
                        slow=slow,
                        trades_count=len(trades),
                        confirmation_window=model_confirmation_window,
                    ))
                    metrics = calculate_metrics(trades, equity, execution_spec.initial_capital)
                    metric_rows.append({
                        "symbol": symbol,
                        "segment": segment,
                        "model": model,
                        "fast_length": fast,
                        "slow_length": slow,
                        "configuration_id": configuration_id,
                        "confirmation_window": model_confirmation_window,
                        **metrics,
                    })

    signals = pd.concat(all_signals, ignore_index=True) if all_signals else pd.DataFrame()
    trades = pd.concat(all_trades, ignore_index=True) if all_trades else pd.DataFrame()
    equity = pd.concat(all_equity, ignore_index=True) if all_equity else pd.DataFrame()
    metrics = pd.DataFrame(metric_rows)
    diagnostics = pd.DataFrame(diagnostic_rows)

    signals.to_csv(output_dir / "signals_report.csv", index=False)
    trades.to_csv(output_dir / "trades_report.csv", index=False)
    equity.to_csv(output_dir / "equity_curves.csv", index=False)
    metrics.to_csv(output_dir / "metrics_by_asset.csv", index=False)
    diagnostics.to_csv(output_dir / "signal_diagnostics.csv", index=False)

    if not metrics.empty:
        grid_summary = metrics.groupby(["configuration_id", "segment"], as_index=False).agg(
            median_total_return=("total_return", "median"),
            median_return_traded_assets=("total_return", lambda s: s[s != 0].median() if (s != 0).any() else 0.0),
            median_sortino=("sortino_ratio", "median"),
            median_max_drawdown=("maximum_drawdown", "median"),
            median_calmar=("calmar_ratio", "median"),
            median_gain_to_loss=("gain_to_loss_ratio", "median"),
            median_profit_factor=("profit_factor", "median"),
            total_implementation_shortfall=("implementation_shortfall", "sum"),
            median_implementation_shortfall_bps=("implementation_shortfall_bps", "median"),
            profitable_assets=("total_return", lambda s: int((s > 0).sum())),
            assets_with_trades=("trades", lambda s: int((s > 0).sum())),
            assets=("symbol", "nunique"),
            total_trades=("trades", "sum"),
        )
        grid_summary["coverage_ratio"] = grid_summary["assets_with_trades"] / grid_summary["assets"]
    else:
        grid_summary = pd.DataFrame()
    grid_summary.to_csv(output_dir / "grid_summary.csv", index=False)

    return {
        "quality": quality,
        "signals": signals,
        "trades": trades,
        "equity": equity,
        "metrics": metrics,
        "diagnostics": diagnostics,
        "grid_summary": grid_summary,
    }


if __name__ == "__main__":
    run_grid()
