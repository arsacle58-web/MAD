"""Genera reportes CSV consolidados a partir de los resultados del Grid."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from config import DEFAULT_OUTPUT_DIR


def build_csv_reports(results_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    metrics_path = results_dir / "metrics_by_asset.csv"
    trades_path = results_dir / "trades_report.csv"
    if not metrics_path.exists():
        raise FileNotFoundError("Ejecute experiment.py antes de generar reportes.")

    metrics = pd.read_csv(metrics_path)
    trades = pd.read_csv(trades_path) if trades_path.exists() else pd.DataFrame()
    outputs: dict[str, Path] = {}

    by_model = metrics.groupby(["model", "segment"], as_index=False).agg(
        median_return=("total_return", "median"),
        median_sortino=("sortino_ratio", "median"),
        median_drawdown=("maximum_drawdown", "median"),
        median_calmar=("calmar_ratio", "median"),
        median_gain_to_loss=("gain_to_loss_ratio", "median"),
        implementation_shortfall=("implementation_shortfall", "sum"),
        profitable_assets=("total_return", lambda s: int((s > 0).sum())),
        assets=("symbol", "nunique"),
        trades=("trades", "sum"),
    )
    path = results_dir / "metrics_by_model.csv"
    by_model.to_csv(path, index=False)
    outputs["metrics_by_model"] = path

    by_config = metrics.groupby(["configuration_id", "segment"], as_index=False).agg(
        median_return=("total_return", "median"),
        median_sortino=("sortino_ratio", "median"),
        median_drawdown=("maximum_drawdown", "median"),
        median_calmar=("calmar_ratio", "median"),
        median_gain_to_loss=("gain_to_loss_ratio", "median"),
        implementation_shortfall=("implementation_shortfall", "sum"),
        profitable_assets=("total_return", lambda s: int((s > 0).sum())),
        assets=("symbol", "nunique"),
        trades=("trades", "sum"),
    )
    path = results_dir / "metrics_by_configuration.csv"
    by_config.to_csv(path, index=False)
    outputs["metrics_by_configuration"] = path

    comparison = metrics.pivot_table(
        index=["symbol", "configuration_id"], columns="segment",
        values=["total_return", "sortino_ratio", "maximum_drawdown", "calmar_ratio"],
        aggfunc="first",
    )
    comparison.columns = [f"{metric}_{segment}" for metric, segment in comparison.columns]
    comparison = comparison.reset_index()
    path = results_dir / "train_validation_test_comparison.csv"
    comparison.to_csv(path, index=False)
    outputs["train_validation_test_comparison"] = path

    if not trades.empty:
        friction = trades.groupby(["symbol", "model", "fast_length", "slow_length", "segment"], as_index=False).agg(
            implementation_shortfall=("implementation_shortfall", "sum"),
            entry_commissions=("entry_commission", "sum"),
            exit_commissions=("exit_commission", "sum"),
            entry_slippage=("entry_slippage_cost", "sum"),
            exit_slippage=("exit_slippage_cost", "sum"),
            trades=("net_pnl", "size"),
        )
    else:
        friction = pd.DataFrame()
    path = results_dir / "implementation_shortfall_report.csv"
    friction.to_csv(path, index=False)
    outputs["implementation_shortfall_report"] = path
    return outputs


if __name__ == "__main__":
    build_csv_reports()
