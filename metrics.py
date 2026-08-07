"""Métricas de rendimiento, riesgo y fricción para el backtest.

Incluye compatibilidad con el motor actual y añade:
- Sortino Ratio
- Maximum Drawdown
- Calmar Ratio
- Gain-to-Loss Ratio = ganancia media / pérdida media absoluta
- Profit Factor = ganancias brutas / pérdidas brutas
- Implementation Shortfall absoluto, porcentual y en puntos básicos
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd


def _safe_div(num: float, den: float) -> float:
    """División segura; devuelve NaN si el denominador no es válido."""
    if den is None or not np.isfinite(den) or den == 0:
        return np.nan
    return float(num / den)


def maximum_drawdown(equity: pd.Series) -> float:
    """Maximum Drawdown expresado como retorno negativo."""
    values = pd.to_numeric(equity, errors="coerce").dropna()
    if values.empty:
        return np.nan

    running_max = values.cummax()
    drawdown = values / running_max - 1.0
    return float(drawdown.min())


def _implementation_shortfall_metrics(
    trades: pd.DataFrame,
    initial_capital: float,
) -> tuple[float, float, float]:
    """Calcula IS absoluto, sobre capital inicial y en puntos básicos negociados.

    El cálculo en bps utiliza como base el nominal de entrada agregado:

        IS_bps = sum(IS_USD) / sum(entry_notional) * 10_000

    Esto permite comparar configuraciones con distinto número de operaciones.
    Valores positivos representan fricción; valores negativos, mejora de ejecución.
    """
    if trades.empty or "implementation_shortfall" not in trades.columns:
        return 0.0, 0.0, 0.0

    shortfall = pd.to_numeric(
        trades["implementation_shortfall"], errors="coerce"
    ).fillna(0.0)
    total_shortfall = float(shortfall.sum())

    if "entry_notional" in trades.columns:
        traded_notional = float(
            pd.to_numeric(trades["entry_notional"], errors="coerce")
            .abs()
            .fillna(0.0)
            .sum()
        )
    else:
        traded_notional = 0.0

    shortfall_pct = _safe_div(total_shortfall, float(initial_capital))
    shortfall_bps = _safe_div(total_shortfall * 10_000.0, traded_notional)

    return (
        total_shortfall,
        0.0 if np.isnan(shortfall_pct) else shortfall_pct,
        0.0 if np.isnan(shortfall_bps) else shortfall_bps,
    )


def calculate_metrics(
    trades: pd.DataFrame,
    equity: pd.DataFrame,
    initial_capital: float,
    periods_per_year: int = 252,
) -> dict[str, float | int]:
    """Calcula métricas homogéneas para una configuración, activo y segmento."""
    if initial_capital <= 0:
        raise ValueError("initial_capital debe ser positivo.")
    if periods_per_year <= 0:
        raise ValueError("periods_per_year debe ser positivo.")

    if equity.empty:
        return {
            "initial_capital": float(initial_capital),
            "final_equity": float(initial_capital),
            "total_return": 0.0,
            "annualized_return": np.nan,
            "sharpe_ratio": np.nan,
            "sortino_ratio": np.nan,
            "maximum_drawdown": np.nan,
            "calmar_ratio": np.nan,
            "gain_to_loss_ratio": np.nan,
            "profit_factor": np.nan,
            "implementation_shortfall": 0.0,
            "implementation_shortfall_pct": 0.0,
            "implementation_shortfall_bps": 0.0,
            "commissions_total": 0.0,
            "slippage_total": 0.0,
            "net_profit": 0.0,
            "trades": 0,
            "win_rate": np.nan,
            "expectancy": np.nan,
            "average_gain": np.nan,
            "average_loss": np.nan,
            "average_bars_held": np.nan,
        }

    ordered_equity = equity.copy()
    if "datetime" in ordered_equity.columns:
        ordered_equity = ordered_equity.sort_values("datetime")
        ordered_equity = ordered_equity.drop_duplicates("datetime", keep="last")

    eq = pd.to_numeric(ordered_equity["equity"], errors="coerce").dropna()
    if eq.empty:
        eq = pd.Series([float(initial_capital)], dtype=float)

    final_equity = float(eq.iloc[-1])
    total_return = final_equity / initial_capital - 1.0

    daily_returns = (
        eq.pct_change()
        .replace([np.inf, -np.inf], np.nan)
        .dropna()
    )

    years = max(len(eq) / periods_per_year, 1.0 / periods_per_year)
    annualized_return = (
        (final_equity / initial_capital) ** (1.0 / years) - 1.0
        if final_equity > 0
        else -1.0
    )

    mean_daily = float(daily_returns.mean()) if not daily_returns.empty else np.nan
    volatility = float(daily_returns.std(ddof=0)) if not daily_returns.empty else np.nan
    # Sortino estándar con MAR diario = 0: downside deviation respecto a cero,
    # incluyendo los retornos no negativos como desviación downside igual a 0.
    downside_deviation = (
        float(np.sqrt(np.mean(np.minimum(daily_returns.to_numpy(dtype=float), 0.0) ** 2)))
        if not daily_returns.empty
        else np.nan
    )

    sharpe = _safe_div(
        mean_daily * periods_per_year,
        volatility * math.sqrt(periods_per_year),
    )
    sortino = _safe_div(
        mean_daily * periods_per_year,
        downside_deviation * math.sqrt(periods_per_year),
    )

    max_dd = maximum_drawdown(eq)
    calmar = _safe_div(annualized_return, abs(max_dd))

    if trades.empty:
        net = pd.Series(dtype=float)
        wins = pd.Series(dtype=float)
        losses = pd.Series(dtype=float)
        gross_profit = 0.0
        gross_loss = 0.0
        commissions = 0.0
        slippage = 0.0
    else:
        net = pd.to_numeric(trades["net_pnl"], errors="coerce").dropna()
        wins = net[net > 0]
        losses = net[net < 0]
        gross_profit = float(wins.sum())
        gross_loss = float(abs(losses.sum()))

        entry_commission = (
            pd.to_numeric(trades["entry_commission"], errors="coerce")
            .fillna(0.0)
            .sum()
            if "entry_commission" in trades.columns
            else 0.0
        )
        exit_commission = (
            pd.to_numeric(trades["exit_commission"], errors="coerce")
            .fillna(0.0)
            .sum()
            if "exit_commission" in trades.columns
            else 0.0
        )
        commissions = float(entry_commission + exit_commission)

        entry_slippage = (
            pd.to_numeric(trades["entry_slippage_cost"], errors="coerce")
            .fillna(0.0)
            .sum()
            if "entry_slippage_cost" in trades.columns
            else 0.0
        )
        exit_slippage = (
            pd.to_numeric(trades["exit_slippage_cost"], errors="coerce")
            .fillna(0.0)
            .sum()
            if "exit_slippage_cost" in trades.columns
            else 0.0
        )
        slippage = float(entry_slippage + exit_slippage)

    average_gain = float(wins.mean()) if len(wins) else np.nan
    average_loss = float(losses.mean()) if len(losses) else np.nan

    # Diferenciación correcta:
    # Gain-to-Loss = ganancia media / pérdida media absoluta.
    gain_to_loss = _safe_div(average_gain, abs(average_loss))
    # Profit Factor = ganancias brutas / pérdidas brutas.
    profit_factor = _safe_div(gross_profit, gross_loss)

    implementation_shortfall, shortfall_pct, shortfall_bps = (
        _implementation_shortfall_metrics(trades, initial_capital)
    )

    average_bars_held = (
        float(pd.to_numeric(trades["bars_held"], errors="coerce").mean())
        if not trades.empty and "bars_held" in trades.columns
        else np.nan
    )

    return {
        "initial_capital": float(initial_capital),
        "final_equity": final_equity,
        "total_return": total_return,
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe,
        "sortino_ratio": sortino,
        "maximum_drawdown": max_dd,
        "calmar_ratio": calmar,
        "gain_to_loss_ratio": gain_to_loss,
        "profit_factor": profit_factor,
        "implementation_shortfall": implementation_shortfall,
        "implementation_shortfall_pct": shortfall_pct,
        "implementation_shortfall_bps": shortfall_bps,
        "commissions_total": commissions,
        "slippage_total": slippage,
        "net_profit": float(net.sum()) if not net.empty else 0.0,
        "trades": int(len(net)),
        "win_rate": float((net > 0).mean()) if len(net) else np.nan,
        "expectancy": float(net.mean()) if len(net) else np.nan,
        "average_gain": average_gain,
        "average_loss": average_loss,
        "average_bars_held": average_bars_held,
    }
