"""Pruebas de regresión para las cinco correcciones de auditoría 2026-08-06."""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from audit_visualization import _build_trade_events
from backtest import ExecutionSpec, run_backtest
from experiment import build_segment_signals
from metrics import calculate_metrics
from signals import SignalSpec, add_model_signals


def _engine_frame(rows: list[dict[str, object]]) -> pd.DataFrame:
    base = []
    for i, values in enumerate(rows):
        close = float(values.get("close", 100.0))
        open_ = float(values.get("open", close))
        high = float(values.get("high", max(open_, close) + 1.0))
        low = float(values.get("low", min(open_, close) - 1.0))
        base.append({
            "datetime": pd.Timestamp("2020-01-01") + pd.Timedelta(days=i),
            "symbol": "TEST",
            "open": open_, "high": high, "low": low, "close": close,
            "long_signal": bool(values.get("long_signal", False)),
            "short_signal": bool(values.get("short_signal", False)),
            "bullish_cross": bool(values.get("bullish_cross", False)),
            "bearish_cross": bool(values.get("bearish_cross", False)),
            "model": "ma_crossover",
            "fast_length": 10,
            "slow_length": 30,
        })
    return pd.DataFrame(base)


def test_signal_state_resets_at_segment_boundary() -> None:
    rows = 8  # train=4, validation=2, test=2 con el split 50/25/25.
    frame = pd.DataFrame({
        "datetime": pd.date_range("2020-01-01", periods=rows, freq="D"),
        "symbol": ["TEST"] * rows,
        "distance_pct": [0.1] * rows,
        "distance_abs": [0.1] * rows,
        "distance_expansion": [0.1] * rows,
        "bullish_cross": [False, False, False, True, False, False, False, False],
        "bearish_cross": [False] * rows,
        "z_signed_distance": [-0.2, -0.1, 0.0, 0.0, 1.0, 1.1, 1.2, 1.3],
    })
    spec = SignalSpec(confirmation_window=5, threshold=0.5)

    # Control: sin reset, el cruce del último día de train activa señal en validation.
    full = add_model_signals(frame, "signed_distance", spec)
    assert bool(full.loc[4, "long_signal"])

    segmented = build_segment_signals(frame, "signed_distance", spec)
    validation = segmented["validation"].reset_index(drop=True)
    assert not bool(validation["long_signal"].any())
    assert not bool(validation["recent_bullish_cross"].any())


def test_signed_round_trip_implementation_shortfall() -> None:
    frame = _engine_frame([
        {"close": 100.0, "long_signal": True, "bullish_cross": True},
        {"open": 105.0, "close": 110.0, "bearish_cross": True},
        {"open": 108.0, "close": 108.0},
        {"open": 108.0, "close": 108.0},
    ])
    spec = ExecutionSpec(
        initial_capital=1_000.0,
        position_notional=100.0,
        flat_commission=0.0,
        percentage_commission=0.0,
        slippage_bps=0.0,
    )
    trades, _ = run_backtest(frame, spec)
    assert len(trades) == 1
    trade = trades.iloc[0]
    qty = 100.0 / 105.0
    expected_entry = qty * (105.0 - 100.0)
    expected_exit = qty * (110.0 - 108.0)
    assert math.isclose(trade["entry_implementation_shortfall"], expected_entry, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(trade["exit_implementation_shortfall"], expected_exit, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(trade["implementation_shortfall"], expected_entry + expected_exit, rel_tol=0, abs_tol=1e-12)


def test_standard_sortino_uses_zero_target_downside_deviation() -> None:
    equity = pd.DataFrame({
        "datetime": pd.date_range("2020-01-01", periods=4, freq="D"),
        "equity": [1000.0, 1010.0, 1000.0, 1020.0],
    })
    metrics = calculate_metrics(pd.DataFrame(), equity, 1000.0)
    returns = pd.Series([1010/1000 - 1, 1000/1010 - 1, 1020/1000 - 1], dtype=float)
    downside = float(np.sqrt(np.mean(np.minimum(returns.to_numpy(), 0.0) ** 2)))
    expected = float(returns.mean() * 252 / (downside * math.sqrt(252)))
    assert math.isfinite(metrics["sortino_ratio"])
    assert math.isclose(metrics["sortino_ratio"], expected, rel_tol=0, abs_tol=1e-12)


def test_multiple_exit_events_same_date_are_preserved() -> None:
    trades = pd.DataFrame([
        {
            "symbol": "TEST", "configuration_id": "cfg", "segment": "test",
            "trade_id": "T1", "direction": "long",
            "signal_time": pd.Timestamp("2020-01-01"),
            "entry_time": pd.Timestamp("2020-01-02"),
            "exit_time": pd.Timestamp("2020-01-04"),
            "decision_price": 100.0, "entry_price": 101.0, "exit_price": 103.0,
            "net_pnl": 1.0, "exit_reason": "opposite_cross",
        },
        {
            "symbol": "TEST", "configuration_id": "cfg", "segment": "test",
            "trade_id": "T2", "direction": "short",
            "signal_time": pd.Timestamp("2020-01-03"),
            "entry_time": pd.Timestamp("2020-01-04"),
            "exit_time": pd.Timestamp("2020-01-04"),
            "decision_price": 103.0, "entry_price": 102.0, "exit_price": 101.0,
            "net_pnl": 1.0, "exit_reason": "end_of_data",
        },
    ])
    events = _build_trade_events(trades)
    exits = events.loc[events["event_type"].eq("exit")]
    same_day = exits.loc[exits["datetime"].eq(pd.Timestamp("2020-01-04"))]
    assert len(same_day) == 2
    assert set(same_day["trade_id"]) == {"T1", "T2"}


def test_no_new_position_is_opened_on_last_segment_bar() -> None:
    frame = _engine_frame([
        {"close": 100.0, "long_signal": True, "bullish_cross": True},
        {"open": 101.0, "close": 102.0},
        {"open": 102.0, "close": 99.0, "short_signal": True, "bearish_cross": True},
        {"open": 98.0, "close": 97.0},
    ])
    spec = ExecutionSpec(slippage_bps=0.0)
    trades, equity = run_backtest(frame, spec)
    assert len(trades) == 1
    assert trades.iloc[0]["direction"] == "long"
    assert trades.iloc[0]["exit_time"] == frame.iloc[-1]["datetime"]
    # La reversión short habría entrado en la última barra; debe quedar bloqueada.
    assert not ((trades["direction"] == "short") & (trades["entry_time"] == frame.iloc[-1]["datetime"])).any()
    assert bool(equity.iloc[-1]["in_position"]) is False


if __name__ == "__main__":
    test_signal_state_resets_at_segment_boundary()
    test_signed_round_trip_implementation_shortfall()
    test_standard_sortino_uses_zero_target_downside_deviation()
    test_multiple_exit_events_same_date_are_preserved()
    test_no_new_position_is_opened_on_last_segment_bar()
    print("OK: 5 correcciones de auditoría verificadas.")
