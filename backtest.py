"""Motor causal de backtesting diario con posición nominal fija y costes por niveles."""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ExecutionSpec:
    initial_capital: float = 1_000.0
    position_notional: float = 100.0
    tier_threshold: float = 35.0
    flat_commission: float = 0.35
    percentage_commission: float = 0.01
    slippage_bps: float = 5.0
    allow_short: bool = True
    exit_on_opposite_cross: bool = True
    initial_stop_pct: float | None = None
    trailing_activation_pct: float | None = None
    trailing_distance_pct: float | None = None

    def __post_init__(self) -> None:
        if self.initial_capital <= 0 or self.position_notional <= 0:
            raise ValueError("Capital y nominal deben ser positivos.")
        if self.tier_threshold <= 0 or self.flat_commission < 0:
            raise ValueError("Parámetros de comisión inválidos.")
        if not 0 <= self.percentage_commission < 1:
            raise ValueError("percentage_commission debe estar entre 0 y 1.")
        if self.slippage_bps < 0:
            raise ValueError("slippage_bps no puede ser negativo.")
        for value, name in [
            (self.initial_stop_pct, "initial_stop_pct"),
            (self.trailing_activation_pct, "trailing_activation_pct"),
            (self.trailing_distance_pct, "trailing_distance_pct"),
        ]:
            if value is not None and not 0 < value < 1:
                raise ValueError(f"{name} debe estar entre 0 y 1.")


@dataclass
class TradeRecord:
    symbol: str
    model: str
    fast_length: int
    slow_length: int
    direction: str
    signal_time: pd.Timestamp
    entry_time: pd.Timestamp
    exit_time: pd.Timestamp
    decision_price: float
    entry_open: float
    entry_price: float
    exit_reference_price: float
    exit_price: float
    quantity: float
    entry_notional: float
    exit_notional: float
    entry_commission: float
    exit_commission: float
    entry_slippage_cost: float
    exit_slippage_cost: float
    entry_implementation_shortfall: float
    exit_implementation_shortfall: float
    implementation_shortfall: float
    gross_pnl: float
    net_pnl: float
    return_on_notional: float
    bars_held: int
    exit_reason: str
    exit_signal_time: pd.Timestamp | None = None
    exit_decision_price: float | None = None


def commission_for_notional(notional: float, spec: ExecutionSpec) -> float:
    notional = abs(float(notional))
    if notional > spec.tier_threshold:
        return spec.flat_commission
    return notional * spec.percentage_commission


def _slipped_price(price: float, action: Literal["buy", "sell"], bps: float) -> float:
    rate = bps / 10_000.0
    return price * (1.0 + rate) if action == "buy" else price * (1.0 - rate)


def _entry_action(direction: int) -> Literal["buy", "sell"]:
    return "buy" if direction == 1 else "sell"


def _exit_action(direction: int) -> Literal["buy", "sell"]:
    return "sell" if direction == 1 else "buy"


def _implementation_shortfall(
    *,
    direction: int,
    quantity: float,
    entry_decision_price: float,
    entry_price: float,
    exit_decision_price: float,
    exit_price: float,
    entry_commission: float,
    exit_commission: float,
) -> tuple[float, float, float]:
    """Implementation shortfall firmado de ida y vuelta.

    Positivo = ejecución adversa/coste; negativo = mejora frente al precio de decisión.
    Incluye gap + slippage de entrada, gap + slippage de salida y comisiones.
    """
    sign = int(direction)
    qty = float(quantity)
    entry_is = sign * qty * (float(entry_price) - float(entry_decision_price))
    exit_is = sign * qty * (float(exit_decision_price) - float(exit_price))
    total = entry_is + exit_is + float(entry_commission) + float(exit_commission)
    return float(entry_is), float(exit_is), float(total)


def run_backtest(
    frame: pd.DataFrame,
    spec: ExecutionSpec,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Ejecuta señales al cierre en la apertura siguiente.

    Sin datos intradía, el orden causal es conservador:
    1) gap contra stop -> apertura; 2) toque intradía -> stop; 3) salida de señal al cierre,
    ejecutada en la apertura siguiente.
    """
    required = {
        "datetime", "symbol", "open", "high", "low", "close",
        "long_signal", "short_signal", "bullish_cross", "bearish_cross",
        "model", "fast_length", "slow_length",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Faltan columnas para backtest: {sorted(missing)}")

    all_trades: list[TradeRecord] = []
    equity_rows: list[dict[str, object]] = []

    for symbol, group in frame.sort_values(["symbol", "datetime"]).groupby("symbol", sort=False):
        g = group.reset_index(drop=True)
        cash = spec.initial_capital
        position: dict[str, object] | None = None
        pending_entry: dict[str, object] | None = None
        pending_exit: dict[str, object] | None = None

        for i, row in g.iterrows():
            dt = pd.Timestamp(row["datetime"])

            # Salida programada desde el cierre anterior: se ejecuta en esta apertura.
            if pending_exit is not None and int(pending_exit["execute_index"]) != i:
                raise RuntimeError("Una salida pendiente sobrevivió más de una sesión.")
            if pending_entry is not None and int(pending_entry["execute_index"]) != i:
                raise RuntimeError("Una entrada pendiente sobrevivió más de una sesión.")

            if position is not None and pending_exit is not None:
                ref = float(row["open"])
                action = _exit_action(int(position["direction"]))
                exit_price = _slipped_price(ref, action, spec.slippage_bps)
                qty = float(position["quantity"])
                exit_notional = abs(qty * exit_price)
                exit_comm = commission_for_notional(exit_notional, spec)
                sign = int(position["direction"])
                gross = sign * qty * (exit_price - float(position["entry_price"]))
                net = gross - float(position["entry_commission"]) - exit_comm
                exit_slip = abs(exit_price - ref) * qty
                entry_is, exit_is, impl = _implementation_shortfall(
                    direction=sign, quantity=qty,
                    entry_decision_price=float(position["decision_price"]),
                    entry_price=float(position["entry_price"]),
                    exit_decision_price=float(pending_exit["decision_price"]),
                    exit_price=exit_price,
                    entry_commission=float(position["entry_commission"]),
                    exit_commission=exit_comm,
                )
                cash += gross - exit_comm
                all_trades.append(TradeRecord(
                    symbol=str(symbol), model=str(position["model"]),
                    fast_length=int(position["fast_length"]), slow_length=int(position["slow_length"]),
                    direction="long" if sign == 1 else "short",
                    signal_time=pd.Timestamp(position["signal_time"]), entry_time=pd.Timestamp(position["entry_time"]),
                    exit_time=dt, decision_price=float(position["decision_price"]),
                    entry_open=float(position["entry_open"]), entry_price=float(position["entry_price"]),
                    exit_reference_price=ref, exit_price=exit_price, quantity=qty,
                    entry_notional=float(position["entry_notional"]), exit_notional=exit_notional,
                    entry_commission=float(position["entry_commission"]), exit_commission=exit_comm,
                    entry_slippage_cost=float(position["entry_slippage_cost"]), exit_slippage_cost=exit_slip,
                    entry_implementation_shortfall=entry_is, exit_implementation_shortfall=exit_is,
                    implementation_shortfall=impl, gross_pnl=gross, net_pnl=net,
                    return_on_notional=net / float(position["entry_notional"]),
                    bars_held=i - int(position["entry_index"]), exit_reason=str(pending_exit["reason"]),
                    exit_signal_time=pd.Timestamp(pending_exit["signal_time"]),
                    exit_decision_price=float(pending_exit["decision_price"]),
                ))
                position, pending_exit = None, None

            # Entrada programada desde la señal del cierre anterior.
            if position is None and pending_entry is not None:
                direction = int(pending_entry["direction"])
                if direction == -1 and not spec.allow_short:
                    pending_entry = None
                else:
                    ref_open = float(row["open"])
                    action = _entry_action(direction)
                    entry_price = _slipped_price(ref_open, action, spec.slippage_bps)
                    qty = spec.position_notional / entry_price
                    entry_notional = qty * entry_price
                    entry_comm = commission_for_notional(entry_notional, spec)
                    # El nominal es exposición, no una salida de caja. Long y short
                    # requieren la misma capacidad: pagar la comisión de entrada.
                    needed_cash = entry_comm
                    if cash >= needed_cash:
                        # El nominal es exposición fija; el capital realizado solo paga la comisión
                        # hasta que la operación cierre y materialice su P&L.
                        cash -= entry_comm
                        stop = None
                        if spec.initial_stop_pct is not None:
                            stop = entry_price * (1 - spec.initial_stop_pct) if direction == 1 else entry_price * (1 + spec.initial_stop_pct)
                        position = {
                            **pending_entry, "entry_time": dt, "entry_index": i,
                            "entry_open": ref_open, "entry_price": entry_price,
                            "quantity": qty, "entry_notional": entry_notional,
                            "entry_commission": entry_comm,
                            "entry_slippage_cost": abs(entry_price - ref_open) * qty,
                            "stop": stop, "best_price": entry_price,
                        }
                        position.pop("execute_index", None)
                    pending_entry = None

            # Stop y trailing sobre la posición ya abierta.
            if position is not None:
                direction = int(position["direction"])
                entry_price = float(position["entry_price"])
                if direction == 1:
                    position["best_price"] = max(float(position["best_price"]), float(row["high"]))
                else:
                    position["best_price"] = min(float(position["best_price"]), float(row["low"]))

                if spec.trailing_activation_pct is not None and spec.trailing_distance_pct is not None:
                    best = float(position["best_price"])
                    activated = (
                        best >= entry_price * (1 + spec.trailing_activation_pct)
                        if direction == 1 else best <= entry_price * (1 - spec.trailing_activation_pct)
                    )
                    if activated:
                        trail = best * (1 - spec.trailing_distance_pct) if direction == 1 else best * (1 + spec.trailing_distance_pct)
                        old = position["stop"]
                        position["stop"] = trail if old is None else (max(float(old), trail) if direction == 1 else min(float(old), trail))

                stop = position["stop"]
                stop_hit = False
                stop_ref = None
                reason = None
                if stop is not None:
                    stop = float(stop)
                    if direction == 1:
                        if float(row["open"]) <= stop:
                            stop_ref, reason = float(row["open"]), "gap_stop"
                        elif float(row["low"]) <= stop:
                            stop_ref, reason = stop, "intraday_stop"
                    else:
                        if float(row["open"]) >= stop:
                            stop_ref, reason = float(row["open"]), "gap_stop"
                        elif float(row["high"]) >= stop:
                            stop_ref, reason = stop, "intraday_stop"
                    stop_hit = stop_ref is not None

                if stop_hit:
                    action = _exit_action(direction)
                    exit_price = _slipped_price(float(stop_ref), action, spec.slippage_bps)
                    qty = float(position["quantity"])
                    exit_notional = abs(qty * exit_price)
                    exit_comm = commission_for_notional(exit_notional, spec)
                    gross = direction * qty * (exit_price - entry_price)
                    net = gross - float(position["entry_commission"]) - exit_comm
                    exit_slip = abs(exit_price - float(stop_ref)) * qty
                    entry_is, exit_is, impl = _implementation_shortfall(
                        direction=direction, quantity=qty,
                        entry_decision_price=float(position["decision_price"]),
                        entry_price=entry_price,
                        exit_decision_price=float(stop_ref),
                        exit_price=exit_price,
                        entry_commission=float(position["entry_commission"]),
                        exit_commission=exit_comm,
                    )
                    cash += gross - exit_comm
                    all_trades.append(TradeRecord(
                        symbol=str(symbol), model=str(position["model"]),
                        fast_length=int(position["fast_length"]), slow_length=int(position["slow_length"]),
                        direction="long" if direction == 1 else "short",
                        signal_time=pd.Timestamp(position["signal_time"]), entry_time=pd.Timestamp(position["entry_time"]),
                        exit_time=dt, decision_price=float(position["decision_price"]),
                        entry_open=float(position["entry_open"]), entry_price=entry_price,
                        exit_reference_price=float(stop_ref), exit_price=exit_price, quantity=qty,
                        entry_notional=float(position["entry_notional"]), exit_notional=exit_notional,
                        entry_commission=float(position["entry_commission"]), exit_commission=exit_comm,
                        entry_slippage_cost=float(position["entry_slippage_cost"]), exit_slippage_cost=exit_slip,
                        entry_implementation_shortfall=entry_is, exit_implementation_shortfall=exit_is,
                        implementation_shortfall=impl, gross_pnl=gross, net_pnl=net,
                        return_on_notional=net / float(position["entry_notional"]),
                        bars_held=i - int(position["entry_index"]), exit_reason=str(reason),
                        exit_signal_time=dt, exit_decision_price=float(stop_ref),
                    ))
                    position = None

            # Generación de órdenes para la próxima apertura.
            # Las salidas sí pueden ejecutarse en la última sesión del segmento,
            # pero no se abren posiciones nuevas en esa última sesión.
            has_next_bar = i + 1 < len(g)
            has_next_entry_bar = i + 1 < len(g) - 1
            if has_next_bar and position is not None and spec.exit_on_opposite_cross:
                direction = int(position["direction"])
                if (direction == 1 and bool(row["bearish_cross"])) or (direction == -1 and bool(row["bullish_cross"])):
                    pending_exit = {
                        "reason": "opposite_cross",
                        "signal_time": dt,
                        "decision_price": float(row["close"]),
                        "execute_index": i + 1,
                    }

            signal_direction = (
                1 if bool(row["long_signal"])
                else -1 if bool(row["short_signal"])
                else 0
            )
            if has_next_entry_bar and pending_entry is None and signal_direction != 0:
                can_schedule_entry = position is None
                can_schedule_reversal = (
                    position is not None
                    and pending_exit is not None
                    and signal_direction == -int(position["direction"])
                )
                if can_schedule_entry or can_schedule_reversal:
                    pending_entry = {
                        "direction": signal_direction,
                        "signal_time": dt,
                        "decision_price": float(row["close"]),
                        "model": str(row["model"]),
                        "fast_length": int(row["fast_length"]),
                        "slow_length": int(row["slow_length"]),
                        "execute_index": i + 1,
                    }

            mark = 0.0
            if position is not None:
                mark = int(position["direction"]) * float(position["quantity"]) * (float(row["close"]) - float(position["entry_price"]))
            equity_rows.append({
                "datetime": dt, "symbol": str(symbol), "model": str(row["model"]),
                "fast_length": int(row["fast_length"]), "slow_length": int(row["slow_length"]),
                "cash": cash, "unrealized_pnl": mark, "equity": cash + mark,
                "in_position": position is not None,
            })

        # Cierre final al último cierre para no dejar P&L abierto fuera del reporte.
        if position is not None and not g.empty:
            row = g.iloc[-1]
            ref = float(row["close"])
            direction = int(position["direction"])
            action = _exit_action(direction)
            exit_price = _slipped_price(ref, action, spec.slippage_bps)
            qty = float(position["quantity"])
            exit_notional = abs(qty * exit_price)
            exit_comm = commission_for_notional(exit_notional, spec)
            gross = direction * qty * (exit_price - float(position["entry_price"]))
            net = gross - float(position["entry_commission"]) - exit_comm
            exit_slip = abs(exit_price - ref) * qty
            entry_is, exit_is, impl = _implementation_shortfall(
                direction=direction, quantity=qty,
                entry_decision_price=float(position["decision_price"]),
                entry_price=float(position["entry_price"]),
                exit_decision_price=ref,
                exit_price=exit_price,
                entry_commission=float(position["entry_commission"]),
                exit_commission=exit_comm,
            )
            cash += gross - exit_comm
            all_trades.append(TradeRecord(
                symbol=str(symbol), model=str(position["model"]), fast_length=int(position["fast_length"]),
                slow_length=int(position["slow_length"]), direction="long" if direction == 1 else "short",
                signal_time=pd.Timestamp(position["signal_time"]), entry_time=pd.Timestamp(position["entry_time"]),
                exit_time=pd.Timestamp(row["datetime"]), decision_price=float(position["decision_price"]),
                entry_open=float(position["entry_open"]), entry_price=float(position["entry_price"]),
                exit_reference_price=ref, exit_price=exit_price, quantity=qty,
                entry_notional=float(position["entry_notional"]), exit_notional=exit_notional,
                entry_commission=float(position["entry_commission"]), exit_commission=exit_comm,
                entry_slippage_cost=float(position["entry_slippage_cost"]), exit_slippage_cost=exit_slip,
                entry_implementation_shortfall=entry_is, exit_implementation_shortfall=exit_is,
                implementation_shortfall=impl, gross_pnl=gross, net_pnl=net,
                return_on_notional=net / float(position["entry_notional"]),
                bars_held=len(g) - 1 - int(position["entry_index"]), exit_reason="end_of_data",
                exit_signal_time=pd.Timestamp(row["datetime"]), exit_decision_price=ref,
            ))
            final_equity = {
                "datetime": pd.Timestamp(row["datetime"]), "symbol": str(symbol),
                "model": str(position["model"]), "fast_length": int(position["fast_length"]),
                "slow_length": int(position["slow_length"]), "cash": cash,
                "unrealized_pnl": 0.0, "equity": cash, "in_position": False,
            }
            if equity_rows and pd.Timestamp(equity_rows[-1]["datetime"]) == pd.Timestamp(row["datetime"]):
                equity_rows[-1] = final_equity
            else:
                equity_rows.append(final_equity)

    trades = pd.DataFrame([asdict(t) for t in all_trades])
    equity = pd.DataFrame(equity_rows)
    return trades, equity
