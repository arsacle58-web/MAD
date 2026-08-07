from __future__ import annotations

import pandas as pd

from backtest import ExecutionSpec, run_backtest


def _frame(rows):
    base = pd.DataFrame(rows)
    base['datetime'] = pd.to_datetime(base['datetime'])
    defaults = {
        'symbol': 'TEST', 'high': None, 'low': None, 'close': None,
        'long_signal': False, 'short_signal': False,
        'bullish_cross': False, 'bearish_cross': False,
        'model': 'test', 'fast_length': 2, 'slow_length': 3,
    }
    for c, v in defaults.items():
        if c not in base:
            base[c] = v
    for c in ['long_signal','short_signal','bullish_cross','bearish_cross']:
        base[c] = base[c].fillna(False).astype(bool)
    base['close'] = base['close'].fillna(base['open'])
    base['high'] = base['high'].fillna(base[['open', 'close']].max(axis=1))
    base['low'] = base['low'].fillna(base[['open', 'close']].min(axis=1))
    return base


def test_entry_is_exactly_next_bar():
    f = _frame([
        {'datetime':'2020-01-01','open':100,'long_signal':True,'bullish_cross':True},
        {'datetime':'2020-01-02','open':101},
        {'datetime':'2020-01-03','open':102,'bearish_cross':True},
        {'datetime':'2020-01-06','open':99},
    ])
    t, e = run_backtest(f, ExecutionSpec(slippage_bps=0))
    assert len(t) == 1
    assert t.iloc[0].signal_time == pd.Timestamp('2020-01-01')
    assert t.iloc[0].entry_time == pd.Timestamp('2020-01-02')
    assert t.iloc[0].exit_signal_time == pd.Timestamp('2020-01-03')
    assert t.iloc[0].exit_time == pd.Timestamp('2020-01-06')
    assert not e.duplicated(['symbol','datetime']).any()


def test_reversal_closes_then_opens_same_next_open():
    f = _frame([
        {'datetime':'2020-01-01','open':100,'short_signal':True,'bearish_cross':True},
        {'datetime':'2020-01-02','open':99},
        {'datetime':'2020-01-03','open':98,'long_signal':True,'bullish_cross':True},
        {'datetime':'2020-01-06','open':101},
        {'datetime':'2020-01-07','open':102,'bearish_cross':True},
        {'datetime':'2020-01-08','open':100},
    ])
    t, _ = run_backtest(f, ExecutionSpec(slippage_bps=0))
    assert len(t) == 2
    assert t.iloc[0].direction == 'short'
    assert t.iloc[0].exit_time == pd.Timestamp('2020-01-06')
    assert t.iloc[1].direction == 'long'
    assert t.iloc[1].signal_time == pd.Timestamp('2020-01-03')
    assert t.iloc[1].entry_time == pd.Timestamp('2020-01-06')


def test_long_and_short_have_symmetric_funding_rule():
    spec = ExecutionSpec(initial_capital=1.0, position_notional=100, flat_commission=.35, slippage_bps=0)
    long_f = _frame([
        {'datetime':'2020-01-01','open':100,'long_signal':True,'bullish_cross':True},
        {'datetime':'2020-01-02','open':100},
        {'datetime':'2020-01-03','open':100},
    ])
    short_f = _frame([
        {'datetime':'2020-01-01','open':100,'short_signal':True,'bearish_cross':True},
        {'datetime':'2020-01-02','open':100},
        {'datetime':'2020-01-03','open':100},
    ])
    lt,_ = run_backtest(long_f,spec)
    st,_ = run_backtest(short_f,spec)
    assert len(lt) == len(st) == 1


def run_all():
    test_entry_is_exactly_next_bar()
    test_reversal_closes_then_opens_same_next_open()
    test_long_and_short_have_symmetric_funding_rule()
    print('OK: engine integrity tests')

if __name__ == '__main__':
    run_all()
