from __future__ import annotations

import pandas as pd

from backtest import ExecutionSpec, run_backtest
from config import DATA_CONFIG, GRID_CONFIG
from data_loader import load_all_assets
from experiment import build_segment_signals
from indicators import add_sma_features
from signals import SignalSpec, add_baseline_signals, add_model_signals
from zscore import ZScoreSpec, add_model_zscore


def next_session_map(frame: pd.DataFrame) -> dict[pd.Timestamp, pd.Timestamp]:
    d = pd.to_datetime(frame['datetime']).reset_index(drop=True)
    return dict(zip(d.iloc[:-1], d.iloc[1:]))


def validate() -> None:
    data, quality = load_all_assets(DATA_CONFIG)
    assert not data.empty
    zspec = ZScoreSpec(GRID_CONFIG.z_lookback, GRID_CONFIG.z_ddof, GRID_CONFIG.z_epsilon)
    exspec = ExecutionSpec()
    errors=[]
    checked_trades=0
    checked_runs=0
    data = data[data['symbol'].eq('DBC')].copy()
    for symbol, sd in data.groupby('symbol', sort=False):
        for fast, slow in GRID_CONFIG.sma_pairs:
            feat=add_sma_features(sd,fast,slow)
            for model in GRID_CONFIG.models:
                if model==GRID_CONFIG.baseline_model:
                    source=feat
                    sigspec=None
                else:
                    source=add_model_zscore(feat,model,zspec)
                    sigspec=SignalSpec(GRID_CONFIG.confirmation_window_for(fast),GRID_CONFIG.initial_thresholds[model])
                for segment, sf in build_segment_signals(source,model,sigspec).items():
                    trades,equity=run_backtest(sf,exspec)
                    checked_runs += 1
                    if equity.duplicated(['symbol','datetime']).any():
                        errors.append((symbol,model,fast,slow,segment,'duplicate_equity'))
                    nxt=next_session_map(sf)
                    for tr in trades.itertuples(index=False):
                        checked_trades += 1
                        expected=nxt.get(pd.Timestamp(tr.signal_time))
                        if expected is None or pd.Timestamp(tr.entry_time)!=expected:
                            errors.append((symbol,model,fast,slow,segment,'delayed_entry',tr.signal_time,tr.entry_time,expected))
                        if tr.exit_reason=='opposite_cross':
                            expected_exit=nxt.get(pd.Timestamp(tr.exit_signal_time))
                            if expected_exit is None or pd.Timestamp(tr.exit_time)!=expected_exit:
                                errors.append((symbol,model,fast,slow,segment,'delayed_exit',tr.exit_signal_time,tr.exit_time,expected_exit))
    if errors:
        print('ERRORS',len(errors))
        for e in errors[:50]: print(e)
        raise SystemExit(1)
    print(f'OK: {checked_runs} corridas, {checked_trades} operaciones; entradas/salidas causales y equity sin duplicados.')

if __name__=='__main__':
    validate()
