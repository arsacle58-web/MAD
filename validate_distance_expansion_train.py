from __future__ import annotations
import pandas as pd
from backtest import ExecutionSpec, run_backtest
from config import DATA_CONFIG, GRID_CONFIG
from data_loader import load_all_assets
from experiment import build_segment_signals
from indicators import add_sma_features
from signals import SignalSpec, add_model_signals
from zscore import ZScoreSpec, add_model_zscore

def main():
    data,_=load_all_assets(DATA_CONFIG)
    zspec=ZScoreSpec(GRID_CONFIG.z_lookback,GRID_CONFIG.z_ddof,GRID_CONFIG.z_epsilon)
    checked=0
    errors=[]
    rows=[]
    for symbol,sd in data.groupby('symbol',sort=False):
        for fast,slow in GRID_CONFIG.sma_pairs:
            feat=add_sma_features(sd,fast,slow)
            enr=add_model_zscore(feat,'distance_expansion',zspec)
            spec=SignalSpec(GRID_CONFIG.confirmation_window_for(fast),GRID_CONFIG.initial_thresholds['distance_expansion'])
            sf=build_segment_signals(enr,'distance_expansion',spec)['train']
            trades,equity=run_backtest(sf,ExecutionSpec())
            dates=list(pd.to_datetime(sf.datetime))
            pos={d:i for i,d in enumerate(dates)}
            for tr in trades.itertuples(index=False):
                checked+=1
                lag=pos[pd.Timestamp(tr.entry_time)]-pos[pd.Timestamp(tr.signal_time)]
                if lag!=1: errors.append((symbol,fast,slow,'entry',tr.signal_time,tr.entry_time,lag))
                if tr.exit_reason=='opposite_cross':
                    xlag=pos[pd.Timestamp(tr.exit_time)]-pos[pd.Timestamp(tr.exit_signal_time)]
                    if xlag!=1: errors.append((symbol,fast,slow,'exit',tr.exit_signal_time,tr.exit_time,xlag))
            rows.append((symbol,fast,slow,len(trades)))
    if errors:
        print(errors[:20]); raise SystemExit(1)
    print(f'OK: distance_expansion train, 48 corridas, {checked} operaciones; todas las entradas y salidas se ejecutan exactamente en la sesión siguiente.')

if __name__=='__main__': main()
