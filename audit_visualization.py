"""Genera datos de auditoría y visores Plotly interactivos por activo.

Salidas en results/:
- trade_chart_data.csv
- trade_events.csv
- trade_audit_summary.csv
- trade_viewers/<SYMBOL>__trade_viewer.html

Uso:
    python audit_visualization.py

Requisito:
    pip install plotly
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from config import DATA_CONFIG, DEFAULT_OUTPUT_DIR, GRID_CONFIG, SPLIT_CONFIG
from data_loader import load_all_assets
from indicators import add_sma_features
from zscore import ZScoreSpec, add_model_zscore


MODEL_Z_COLUMNS = {
    "price_vs_slow": "z_price_vs_slow",
    "signed_distance": "z_signed_distance",
    "absolute_distance": "z_absolute_distance",
    "distance_expansion": "z_distance_expansion",
}


def _safe_filename(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", value.strip())
    return cleaned.strip("_") or "asset"


def _confirmation_window(fast: int) -> int:
    """Usa la regla dinámica si está disponible; conserva compatibilidad."""
    method = getattr(GRID_CONFIG, "confirmation_window_for", None)
    if callable(method):
        return int(method(fast))
    return int(min(20, max(5, math.ceil(fast / 2))))


def _assign_segments(frame: pd.DataFrame) -> pd.Series:
    n = len(frame)
    train_end = int(n * SPLIT_CONFIG.train_fraction)
    validation_end = train_end + int(n * SPLIT_CONFIG.validation_fraction)
    segment = np.full(n, "test", dtype=object)
    segment[:train_end] = "train"
    segment[train_end:validation_end] = "validation"
    return pd.Series(segment, index=frame.index, dtype="object")


def _build_trade_ids(trades: pd.DataFrame) -> pd.DataFrame:
    if trades.empty:
        return trades.copy()
    out = trades.copy()
    out = out.sort_values(
        ["symbol", "configuration_id", "segment", "entry_time", "exit_time"]
    ).reset_index(drop=True)
    seq = out.groupby(["symbol", "configuration_id", "segment"]).cumcount() + 1
    symbol_key = out["symbol"].astype(str).map(_safe_filename)
    out["trade_id"] = (
        symbol_key
        + "__"
        + out["configuration_id"].astype(str)
        + "__"
        + out["segment"].astype(str)
        + "__"
        + seq.astype(str).str.zfill(4)
    )
    return out



def _build_trade_events(trades: pd.DataFrame) -> pd.DataFrame:
    """Una fila por evento para evitar sobrescrituras en fechas compartidas."""
    columns = [
        "symbol", "configuration_id", "segment", "trade_id", "event_type",
        "datetime", "price", "direction", "net_pnl", "exit_reason",
    ]
    if trades.empty:
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    for trade in trades.itertuples(index=False):
        base = {
            "symbol": trade.symbol,
            "configuration_id": trade.configuration_id,
            "segment": trade.segment,
            "trade_id": trade.trade_id,
            "direction": trade.direction,
        }
        rows.append({
            **base, "event_type": "signal", "datetime": pd.Timestamp(trade.signal_time),
            "price": float(trade.decision_price), "net_pnl": np.nan, "exit_reason": "",
        })
        rows.append({
            **base, "event_type": "entry", "datetime": pd.Timestamp(trade.entry_time),
            "price": float(trade.entry_price), "net_pnl": np.nan, "exit_reason": "",
        })
        rows.append({
            **base, "event_type": "exit", "datetime": pd.Timestamp(trade.exit_time),
            "price": float(trade.exit_price), "net_pnl": float(trade.net_pnl),
            "exit_reason": str(trade.exit_reason),
        })

    events = pd.DataFrame(rows, columns=columns)
    return events.sort_values(
        ["symbol", "configuration_id", "segment", "datetime", "event_type", "trade_id"]
    ).reset_index(drop=True)

def build_audit_data(
    results_dir: Path = DEFAULT_OUTPUT_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Reconstruye velas/indicadores y una tabla normalizada de eventos de trades."""
    results_dir.mkdir(parents=True, exist_ok=True)
    trades_path = results_dir / "trades_report.csv"
    if not trades_path.exists():
        raise FileNotFoundError("Falta results/trades_report.csv. Ejecute experiment.py primero.")

    trades = pd.read_csv(
        trades_path,
        parse_dates=["signal_time", "entry_time", "exit_time"],
    )
    trades = _build_trade_ids(trades)

    data, quality = load_all_assets(DATA_CONFIG)
    if data.empty:
        raise RuntimeError("No hay datos válidos en la carpeta 12_activos.")

    z_spec = ZScoreSpec(
        lookback=GRID_CONFIG.z_lookback,
        ddof=GRID_CONFIG.z_ddof,
        epsilon=GRID_CONFIG.z_epsilon,
    )

    pieces: list[pd.DataFrame] = []
    for symbol, symbol_data in data.groupby("symbol", sort=False):
        base = symbol_data.sort_values("datetime").reset_index(drop=True)
        for fast, slow in GRID_CONFIG.sma_pairs:
            features = add_sma_features(base, fast, slow)
            for model in GRID_CONFIG.models:
                cfg = f"{model}__sma_{fast}_{slow}"
                common_cols = [
                    "datetime", "symbol", "open", "high", "low", "close", "volume",
                    "sma_fast", "sma_slow", "distance_pct", "distance_abs",
                    "distance_expansion", "price_vs_slow_pct", "bullish_cross",
                    "bearish_cross",
                ]
                if model == GRID_CONFIG.baseline_model:
                    subset = features[common_cols].copy()
                    subset["z_value"] = np.nan
                    confirmation_window = 0
                    z_threshold = np.nan
                else:
                    enriched = add_model_zscore(features, model, z_spec)
                    z_col = MODEL_Z_COLUMNS[model]
                    subset = enriched[common_cols + [z_col]].copy()
                    subset = subset.rename(columns={z_col: "z_value"})
                    confirmation_window = _confirmation_window(fast)
                    z_threshold = float(GRID_CONFIG.initial_thresholds[model])
                subset["model"] = model
                subset["fast_length"] = fast
                subset["slow_length"] = slow
                subset["configuration_id"] = cfg
                subset["confirmation_window"] = confirmation_window
                subset["z_threshold"] = z_threshold
                subset["segment"] = _assign_segments(subset)
                pieces.append(subset)

    chart = pd.concat(pieces, ignore_index=True)
    chart["datetime"] = pd.to_datetime(chart["datetime"])

    # Los eventos de operaciones viven en una tabla separada. Una vela puede
    # contener varias salidas/entradas/señales sin que una sobrescriba a otra.
    events = _build_trade_events(trades)
    events.to_csv(results_dir / "trade_events.csv", index=False)

    chart_path = results_dir / "trade_chart_data.csv"
    chart.to_csv(chart_path, index=False)

    summary_cols = [
        "trade_id", "symbol", "configuration_id", "segment", "model",
        "fast_length", "slow_length", "direction", "signal_time", "entry_time",
        "exit_time", "decision_price", "entry_open", "entry_price",
        "exit_reference_price", "exit_price", "quantity", "entry_notional",
        "exit_notional", "entry_commission", "exit_commission",
        "entry_slippage_cost", "exit_slippage_cost",
        "entry_implementation_shortfall", "exit_implementation_shortfall",
        "implementation_shortfall",
        "gross_pnl", "net_pnl", "return_on_notional", "bars_held", "exit_reason",
        "exit_signal_time", "exit_decision_price",
    ]
    summary = trades[[c for c in summary_cols if c in trades.columns]].copy()
    if not summary.empty:
        session_maps = {
            symbol: {pd.Timestamp(dt): i for i, dt in enumerate(group.sort_values("datetime")["datetime"])}
            for symbol, group in data.groupby("symbol", sort=False)
        }
        def session_gap(row: pd.Series, start_col: str, end_col: str) -> int | float:
            mapping = session_maps.get(row["symbol"], {})
            start = mapping.get(pd.Timestamp(row[start_col]))
            end = mapping.get(pd.Timestamp(row[end_col]))
            return np.nan if start is None or end is None else int(end - start)
        summary["signal_to_entry_sessions"] = summary.apply(
            lambda r: session_gap(r, "signal_time", "entry_time"), axis=1
        )
        if "exit_signal_time" in summary.columns:
            summary["exit_signal_to_exit_sessions"] = summary.apply(
                lambda r: session_gap(r, "exit_signal_time", "exit_time"), axis=1
            )
    summary.to_csv(results_dir / "trade_audit_summary.csv", index=False)
    return chart, events, summary


def _json_records(frame: pd.DataFrame) -> list[dict[str, Any]]:
    clean = frame.copy()
    clean["datetime"] = pd.to_datetime(clean["datetime"]).dt.strftime("%Y-%m-%d")
    clean = clean.replace({np.nan: None, np.inf: None, -np.inf: None})
    return clean.to_dict(orient="records")


def _build_asset_html(
    symbol: str, asset_data: pd.DataFrame, asset_events: pd.DataFrame, output_path: Path
) -> None:
    try:
        from plotly.offline import get_plotlyjs
    except ImportError as exc:
        raise RuntimeError("Instale Plotly con: pip install plotly") from exc

    configurations = sorted(asset_data["configuration_id"].dropna().unique().tolist())
    data_json = json.dumps(_json_records(asset_data), ensure_ascii=False, separators=(",", ":"))
    event_json = json.dumps(_json_records(asset_events), ensure_ascii=False, separators=(",", ":"))
    plotly_js = get_plotlyjs()
    title = f"Auditoría de operaciones — {symbol}"

    html = f"""<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<style>
body {{ margin:0; font-family:Arial,sans-serif; background:#111827; color:#e5e7eb; }}
header {{ padding:16px 20px 8px; }}
.controls {{ display:grid; grid-template-columns:repeat(4,minmax(150px,1fr)); gap:12px; padding:8px 20px 12px; }}
label {{ font-size:13px; color:#cbd5e1; }}
select {{ width:100%; margin-top:4px; padding:8px; border-radius:6px; border:1px solid #475569; background:#1f2937; color:#f8fafc; }}
#chart {{ width:100%; height:78vh; min-height:620px; }}
.note {{ padding:0 20px 14px; color:#94a3b8; font-size:13px; }}
@media(max-width:800px) {{ .controls {{ grid-template-columns:1fr 1fr; }} }}
</style>
<script>{plotly_js}</script>
</head>
<body>
<header><h2 style="margin:0">{title}</h2></header>
<div class="controls">
<label>Configuración<select id="configuration"></select></label>
<label>Segmento<select id="segment"><option value="train">train</option><option value="validation">validation</option><option value="test" selected>test</option><option value="all">todos</option></select></label>
<label>Dirección<select id="direction"><option value="all">long y short</option><option value="long">solo long</option><option value="short">solo short</option></select></label>
<label>Precio<select id="priceMode"><option value="candles">velas</option><option value="line">línea de cierre</option></select></label>
</div>
<div id="chart"></div>
<div class="note">Triángulo arriba: entrada long · triángulo abajo: entrada short · X: salida · rombo: señal. Use zoom y hover para auditar fechas y valores.</div>
<script>
const rows={data_json};
const events={event_json};
const configurations={json.dumps(configurations, ensure_ascii=False)};
const cfg=document.getElementById('configuration');
configurations.forEach(v=>{{const o=document.createElement('option');o.value=v;o.textContent=v;cfg.appendChild(o);}});
const segment=document.getElementById('segment');
const direction=document.getElementById('direction');
const priceMode=document.getElementById('priceMode');

function arr(data,key){{return data.map(r=>r[key]);}}
function eventRows(type){{return events.filter(e=>
  e.configuration_id===cfg.value &&
  (segment.value==='all'||e.segment===segment.value) &&
  (direction.value==='all'||e.direction===direction.value) &&
  e.event_type===type
);}}
function hoverText(data){{return data.map(r=>[
  `Fecha: ${{r.datetime}}`,
  `Trade: ${{r.trade_id||''}}`,
  `Dirección: ${{r.direction||''}}`,
  r.event_type==='exit'?`P&L neto: ${{r.net_pnl==null?'':Number(r.net_pnl).toFixed(2)}}`:'',
  r.event_type==='exit'?`Salida: ${{r.exit_reason||''}}`:''
].filter(Boolean).join('<br>'));}}

function render(){{
  let data=rows.filter(r=>r.configuration_id===cfg.value && (segment.value==='all'||r.segment===segment.value));
  const traces=[];
  if(priceMode.value==='candles'){{
    traces.push({{type:'candlestick',x:arr(data,'datetime'),open:arr(data,'open'),high:arr(data,'high'),low:arr(data,'low'),close:arr(data,'close'),name:'OHLC',xaxis:'x',yaxis:'y'}});
  }} else {{
    traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:arr(data,'close'),name:'Cierre',xaxis:'x',yaxis:'y',line:{{width:1.2}}}});
  }}
  traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:arr(data,'sma_fast'),name:'SMA rápida',xaxis:'x',yaxis:'y',line:{{width:1.4}}}});
  traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:arr(data,'sma_slow'),name:'SMA lenta',xaxis:'x',yaxis:'y',line:{{width:1.4}}}});

  const sig=eventRows('signal');
  traces.push({{type:'scatter',mode:'markers',x:arr(sig,'datetime'),y:arr(sig,'price'),name:'Señal',xaxis:'x',yaxis:'y',text:hoverText(sig),hovertemplate:'%{{text}}<extra></extra>',marker:{{symbol:'diamond',size:9}}}});
  const entries=eventRows('entry');
  const longs=entries.filter(e=>e.direction==='long');
  traces.push({{type:'scatter',mode:'markers',x:arr(longs,'datetime'),y:arr(longs,'price'),name:'Entrada long',xaxis:'x',yaxis:'y',text:hoverText(longs),hovertemplate:'%{{text}}<extra></extra>',marker:{{symbol:'triangle-up',size:12}}}});
  const shorts=entries.filter(e=>e.direction==='short');
  traces.push({{type:'scatter',mode:'markers',x:arr(shorts,'datetime'),y:arr(shorts,'price'),name:'Entrada short',xaxis:'x',yaxis:'y',text:hoverText(shorts),hovertemplate:'%{{text}}<extra></extra>',marker:{{symbol:'triangle-down',size:12}}}});
  const exits=eventRows('exit');
  traces.push({{type:'scatter',mode:'markers',x:arr(exits,'datetime'),y:arr(exits,'price'),name:'Salida',xaxis:'x',yaxis:'y',text:hoverText(exits),hovertemplate:'%{{text}}<extra></extra>',marker:{{symbol:'x',size:11}}}});

  traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:arr(data,'z_value'),name:'Z-score',xaxis:'x2',yaxis:'y2',line:{{width:1.4}}}});
  const threshold=data.length?Number(data[0].z_threshold):0;
  traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:data.map(()=>threshold),name:'Umbral +',xaxis:'x2',yaxis:'y2',line:{{dash:'dash',width:1}}}});
  traces.push({{type:'scatter',mode:'lines',x:arr(data,'datetime'),y:data.map(()=>-threshold),name:'Umbral -',xaxis:'x2',yaxis:'y2',line:{{dash:'dash',width:1}}}});

  const layout={{
    paper_bgcolor:'#111827',plot_bgcolor:'#111827',font:{{color:'#e5e7eb'}},
    margin:{{l:60,r:25,t:25,b:45}},hovermode:'x unified',dragmode:'zoom',
    xaxis:{{domain:[0,1],anchor:'y',rangeslider:{{visible:false}},showgrid:true,gridcolor:'#263244'}},
    yaxis:{{domain:[0.32,1],title:'Precio',showgrid:true,gridcolor:'#263244'}},
    xaxis2:{{domain:[0,1],anchor:'y2',matches:'x',showgrid:true,gridcolor:'#263244'}},
    yaxis2:{{domain:[0,0.24],title:'Z-score',showgrid:true,gridcolor:'#263244',zeroline:true}},
    legend:{{orientation:'h',y:1.04,x:0}},
    title:{{text:`${{cfg.value}} · ${{segment.value}}`,font:{{size:15}}}}
  }};
  Plotly.react('chart',traces,layout,{{responsive:true,displaylogo:false,scrollZoom:true}});
}}
[cfg,segment,direction,priceMode].forEach(el=>el.addEventListener('change',render));
render();
</script>
</body>
</html>"""
    output_path.write_text(html, encoding="utf-8")


def generate_trade_viewers(results_dir: Path = DEFAULT_OUTPUT_DIR) -> dict[str, Path]:
    chart, events, summary = build_audit_data(results_dir)
    viewers_dir = results_dir / "trade_viewers"
    viewers_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {
        "trade_chart_data": results_dir / "trade_chart_data.csv",
        "trade_events": results_dir / "trade_events.csv",
        "trade_audit_summary": results_dir / "trade_audit_summary.csv",
    }
    for symbol, asset_data in chart.groupby("symbol", sort=False):
        path = viewers_dir / f"{_safe_filename(symbol)}__trade_viewer.html"
        asset_events = events.loc[events["symbol"].eq(symbol)].copy()
        _build_asset_html(symbol, asset_data, asset_events, path)
        outputs[str(symbol)] = path
    return outputs


if __name__ == "__main__":
    outputs = generate_trade_viewers()
    print("Archivos generados:")
    for name, path in outputs.items():
        print(f"- {name}: {path}")
