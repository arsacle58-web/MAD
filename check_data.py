"""Diagnóstico mínimo del lector antes de ejecutar el Grid."""
from pathlib import Path
import data_loader
from config import DATA_CONFIG
from data_loader import discover_files, read_ohlcv_file, validate_ohlcv

print(f"data_loader usado: {Path(data_loader.__file__).resolve()}")
print(f"carpeta de datos: {DATA_CONFIG.data_dir.resolve()}")

files = discover_files(DATA_CONFIG)
print(f"archivos detectados: {len(files)}")
for path in files:
    raw = read_ohlcv_file(path, DATA_CONFIG)
    clean, reports = validate_ohlcv(raw, path.name, DATA_CONFIG)
    print(f"\n{path.name}")
    print(f"  filas leídas: {len(raw)}")
    print(f"  fechas nulas: {raw['datetime'].isna().sum()}")
    print(f"  filas válidas: {len(clean)}")
    for report in reports:
        print(f"  estado: {report.status} | {report.notes}")
