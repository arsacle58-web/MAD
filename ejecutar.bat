@echo off
setlocal

echo.
echo === 1/3 Ejecutando backtest Grid ===
python experiment.py
if errorlevel 1 goto error

echo.
echo === 2/3 Generando reportes ===
python analysis.py
if errorlevel 1 goto error

echo.
echo === 3/3 Generando visualizaciones ===
python audit_visualization.py
if errorlevel 1 goto error

echo.
echo === Proceso completado correctamente ===
pause
exit /b 0

:error
echo.
echo === El proceso se detuvo por un error ===
pause
exit /b 1