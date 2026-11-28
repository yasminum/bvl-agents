# Micro-tareas para el Agent Manager de Antigravity (Gemini Flash, plan Free)

Pega cada tarea como instruccion al agente de Antigravity con este proyecto
abierto. Una tarea a la vez; pide siempre el plan antes de escribir codigo y
verifica con `python -m pytest` (o corriendo el script indicado).

## Tarea 1 - Validar tickers .LM
Objetivo: confirmar que tickers del BVL_TICKERS de data/steward.py devuelven
datos reales en yfinance (prueba CREDITC1.LM y ^SPBL25T primero). Los que
fallen, marcalos en un comentario CANDIDATO_INVALIDO y sacalos de la lista
por defecto. No cambies nada mas.

## Tarea 2 - Walk-forward split
Objetivo: agregar a demo_backtest.py un modo --walk-forward que separa
train (primeros 70% de fechas) y test (30% final), corra el enjambre en
ambos y reporte las metricas de cada tramo por separado. Sin cambiar el
motor de backtest.

## Tarea 3 - Ablacion del Critico
Objetivo: agregar flag --sin-critico a demo_backtest.py que salte al
Adversarial Critic y deje que el PM decida solo con las dos tesis. Guardar
ambos resumenes (backtest_resumen.json y backtest_resumen_ablacion.json)
para comparar el aporte del critico.

## Tarea 4 - Data quality report
Objetivo: que el Data Steward emita data_quality.json con: dias faltantes por
ticker, outliers (retornos >4 sigma) y fuente usada (real o sintetico).

## Tarea 5 - Reintentos con backoff
Objetivo: en agents/gemini_client.py, ante HTTP 429 esperar 20 s y 60 s
(exponencial) antes de fallar; maximo 2 esperas por llamada. Mantener el
presupuesto GEMINI_MAX_CALLS.

## Tarea 6 - Indicadores extra
Objetivo: agregar ATR(14) y Bollinger (20, 2) al snapshot del Data Steward,
con su test unitario correspondiente (serie sintetica con semilla fija).
