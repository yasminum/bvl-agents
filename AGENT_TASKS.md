# Micro-tareas delegables al agente de Antigravity (versión gratuita)

Pega UNA tarea a la vez en el panel de agentes. Cada una es autocontenida,
verificable y no requiere modelos de pago.

| ID | Tarea (prompt corto) | Verificación |
|----|----------------------|--------------|
| T1 | Crea el venv e instala requirements.txt | `python -c "import yfinance, streamlit, pyvis, plotly, feedparser"` sin error |
| T2 | Copia .env.example a .env y verifica el modelo Flash vigente con el endpoint /v1beta/models | `curl` lista modelos; GEMINI_MODEL actualizado |
| T3 | Corre tests/smoke_test.py y pega la salida completa | Termina en "SMOKE TEST COMPLETO" |
| T4 | Corre main.py --offline y resume la decisión por acción en una tabla | 5 filas con acción/peso/confianza |
| T5 | Corre main.py --live y reporta RTR, vetos y tokens usados | ≤ 7 llamadas; costo S/ 0.00 |
| T6 | Abre el dashboard, reproduce la última cascada y lista qué agente dice qué | 12 nodos + 16 sinapsis visibles |
| T7 | Corre demo_backtest.py y comenta el resultado vs benchmark honestamente | Métricas + 25 rebalanceos |
| T8 | Haz el commit y push a github.com/yasminum/bvl-agents (sin .env) | `git status` sin .env; push OK |
| T9 | Mejora: añade RSI(2) de Connors y el ratio Sharpe de Sortino a indicators.py | smoke test sigue pasando; 46 vars/acción |
| T10 | Mejora: guarda cada cascada también como Issue en Linear (reporting/linear_reporter.py ya existe) | Issue visible con el debate |

Reglas para el agente: no usar modelos de pago, no subir .env, no cambiar
guardrails, todo número sale del snapshot o de la auditoría.
