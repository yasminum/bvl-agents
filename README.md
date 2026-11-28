# Enjambre Sináptico BVL v3

Doce agentes autónomos que debaten en cascada y deciden **COMPRAR / VENDER /
HOLD** sobre la Bolsa de Valores de Lima, con **~252 variables visibles**, un
**grafo neuronal estilo Obsidian** donde cada mensaje del debate es una
sinapsis, y costo de LLM **S/ 0.00** (solo Gemini Flash, capa gratuita).

> POC de un día, implementable en **Antigravity (gratuito)** + **Gemini Flash
> API (gratuita)**. Diseñado para mostrarse en vivo a un cliente: modo offline
> determinista para grabar la demo sin gastar cuota.

## Qué tiene esta versión (v3)

| Antes (v2) | Ahora (v3) |
|---|---|
| 5 agentes | **12 agentes** (ver cascada abajo) |
| ~70 variables | **~252 variables** (44 por acción + macro + sentimiento + riesgo + memoria) |
| Decisión global única | Decisión global **y por acción** con pesos (0–20% cada una) |
| Sin auditoría visual | Grafo Obsidian + tarjetas + tabla + JSONL de sinapsis reproducible |
| Sin control previo | **Compliance Officer con veto** (liquidez, spread, VaR, RTR, concentración) |
| Sin memoria | **Memory Bank**: el enjambre recuerda sus decisiones previas |

## La cascada (orden de la sinapsis)

```
MERCADO (yfinance) -> DATA STEWARD (252 variables, 0 LLM)
   -> TECHNICAL  \                                -> ADVERSARIAL CRITIC (red team)
   -> QUANT RISK  )  5 analistas en paralelo            |
   -> MACRO      /      (Gemini Flash)                 v
   -> NEWS       \                                    COMPLIANCE OFFICER (veto)
   -> SECTOR     /                                         ^
      MEMORY BANK (decisiones previas) -> PORTFOLIO MANAGER -> AUDIT ARCHIVIST
                                          (COMPRAR/VENDER/HOLD     |
                                           + pesos por acción)     v
                                                              MEMORY BANK (loop)
```

| # | Agente | Rol | Motor |
|---|---|---|---|
| 1 | MERCADO | Feed yfinance: 5 acciones .LM + 10 series macro | Datos |
| 2 | DATA STEWARD | Calcula las 252 variables; único que toca los datos | Determinista |
| 3 | TECHNICAL | 40 variables técnicas por acción | Gemini Flash |
| 4 | QUANT RISK | Volatilidad, VaR/CVaR, beta, Amihud, días sin volumen | Gemini Flash |
| 5 | MACRO | Cobre, plata, oro, S&P500, VIX, EEM, WTI, DXY, 10Y, USD/PEN | Gemini Flash |
| 6 | NEWS & SENTIMENT | Titulares RSS peruanos + polaridad | Gemini Flash |
| 7 | SECTOR | Rotación minería vs consumo vs financiero | Gemini Flash |
| 8 | ADVERSARIAL CRITIC | Ataca la tesis más débil, puntúa RTR (0–100) | Gemini Flash |
| 9 | COMPLIANCE | Gates de liquidez/spread/VaR/RTR; puede vetar | Reglas (0 LLM) |
| 10 | MEMORY BANK | Inyecta el historial de decisiones al PM | Determinista |
| 11 | PORTFOLIO MANAGER | Decisión final global y por acción | Gemini Flash |
| 12 | AUDIT ARCHIVIST | CSV + JSONL de sinapsis + Issue en Linear | Determinista |

## Catálogo de variables (~252)

- **44 por acción × 5**: precio, var 1d; ROC 1m/3m/6m; RSI 14 y 7; estocástico
  %K/%D; Williams %R; CCI(20); ADX(14); SMA 20/50/200 + estado de tendencia;
  MACD (línea, señal, histograma) + PPO; Bollinger %B y ancho; ATR(14) y ATR%;
  volatilidad 20d/60d anualizada; ratio de volumen vs media 30d; tendencia OBV;
  posición 52 semanas; distancia al máximo 52s; máx. drawdown 1 año; beta vs
  S&P 500; Sharpe; skew; kurtosis; CVaR 95%; correlación con cobre y con USD/PEN
  (6m); soporte y resistencia de 3 meses; **spread proxy Parkinson**; **illiquidez
  de Amihud**; **valor diario negociado S/**; **días sin volumen en 60**.
- **22 macro**: USD/PEN (nivel, 1m, 3m); cobre (nivel, 1m, 3m, 6m, RSI, posición
  52s); plata y oro 1m; S&P 500 (nivel, 1m, RSI); VIX + régimen; EEM; WTI; DXY;
  Treasury 10Y; índice BVL proxy (1m, 3m).
- **Sentimiento**: n.º de titulares, polaridad léxico (−100…+100), categorías.
- **Riesgo portafolio**: VaR 95%, CVaR, fricción round-trip 1.6%, umbral 3×,
  Herfindahl, límite de posición.
- **Memoria**: decisiones previas, última decisión.

## Instalación (Windows / Antigravity)

```powershell
cd ruta\a\quants-bvl          # o la carpeta donde descomprimiste esto
py -3 -m venv .venv
.venv\Scripts\pip install -r requirements.txt
copy .env.example .env        # pega tu GEMINI_API_KEY gratuita
.venv\Scripts\streamlit run app_dashboard.py
```

O simplemente doble clic en **run_dashboard.bat**.

Clave gratuita: <https://aistudio.google.com/apikey> · Verifica el modelo Flash
vigente en tu cuenta: <https://ai.google.dev/gemini-api/docs/rate-limits>
(el lineup cambia; se configura en `.env`).

## Uso

```powershell
.venv\Scripts\python main.py --offline     # cascada determinista, 0 llamadas
.venv\Scripts\python main.py --live        # 7 llamadas Gemini Flash (S/ 0.00)
.venv\Scripts\python main.py --backtest    # walk-forward 3 años con costos
.venv\Scripts\python tests\smoke_test.py   # validación completa (offline)
.venv\Scripts\streamlit run app_dashboard.py
```

En el dashboard: **Disparar Sinapsis** corre la cascada (offline o Gemini
según el modo del panel lateral); **Reproducir Última Cascada** re-anima el
debate guardado en `auditoria/eventos.jsonl` (ideal para la demo, sin cuota).

## Subir a GitHub (github.com/yasminum/bvl-agents)

```powershell
cd ruta\a\quants-bvl
git init
git add .
git commit -m "Enjambre BVL v3: 12 agentes, 252 variables, grafo Obsidian"
git branch -M main
git remote add origin https://github.com/yasminum/bvl-agents.git
git push -u origin main        # si el repo ya tiene archivos: git pull origin main --allow-unrelated-histories
```

**Seguridad**: `.env` está excluido por `.gitignore` — nunca lo subas ni pegues
la clave en chats. Si filtraste una clave, revócala en AI Studio (gratis) y
genera otra.

## ¿Por qué no Mesh ni Buzz externos?

- **Buzz / event bus**: sí lo usamos, pero *dentro* del proceso: cada mensaje
  del debate es un evento (`auditoria/eventos.jsonl`) que alimenta el grafo en
  vivo. Un bus externo añadiría infraestructura sin aportar nada a un POC de
  5 llamadas LLM.
- **Mesh (multi-modelo distribuido)**: tiene sentido cuando repartes roles
  entre modelos o máquinas distintas. Aquí el objetivo era el contrario: un
  solo cerebro gratuito (Gemini Flash) y todo auditable en un proceso. El
  "harness" (estilo Claude Code / Antigravity) lo cumple el orquestador de
  Python: cada agente solo ve su sección del snapshot y su salida queda
  registrada.
- Cuando quieras escalar (más mercados, agentes en paralelo real), el bus de
  eventos ya es la frontera natural para cambiarlo por ZeroMQ/Kafka sin
  reescribir los agentes.

## Guardrails anti-alucinación

1. Ningún agente inventa datos: todos leen el snapshot del Data Steward.
2. Salida obligatoria en JSON; si Gemini falla, el rol cae a su cerebro
   determinista (y queda marcado `_fallback` en la auditoría).
3. El Portfolio Manager no tiene fallback: tras N fallos ejecuta **HOLD**.
4. Compliance bloquea COMPRAR si hay veto (liquidez, spread, VaR, RTR).
5. Umbral de fricción: solo se compra si el recorrido esperado supera 3× el
   costo round-trip (1.6%).

## Limitaciones honestas (decírselas al cliente suma)

- El spread es un **proxy Parkinson** (rango H-L), no datos L2 de la SAB.
- El backtest usa el motor determinista (sin macro histórico) y no es una
  promesa de rentabilidad: muestra disciplina de proceso y costos reales.
- Con datos reales actuales, el Compliance suele vetar por iliquidez (días sin
  volumen): es una **característica**, no un bug — el sistema se niega a
  operar donde no se puede salir bien.
- Los titulares RSS pueden caerse; el sistema lo declara y pasa a sintéticos
  derivados de los datos.

## Estructura

```
app_dashboard.py   Dashboard Obsidian (grafo + variables + backtest + auditoría)
main.py            Cascada de 12 agentes (CLI) + event bus
config.py          Universo, umbrales, paleta
data/steward.py    Data Steward: 252 variables + snapshot.json
agents/            roles.py (7 cerebros LLM) · offline_brain.py · compliance.py
                   gemini_client.py (cuota gratuita) · news_fetch.py (RSS)
analytics/         indicators.py (40 técnicas) · microstructure.py (4 BVL)
backtest/engine.py Walk-forward mensual con fricción 1.6%
auditoria/         decisiones_auditoria.csv · eventos.jsonl (sinapsis)
tests/smoke_test.py
PROMPT_ANTIGRAVITY.md   Prompt maestro para el agente de Antigravity
AGENT_TASKS.md          Micro-tareas delegables
```

Stack 100% gratuito: **yfinance** (datos) · **Gemini Flash API** free tier
(cerebros) · **Streamlit + pyvis/vis.js** (grafo Obsidian) · **plotly**
(gráficos) · **feedparser** (RSS) · **Linear** free tier (Issues, opcional).
