# Enjambre BVL - POC de agentes autonomos (solo Gemini Flash, costo cero)

Enjambre de 5 agentes que conversan, se critican adversarialmente y deciden
COMPRAR / VENDER / HOLD sobre acciones de la Bolsa de Valores de Lima (BVL),
con trazabilidad completa (Linear + CSV) y backtest con comisiones realistas.

Disenado para construirse y correrse dentro de Google Antigravity (plan
gratuito) usando unicamente Gemini Flash. Cero tokens de pago: ni Claude,
ni Kimi, ni OpenRouter.

## Arquitectura (5 roles)

1. Data Steward (sin LLM): descarga tickers `.LM` con yfinance (ej. CREDITC1.LM),
   valida calidad y calcula RSI(14), MACD, SMA50/200. Si no hay red o la calidad
   es mala, genera datos sinteticos calibrados y lo DECLARA en el snapshot.
2. Technical Analyst (Gemini Flash): tesis tecnica solo desde el snapshot.
3. News Analyst (Gemini Flash): tesis contextual; sin noticias -> neutral declarado.
4. Adversarial Critic / Red Team (Gemini Flash): ataca ambas tesis y emite
   RTR score (robustez 0-100).
5. Portfolio Manager (Gemini Flash): decision final con guardrail HOLD por
   defecto tras 3 fallos.

Guardrails: maximo 2 rondas de debate, JSON estricto con validacion de esquema,
los agentes nunca inventan precios (solo leen el snapshot).

## Instalacion en Antigravity (dia 1, 15 minutos)

1. Instala Google Antigravity (gratis): https://antigravity.google
   Inicia sesion con tu cuenta Google (plan Free, cuota semanal).
2. Crea la carpeta del proyecto en tu maquina, por ejemplo:
   `C:\Users\yurrego\OneDrive - EFICITEC S.A.C\Documentos\quants-bvl`
   y descomprime este ZIP dentro.
3. Abre Antigravity -> Open Project / Abrir carpeta -> selecciona `quants-bvl`.
   El Agent Manager ya puede leer y editar el proyecto.
4. En la terminal integrada de Antigravity:
   ```
   python -m venv .venv
   .venv\Scripts\activate        # Windows
   pip install -r requirements.txt
   copy .env.example .env
   ```
5. Crea la clave gratuita de Gemini en https://aistudio.google.com/apikey,
   pegala en `.env` (GEMINI_API_KEY) y ajusta GEMINI_MODEL al Flash vigente
   en tu cuenta (el lineup cambia; revisa aistudio.google.com/docs/rate-limits).

## Correr

```
python main.py --offline     # demo completa sin gastar cuota (cerebro determinista)
python main.py               # 1 ciclo real de decision (~4 llamadas a Gemini Flash)
python demo_backtest.py      # backtest 3 anios con curva de equity + resumen JSON
```

Sin credenciales de Linear, la auditoria cae a `decisiones_auditoria.csv`.

## Presupuesto de cuota (costo cero)

- 1 ciclo de decision = 4 llamadas (Technical, News, Critic, PM) + reintentos
  acotados (max ~7 en el peor caso).
- 12 fechas de backtest en modo offline = 0 llamadas.
- La capa gratuita de la API Gemini tiene limites RPM/RPD por proyecto y el
  plan Free de Antigravity tiene cuota semanal: con 1 ciclo diario estas muy
  por debajo de ambos. GEMINI_MAX_CALLS corta el grifo si algo se descontrola.

## Como delegar el mantenimiento a Antigravity

El archivo AGENT_TASKS.md trae micro-tareas listas para pegar en el
Agent Manager de Antigravity (el agente trabaja con Gemini Flash de tu
plan gratuito y no gasta tus creditos de pago).

## Limites honestos

- El fallback sintetico sirve para probar la tuberia, NO para inferir
  rentabilidad real. Siempre queda declarado en el snapshot.
- El POC no ejecuta ordenes ni es asesoramiento financiero.
- Los tickers `.LM` distintos a CREDITC1.LM deben validarse en tu cuenta de
  Yahoo Finance; el indice de referencia es ^SPBL25PT.
