# PROMPT MAESTRO PARA ANTIGRAVITY (versión gratuita)

Copia y pega TODO este prompt en el panel de agentes de Antigravity, con la
carpeta de este proyecto abierta como workspace. Su agente gratuito (Gemini
Flash) puede ejecutarlo completo sin gastar tus modelos de pago.

---

Actúa como ingeniero de un equipo quant. En esta carpeta tienes el proyecto
"Enjambre Sináptico BVL v3": 12 agentes autónomos que deciden COMPRAR / VENDER
/HOLD sobre la Bolsa de Valores de Lima con ~252 variables, un grafo Obsidian
en Streamlit y costo de LLM S/ 0.00 (solo Gemini Flash gratuito).

Ejecuta estos pasos EN ORDEN y muéstrame el resultado de cada uno:

1. ENTORNO: crea `.venv` con `py -3 -m venv .venv` e instala
   `requirements.txt`. No instales nada fuera del venv.
2. CLAVE: verifica que exista `.env` (copia de `.env.example`) con
   `GEMINI_API_KEY`. La clave es gratuita en aistudio.google.com/apikey.
   Verifica además el nombre del modelo Flash vigente con
   `curl "https://generativelanguage.googleapis.com/v1beta/models?key=$GEMINI_API_KEY"`
   y actualiza `GEMINI_MODEL` en `.env` si hace falta.
3. SMOKE TEST: corre `.venv\Scripts\python tests\smoke_test.py`. Debe terminar
   con "SMOKE TEST COMPLETO". Si falla, arregla el error y vuelve a correr.
4. CASCADA OFFLINE: corre `.venv\Scripts\python main.py --offline` y muestra
   la decisión final y las 5 filas por acción.
5. CASCADA EN VIVO: corre `.venv\Scripts\python main.py --live` (7 llamadas a
   la capa gratuita). Muestra la decisión, el RTR del crítico y si Compliance
   vetó. Si sale HTTP 429, espera un minuto y reintenta una sola vez.
6. DASHBOARD: lanza `.venv\Scripts\streamlit run app_dashboard.py`, abre
   http://localhost:8501, pulsa "Reproducir Última Cascada" y dime si los 12
   nodos, las sinapsis con etiquetas (VENDER/HOLD/RTR/VETO) y las tarjetas de
   abajo se ven bien. Arregla cualquier error visual que encuentres.
7. GIT: prepara el commit del proyecto hacia
   https://github.com/yasminum/bvl-agents :
   `git init && git add . && git commit -m "Enjambre BVL v3" && git branch -M main`
   `git remote add origin https://github.com/yasminum/bvl-agents.git`
   `git push -u origin main` (si el repo remoto ya tiene archivos:
   `git pull origin main --allow-unrelated-histitories` antes del push).
8. VERIFICA antes de pushear que `.env` NO está incluido (`git status` no debe
   listar `.env`; `.gitignore` ya lo excluye). Nunca subas claves a GitHub.

REGLAS FIJAS:
- No cambies la arquitectura de la cascada ni los guardrails (HOLD por
  defecto, veto de Compliance, umbral de fricción 3x).
- No uses ningún modelo de pago: solo Gemini Flash vía la API gratuita.
- Todo número que muestres debe salir de `data/snapshot.json`,
  `auditoria/decisiones_auditoria.csv` o `auditoria/eventos.jsonl`.
- Si un paso falla dos veces, detente y muéstrame el error completo.

MEJORAS OPCIONALES (solo si los pasos 1-8 pasaron y sobra tiempo):
a) Añade un walk-forward semanal al backtest además del mensual.
b) Añade 2 acciones más del selectivo BVL al universo (config.py) y re-corre
   el smoke test para validar que las 44 variables por acción se calculan.
c) Graba un video de 60 s de la demo: modo offline, "Reproducir Última
   Cascada", y muestra la pestaña "Impacto en la decisión".
