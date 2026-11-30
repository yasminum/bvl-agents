"""Roles v3: 7 cerebros LLM (Gemini Flash) + fallback determinista por rol.

Reglas de oro (anti-alucinacion):
- Cada agente SOLO ve la seccion del snapshot que le corresponde.
- Debe citar >=3 variables con nombre y valor exactos del snapshot.
- Si Gemini falla en un analista, cae a su cerebro determinista (_fallback=True).
- El Portfolio Manager NO tiene fallback offline: su guardrail es HOLD.
"""
import json

from agents import offline_brain
from data import steward

SCHEMA_TESIS = ('{"action": "COMPRAR|VENDER|HOLD", "confidence": 0-100, '
                '"variables_clave": [{"variable": "nombre_exacto", '
                '"valor": "valor observado", "impacto": "explicacion breve"}], '
                '"rationale": "maximo 3 frases"}')
SCHEMA_CRITICA = ('{"ataques": [{"ataque": "texto", "variable": "nombre", '
                  '"severidad": 1-10}], "weakest_point": "texto", '
                  '"recommended_action": "COMPRAR|VENDER|HOLD", '
                  '"rtr_score": 0-100}')
SCHEMA_DECISION = ('{"decision_global": "COMPRAR|VENDER|HOLD", '
                   '"confianza": 0-100, "por_ticker": {"SCCO.LM": '
                   '{"action": "COMPRAR|VENDER|HOLD", "peso_pct": 0-20, '
                   '"confianza": 0-100}}, "justificacion": ["p1", "p2", "p3"]}')

ANTE = ("SOLO puedes citar variables que aparecen textualmente en el snapshot. "
        "Si un dato no esta, di que no esta. Cita al menos 3 variables con su "
        "valor exacto. Responde UNICAMENTE con JSON valido.")

SYSTEM_TECHNICAL = (
    "Eres un Technical Analyst senior de la Bolsa de Valores de Lima. Lees la "
    "matriz tecnica (osciladores, medias, MACD, Bollinger, y niveles armonicos "
    "de FIBONACCI: retrocesos 23.6%, 38.2%, 50%, Proporcion Aurea 61.8%, "
    "Golden Pocket 65%, 78.6%, soportes/resistencias armonicos, y POC de Pareto 80/20). "
    + ANTE + " Formato: " + SCHEMA_TESIS)

SYSTEM_QUANT = (
    "Eres un Quant de Riesgo. Tu mision es proteger el capital: volatilidad "
    "anualizada, VaR/CVaR historico, beta, sharpe, skew, kurtosis, drawdown, "
    "concentracion de volumen de PARETO (80/20 top20), spread Parkinson, "
    "illiquidez de Amihud y dias sin volumen (microestructura BVL). "
    + ANTE + " Formato: " + SCHEMA_TESIS)

SYSTEM_MACRO = (
    "Eres un Macro Strategist para Peru: cobre COMEX, plata, oro, S&P 500, "
    "VIX, EEM, WTI, DXY, Treasury 10Y, USD/PEN y el indice S&P/BVL Lima 25. "
    "Traduces el ciclo global a exposicion BVL. " + ANTE + " Formato: " +
    SCHEMA_TESIS)

SYSTEM_NEWS = (
    "Eres un analista de News & Sentiment del mercado peruano. Recibes "
    "titulares (RSS real o sinteticos declarados derivados de datos) y una "
    "polaridad calculada con lexicon. Si los titulares son sinteticos o no "
    "traen hechos verificables, tu confianza debe ser <= 55 y el impacto "
    "neutral. NUNCA inventes hechos. " + ANTE + " Formato: " + SCHEMA_TESIS)

SYSTEM_SECTOR = (
    "Eres un Sector Strategist de la BVL: rotacion mineria (SCCO, BVN) vs "
    "consumo (ALICORC1, BACKUSI1) vs financiero (CREDITC1). Comparas la fuerza "
    "relativa de cada accion contra su grupo y contra los commodities que "
    "gobiernan el bloque minero. " + ANTE + " Formato: " + SCHEMA_TESIS)

SYSTEM_CRITIC = (
    "Eres el Adversarial Critic (red team) del enjambre. Recibes las 5 tesis "
    "de los analistas y la matriz de riesgo completa. Tu trabajo es DESTRUIR "
    "la tesis mas debil con los numeros: iliquidez, dias sin volumen, "
    "friccion de costos round-trip, divergencias entre tesis, variables que "
    "nadie miro. No edulcores. " + ANTE + " Formato: " + SCHEMA_CRITICA)

SYSTEM_PM = (
    "Eres el Portfolio Manager. Recibes las 5 tesis, la critica adversarial "
    "(RTR), el dictamen de Compliance y la memoria de decisiones previas. "
    "Aplica principios de optimizacion multiobjetivo de 2.a Generacion (SPEA2 / Pareto Front): "
    "equilibra simultaneamente (1) Retorno esperado, (2) CVaR95 de cola y (3) Friccion de "
    "iliquidez de Amihud + comision SAB 0.5%. Evita soluciones dominadas. "
    "Emite UNA decision global y una por accion con pesos optimos de Pareto (max 20% cada una). "
    "La BVL es poco liquida: la friccion round-trip es "
    "1.6%, asi que la inaccion (HOLD) es el estado por defecto ante baja liquidez o debilidad. "
    "Si Compliance veto, no puedes COMPRAR. " + ANTE + " Formato: " +
    SCHEMA_DECISION)


def _seguro(rol, client, system, user, offline_fn):
    """Llama a Gemini Flash; si falla, cerebro determinista con _fallback."""
    if client is None:
        r = offline_fn()
        r["_fallback"] = False
        r["_modo"] = "offline"
        return r
    try:
        r = client.chat_json(system, user, agente=rol)
        r["_fallback"] = False
        r["_modo"] = "gemini-flash"
        return r
    except Exception as e:
        r = offline_fn()
        r["_fallback"] = True
        r["_error"] = f"{type(e).__name__}: {e}"
        r["_modo"] = "fallback-determinista"
        return r


def technical(snapshot, client=None):
    user = (steward.meta_linea(snapshot) + "\n\nMATRIZ TECNICA:\n" +
            steward.tabla_tecnica(snapshot) +
            "\n\nEmite tu tesis tecnica global.")
    return _seguro("TECHNICAL", client, SYSTEM_TECHNICAL, user,
                   lambda: offline_brain.technical(snapshot))


def quant_risk(snapshot, client=None):
    user = (steward.meta_linea(snapshot) + "\n\nMATRIZ DE RIESGO Y "
            "MICROESTRUCTURA:\n" + steward.tabla_riesgo(snapshot) +
            "\n\nRIESGO PORTAFOLIO:\n" + steward.bloque_riesgo(snapshot) +
            "\n\nEmite tu dictamen de riesgo.")
    return _seguro("QUANT_RISK", client, SYSTEM_QUANT, user,
                   lambda: offline_brain.quant_risk(snapshot))


def macro(snapshot, client=None):
    user = (steward.meta_linea(snapshot) + "\n\nBLOQUE MACRO (22 variables):\n" +
            steward.bloque_macro(snapshot) +
            "\n\nTraduce el ciclo a exposicion BVL.")
    return _seguro("MACRO", client, SYSTEM_MACRO, user,
                   lambda: offline_brain.macro(snapshot))


def news(snapshot, client=None):
    user = (steward.meta_linea(snapshot) + "\n\nPANEL DE NOTICIAS:\n" +
            steward.bloque_noticias(snapshot) +
            "\n\nEmite tu lectura de sentimiento.")
    return _seguro("NEWS", client, SYSTEM_NEWS, user,
                   lambda: offline_brain.news(snapshot))


def sector(snapshot, client=None):
    user = (steward.meta_linea(snapshot) + "\n\nFUERZA RELATIVA SECTORIAL:\n" +
            steward.bloque_sector(snapshot) +
            "\n\nEmite tu tesis de rotacion sectorial.")
    return _seguro("SECTOR", client, SYSTEM_SECTOR, user,
                   lambda: offline_brain.sector(snapshot))


def adversarial_critic(snapshot, tesis, client=None):
    debate = "\n\n".join(
        f"[{rol.upper()}] {json.dumps(t, ensure_ascii=False)[:1200]}"
        for rol, t in tesis.items())
    user = (steward.meta_linea(snapshot) + "\n\nTESIS DE LOS 5 ANALISTAS:\n" +
            debate + "\n\nMATRIZ DE RIESGO:\n" +
            steward.tabla_riesgo(snapshot) +
            "\n\nRIEGO PORTAFOLIO:\n" + steward.bloque_riesgo(snapshot) +
            "\n\nAtaca la tesis mas debil. Se cruel con los numeros.")
    return _seguro("CRITIC", client, SYSTEM_CRITIC, user,
                   lambda: offline_brain.critic(snapshot, tesis))


def portfolio_manager(snapshot, tesis, critic_o, compliance, memoria,
                      client=None, retries=3):
    """Decision final anclada a SPEA2 + enforcement programatico de VETO Compliance."""
    spea2_anchor = offline_brain.pm(snapshot, tesis, critic_o, compliance, memoria)
    if client is None:
        spea2_anchor["_fallback"] = False
        spea2_anchor["_modo"] = "offline"
        return spea2_anchor
    debate = "\n\n".join(
        f"[{rol.upper()}] {json.dumps(t, ensure_ascii=False)[:900]}"
        for rol, t in tesis.items())
    user = (steward.meta_linea(snapshot) + "\n\nTESIS (5 analistas):\n" +
            debate + "\n\nCRITICA ADVERSARIAL:\n" +
            json.dumps(critic_o, ensure_ascii=False)[:1200] +
            "\n\nCOMPLIANCE (obligatorio):\n" +
            json.dumps(compliance, ensure_ascii=False)[:1200] +
            "\n\nOPTIMIZACION MULTIOBJETIVO SPEA2 (pesos de referencia en Frontera de Pareto):\n" +
            json.dumps(spea2_anchor.get("por_ticker", {}), ensure_ascii=False)[:900] +
            "\n\nMEMORIA:\n" + steward.bloque_memoria(snapshot) +
            "\n\nRIESGO:\n" + steward.bloque_riesgo(snapshot) +
            "\n\nEmite la decision final global y por accion.")
    for _ in range(retries):
        try:
            d = client.chat_json(SYSTEM_PM, user, agente="PM")
            if not isinstance(d, dict) or "decision_global" not in d:
                raise ValueError("JSON sin decision_global")
            # Enforcement programatico irrompible: si Compliance veto, prohibido COMPRAR
            if not compliance.get("aprobado", False):
                if d.get("decision_global") == "COMPRAR":
                    d["decision_global"] = "HOLD"
                for tk, tk_d in (d.get("por_ticker") or {}).items():
                    if isinstance(tk_d, dict) and tk_d.get("action") == "COMPRAR":
                        tk_d["action"] = "HOLD"
                        tk_d["peso_pct"] = 0
            # Acotar todo peso_pct al tope institucional (20%)
            for tk, tk_d in (d.get("por_ticker") or {}).items():
                if isinstance(tk_d, dict):
                    if tk_d.get("action") == "HOLD":
                        tk_d["peso_pct"] = 0
                    else:
                        tk_d["peso_pct"] = min(config.MAX_POS_PCT, max(0, int(tk_d.get("peso_pct") or 0)))
            d["_fallback"] = False
            d["_modo"] = "gemini-flash"
            return d
        except Exception:
            continue
    return {"decision_global": "HOLD", "confianza": 0,
            "por_ticker": {t: {"action": "HOLD", "peso_pct": 0,
                               "confianza": 0}
                           for t in snapshot["tickers"]},
            "justificacion": [f"Guardrail: el Portfolio Manager no produjo "
                              f"JSON valido tras {retries} intentos; se ejecuta "
                              f"HOLD por defecto."],
            "_fallback": True, "_modo": "guardrail-hold"}
