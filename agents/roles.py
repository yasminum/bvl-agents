"""Los 5 roles del enjambre. Cada funcion devuelve un dict estructurado.
Todos los roles LLM usan Gemini Flash (gratuito). El Data Steward no usa LLM.

Guardrails anti-alucinacion:
- Los agentes NUNCA inventan precios: solo leen el snapshot del Data Steward.
- Salida obligatoria en JSON con esquema; si no, ValueError -> reintento.
- El Portfolio Manager cae en HOLD por defecto tras N fallos.
"""

SCHEMA_TESIS = ('{"action": "COMPRAR|VENDER|HOLD", "confidence": 0-100, '
                '"key_levels": "soporte/resistencia observados", '
                '"rationale": "maximo 3 frases"}')
SCHEMA_CRITICA = ('{"attacks": ["ataque 1", "ataque 2"], '
                  '"weakest_point": "la debilidad mas grave", '
                  '"recommended_action": "COMPRAR|VENDER|HOLD", '
                  '"rtr_score": 0-100}')
SCHEMA_DECISION = ('{"action": "COMPRAR|VENDER|HOLD", "confidence": 0-100, '
                   '"justification": ["punto 1", "punto 2", "punto 3"]}')

SYSTEM_TECHNICAL = (
    "Eres un Technical Analyst senior especializado en la Bolsa de Valores de "
    "Lima (BVL). Solo usas los datos del SNAPSHOT que se te da. Nunca inventas "
    f"precios ni volumenes. Responde con JSON: {SCHEMA_TESIS}")

SYSTEM_NEWS = (
    "Eres un analista macro y de noticias del mercado peruano (precio del "
    "cobre, tipo de cambio PEN/USD, clima politico, resultados de empresas). "
    "Si el snapshot no contiene noticias concretas, declaralo y asigna "
    f"neutralidad. Nunca inventas hechos. Responde con JSON: {SCHEMA_TESIS}")

SYSTEM_CRITIC = (
    "Eres un gestor de riesgo adversarial (red team). Tu unico trabajo es "
    "DESTRUIR tesis debiles: falacias logicas, niveles ignorados, riesgo macro "
    "no cuantificado, exceso de confianza en un solo indicador. No edulcores. "
    f"Responde con JSON: {SCHEMA_CRITICA}")

SYSTEM_PM = (
    "Eres el Portfolio Manager final. Pesas las tesis y las criticas y emites "
    "UNA decision para la BVL. Si la evidencia es debil o contradictoria, HOLD. "
    "La BVL spot es poco liquida: prioriza no perder por comisiones. "
    f"Responde con JSON: {SCHEMA_DECISION}")


def technical_analyst(snapshot, client):
    user = f"SNAPSHOT:\n{snapshot}\n\nEmite tu tesis tecnica."
    return client.chat_json(SYSTEM_TECHNICAL, user)


def news_analyst(snapshot, client):
    user = f"SNAPSHOT:\n{snapshot}\n\nEmite tu tesis contextual (macro/noticias)."
    return client.chat_json(SYSTEM_NEWS, user)


def adversarial_critic(snapshot, tesis_tec, tesis_news, client):
    user = (f"SNAPSHOT:\n{snapshot}\n\nTESIS TECNICA:\n{tesis_tec}\n\n"
            f"TESIS CONTEXTUAL:\n{tesis_news}\n\nAtaca ambas tesis.")
    return client.chat_json(SYSTEM_CRITIC, user)


def portfolio_manager(snapshot, debate, client, retries=3):
    """Decision final con guardrail: si falla N veces -> HOLD por defecto."""
    debate_txt = "\n\n".join(f"[{rol.upper()}]\n{cuerpo}" for rol, cuerpo in debate)
    user = f"SNAPSHOT:\n{snapshot}\n\nDEBATE COMPLETO:\n{debate_txt}\n\nDecide."
    for _ in range(retries):
        try:
            decision = client.chat_json(SYSTEM_PM, user, retries=0)
            if not isinstance(decision, dict) or "action" not in decision:
                raise ValueError("JSON invalido o sin campo action")
            decision["_fallback"] = False
            return decision
        except (ValueError, TypeError, RuntimeError):
            continue
    return {"action": "HOLD", "confidence": 0,
            "justification": ["Guardrail: el Portfolio Manager no produjo una "
                              f"decision valida tras {retries} intentos; se "
                              "ejecuta HOLD por defecto."],
            "_fallback": True}
