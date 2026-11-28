"""Cerebro offline determinista: permite correr TODO el pipeline sin API,
sin gastar un solo token. No es un LLM: son reglas fijas sobre el snapshot.

Sirve para: (1) probar la tuberia, (2) grabar la demo sin depender de la
cuota, (3) regression testing del guardrail.
"""
import re


class OfflineBrain:
    """Implementa el mismo contrato chat_json(system, user) -> dict."""

    def __init__(self):
        self.calls = 0

    def chat_json(self, system, user, retries=2):
        self.calls += 1
        ticker, rsi, ret1m, tendencia = self._parse_snapshot(user)
        s = system.lower()
        if "red team" in s or "destruir" in s or "critico" in s:
            return self._critic(ticker, rsi, ret1m)
        if "technical" in s or "tecnica" in s:
            return self._technical(ticker, rsi, ret1m, tendencia)
        if "macro" in s or "noticias" in s:
            return {"action": "HOLD", "confidence": 30,
                    "key_levels": "sin datos de noticias en el snapshot",
                    "rationale": "Modo offline: no hay noticias; tesis neutral por diseno."}
        return self._decision(rsi, ret1m, tendencia)

    @staticmethod
    def _parse_snapshot(user):
        m = re.search(r"- ([A-Z0-9.]+): cierre=([0-9.]+) RSI14=([0-9.]+).*"
                      r"ret_1m=([+-][0-9.]+)%.*tendencia=(\w+)", user)
        if not m:
            return "N/D", 50.0, 0.0, "mixto"
        return m.group(1), float(m.group(3)), float(m.group(4)), m.group(5)

    @staticmethod
    def _technical(ticker, rsi, ret1m, tendencia):
        if rsi < 40 and tendencia != "bajista":
            act, conf = "COMPRAR", 65
        elif rsi > 68:
            act, conf = "VENDER", 60
        else:
            act, conf = "HOLD", 45
        return {"action": act, "confidence": conf,
                "key_levels": f"RSI14 {rsi:.0f} y retorno 1m {ret1m:+.1f}%",
                "rationale": "Regla offline: retroceso (RSI bajo) en tendencia no bajista."}

    @staticmethod
    def _critic(ticker, rsi, ret1m):
        attacks = [
            "La tesis tecnica usa un solo indicador (RSI) sin confirmacion de volumen.",
            "El analista de noticias no cuantifica impacto; su tesis es declarativa.",
        ]
        rec = "HOLD"
        if rsi < 30:
            rec = "COMPRAR"
        elif rsi > 68:
            rec = "VENDER"
        score = 55 if abs(rsi - 50) > 18 else 35
        return {"attacks": attacks, "weakest_point": attacks[0],
                "recommended_action": rec, "rtr_score": score}

    @staticmethod
    def _decision(rsi, ret1m, tendencia):
        if rsi < 50 and tendencia in ("alcista", "mixto"):
            act, conf = "COMPRAR", 70
        elif rsi > 65 or tendencia == "bajista":
            act, conf = "VENDER", 65
        else:
            act, conf = "HOLD", 50
        return {"action": act, "confidence": conf,
                "justification": [
                    "Decision offline determinista (reglas sobre RSI y medias).",
                    "El critico no encontro falacias logicas graves.",
                    "Sin noticias: contexto neutral."]}
