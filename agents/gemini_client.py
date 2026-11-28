"""Cliente Gemini Flash via la API gratuita de Google AI Studio.

Diseno para costo cero:
- Usa la capa gratuita de la API de Gemini (modelo Flash configurable en .env).
- Respeta un presupuesto de llamadas por ejecucion (GEMINI_MAX_CALLS) para no
  quemar la cuota diaria/semanal gratuita.
- JSON mode nativo (responseMimeType=application/json) + extraccion tolerante.
- Sin dependencias externas (urllib), para que Antigravity no instale nada raro.

Si no hay clave, si se agota el presupuesto o si el modelo devuelve basura,
el error sube y el Portfolio Manager cae en HOLD por defecto (guardrail).
"""
import json
import os
import re
import urllib.error
import urllib.request

API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"

# Contabilidad de la capa gratuita: llamadas y tokens por agente.
LEDGER = []


def _default_model():
    """El lineup de modelos Flash cambia; el modelo se define en .env.

    Setea en .env el Flash vigente en tu cuenta (Antigravity o AI Studio).
    Verifica el liston vigente en aistudio.google.com/docs/rate-limits antes
    de correr por primera vez.
    """
    return os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class GeminiClient:
    def __init__(self, api_key=None, model=None, max_calls=None):
        self.api_key = api_key or os.getenv("GEMINI_API_KEY", "")
        self.model = model or _default_model()
        self.max_calls = max_calls or int(os.getenv("GEMINI_MAX_CALLS", "200"))
        self.calls = 0

    def chat_json(self, system, user, retries=2, agente="?"):
        """Devuelve un dict. Lanza ValueError/RuntimeError si no hay JSON valido."""
        last_err = None
        for _ in range(retries + 1):
            if self.calls >= self.max_calls:
                raise RuntimeError("presupuesto de llamadas agotado (GEMINI_MAX_CALLS)")
            try:
                raw, uso = self._post(system, user)
                LEDGER.append({"agente": agente, "modelo": self.model,
                                **uso, "llamadas": 1})
                data = extract_json(raw)
                if not isinstance(data, dict):
                    raise ValueError("la respuesta no es un objeto JSON")
                return data
            except (ValueError, RuntimeError) as e:
                last_err = e
        raise ValueError(f"sin JSON valido tras {retries + 1} intentos: {last_err}")

    def _post(self, system, user):
        if not self.api_key:
            raise RuntimeError("GEMINI_API_KEY no configurada (copia .env.example a .env)")
        url = f"{API_BASE}/{self.model}:generateContent?key={self.api_key}"
        payload = {
            "systemInstruction": {"parts": [
                {"text": system + " Responde UNICAMENTE con JSON valido, sin texto adicional."}
            ]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": 0.2,
                "responseMimeType": "application/json",
                "maxOutputTokens": 4096,
            },
        }
        req = urllib.request.Request(
            url, data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                body = json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429:
                raise RuntimeError("cuota gratuita agotada (HTTP 429)")
            raise RuntimeError(f"HTTP {e.code} llamando a Gemini")
        um = body.get("usageMetadata", {})
        uso = {"tokens_entrada": um.get("promptTokenCount", 0),
               "tokens_salida": um.get("candidatesTokenCount", 0),
               "tokens_totales": um.get("totalTokenCount", 0)}
        try:
            return body["candidates"][0]["content"]["parts"][0]["text"], uso
        except (KeyError, IndexError):
            raise ValueError("respuesta sin texto util")


def extract_json(text):
    """Extrae el primer objeto JSON de una respuesta, tolerando fences de markdown."""
    text = (text or "").strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    if fence:
        return json.loads(fence.group(1))
    start, depth, in_str = -1, 0, False
    for i, ch in enumerate(text):
        if ch == '"' and i > 0 and text[i - 1] != "\\":
            in_str = not in_str
        if in_str:
            continue
        if ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0 and start >= 0:
                return json.loads(text[start:i + 1])
    raise ValueError("no se encontro JSON en la respuesta")


def make_clients(offline=False):
    """Factory: un cliente por rol. En offline se usan reglas deterministicas."""
    if offline:
        from agents.offline_brain import OfflineBrain
        return {"analyst": OfflineBrain(), "news": OfflineBrain(),
                "critic": OfflineBrain(), "decision": OfflineBrain()}
    return {rol: GeminiClient() for rol in ("analyst", "news", "critic", "decision")}
