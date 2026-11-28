"""News & Sentiment: titulares RSS gratuitos de prensa economica peruana.

Fuentes candidatas (todas gratuitas): gestion.pe, elcomercio.pe, bvl.com.pe.
Si la red falla, genera titulares SINTETICOS derivados de los datos reales del
snapshot (declarados como sinteticos) para que el agente nunca invente hechos.
"""
import re

CATEGORIAS = {
    "mineria": ["cobre", "mineria", "mina", "buenaventura", "southern",
                "volcan", "antamina", "oro", "plata"],
    "finanzas": ["credicorp", "bcps", "bcp", "banco", "tipo de cambio",
                 "sunat", "reserva", "bcrp", "inflacion"],
    "consumo": ["alicorp", "backus", "consumo", "retail", "inretail",
                "venta", "pbi"],
    "politica": ["congreso", "presidente", "elecciones", "ministerio",
                 "gobierno", "proyecto"],
    "mercado": ["bvl", "bolsa", "acciones", "investors", "rating",
                "moodys", "sp"],
}

FEEDS = [
    "https://gestion.pe/rss/economia",
    "https://elcomercio.pe/economia/rss",
    "https://www.bvl.com.pe/rss/noticias",
]


def _clasificar(texto):
    texto = (texto or "").lower()
    for cat, palabras in CATEGORIAS.items():
        if any(p in texto for p in palabras):
            return cat
    return "otros"


def fetch_headlines(max_n=10, timeout=5):
    """Intenta RSS reales. Devuelve (titulares, fuente). Si falla -> ([], None)."""
    try:
        import feedparser
        import requests
    except ImportError:
        return [], None
    for url in FEEDS:
        try:
            r = requests.get(url, timeout=timeout,
                             headers={"User-Agent": "Mozilla/5.0 bvl-agents"})
            if r.status_code != 200:
                continue
            feed = feedparser.parse(r.content)
            items = feed.entries[:max_n]
            if not items:
                continue
            return ([{"titulo": e.get("title", "").strip(),
                      "fuente": url.split("/")[2],
                      "categoria": _clasificar(e.get("title", ""))}
                     for e in items if e.get("title")], url.split("/")[2])
        except Exception:
            continue
    return [], None


def synthetic_headlines(macro, tickers):
    """Titulares declarados SINTETICOS, derivados de datos REALES del snapshot.

    Nunca afirma hechos politicos: solo describe lo que los numeros dicen.
    """
    out = []
    cobre = macro.get("cobre_var_1m")
    if cobre is not None:
        direccion = "avanza" if cobre > 0 else "retrocede"
        out.append({"titulo": f"[SINTETICO-DATO] El cobre {direccion} "
                              f"{abs(cobre):.1f}% en el mes (COMEX)",
                    "fuente": "snapshot", "categoria": "mineria"})
    pen = macro.get("usdpen_var_1m")
    if pen is not None:
        out.append({"titulo": f"[SINTETICO-DATO] El tipo de cambio USD/PEN "
                              f"se mueve {pen:+.1f}% en el mes",
                    "fuente": "snapshot", "categoria": "finanzas"})
    spx = macro.get("spx_var_1m")
    if spx is not None:
        out.append({"titulo": f"[SINTETICO-DATO] El S&P 500 vario "
                              f"{spx:+.1f}% en el mes", "fuente": "snapshot",
                    "categoria": "mercado"})
    vix = macro.get("vix")
    if vix is not None:
        estado = "miedo elevado" if vix > 25 else "calma relativa" if vix < 18 \
            else "neutralidad"
        out.append({"titulo": f"[SINTETICO-DATO] VIX en {vix:.0f}: "
                              f"{estado} en mercados globales",
                    "fuente": "snapshot", "categoria": "mercado"})
    # mejor y peor accion del mes
    if tickers:
        ranked = sorted(((t, m.get("roc_1m") or 0) for t, m in tickers.items()),
                        key=lambda x: x[1])
        peor, rp = ranked[0]
        mejor, rm = ranked[-1]
        out.append({"titulo": f"[SINTETICO-DATO] {mejor} lidera el mes con "
                              f"{rm:+.1f}%", "fuente": "snapshot",
                    "categoria": "mercado"})
        out.append({"titulo": f"[SINTETICO-DATO] {peor} cae "
                              f"{rp:+.1f}% en el mes",
                    "fuente": "snapshot", "categoria": "mercado"})
    return out


def polaridad_simple(titulares):
    """Polaridad -100..+100 con lexicon economico simple (0 llamadas LLM)."""
    positivas = ["avanza", "sube", "avance", "lidera", "gana", "crece",
                 "record", "mejora", "alza"]
    negativas = ["retrocede", "cae", "baja", "perdida", "riesgo", "caida",
                 "desplome", "protesta", "conflicto", "crisis"]
    if not titulares:
        return 0.0
    score = 0
    for h in titulares:
        t = (h.get("titulo") or "").lower()
        score += sum(1 for p in positivas if p in t)
        score -= sum(1 for n in negativas if n in t)
    return max(-100.0, min(100.0, 100.0 * score / max(1, len(titulares) * 2)))


def construir_sentimiento(macro, tickers):
    """Pipeline completo del agente NEWS (sin LLM): noticias + polaridad."""
    titulares, fuente = fetch_headlines()
    sintetico = False
    if not titulares:
        titulares = synthetic_headlines(macro, tickers)
        fuente = "sintetico-derivado-de-datos"
        sintetico = True
    conteo = {}
    for h in titulares:
        conteo[h["categoria"]] = conteo.get(h["categoria"], 0) + 1
    return {
        "n_titulares": len(titulares),
        "fuente": fuente,
        "es_sintetico": sintetico,
        "polaridad_lexicon": round(polaridad_simple(titulares), 1),
        "categorias": conteo,
        "titulares": titulares[:10],
    }


def limpiar(texto, max_len=140):
    return re.sub(r"\s+", " ", (texto or ""))[:max_len]
