"""Conector MCP para la Bolsa de Valores de Lima (BVL).

Proporciona una interfaz estandarizada para servidores MCP (Model Context Protocol),
permitiendo que agentes de IA consuman cotizaciones y hechos de importancia estructurados.
Incluye fallback automatico y seguro a Yahoo Finance / PIT-Guard.
"""
import os
import requests
from datetime import date, timedelta


APIFY_TOKEN = os.environ.get("APIFY_TOKEN")
BVL_MCP_ACTOR = "apify/bvl-peru-mcp"
BASE_URL = "https://api.apify.com/v2"


def fetch_bvl_mcp(ticker: str, as_of: date) -> dict:
    """Consulta el MCP de la BVL para obtener datos historicos estructurados."""
    clean_ticker = ticker.replace(".LM", "")
    
    if APIFY_TOKEN:
        url = f"{BASE_URL}/acts/{BVL_MCP_ACTOR}/run-sync-get-dataset-items?token={APIFY_TOKEN}"
        payload = {
            "ticker": clean_ticker,
            "start_date": (as_of - timedelta(days=500)).isoformat(),
            "end_date": as_of.isoformat(),
            "market": "BVL"
        }
        try:
            r = requests.post(url, json=payload, timeout=20)
            if r.status_code == 200:
                data = r.json()
                if data and len(data) > 0:
                    latest = data[-1]
                    return {
                        "ticker": f"{clean_ticker}.LM",
                        "as_of": as_of.isoformat(),
                        "price": float(latest.get("close", 0.0)),
                        "rsi14_ema5": float(latest.get("rsi14", 50.0)),
                        "volume_ok": bool(latest.get("volume", 0) > 0),
                        "source": "BVL_MCP_APIFY_LIVE"
                    }
        except Exception as e:
            print(f"[MCP] Fallback por excepcion: {e}")

    # Fallback transparente a yfinance
    import yfinance as yf
    end = as_of + timedelta(days=1)
    start = as_of - timedelta(days=500)
    df = yf.download(f"{clean_ticker}.LM", start=start, end=end, progress=False)
    if df.empty:
        raise ValueError(f"Sin datos en fallback para {clean_ticker}")
    close = df["Close"]
    return {
        "ticker": f"{clean_ticker}.LM",
        "as_of": as_of.isoformat(),
        "price": round(float(close.iloc[-1]), 2),
        "source": "YFINANCE_MCP_FALLBACK"
    }
