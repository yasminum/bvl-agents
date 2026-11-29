"""Configuracion central del Enjambre BVL v3: 12 agentes, ~70 variables.

Todo gratuito: yfinance (datos), Gemini Flash (cerebros LLM), Streamlit (panel).
"""
import os

from dotenv import load_dotenv

load_dotenv()

# ------------------------- Universo BVL (Yahoo .LM) -------------------------
BVL_TICKERS = {
    "SCCO.LM": "Southern Copper (cobre)",
    "CREDITC1.LM": "Credicorp (financiero)",
    "BVN.LM": "Buenaventura (oro/plata)",
    "ALICORC1.LM": "Alicorp (consumo)",
    "BACKUSI1.LM": "Backus (consumo)",
}

# ------------------------- Macro (gratis via yfinance) ----------------------
# Nota: el indice S&P/BVL Lima 25 (^SPBL25PT) no siempre esta disponible en
# Yahoo; el steward construye un PROXY igual-ponderado con las 5 acciones.
MACRO_TICKERS = {
    "PEN=X": "USD/PEN (tipo de cambio)",
    "HG=F": "Cobre COMEX",
    "SI=F": "Plata",
    "GC=F": "Oro",
    "^GSPC": "S&P 500",
    "^VIX": "VIX (indice del miedo)",
    "EEM": "Emergentes (EEM)",
    "CL=F": "Petroleo WTI",
    "DX-Y.NYB": "Indice dolar (DXY)",
    "^TNX": "Treasury 10Y (%)",
}
BVL_INDEX = "^SPBL25PT"   # no se descarga: se usa proxy igual-ponderado
BENCHMARK_SXP = "^GSPC"   # beta global

# ------------------------- Costos y guardrails BVL --------------------------
COSTO_FRICCION_RT = 0.016     # 1.6% ida y vuelta (SAB + CAVALI + IGV + spread)
UMBRAL_CONVICCION = 25.0      # actuar solo si |score neto| supera 25 puntos
MULTIPLO_COSTO = 3.0          # retorno esperado > 3x costo de transaccion
MAX_POS_PCT = 20.0            # maximo 20% del portafolio por accion
MIN_ADV_SOLES = 50_000        # liquidez minima: S/ negociados por dia
MAX_SPREAD_PCT = 3.0          # spread proxy (Parkinson) maximo tolerable
MAX_DIAS_VOL_CERO = 20        # dias sin volumen tolerables en 60 sesiones
MIN_RTR = 40                  # RTR minimo para habilitar una accion

# ------------------------- Gemini Flash (capa gratuita) ---------------------
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
GEMINI_MAX_CALLS = int(os.getenv("GEMINI_MAX_CALLS", "200"))

# ------------------------- Paleta del grafo sinaptico ----------------------
NODE_COLORS = {
    "MERCADO": "#8b949e",
    "DATA_STEWARD": "#58a6ff",
    "TECHNICAL": "#3fb950",
    "QUANT_RISK": "#39c5cf",
    "MACRO": "#d29922",
    "NEWS": "#ff7b72",
    "SECTOR": "#bc8cff",
    "CRITIC": "#f85149",
    "COMPLIANCE": "#ffa657",
    "MEMORY": "#79c0ff",
    "PM": "#d2a8ff",
    "AUDIT": "#7ee787",
}
EDGE_COLORS = {"COMPRAR": "#3fb950", "VENDER": "#f85149",
               "HOLD": "#e3b341", "DATA": "#38bdf8", "VETO": "#f85149"}

NODO_LABELS = {
    "MERCADO": "MERCADO\n(yfinance)",
    "DATA_STEWARD": "DATA STEWARD\n(44 vars/accion)",
    "TECHNICAL": "TECHNICAL\nANALYST",
    "QUANT_RISK": "QUANT RISK\nANALYST",
    "MACRO": "MACRO\nANALYST",
    "NEWS": "NEWS &\nSENTIMENT",
    "SECTOR": "SECTOR\nSTRATEGIST",
    "CRITIC": "ADVERSARIAL\nCRITIC",
    "COMPLIANCE": "COMPLIANCE\nOFFICER",
    "MEMORY": "MEMORY\nBANK",
    "PM": "PORTFOLIO\nMANAGER",
    "AUDIT": "AUDIT\nARCHIVIST",
}

# ------------------------- Cascada (orden de la sinapsis) -------------------
ANALISTAS = ["TECHNICAL", "QUANT_RISK", "MACRO", "NEWS", "SECTOR"]
AGENTES = (["MERCADO", "DATA_STEWARD"] + ANALISTAS +
           ["CRITIC", "COMPLIANCE", "MEMORY", "PM", "AUDIT"])

PERIODO_DEFECTO = "3y"
SEEDS_JSON = 7  # posicion inicial de nodos del grafo (estetica Obsidian)
