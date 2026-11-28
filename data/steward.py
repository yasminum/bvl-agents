"""Data Steward v3: el UNICO modulo que toca los datos.

Descarga la BVL (tickers .LM, OHLCV) + 11 series macro, calcula ~71 variables
(38 por accion x 5 acciones + contexto macro/sentimiento/riesgo/memoria) y
construye el snapshot que los agentes LLM SOLO LEEN (guardrail
anti-alucinacion). Si la red falla, genera sintetico DECLARADO.
"""
import json
import os
from datetime import datetime

import numpy as np
import pandas as pd

import config
from agents import news_fetch
from analytics import indicators as ind
from analytics import microstructure as micro

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")


# ----------------------------- Descarga --------------------------------------
def fetch_bvl_ohlcv(tickers=None, period=None):
    """OHLCV por ticker BVL. Devuelve (dict[ticker -> df], calidad dict)."""
    import yfinance as yf
    tickers = tickers or list(config.BVL_TICKERS)
    period = period or config.PERIODO_DEFECTO
    raw = yf.download(tickers, period=period, auto_adjust=True, progress=False,
                      group_by="ticker", threads=True)
    out, calidad = {}, {}
    for t in tickers:
        try:
            df = raw[t].dropna(subset=["Close"]) if isinstance(
                raw.columns, pd.MultiIndex) else raw
        except (KeyError, TypeError):
            df = pd.DataFrame()
        if df.empty or len(df) < 60:
            out[t], calidad[t] = pd.DataFrame(), 0.0
            continue
        for col in ("Open", "High", "Low", "Close", "Volume"):
            if col not in df.columns:
                df[col] = df["Close"]
        out[t] = df[["Open", "High", "Low", "Close", "Volume"]]
        completitud = 1 - df["Close"].isna().mean()
        volumen_activo = 1 - (df["Volume"] <= 0).mean()
        calidad[t] = round(min(completitud, volumen_activo), 3)
    return out, calidad


def fetch_macro():
    """Series macro gratuitas. Devuelve dict[nombre -> Series Close] (+SPX)."""
    import yfinance as yf
    nombres = dict(config.MACRO_TICKERS)
    raw = yf.download(list(nombres), period=config.PERIODO_DEFECTO,
                      auto_adjust=True, progress=False, threads=True)
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else \
        raw.to_frame() if not isinstance(raw, pd.DataFrame) else raw
    out = {}
    for t in nombres:
        try:
            s = close[t].dropna()
            if len(s) > 0:
                out[t] = s
        except (KeyError, TypeError):
            continue
    return out


def proxy_indice_bvl(bvl_data):
    """Indice BVL proxy: nivel igual-ponderado de las acciones descargadas.
    (El ^SPBL25PT real no siempre existe en Yahoo; esto es transparente.)"""
    closes = pd.DataFrame({t: d["Close"] for t, d in bvl_data.items()
                           if not d.empty}).dropna(how="all")
    if closes.empty:
        return None
    rets = closes.pct_change(fill_method=None).mean(axis=1).fillna(0)
    return (1 + rets).cumprod() * 1000


# ----------------------------- Sintetico declarado ---------------------------
def make_synthetic_ohlcv(tickers=None, days=520, seed=42):
    """GBM + microestructura BVL realista (dias sin volumen, rangos H-L).

    Escenario de ESTRES declarado, no una estimacion de retorno.
    """
    rng = np.random.default_rng(seed)
    tickers = tickers or list(config.BVL_TICKERS)
    fechas = pd.bdate_range(end=pd.Timestamp.today(), periods=days)
    out, calidad = {}, {}
    for t in tickers:
        mu, sg = 0.05 / 252, 0.24 / np.sqrt(252)
        r = rng.normal(mu, sg, days)
        close = 100 * np.exp(np.cumsum(r))
        open_ = np.roll(close, 1) * (1 + rng.normal(0, 0.004, days))
        open_[0] = close[0]
        hi = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.008, days)))
        lo = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.008, days)))
        vol = rng.lognormal(mean=13.0, sigma=0.9, size=days)
        vol[rng.random(days) < 0.15] = 0          # BVL: sesiones sin negocio
        out[t] = pd.DataFrame(
            {"Open": open_, "High": hi, "Low": lo, "Close": close,
             "Volume": vol}, index=fechas)
        calidad[t] = 0.85
    return out, calidad


# ----------------------------- Bloques del snapshot ---------------------------
def _bloque_macro(series, bvl_proxy=None):
    """22 variables macro desde las series descargadas."""
    def var(t, n=21):
        s = series.get(t)
        if s is None or len(s) < n + 5:
            return None
        return round(float(s.pct_change(n).iloc[-1] * 100), 1)

    def nivel(t):
        s = series.get(t)
        return round(float(s.iloc[-1]), 2) if s is not None and len(s) else None

    vix = nivel("^VIX")
    regimen = ("calma" if (vix or 20) < 18 else
               "estres" if (vix or 20) > 25 else "neutral")
    def var_proxy(n):
        if bvl_proxy is None or len(bvl_proxy) < n + 5:
            return None
        return round(float(bvl_proxy.pct_change(n).iloc[-1] * 100), 1)
    cobre = series.get("HG=F")
    m = {
        "usdpen": nivel("PEN=X"), "usdpen_var_1m": var("PEN=X"),
        "usdpen_var_3m": var("PEN=X", 63),
        "cobre": nivel("HG=F"), "cobre_var_1m": var("HG=F"),
        "cobre_var_3m": var("HG=F", 63), "cobre_var_6m": var("HG=F", 126),
        "cobre_rsi14": round(float(ind.rsi(cobre).iloc[-1]), 1)
        if cobre is not None and len(cobre) > 30 else None,
        "plata_var_1m": var("SI=F"), "oro_var_1m": var("GC=F"),
        "spx": nivel("^GSPC"), "spx_var_1m": var("^GSPC"),
        "spx_rsi14": round(float(ind.rsi(series["^GSPC"]).iloc[-1]), 1)
        if "^GSPC" in series and len(series["^GSPC"]) > 30 else None,
        "vix": vix, "vix_regimen": regimen,
        "eem_var_1m": var("EEM"), "wti_var_1m": var("CL=F"),
        "dxy_var_1m": var("DX-Y.NYB"), "us10y_nivel": nivel("^TNX"),
        "bvl_idx_var_1m": var_proxy(21),
        "bvl_idx_var_3m": var_proxy(63),
    }
    r52 = cobre.tail(252) if cobre is not None else None
    m["cobre_pos_52s"] = round(float((cobre.iloc[-1] - r52.min()) /
                                     (r52.max() - r52.min()) * 100), 1) \
        if r52 is not None and len(r52) > 100 and r52.max() > r52.min() else None
    return m


def _bloque_riesgo(bvl_data, macro_series):
    """6 variables de riesgo a nivel portafolio (igual ponderado)."""
    closes = pd.DataFrame({t: d["Close"] for t, d in bvl_data.items()
                            if not d.empty})
    rets = closes.pct_change(fill_method=None).dropna(how="all").tail(252)
    port = rets.mean(axis=1)
    var95, cvar95 = ind.var_cvar_historico(port)
    w = np.array([1 / len(closes.columns)] * len(closes.columns))
    return {
        "var95_1d_pct": round(var95, 2) if var95 is not None else None,
        "cvar95_1d_pct": round(cvar95, 2) if cvar95 is not None else None,
        "costo_friccion_rt_pct": round(config.COSTO_FRICCION_RT * 100, 2),
        "umbral_3x_costo_pct": round(
            config.COSTO_FRICCION_RT * config.MULTIPLO_COSTO * 100, 1),
        "herfindahl_portafolio": round(float((w ** 2).sum()), 3),
        "max_pos_pct_por_accion": config.MAX_POS_PCT,
    }


def _bloque_memoria(csv_path="auditoria/decisiones_auditoria.csv"):
    base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(base, csv_path)
    if not os.path.exists(path):
        return {"n_decisiones_previas": 0, "ultima_decision": None,
                "ultima_confianza": None, "nota": "sin historial: primera ejecucion"}
    try:
        df = pd.read_csv(path)
        ult = df.iloc[-1]
        return {"n_decisiones_previas": int(len(df)),
                "ultima_decision": str(ult.get("decision_global")),
                "ultima_confianza": float(ult.get("confianza", 0)),
                "nota": "contexto inyectado al Portfolio Manager"}
    except Exception:
        return {"n_decisiones_previas": 0, "ultima_decision": None,
                "ultima_confianza": None, "nota": "csv ilegible"}


# ----------------------------- Snapshot completo -----------------------------
def build_snapshot(tickers=None, period=None, allow_synthetic=True):
    """Devuelve (snapshot_dict, texto_para_llm_ready_por_rol_separado)."""
    fuente_bvl, sintetico = "yfinance (.LM) REAL", False
    try:
        bvl_data, calidad = fetch_bvl_ohlcv(tickers, period)
        if not bvl_data or all(d.empty for d in bvl_data.values()):
            raise ValueError("sin datos BVL utilizables")
    except Exception as e:
        if not allow_synthetic:
            raise
        bvl_data, calidad = make_synthetic_ohlcv(tickers)
        fuente_bvl, sintetico = f"SINTETICO DECLARADO ({type(e).__name__})", True

    try:
        macro_series = fetch_macro()
        fuente_macro = "yfinance REAL"
    except Exception:
        macro_series, fuente_macro = {}, "no disponible"
    bvl_proxy = proxy_indice_bvl(bvl_data)

    macro = _bloque_macro(macro_series, bvl_proxy)
    riesgo = _bloque_riesgo(bvl_data, macro_series)

    # --- 38 variables por accion ---
    cobre_s = macro_series.get("HG=F")
    pen_s = macro_series.get("PEN=X")
    spx_s = macro_series.get("^GSPC")
    tick_vars = {}
    for t, df in bvl_data.items():
        if df.empty:
            continue
        v = ind.compute_ticker(df, cobre_s, pen_s, spx_s) or {}
        v.update(micro.compute_micro(df))
        v["nombre"] = config.BVL_TICKERS.get(t, t)
        v["calidad_datos"] = calidad.get(t)
        tick_vars[t] = v
    sentimiento = news_fetch.construir_sentimiento(macro, tick_vars)
    memoria = _bloque_memoria()

    # 44 por accion (40 tecnicas + 4 microestructura) + macro + sentimiento
    # + riesgo portafolio + memoria
    n_vars = (sum(len([k for k in v if k not in ("nombre", "calidad_datos")])
                 for v in tick_vars.values())
              + len(macro) + 2 + len(riesgo) + 2)
    snapshot = {
        "meta": {
            "fecha": datetime.now().isoformat(timespec="seconds"),
            "fuente_bvl": fuente_bvl, "sintetico": sintetico,
            "fuente_macro": fuente_macro, "n_variables": int(n_vars),
            "n_acciones": len(tick_vars),
            "agentes": config.AGENTES,
        },
        "tickers": tick_vars,
        "macro": macro,
        "sentimiento": sentimiento,
        "riesgo": riesgo,
        "memoria": memoria,
    }
    _guardar(snapshot)
    return snapshot


def _guardar(snapshot):
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(os.path.join(DATA_DIR, "snapshot.json"), "w",
              encoding="utf-8") as f:
        json.dump(snapshot, f, ensure_ascii=False, indent=1, default=str)


def cargar_snapshot():
    path = os.path.join(DATA_DIR, "snapshot.json")
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


# ------------------------- Renderizado para los LLM -------------------------
def _tabla(df):
    return df.to_string()

COLS_TECNICOS = ["precio", "var_1d_pct", "rsi14", "rsi7", "stoch_k",
                 "williams_r", "cci20", "adx14", "estado_tendencia",
                 "macd_hist", "ppo", "bb_pctb", "bb_ancho", "atr_pct",
                 "roc_1m", "roc_3m", "roc_6m", "vol_ratio_30d", "obv_tendencia",
                 "pos_52s", "soporte_3m", "resistencia_3m",
                 "fibo_618", "fibo_soporte_inmediato", "fibo_resistencia_inmediata",
                 "fibo_retroceso_pct", "fibo_en_zona_dorada", "fibo_dist_618_pct",
                 "pareto_poc", "pareto_dist_poc_pct", "pareto_vol_concentracion_top20_pct",
                 "pareto_val", "pareto_vah", "pareto_alerta_bloque"]
COLS_FIBO_PARETO = ["fibo_swing_high", "fibo_swing_low", "fibo_382", "fibo_500",
                    "fibo_618", "fibo_650", "fibo_786", "fibo_ext_161",
                    "fibo_soporte_inmediato", "fibo_resistencia_inmediata",
                    "fibo_en_zona_dorada", "fibo_dist_618_pct",
                    "pareto_poc", "pareto_dist_poc_pct",
                    "pareto_vol_concentracion_top20_pct", "pareto_val", "pareto_vah",
                    "pareto_alerta_bloque"]
COLS_RIESGO = ["vol_20d", "vol_60d", "atr_pct", "beta_spx", "sharpe_1a",
               "skew_1a", "kurt_1a", "mdd_1a_pct", "cvar95_1d_pct",
               "spread_parkinson_pct", "amihud_60d", "valor_diario_soles",
               "dias_vol_cero_60d", "corr_cobre_6m", "corr_usdpen_6m",
               "calidad_datos", "pareto_vol_concentracion_top20_pct",
               "pareto_alerta_bloque"]


def tabla_tecnica(snapshot):
    df = pd.DataFrame(snapshot["tickers"]).T[COLS_TECNICOS]
    return _tabla(df)


def tabla_riesgo(snapshot):
    df = pd.DataFrame(snapshot["tickers"]).T[COLS_RIESGO]
    return _tabla(df)


def bloque_macro(snapshot):
    m = snapshot["macro"]
    return "\n".join(f"- {k}: {v}" for k, v in m.items())


def bloque_noticias(snapshot):
    s = snapshot["sentimiento"]
    tit = "\n".join(f"  * [{h['categoria']}] {h['titulo']}"
                    for h in s.get("titulares", []))
    return (f"fuente: {s['fuente']} (sintetico={s['es_sintetico']})\n"
            f"polaridad lexicon: {s['polaridad_lexicon']}/100\n"
            f"categorias: {s['categorias']}\ntitulares:\n{tit}")


def bloque_sector(snapshot):
    mineria = ["SCCO.LM", "BVN.LM"]
    consumo = ["ALICORC1.LM", "BACKUSI1.LM"]
    fin = ["CREDITC1.LM"]

    def promedio(grupo, campo):
        vals = [snapshot["tickers"][t].get(campo) for t in grupo
                if t in snapshot["tickers"]
                and snapshot["tickers"][t].get(campo) is not None]
        return round(float(np.mean(vals)), 1) if vals else None

    lineas = ["Fuerza relativa por sector (retorno 1m / 3m / 6m):"]
    for nombre, grupo in [("MINERIA", mineria), ("CONSUMO", consumo),
                          ("FINANCIERO", fin)]:
        lineas.append(
            f"- {nombre}: 1m={promedio(grupo, 'roc_1m')}% "
            f"3m={promedio(grupo, 'roc_3m')}% 6m={promedio(grupo, 'roc_6m')}%")
    lineas.append("Contexto de commodities (rota la mineria):")
    m = snapshot["macro"]
    lineas.append(f"- cobre_1m={m.get('cobre_var_1m')}% "
                  f"plata_1m={m.get('plata_var_1m')}% "
                  f"oro_1m={m.get('oro_var_1m')}% "
                  f"cobre_pos_52s={m.get('cobre_pos_52s')}")
    return "\n".join(lineas)


def bloque_riesgo(snapshot):
    r = snapshot["riesgo"]
    return "\n".join(f"- {k}: {v}" for k, v in r.items())


def bloque_memoria(snapshot):
    return "\n".join(f"- {k}: {v}" for k, v in snapshot["memoria"].items())


def meta_linea(snapshot):
    m = snapshot["meta"]
    return (f"FECHA: {m['fecha']} | DATOS BVL: {m['fuente_bvl']} | "
            f"MACRO: {m['fuente_macro']} | VARIABLES ACTIVAS: {m['n_variables']}")
