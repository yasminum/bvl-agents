"""
Conector Live de Cadenas de Opciones (yfinance) + Contexto Técnico + Puentes ADR BVL.

Conecta:
  1. ADRs peruanos líquidos con cadena de opciones real en EE.UU.:
     - SCCO (Southern Copper -> SCCO.LM)
     - BAP  (Credicorp       -> CREDITC1.LM)
     - BVN  (Buenaventura    -> BVN.LM)
     - EPU  (iShares MSCI Peru ETF)
  2. Benchmarks de referencia del video (PLTR, AAL, SPY, AAPL).
  3. Puente directo al snapshot cuantitativo del Enjambre BVL v3 (../data/snapshot.json).
  4. Detector de Actividad Inusual de Opciones (UOA: Vol/OI > 1.5, estilo Najarian).
"""

import json
import math
import os
from datetime import datetime, date
from typing import Dict, Any, List, Optional

import numpy as np
import pandas as pd
import yfinance as yf

from bsm_engine import bsm_put, bsm_call, expected_move_1sd

RISK_FREE_RATE = 0.043  # Tasa Treasury 3m aproximada

UNIVERSE_OPTIONS = {
    "SCCO": {"nombre": "Southern Copper (ADR Perú)", "bvl_ticker": "SCCO.LM", "grupo": "Perú / BVL ADR"},
    "BAP":  {"nombre": "Credicorp Ltd. (ADR Perú)",  "bvl_ticker": "CREDITC1.LM", "grupo": "Perú / BVL ADR"},
    "BVN":  {"nombre": "Buenaventura (ADR Perú)",    "bvl_ticker": "BVN.LM", "grupo": "Perú / BVL ADR"},
    "EPU":  {"nombre": "iShares MSCI Peru ETF",      "bvl_ticker": None, "grupo": "Perú / BVL ETF"},
    "PLTR": {"nombre": "Palantir Tech (Caso Video)", "bvl_ticker": None, "grupo": "USA Benchmark"},
    "NVDA": {"nombre": "NVIDIA Corp (Alta Liquidez)", "bvl_ticker": None, "grupo": "USA Benchmark"},
    "SPY":  {"nombre": "S&P 500 ETF (Liquidez Max)", "bvl_ticker": None, "grupo": "USA Benchmark"},
    "QQQ":  {"nombre": "Nasdaq 100 ETF",             "bvl_ticker": None, "grupo": "USA Benchmark"},
    "AAL":  {"nombre": "American Airlines (Video)",  "bvl_ticker": None, "grupo": "USA Benchmark"},
    "AAPL": {"nombre": "Apple Inc.",                 "bvl_ticker": None, "grupo": "USA Benchmark"},
}


def load_bvl_swarm_bridge(symbol: str) -> Optional[Dict[str, Any]]:
    """Lee el snapshot y la última decisión del Enjambre BVL v3 si el símbolo es ADR peruano."""
    meta = UNIVERSE_OPTIONS.get(symbol, {})
    bvl_ticker = meta.get("bvl_ticker")
    if not bvl_ticker:
        return None

    parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    snap_path = os.path.join(parent_dir, "data", "snapshot.json")
    if not os.path.exists(snap_path):
        return None

    try:
        with open(snap_path, "r", encoding="utf-8") as f:
            snap = json.load(f)
        tk_data = snap.get("tickers", {}).get(bvl_ticker)
        if not tk_data:
            return {
                "bvl_ticker": bvl_ticker,
                "ticker_en_snapshot": False,
                "fecha_snapshot": snap.get("meta", {}).get("fecha"),
                "nota": f"{bvl_ticker} no incluido en el último snapshot local; macro BVL activa.",
                "cobre_var_3m": snap.get("macro", {}).get("cobre_var_3m"),
                "vix": snap.get("macro", {}).get("vix"),
                "usdpen": snap.get("macro", {}).get("usdpen_nivel"),
            }
        return {
            "bvl_ticker": bvl_ticker,
            "ticker_en_snapshot": True,
            "fecha_snapshot": snap.get("meta", {}).get("fecha"),
            "estado_tendencia": tk_data.get("estado_tendencia"),
            "rsi14": tk_data.get("rsi14"),
            "fibo_618": tk_data.get("fibo_618"),
            "fibo_soporte": tk_data.get("fibo_soporte_inmediato"),
            "pareto_poc": tk_data.get("pareto_poc"),
            "vol_60d": tk_data.get("vol_60d"),
            "cvar95_1d_pct": tk_data.get("cvar95_1d_pct"),
            "amihud_60d": tk_data.get("amihud_60d"),
            "cobre_var_3m": snap.get("macro", {}).get("cobre_var_3m"),
            "vix": snap.get("macro", {}).get("vix"),
        }
    except Exception:
        return None


def fetch_underlying_context(symbol: str) -> Dict[str, Any]:
    """
    Descarga histórico 1y del subyacente y calcula:
    spot, HV20, HV30, HV60, SMA20, SMA50, Soporte 60d, Fibo 61.8%, IV Rank proxy (HV Rank).
    """
    hist = yf.Ticker(symbol).history(period="1y", auto_adjust=True)
    if hist.empty or len(hist) < 40:
        raise ValueError(f"Sin datos históricos suficientes para {symbol}")

    close = hist["Close"].dropna()
    low = hist["Low"].dropna()
    high = hist["High"].dropna()

    spot = float(close.iloc[-1])
    log_rets = np.log(close / close.shift(1)).dropna()

    hv20 = float(log_rets.tail(20).std() * math.sqrt(252))
    hv30 = float(log_rets.tail(30).std() * math.sqrt(252))
    hv60 = float(log_rets.tail(60).std() * math.sqrt(252))

    # Serie móvil HV30 en 1 año para calcular el percentil histórico de volatilidad
    rolling_hv30 = (log_rets.rolling(30).std() * math.sqrt(252)).dropna()
    hv_min = float(rolling_hv30.min()) if len(rolling_hv30) else hv30 * 0.7
    hv_max = float(rolling_hv30.max()) if len(rolling_hv30) else hv30 * 1.4

    sma20 = float(close.tail(20).mean())
    sma50 = float(close.tail(50).mean()) if len(close) >= 50 else sma20
    support_60d = float(low.tail(60).min())
    high_60d = float(high.tail(60).max())

    # Nivel áureo de Fibonacci 61.8% del rango trimestral
    fibo_618 = high_60d - 0.618 * (high_60d - support_60d)
    # Soporte técnico más defendible por debajo del precio actual
    below_spot = [lvl for lvl in (sma50, fibo_618, support_60d) if lvl < spot * 0.99]
    key_support = max(below_spot) if below_spot else support_60d

    # RSI 14
    diff = close.diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    rsi14 = float((100 - 100 / (1 + up / dn.replace(0, np.nan))).iloc[-1])

    return {
        "symbol": symbol,
        "nombre": UNIVERSE_OPTIONS.get(symbol, {}).get("nombre", symbol),
        "spot": round(spot, 2),
        "hv20": round(hv20, 4),
        "hv30": round(hv30, 4),
        "hv60": round(hv60, 4),
        "hv_min_1y": round(hv_min, 4),
        "hv_max_1y": round(hv_max, 4),
        "sma20": round(sma20, 2),
        "sma50": round(sma50, 2),
        "support_60d": round(support_60d, 2),
        "high_60d": round(high_60d, 2),
        "fibo_618": round(fibo_618, 2),
        "key_support": round(key_support, 2),
        "rsi14": round(rsi14, 1),
        "bvl_bridge": load_bvl_swarm_bridge(symbol),
        "fetched_at": datetime.now().isoformat(timespec="seconds"),
    }


def _select_expirations(expirations: List[str], min_dte: int = 18, max_dte: int = 65) -> List[Dict[str, Any]]:
    """Filtra fechas de vencimiento dentro de la ventana óptima (preferencia 30–45 DTE)."""
    today = date.today()
    out = []
    for exp_str in expirations:
        try:
            exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
            dte = (exp_dt - today).days
            if min_dte <= dte <= max_dte:
                out.append({"expiration": exp_str, "dte": dte})
        except ValueError:
            continue
    # Si no hubo en ventana estricta, tomar las 2 más cercanas > 10 DTE
    if not out:
        for exp_str in expirations:
            try:
                exp_dt = datetime.strptime(exp_str, "%Y-%m-%d").date()
                dte = (exp_dt - today).days
                if dte >= 10:
                    out.append({"expiration": exp_str, "dte": dte})
            except ValueError:
                continue
        out = out[:2]
    return sorted(out, key=lambda x: abs(x["dte"] - 35))[:3]


def _enrich_side(df_side: pd.DataFrame, side: str, spot: float, hv30: float,
                 exp_str: str, dte: int, T: float,
                 atm_ivs: List[float], uoa_alerts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Enriquece una tabla de CALLs o PUTs con BSM exacto, NBBO/fallback y UOA (Najarian)."""
    if df_side is None or df_side.empty:
        return []
    lo_mult, hi_mult = (0.55, 1.05) if side == "PUT" else (0.95, 1.45)
    df_f = df_side[(df_side["strike"] >= spot * lo_mult) & (df_side["strike"] <= spot * hi_mult)].copy()
    if df_f.empty:
        return []

    rows = []
    for _, row in df_f.iterrows():
        strike = float(row["strike"])
        bid = float(row.get("bid") or 0.0)
        ask = float(row.get("ask") or 0.0)
        last = float(row.get("lastPrice") or 0.0)
        iv_raw = float(row.get("impliedVolatility") or 0.0)
        vol = int(row.get("volume") or 0) if pd.notna(row.get("volume")) else 0
        oi = int(row.get("openInterest") or 0) if pd.notna(row.get("openInterest")) else 0

        iv = iv_raw if 0.08 <= iv_raw <= 3.0 else max(hv30 * 1.12, 0.20)
        bsm = bsm_put(spot, strike, T, RISK_FREE_RATE, iv) if side == "PUT" else bsm_call(spot, strike, T, RISK_FREE_RATE, iv)

        if bid > 0 and ask > 0 and ask >= bid:
            mid = (bid + ask) / 2.0
            spread_abs = ask - bid
            quote_source = "LIVE_NBBO"
        elif last > 0:
            mid = last
            spread_abs = max(0.05, round(last * 0.06, 2))
            bid = max(0.01, round(mid - spread_abs / 2.0, 2))
            ask = round(mid + spread_abs / 2.0, 2)
            quote_source = "LAST_EST"
        else:
            mid = bsm["price"]
            spread_abs = max(0.05, round(mid * 0.08, 2))
            bid = max(0.01, round(mid - spread_abs / 2.0, 2))
            ask = round(mid + spread_abs / 2.0, 2)
            quote_source = "BSM_THEO"

        spread_pct = (spread_abs / mid * 100.0) if mid > 0 else 999.0

        if abs(strike - spot) / spot <= 0.05:
            atm_ivs.append(iv)

        # Detector UOA HeatSeeker (Najarian: Volumen >= 50 y Vol/OI >= 1.5x)
        vol_oi_ratio = (vol / oi) if oi >= 15 else (float(vol) / 20.0 if vol >= 200 else 0.0)
        if vol >= 50 and vol_oi_ratio >= 1.5:
            uoa_alerts.append({
                "side": side,
                "expiration": exp_str,
                "dte": dte,
                "strike": strike,
                "volume": vol,
                "open_interest": oi,
                "vol_oi_ratio": round(vol_oi_ratio, 2),
                "mid": round(mid, 2),
                "delta": bsm["delta"],
                "iv_pct": round(iv * 100.0, 1),
                "premium_flow_usd": round(vol * mid * 100.0, 0),
                "sesgo": "ALCISTA (Call Sweep)" if side == "CALL" else "BAJISTA / HEDGE (Put Sweep)",
            })

        rows.append({
            "side": side,
            "expiration": exp_str,
            "dte": dte,
            "strike": strike,
            "bid": round(bid, 2),
            "ask": round(ask, 2),
            "mid": round(mid, 2),
            "spread_abs": round(spread_abs, 2),
            "spread_pct": round(spread_pct, 1),
            "volume": vol,
            "openInterest": oi,
            "iv": round(iv, 4),
            "iv_pct": round(iv * 100.0, 1),
            "delta": bsm["delta"],
            "gamma": bsm["gamma"],
            "theta": bsm["theta"],
            "vega": bsm["vega"],
            "prob_itm": bsm["prob_itm"],
            "prob_otm": bsm["prob_otm"],
            "quote_source": quote_source,
        })
    return rows


def fetch_puts_chain(symbol: str, min_dte: int = 18, max_dte: int = 65) -> Dict[str, Any]:
    """
    Descarga cadenas reales completas (CALLs y PUTs) en ventana 21–55 DTE,
    calcula Griegas BSM exactas, Put/Call Skew, Expected Move 1-SD (Najarian p.141)
    y alertas de Actividad Inusual de Opciones (UOA HeatSeeker).
    """
    ctx = fetch_underlying_context(symbol)
    spot = ctx["spot"]
    hv30 = ctx["hv30"]

    tk = yf.Ticker(symbol)
    exps = list(tk.options or [])
    if not exps:
        raise ValueError(f"{symbol} no tiene cadenas de opciones disponibles en Yahoo Finance.")

    selected = _select_expirations(exps, min_dte=min_dte, max_dte=max_dte)
    chains = []
    uoa_alerts = []
    atm_ivs = []
    tot_put_vol, tot_call_vol = 0, 0
    tot_put_oi, tot_call_oi = 0, 0

    for exp_info in selected:
        exp_str = exp_info["expiration"]
        dte = exp_info["dte"]
        T = max(dte, 1) / 365.0

        try:
            opt_chain = tk.option_chain(exp_str)
            puts_df = opt_chain.puts.copy()
            calls_df = opt_chain.calls.copy()
        except Exception:
            continue

        enriched_puts = _enrich_side(puts_df, "PUT", spot, hv30, exp_str, dte, T, atm_ivs, uoa_alerts)
        enriched_calls = _enrich_side(calls_df, "CALL", spot, hv30, exp_str, dte, T, atm_ivs, uoa_alerts)

        tot_put_vol += sum(p["volume"] for p in enriched_puts)
        tot_call_vol += sum(c["volume"] for c in enriched_calls)
        tot_put_oi += sum(p["openInterest"] for p in enriched_puts)
        tot_call_oi += sum(c["openInterest"] for c in enriched_calls)

        if enriched_puts or enriched_calls:
            chains.append({
                "expiration": exp_str,
                "dte": dte,
                "puts": enriched_puts,
                "calls": enriched_calls,
            })

    # IV ATM promedio, IV Rank Proxy, Expected Move 1-SD y Put/Call Skew
    atm_iv = float(np.mean(atm_ivs)) if atm_ivs else max(hv30 * 1.10, 0.25)
    denom = max(0.05, ctx["hv_max_1y"] - ctx["hv_min_1y"])
    iv_rank_proxy = float(np.clip((atm_iv - ctx["hv_min_1y"]) / denom * 100.0, 0.0, 100.0))
    vrp_ratio = atm_iv / max(0.05, hv30)
    ref_dte = chains[0]["dte"] if chains else 30

    ctx["atm_iv"] = round(atm_iv, 4)
    ctx["atm_iv_pct"] = round(atm_iv * 100.0, 1)
    ctx["iv_rank_proxy"] = round(iv_rank_proxy, 1)
    ctx["vrp_ratio"] = round(vrp_ratio, 2)
    ctx["expected_move_1sd"] = expected_move_1sd(spot, atm_iv, ref_dte)
    ctx["pc_vol_ratio"] = round(tot_put_vol / max(1, tot_call_vol), 2)
    ctx["pc_oi_ratio"] = round(tot_put_oi / max(1, tot_call_oi), 2)
    ctx["tot_call_vol"] = tot_call_vol
    ctx["tot_put_vol"] = tot_put_vol

    uoa_alerts = sorted(uoa_alerts, key=lambda x: x["premium_flow_usd"], reverse=True)[:15]

    return {
        "context": ctx,
        "chains": chains,
        "uoa_alerts": uoa_alerts,
    }
