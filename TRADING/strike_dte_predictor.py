"""
Motor Milimétrico de Predictibilidad de Strike y Vencimiento (DTE)
Responde directamente al requerimiento de la Mesa de Dinero SAB:
  "Lo que buscan es predictibilidad en el Strike y en el tiempo de vencimiento a pedir"

Evalúa la superficie completa (Strike K × Vencimiento T) en 4 perfiles:
  - COMPRAR CALL  (Alcista · Comprador)
  - COMPRAR PUT   (Bajista / Cobertura · Comprador)
  - VENDER PUT    (Ingreso / Adquisición con descuento · Vendedor)
  - VENDER CALL   (Covered Call / Ingreso · Vendedor)

Combina:
  1. Integración numérica exacta (81 puntos) de Valor Esperado Físico (HV30 + deriva acotada)
     vs Precio de Mercado (NBBO) para detectar opciones mal valoradas (Najarian p. 66).
  2. Contraste Probabilidad Real vs Probabilidad Implícita (Edge de Probabilidad ΔP).
  3. Eficiencia Temporal de la Curva DTE:
     - Compradores: maximiza Gamma/|Theta| y evita <21 DTE + IV Crush de Earnings.
     - Vendedores: maximiza |Theta|/Gamma (sweet spot matemático 25–45 DTE) + soporte técnico.
  4. Alerta en vivo de Resultados Trimestrales (next_earnings_date real desde yfinance).
"""

import math
from datetime import datetime, date
from typing import Dict, Any, List, Tuple

import numpy as np

from bsm_engine import norm_cdf, bsm_call, bsm_put
from options_data import RISK_FREE_RATE


# Cuadratura discreta de 81 puntos sobre [-4.2, +4.2] con mezcla de colas pesadas (15% cola ancha)
_Z_GRID = np.linspace(-4.2, 4.2, 81)
_DZ = float(_Z_GRID[1] - _Z_GRID[0])
_PDF_CORE = np.exp(-0.5 * _Z_GRID ** 2) / math.sqrt(2.0 * math.pi)
_PDF_TAIL = np.exp(-0.5 * (_Z_GRID / 1.45) ** 2) / (1.45 * math.sqrt(2.0 * math.pi))
_WEIGHTS = (0.85 * _PDF_CORE + 0.15 * _PDF_TAIL) * _DZ
_WEIGHTS = _WEIGHTS / np.sum(_WEIGHTS)


def _estimate_physical_drift(ctx: Dict[str, Any], uoa_alerts: List[Dict[str, Any]]) -> Tuple[float, str]:
    """
    Estima la deriva anualizada física conservadora mu ∈ [-0.14, +0.14] a partir de
    estructura técnica (SMA20/50, RSI14) + flujo UOA (Call vs Put sweeps).
    Acotada estrictamente para evitar extrapolación optimista.
    """
    spot = ctx["spot"]
    sma20 = ctx["sma20"]
    sma50 = ctx["sma50"]
    rsi = ctx["rsi14"]

    mu = RISK_FREE_RATE  # punto de partida neutral (~4.3%)
    notes = []

    if spot > sma20 and sma20 > sma50:
        mu += 0.055
        notes.append("tendencia alcista SMA20>SMA50")
    elif spot < sma20 and sma20 < sma50:
        mu -= 0.085
        notes.append("tendencia bajista SMA20<SMA50")
    elif spot < sma50:
        mu -= 0.04

    if rsi < 35:
        mu += 0.03
        notes.append("sobreventa RSI")
    elif rsi > 72:
        mu -= 0.035
        notes.append("sobrecompra RSI")

    call_flow = sum(a["premium_flow_usd"] for a in uoa_alerts if a.get("side") == "CALL")
    put_flow = sum(a["premium_flow_usd"] for a in uoa_alerts if a.get("side") == "PUT")
    if call_flow + put_flow > 0:
        imb = (call_flow - put_flow) / (call_flow + put_flow)
        mu += 0.04 * imb
        notes.append(f"flujo UOA {'alcista' if imb > 0.1 else 'bajista' if imb < -0.1 else 'equilibrado'}")

    mu = float(np.clip(mu, -0.14, 0.14))
    return mu, (", ".join(notes) if notes else "régimen neutral")


def _physical_option_eval(S: float, K: float, T: float, sigma_real: float,
                          mu_real: float, side: str, market_price: float,
                          is_buyer: bool) -> Dict[str, float]:
    """
    Integración numérica exacta de Payoff al vencimiento bajo la densidad física
    (HV30 + deriva conservadora + 15% colas gordas) para calcular:
      - fair_value_real: precio teórico físico
      - ev_usd: valor esperado neto por contrato (100 acciones)
      - prob_profit_real: probabilidad real de terminar con ganancia neta (cruzando breakeven)
      - prob_itm_real: probabilidad real de terminar ITM
    """
    T = max(T, 1.0 / 365.0)
    sigma_real = max(0.08, sigma_real)
    s_T = S * np.exp((mu_real - 0.5 * sigma_real ** 2) * T + sigma_real * math.sqrt(T) * _Z_GRID)

    if side == "CALL":
        payoff = np.maximum(0.0, s_T - K)
        be = K + market_price
        prob_itm_real = float(np.sum(_WEIGHTS[s_T > K]))
        prob_win_buyer = float(np.sum(_WEIGHTS[s_T > be]))
    else:
        payoff = np.maximum(0.0, K - s_T)
        be = K - market_price
        prob_itm_real = float(np.sum(_WEIGHTS[s_T < K]))
        prob_win_buyer = float(np.sum(_WEIGHTS[s_T < be]))

    disc = math.exp(-RISK_FREE_RATE * T)
    fair_value_real = float(np.sum(_WEIGHTS * payoff)) * disc

    if is_buyer:
        ev_per_share = fair_value_real - market_price
        prob_profit = prob_win_buyer
        edge_pct = ((fair_value_real - market_price) / max(0.05, market_price)) * 100.0
    else:
        ev_per_share = market_price - fair_value_real
        prob_profit = 1.0 - prob_win_buyer
        edge_pct = ((market_price - fair_value_real) / max(0.05, market_price)) * 100.0

    return {
        "fair_value_real": round(fair_value_real, 2),
        "ev_usd": round(ev_per_share * 100.0, 2),
        "edge_pct": round(edge_pct, 1),
        "breakeven": round(be, 2),
        "prob_itm_real_pct": round(prob_itm_real * 100.0, 1),
        "prob_profit_real_pct": round(prob_profit * 100.0, 1),
    }


def predict_optimal_strike_dte(chain_bundle: Dict[str, Any],
                               mode: str = "VENDER_PUT",
                               account_size: float = 5000.0,
                               max_risk_pct: float = 5.0) -> Dict[str, Any]:
    """
    Escanea TODOS los pares (Strike, Vencimiento) disponibles en la cadena live
    y construye el ranking milimétrico + superficie 2D (Heatmap).

    mode: 'COMPRAR_CALL' | 'COMPRAR_PUT' | 'VENDER_PUT' | 'VENDER_CALL'
    """
    ctx = chain_bundle["context"]
    uoa_alerts = chain_bundle.get("uoa_alerts", [])
    spot = ctx["spot"]
    hv30 = max(0.08, float(ctx["hv30"]))
    hv60 = max(0.08, float(ctx.get("hv60") or hv30))
    days_to_earn = ctx.get("days_to_earnings")
    earn_date_str = ctx.get("next_earnings_date")

    is_buyer = mode.startswith("COMPRAR")
    side = "CALL" if mode.endswith("CALL") else "PUT"

    mu_real, drift_note = _estimate_physical_drift(ctx, uoa_alerts)
    rows = []
    dte_summary_map: Dict[str, List[Dict[str, Any]]] = {}

    for exp_block in chain_bundle.get("chains", []):
        exp_str = exp_block["expiration"]
        dte = int(exp_block["dte"])
        T = max(dte, 1) / 365.0
        contracts = exp_block.get("calls" if side == "CALL" else "puts", [])
        crosses_earnings = bool(days_to_earn is not None and 0 <= days_to_earn <= dte)

        for c in contracts:
            strike = float(c["strike"])
            mid = float(c["mid"])
            ask = float(c["ask"])
            bid = float(c["bid"])
            if mid < 0.05:
                continue

            # Precio de ejecución realista (ligeramente peor que mid según lado)
            exec_px = round(mid + min(0.10, c["spread_abs"] * 0.25), 2) if is_buyer else round(max(0.03, mid - min(0.10, c["spread_abs"] * 0.25)), 2)
            abs_delta = abs(float(c["delta"]))

            # Filtrar extremos sin sentido práctico (Delta < 0.08 o > 0.80)
            if abs_delta < 0.08 or abs_delta > 0.80:
                continue

            # Pronóstico de Volatilidad Forward con Reversión a la Media (estilo GARCH):
            # Evita que un pico pasajero de HV30 sobre-infle el Valor Justo a 60–90 días.
            iv_c = max(0.08, float(c["iv"]))
            hv30_win = float(np.clip(hv30, iv_c * 0.65, iv_c * 1.35))
            hv60_win = float(np.clip(hv60, iv_c * 0.65, iv_c * 1.35))
            sigma_fwd = 0.50 * iv_c + 0.30 * hv60_win + 0.20 * hv30_win

            phys = _physical_option_eval(spot, strike, T, sigma_fwd, mu_real, side, exec_px, is_buyer)

            # Probabilidad implícita por el mercado (con IV)
            prob_itm_iv = float(c["prob_itm"]) * 100.0
            prob_profit_iv = prob_itm_iv if is_buyer else (100.0 - prob_itm_iv)
            prob_edge_pp = round(phys["prob_profit_real_pct"] - prob_profit_iv, 1)

            # Eficiencia Temporal de la curva DTE (por qué ESE vencimiento)
            theta_abs = abs(float(c["theta"]))
            gamma_val = max(1e-5, float(c["gamma"]))
            if is_buyer:
                # Comprador: quiere convexidad (Gamma) con bajo sangrado Theta y DTE 35–75 días
                time_ratio = round((gamma_val * spot) / max(0.005, theta_abs), 2)
                if 35 <= dte <= 75:
                    dte_score = 22.0
                    dte_note = "Ventana óptima comprador (35–75 DTE: Theta controlado)"
                elif 21 <= dte < 35:
                    dte_score = 14.0
                    dte_note = "DTE moderado (vigilar aceleración Theta)"
                elif dte > 75:
                    dte_score = 16.0
                    dte_note = "Vencimiento largo (bajo Theta, mayor prima)"
                else:
                    dte_score = 3.0
                    dte_note = "RIESGO THETA (<21 DTE: decaimiento acelerado)"
                # Penalizar fuertemente si cruza Earnings (riesgo IV Crush, Najarian p. 144)
                earn_pen = -14.0 if crosses_earnings else 0.0
            else:
                # Vendedor: quiere máximo alquiler diario (|Theta|) por unidad de Gamma -> Sweet Spot 25–45 DTE
                time_ratio = round(theta_abs / max(1e-4, gamma_val * spot * 0.01), 2)
                if 25 <= dte <= 45:
                    dte_score = 24.0
                    dte_note = "Sweet Spot Vendedor (25–45 DTE: pico Theta/Gamma)"
                elif 18 <= dte < 25 or 45 < dte <= 60:
                    dte_score = 16.0
                    dte_note = "Vencimiento aceptable"
                elif dte < 18:
                    dte_score = 6.0
                    dte_note = "RIESGO GAMMA (<18 DTE: saltos bruscos)"
                else:
                    dte_score = 10.0
                    dte_note = "Theta lento (>60 DTE)"
                # Para vendedor, cruzar earnings implica riesgo de gap binario
                earn_pen = -8.0 if crosses_earnings else 0.0

            # Puntuación del Strike (Zona óptima de Delta + soporte/resistencia)
            if is_buyer:
                # Comprador profesional (Najarian): Delta 0.45–0.65 (ATM/ligeramente ITM, menos valor extrínseco desperdiciado)
                delta_fit = max(0.0, 22.0 - abs(abs_delta - 0.55) * 65.0)
            else:
                # Vendedor profesional: Delta 0.18–0.30 (~70–82% POP) + detrás de soporte/resistencia
                delta_fit = max(0.0, 22.0 - abs(abs_delta - 0.24) * 75.0)

            tech_bonus = 0.0
            if mode == "VENDER_PUT" and strike <= ctx["key_support"] * 1.01:
                tech_bonus = 8.0
            elif mode == "VENDER_CALL" and strike >= ctx["high_60d"] * 0.98:
                tech_bonus = 8.0
            elif mode == "COMPRAR_CALL" and strike <= ctx["sma20"] * 1.03:
                tech_bonus = 5.0
            elif mode == "COMPRAR_PUT" and strike >= ctx["sma20"] * 0.97:
                tech_bonus = 5.0

            # Liquidez microestructural (Bid-Ask + OI)
            liq_score = 12.0
            if c["spread_pct"] > 20.0:
                liq_score -= 10.0
            elif c["spread_pct"] > 10.0:
                liq_score -= 4.0
            if c["openInterest"] >= 200:
                liq_score += 4.0
            elif c["openInterest"] < 20:
                liq_score -= 6.0

            # Valoración relativa (Mispricing Edge % acotado) + Probabilidad Real
            edge_score = float(np.clip(phys["edge_pct"] * 0.35, -18.0, 24.0))
            prob_score = (phys["prob_profit_real_pct"] / 100.0) * (16.0 if not is_buyer else 14.0)

            total_score = float(np.clip(
                20.0 + dte_score + delta_fit + tech_bonus + liq_score + edge_score + prob_score + earn_pen,
                0.0, 98.0
            ))
            # Techo duro de liquidez (evita que strikes muertos sin Open Interest ganen el Top 1)
            if c["openInterest"] < 15 and c["volume"] < 15:
                total_score = min(total_score, 62.0)

            # Capital requerido estimado (1 contrato)
            if is_buyer:
                cap_req = round(exec_px * 100.0, 2)
                roc_ev_pct = round((phys["ev_usd"] / max(1.0, cap_req)) * 100.0, 1)
            else:
                # Capital equivalente en spread típico de $5 o Cash-Secured
                cap_req = round(min(500.0, max(100.0, (strike - exec_px) * 100.0)), 2) if side == "PUT" else round(spot * 100.0, 2)
                roc_ev_pct = round((phys["ev_usd"] / max(1.0, cap_req)) * 100.0, 1)

            rec = {
                "mode": mode,
                "side": side,
                "expiration": exp_str,
                "dte": dte,
                "strike": strike,
                "moneyness": "ITM" if ((side == "CALL" and strike < spot) or (side == "PUT" and strike > spot)) else (
                    "ATM" if abs(strike - spot) / spot < 0.015 else "OTM"
                ),
                "exec_price": exec_px,
                "fair_value_real": phys["fair_value_real"],
                "mispricing_pct": phys["edge_pct"],
                "ev_usd": phys["ev_usd"],
                "roc_ev_pct": roc_ev_pct,
                "prob_profit_real_pct": phys["prob_profit_real_pct"],
                "prob_itm_real_pct": phys["prob_itm_real_pct"],
                "prob_itm_iv_pct": round(prob_itm_iv, 1),
                "prob_edge_pp": prob_edge_pp,
                "breakeven": phys["breakeven"],
                "delta": round(c["delta"], 3),
                "theta": round(c["theta"], 4),
                "gamma": round(c["gamma"], 5),
                "iv_pct": c["iv_pct"],
                "vrp_ratio": round(c["iv"] / hv30, 2),
                "spread_pct": c["spread_pct"],
                "openInterest": c["openInterest"],
                "volume": c["volume"],
                "time_ratio": time_ratio,
                "crosses_earnings": crosses_earnings,
                "dte_note": dte_note,
                "score": round(total_score, 1),
            }
            rows.append(rec)
            dte_summary_map.setdefault(f"{exp_str} ({dte}d)", []).append(rec)

    rows.sort(key=lambda r: (r["score"], r["ev_usd"]), reverse=True)

    # Resumen comparativo por fecha de vencimiento (para justificar POR QUÉ ESE DTE)
    dte_comparison = []
    for exp_label, items in dte_summary_map.items():
        top_item = max(items, key=lambda x: x["score"])
        dte_comparison.append({
            "Vencimiento": exp_label,
            "DTE": top_item["dte"],
            "Cruza Earnings": "⚠️ SÍ (IV Crush)" if top_item["crosses_earnings"] else "✅ NO",
            "Mejor Strike": f"${top_item['strike']:.1f} ({top_item['moneyness']})",
            "Score Máx": top_item["score"],
            "Prob. Ganar Real (%)": top_item["prob_profit_real_pct"],
            "EV Real ($/ct)": top_item["ev_usd"],
            "IV / HV30": f"{top_item['vrp_ratio']:.2f}x",
            "Diagnóstico Temporal": top_item["dte_note"],
        })
    dte_comparison.sort(key=lambda x: x["DTE"])

    best = rows[0] if rows else None

    return {
        "mode": mode,
        "is_buyer": is_buyer,
        "side": side,
        "mu_real_pct": round(mu_real * 100.0, 1),
        "drift_note": drift_note,
        "next_earnings_date": earn_date_str,
        "days_to_earnings": days_to_earn,
        "best": best,
        "top_5": rows[:5],
        "all_rows": rows,
        "dte_comparison": dte_comparison,
    }
