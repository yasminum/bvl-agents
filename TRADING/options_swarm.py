"""
Enjambre Sináptico Predictor de Opciones (10 Agentes Autónomos)
Basado en la metodología institucional de Jon "DRJ" & Pete Najarian
(*How We Trade Options: Building Wealth, Creating Income, and Reducing Risk*).

Resuelve dinámicamente la matriz (Dirección × Régimen de Volatilidad):
  - ALCISTA + IV CARA   -> Bull Put Credit Spread (Vender Vol, p. 99)
  - ALCISTA + IV BARATA -> Bull Call Debit Spread (Comprar Vol, p. 101)
  - BAJISTA + IV CARA   -> Bear Call Credit Spread (Vender Vol, p. 99)
  - BAJISTA + IV BARATA -> Bear Put Debit Spread (Comprar Vol, p. 99)
  - NEUTRAL + IV CARA   -> Iron Condor 4 Patas (Rango + Theta+, p. 111)
  - NEUTRAL + IV BARATA -> Long Strangle / Collar Mark Cuban (p. 42, 105, 124)

Además genera automáticamente un Zero-Cost Collar (estrategia Mark Cuban, p. 42)
para clientes patrimoniales de SAB que ya poseen acciones subyacentes.
"""

import json
import math
import os
import sys
from datetime import datetime
from typing import Dict, Any, List, Optional

import numpy as np

BASE_TRADING = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_TRADING)
AUDIT_DIR = os.path.join(BASE_TRADING, "auditoria_opciones")
SWARM_EVENTS_PATH = os.path.join(AUDIT_DIR, "options_swarm_events.jsonl")
SWARM_TICKETS_PATH = os.path.join(AUDIT_DIR, "options_swarm_tickets.jsonl")

OPTIONS_AGENTS = [
    "OPRA_MARKET",
    "DATA_ENGINEER",
    "VOLATILITY_AGENT",
    "UOA_HEATSEEKER",
    "DIRECTIONAL_TECH",
    "GREEKS_ARCHITECT",
    "ADVERSARIAL_CRITIC",
    "COMPLIANCE_VETO",
    "HEAD_TRADER",
    "AUDIT_ARCHIVIST",
]

AGENT_LABELS = {
    "OPRA_MARKET": "OPRA / NYSE\n(Live Chain)",
    "DATA_ENGINEER": "BSM & VOL\nSURFACE",
    "VOLATILITY_AGENT": "VOLATILITY\n(IV vs HV)",
    "UOA_HEATSEEKER": "HEATSEEKER\n(Najarian UOA)",
    "DIRECTIONAL_TECH": "DIRECTIONAL\n& BVL MACRO",
    "GREEKS_ARCHITECT": "GREEKS &\nSTRATEGY",
    "ADVERSARIAL_CRITIC": "ADVERSARIAL\nCRITIC (RTR)",
    "COMPLIANCE_VETO": "COMPLIANCE\n(7 VETO Gates)",
    "HEAD_TRADER": "HEAD OPTIONS\nTRADER (PM)",
    "AUDIT_ARCHIVIST": "SMV / SAB\nAUDIT LOG",
}

AGENT_COLORS = {
    "OPRA_MARKET": "#94a3b8",
    "DATA_ENGINEER": "#38bdf8",
    "VOLATILITY_AGENT": "#f59e0b",
    "UOA_HEATSEEKER": "#ec4899",
    "DIRECTIONAL_TECH": "#22c55e",
    "GREEKS_ARCHITECT": "#a855f7",
    "ADVERSARIAL_CRITIC": "#f43f5e",
    "COMPLIANCE_VETO": "#fb923c",
    "HEAD_TRADER": "#eab308",
    "AUDIT_ARCHIVIST": "#10b981",
}


def _pick_leg_by_delta(legs: List[Dict[str, Any]], target_abs_delta: float,
                       side: str, min_mid: float = 0.05) -> Optional[Dict[str, Any]]:
    valid = [l for l in legs if l["mid"] >= min_mid]
    if not valid:
        valid = legs
    if not valid:
        return None
    return min(valid, key=lambda l: abs(abs(l["delta"]) - target_abs_delta))


def _pick_leg_by_strike(legs: List[Dict[str, Any]], target_strike: float,
                        exclude_strike: float = None) -> Optional[Dict[str, Any]]:
    valid = [l for l in legs if exclude_strike is None or abs(l["strike"] - exclude_strike) > 1e-4]
    if not valid:
        return None
    return min(valid, key=lambda l: abs(l["strike"] - target_strike))


def _build_collar_cuban(ctx: Dict[str, Any], chain: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """
    Construye el Collar Institucional estilo Mark Cuban (Najarian, p. 42 & p. 124):
    Posición existente en 100 acciones + Compra Put OTM (piso) + Venta Call OTM (financia el put).
    """
    puts = chain.get("puts", [])
    calls = chain.get("calls", [])
    spot = ctx["spot"]
    if not puts or not calls:
        return None

    put_prot = _pick_leg_by_delta(puts, 0.22, "PUT")
    call_cap = _pick_leg_by_delta(calls, 0.25, "CALL")
    if not put_prot or not call_cap:
        return None

    net_cost = round(put_prot["mid"] - call_cap["mid"], 2)  # <= 0 significa Zero-Cost o Crédito!
    downside_floor_pct = round(((put_prot["strike"] - spot) / spot) * 100.0, 1)
    upside_cap_pct = round(((call_cap["strike"] - spot) / spot) * 100.0, 1)

    return {
        "expiration": chain["expiration"],
        "dte": chain["dte"],
        "put_strike": put_prot["strike"],
        "put_mid": put_prot["mid"],
        "call_strike": call_cap["strike"],
        "call_mid": call_cap["mid"],
        "net_cost_per_share": net_cost,
        "net_cost_100sh_usd": round(net_cost * 100.0, 2),
        "downside_floor_pct": downside_floor_pct,
        "upside_cap_pct": upside_cap_pct,
        "etiqueta": "ZERO-COST / CRÉDITO" if net_cost <= 0.05 else "DEBIT COLLAR",
    }


def _agent_volatility(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Agente 1: Reglas de Volatilidad Najarian (pp. 140–145: IV vs HV30)."""
    vrp = ctx["vrp_ratio"]
    iv_rank = ctx["iv_rank_proxy"]
    iv_pct = ctx["atm_iv_pct"]
    hv_pct = round(ctx["hv30"] * 100.0, 1)

    if vrp >= 1.05 or iv_rank >= 55.0:
        regime = "SELL_VOL"
        action = "VENDER_VOL"
        conf = int(min(92, 60 + (vrp - 1.0) * 80 + max(0, iv_rank - 50) * 0.4))
        tesis = (
            f"Opciones CARAS (IV {iv_pct}% > HV30 {hv_pct}%, ratio {vrp:.2f}x, IV Rank {iv_rank:.0f}%). "
            f"Regla Najarian p. 143: vender prima inflada con Credit Spreads o Iron Condors para cobrar Theta + contracción Vega."
        )
    elif vrp <= 0.95 and iv_rank < 45.0:
        regime = "BUY_VOL"
        action = "COMPRAR_VOL"
        conf = int(min(90, 62 + (1.0 - vrp) * 90))
        tesis = (
            f"Opciones BARATAS (IV {iv_pct}% < HV30 {hv_pct}%, ratio {vrp:.2f}x, IV Rank {iv_rank:.0f}%). "
            f"Regla Najarian p. 143: NO regalar prima vendiendo naked/credit spreads; comprar Debit Vertical Spreads con riesgo acotado."
        )
    else:
        regime = "NEUTRAL_VOL"
        action = "SPREAD_NEUTRO"
        conf = 64
        tesis = (
            f"Volatilidad en equilibrio (IV {iv_pct}% vs HV30 {hv_pct}%, ratio {vrp:.2f}x). "
            f"Usar Vertical Spreads para neutralizar exposición a Vega (Najarian p. 99–101)."
        )

    return {
        "agente": "VOLATILITY_AGENT",
        "regime": regime,
        "decision": action,
        "confidence": conf,
        "rationale": tesis,
        "metrics": {"iv_pct": iv_pct, "hv30_pct": hv_pct, "vrp_ratio": vrp, "iv_rank": iv_rank},
    }


def _agent_uoa_heatseeker(ctx: Dict[str, Any], uoa_alerts: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Agente 2: HeatSeeker / Flujo Institucional (Call vs Put Sweeps + P/C Ratio)."""
    call_flow = sum(a["premium_flow_usd"] for a in uoa_alerts if a["side"] == "CALL")
    put_flow = sum(a["premium_flow_usd"] for a in uoa_alerts if a["side"] == "PUT")
    pc_vol = ctx.get("pc_vol_ratio", 1.0)
    pc_oi = ctx.get("pc_oi_ratio", 1.0)

    score = 0.0
    if call_flow + put_flow > 0:
        imbalance = (call_flow - put_flow) / (call_flow + put_flow)
        score += imbalance * 45.0
    # Put/Call Volume ratio: < 0.70 alcista, > 1.25 bajista
    if pc_vol < 0.70:
        score += 22.0
    elif pc_vol > 1.25:
        score -= 22.0
    if pc_oi < 0.80:
        score += 10.0
    elif pc_oi > 1.30:
        score -= 10.0

    if score >= 15.0:
        bias = "ALCISTA"
    elif score <= -15.0:
        bias = "BAJISTA"
    else:
        bias = "NEUTRAL"

    conf = int(min(92, max(48, 52 + abs(score) * 0.7)))
    tesis = (
        f"Flujo UOA detectado ({len(uoa_alerts)} alertas): Call Flow ${call_flow:,.0f} vs Put Flow ${put_flow:,.0f}. "
        f"Put/Call Vol={pc_vol:.2f}x, OI={pc_oi:.2f}x -> Sesgo Smart Money: {bias}."
    )
    return {
        "agente": "UOA_HEATSEEKER",
        "bias": bias,
        "decision": bias,
        "score": round(score, 1),
        "confidence": conf,
        "rationale": tesis,
        "metrics": {"call_flow_usd": call_flow, "put_flow_usd": put_flow, "pc_vol": pc_vol, "n_uoa": len(uoa_alerts)},
    }


def _agent_directional_tech(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Agente 3: Estructura Técnica + Fibonacci 61.8% + Puente Macro BVL."""
    spot = ctx["spot"]
    sma20 = ctx["sma20"]
    sma50 = ctx["sma50"]
    rsi = ctx["rsi14"]
    fibo = ctx["fibo_618"]
    bridge = ctx.get("bvl_bridge")

    score = 0.0
    reasons = []
    if spot > sma20 and sma20 > sma50:
        score += 28.0
        reasons.append(f"Tendencia alcista confirmada (Spot ${spot:.2f} > SMA20 ${sma20:.2f} > SMA50 ${sma50:.2f})")
    elif spot < sma20 and sma20 < sma50:
        score -= 28.0
        reasons.append(f"Tendencia bajista (Spot ${spot:.2f} < SMA20 ${sma20:.2f} < SMA50 ${sma50:.2f})")
    elif spot > sma50:
        score += 12.0
        reasons.append(f"Precio sobre soporte SMA50 (${sma50:.2f})")
    else:
        score -= 12.0
        reasons.append(f"Precio bajo SMA50 (${sma50:.2f})")

    if rsi < 38:
        score += 15.0
        reasons.append(f"RSI14={rsi} (sobreventa táctica)")
    elif rsi > 72:
        score -= 14.0
        reasons.append(f"RSI14={rsi} (sobrecompra: riesgo de retroceso)")
    elif 50 <= rsi <= 68:
        score += 10.0
        reasons.append(f"RSI14={rsi} (momentum sano)")

    if spot > fibo:
        score += 8.0
    else:
        score -= 8.0

    if bridge and bridge.get("cobre_var_3m") is not None and ctx["symbol"] in ("SCCO", "BVN", "EPU"):
        cu3m = float(bridge["cobre_var_3m"])
        if cu3m > 3.0:
            score += 12.0
            reasons.append(f"Macro BVL: Cobre 3m +{cu3m:.1f}% impulsa mineras peruanas")
        elif cu3m < -5.0:
            score -= 12.0
            reasons.append(f"Macro BVL: Cobre 3m {cu3m:.1f}% presiona ADRs peruanos")

    if score >= 14.0:
        bias = "ALCISTA"
    elif score <= -14.0:
        bias = "BAJISTA"
    else:
        bias = "NEUTRAL"

    conf = int(min(92, max(50, 50 + abs(score) * 0.85)))
    return {
        "agente": "DIRECTIONAL_TECH",
        "bias": bias,
        "decision": bias,
        "score": round(score, 1),
        "confidence": conf,
        "rationale": "; ".join(reasons) + ".",
        "metrics": {"spot": spot, "sma20": sma20, "sma50": sma50, "rsi14": rsi, "fibo_618": fibo},
    }


def _agent_greeks_architect(ctx: Dict[str, Any], chains: List[Dict[str, Any]],
                            vol_out: Dict[str, Any], uoa_out: Dict[str, Any],
                            dir_out: Dict[str, Any], target_width: float = 5.0) -> Dict[str, Any]:
    """
    Agente 4: Arquitecto de Estrategia & Griegas (Najarian Core Concepts, pp. 76–138).
    Ensambla el contrato exacto en la cadena live según (Dirección × Régimen Vol).
    """
    if not chains:
        raise ValueError("Sin vencimientos en cadena live.")
    # Preferir vencimientos con al menos 2 puts y 2 calls; luego más cercano a 32 DTE
    rich_chains = [c for c in chains if len(c.get("puts", [])) >= 2 and len(c.get("calls", [])) >= 2]
    pool_chains = rich_chains or chains
    chain = min(pool_chains, key=lambda c: abs(c["dte"] - 32))
    puts = chain.get("puts", [])
    calls = chain.get("calls", [])
    spot = ctx["spot"]
    dte = chain["dte"]
    exp = chain["expiration"]

    # Combinar dirección (60% Técnico + 40% HeatSeeker UOA)
    comb_dir_score = 0.60 * dir_out["score"] + 0.40 * uoa_out["score"]
    if comb_dir_score >= 10.0:
        direction = "ALCISTA"
    elif comb_dir_score <= -10.0:
        direction = "BAJISTA"
    else:
        direction = "NEUTRAL"

    vol_reg = vol_out["regime"]  # SELL_VOL | BUY_VOL | NEUTRAL_VOL
    collar = _build_collar_cuban(ctx, chain)

    # Selección de estrategia institucional según matriz 2x3 de Najarian
    strategy_name = ""
    strategy_type = ""  # CREDIT | DEBIT | CONDOR
    legs_desc = []
    max_profit_usd = 0.0
    max_loss_usd = 0.0
    entry_price = 0.0
    breakevens = []
    net_delta = 0.0
    net_theta = 0.0
    net_vega = 0.0
    net_gamma = 0.0
    avg_spread_pct = 0.0
    min_oi = 0
    pop_est = 50.0
    book_ref = ""
    exit_plan = ""

    # 1. BULL PUT CREDIT SPREAD (Alcista + IV Cara)
    if direction == "ALCISTA" and vol_reg == "SELL_VOL" and len(puts) >= 2:
        short_p = _pick_leg_by_delta(puts, 0.28, "PUT")
        long_p = _pick_leg_by_strike(puts, short_p["strike"] - target_width, exclude_strike=short_p["strike"])
        if long_p["strike"] > short_p["strike"]:
            short_p, long_p = long_p, short_p
        width = round(short_p["strike"] - long_p["strike"], 2)
        credit = max(0.05, round(short_p["mid"] - long_p["mid"], 2))
        strategy_name = "Bull Put Credit Spread"
        strategy_type = "CREDIT"
        entry_price = credit
        max_profit_usd = round(credit * 100.0, 2)
        max_loss_usd = round(max(0.05, width - credit) * 100.0, 2)
        breakevens = [round(short_p["strike"] - credit, 2)]
        net_delta = round(-short_p["delta"] + long_p["delta"], 3)
        net_theta = round((-short_p["theta"] + long_p["theta"]) * 100.0, 2)
        net_vega = round((-short_p["vega"] + long_p["vega"]) * 100.0, 2)
        net_gamma = round(-short_p["gamma"] + long_p["gamma"], 5)
        avg_spread_pct = round((short_p["spread_pct"] + long_p["spread_pct"]) / 2.0, 1)
        min_oi = min(short_p["openInterest"], long_p["openInterest"])
        pop_est = round(short_p["prob_otm"] * 100.0, 1)
        legs_desc = [
            {"accion": "SELL", "tipo": "PUT", "strike": short_p["strike"], "mid": short_p["mid"], "delta": short_p["delta"], "oi": short_p["openInterest"]},
            {"accion": "BUY",  "tipo": "PUT", "strike": long_p["strike"],  "mid": long_p["mid"],  "delta": long_p["delta"],  "oi": long_p["openInterest"]},
        ]
        book_ref = "Najarian Cap. Vertical Spreads (pp. 99–100) + Short Puts (p. 94)"
        exit_plan = f"Take Profit al 50% (+${max_profit_usd*0.5:.0f}) | Stop Loss 2x crédito (-${min(max_loss_usd, max_profit_usd*2):.0f}) | Cierre obligatorio a 7 DTE."

    # 2. BULL CALL DEBIT SPREAD (Alcista + IV Barata/Neutra) -> Solución exacta cuando IV < HV!
    elif direction == "ALCISTA" and len(calls) >= 2:
        long_c = _pick_leg_by_delta(calls, 0.58, "CALL")
        short_c = _pick_leg_by_strike(calls, long_c["strike"] + target_width, exclude_strike=long_c["strike"])
        if short_c["strike"] < long_c["strike"]:
            long_c, short_c = short_c, long_c
        width = round(short_c["strike"] - long_c["strike"], 2)
        debit = max(0.05, round(long_c["mid"] - short_c["mid"], 2))
        debit = min(debit, round(width * 0.85, 2))
        strategy_name = "Bull Call Debit Spread"
        strategy_type = "DEBIT"
        entry_price = debit
        max_loss_usd = round(debit * 100.0, 2)
        max_profit_usd = round(max(0.05, width - debit) * 100.0, 2)
        breakevens = [round(long_c["strike"] + debit, 2)]
        net_delta = round(long_c["delta"] - short_c["delta"], 3)
        net_theta = round((long_c["theta"] - short_c["theta"]) * 100.0, 2)
        net_vega = round((long_c["vega"] - short_c["vega"]) * 100.0, 2)
        net_gamma = round(long_c["gamma"] - short_c["gamma"], 5)
        avg_spread_pct = round((long_c["spread_pct"] + short_c["spread_pct"]) / 2.0, 1)
        min_oi = min(long_c["openInterest"], short_c["openInterest"])
        pop_est = round(long_c["prob_itm"] * 100.0, 1)
        legs_desc = [
            {"accion": "BUY",  "tipo": "CALL", "strike": long_c["strike"],  "mid": long_c["mid"],  "delta": long_c["delta"],  "oi": long_c["openInterest"]},
            {"accion": "SELL", "tipo": "CALL", "strike": short_c["strike"], "mid": short_c["mid"], "delta": short_c["delta"], "oi": short_c["openInterest"]},
        ]
        book_ref = "Najarian Cap. Vertical Spreads (p. 101: caso INTC con IV baja/moderada)"
        exit_plan = f"Regla Najarian (p. 68): Take Profit al +80%–100% (+${min(max_profit_usd, max_loss_usd*0.8):.0f}) | Stop Loss al -50% (-${max_loss_usd*0.5:.0f}) | Cierre antes de 7 DTE."

    # 3. BEAR CALL CREDIT SPREAD (Bajista + IV Cara)
    elif direction == "BAJISTA" and vol_reg == "SELL_VOL" and len(calls) >= 2:
        short_c = _pick_leg_by_delta(calls, 0.28, "CALL")
        long_c = _pick_leg_by_strike(calls, short_c["strike"] + target_width, exclude_strike=short_c["strike"])
        if long_c["strike"] < short_c["strike"]:
            short_c, long_c = long_c, short_c
        width = round(long_c["strike"] - short_c["strike"], 2)
        credit = max(0.05, round(short_c["mid"] - long_c["mid"], 2))
        strategy_name = "Bear Call Credit Spread"
        strategy_type = "CREDIT"
        entry_price = credit
        max_profit_usd = round(credit * 100.0, 2)
        max_loss_usd = round(max(0.05, width - credit) * 100.0, 2)
        breakevens = [round(short_c["strike"] + credit, 2)]
        net_delta = round(-short_c["delta"] + long_c["delta"], 3)
        net_theta = round((-short_c["theta"] + long_c["theta"]) * 100.0, 2)
        net_vega = round((-short_c["vega"] + long_c["vega"]) * 100.0, 2)
        net_gamma = round(-short_c["gamma"] + long_c["gamma"], 5)
        avg_spread_pct = round((short_c["spread_pct"] + long_c["spread_pct"]) / 2.0, 1)
        min_oi = min(short_c["openInterest"], long_c["openInterest"])
        pop_est = round(short_c["prob_otm"] * 100.0, 1)
        legs_desc = [
            {"accion": "SELL", "tipo": "CALL", "strike": short_c["strike"], "mid": short_c["mid"], "delta": short_c["delta"], "oi": short_c["openInterest"]},
            {"accion": "BUY",  "tipo": "CALL", "strike": long_c["strike"],  "mid": long_c["mid"],  "delta": long_c["delta"],  "oi": long_c["openInterest"]},
        ]
        book_ref = "Najarian Cap. Vertical Spreads (pp. 99–100) + Selling Calls (p. 68)"
        exit_plan = f"Take Profit al 50% (+${max_profit_usd*0.5:.0f}) | Stop Loss 2x crédito | Cierre obligatorio a 7 DTE."

    # 4. BEAR PUT DEBIT SPREAD (Bajista + IV Barata/Neutra)
    elif direction == "BAJISTA" and len(puts) >= 2:
        long_p = _pick_leg_by_delta(puts, 0.58, "PUT")
        short_p = _pick_leg_by_strike(puts, long_p["strike"] - target_width, exclude_strike=long_p["strike"])
        if short_p["strike"] > long_p["strike"]:
            long_p, short_p = short_p, long_p
        width = round(long_p["strike"] - short_p["strike"], 2)
        debit = max(0.05, round(long_p["mid"] - short_p["mid"], 2))
        debit = min(debit, round(width * 0.85, 2))
        strategy_name = "Bear Put Debit Spread"
        strategy_type = "DEBIT"
        entry_price = debit
        max_loss_usd = round(debit * 100.0, 2)
        max_profit_usd = round(max(0.05, width - debit) * 100.0, 2)
        breakevens = [round(long_p["strike"] - debit, 2)]
        net_delta = round(long_p["delta"] - short_p["delta"], 3)
        net_theta = round((long_p["theta"] - short_p["theta"]) * 100.0, 2)
        net_vega = round((long_p["vega"] - short_p["vega"]) * 100.0, 2)
        net_gamma = round(long_p["gamma"] - short_p["gamma"], 5)
        avg_spread_pct = round((long_p["spread_pct"] + short_p["spread_pct"]) / 2.0, 1)
        min_oi = min(long_p["openInterest"], short_p["openInterest"])
        pop_est = round(long_p["prob_itm"] * 100.0, 1)
        legs_desc = [
            {"accion": "BUY",  "tipo": "PUT", "strike": long_p["strike"],  "mid": long_p["mid"],  "delta": long_p["delta"],  "oi": long_p["openInterest"]},
            {"accion": "SELL", "tipo": "PUT", "strike": short_p["strike"], "mid": short_p["mid"], "delta": short_p["delta"], "oi": short_p["openInterest"]},
        ]
        book_ref = "Najarian Cap. Vertical Spreads (pp. 99–102)"
        exit_plan = f"Regla Najarian (p. 68): Take Profit al +80% (+${min(max_profit_usd, max_loss_usd*0.8):.0f}) | Stop Loss al -50% (-${max_loss_usd*0.5:.0f}) | Cierre a 7 DTE."

    # 5. IRON CONDOR (Neutral + IV Cara o default neutral)
    elif len(puts) >= 2 and len(calls) >= 2:
        short_p = _pick_leg_by_delta(puts, 0.22, "PUT")
        long_p = _pick_leg_by_strike(puts, short_p["strike"] - target_width, exclude_strike=short_p["strike"])
        short_c = _pick_leg_by_delta(calls, 0.22, "CALL")
        long_c = _pick_leg_by_strike(calls, short_c["strike"] + target_width, exclude_strike=short_c["strike"])
        put_cred = max(0.03, round(short_p["mid"] - long_p["mid"], 2))
        call_cred = max(0.03, round(short_c["mid"] - long_c["mid"], 2))
        total_cred = round(put_cred + call_cred, 2)
        w_max = max(abs(short_p["strike"] - long_p["strike"]), abs(long_c["strike"] - short_c["strike"]))
        strategy_name = "Iron Condor (4 Patas · Rango)"
        strategy_type = "CONDOR"
        entry_price = total_cred
        max_profit_usd = round(total_cred * 100.0, 2)
        max_loss_usd = round(max(0.10, w_max - total_cred) * 100.0, 2)
        breakevens = [round(short_p["strike"] - total_cred, 2), round(short_c["strike"] + total_cred, 2)]
        net_delta = round((-short_p["delta"] + long_p["delta"]) + (-short_c["delta"] + long_c["delta"]), 3)
        net_theta = round(((-short_p["theta"] + long_p["theta"]) + (-short_c["theta"] + long_c["theta"])) * 100.0, 2)
        net_vega = round(((-short_p["vega"] + long_p["vega"]) + (-short_c["vega"] + long_c["vega"])) * 100.0, 2)
        net_gamma = round((-short_p["gamma"] + long_p["gamma"]) + (-short_c["gamma"] + long_c["gamma"]), 5)
        avg_spread_pct = round((short_p["spread_pct"] + short_c["spread_pct"]) / 2.0, 1)
        min_oi = min(short_p["openInterest"], short_c["openInterest"])
        pop_est = round(max(40.0, (1.0 - short_p["prob_itm"] - short_c["prob_itm"]) * 100.0), 1)
        legs_desc = [
            {"accion": "BUY",  "tipo": "PUT",  "strike": long_p["strike"],  "mid": long_p["mid"],  "delta": long_p["delta"],  "oi": long_p["openInterest"]},
            {"accion": "SELL", "tipo": "PUT",  "strike": short_p["strike"], "mid": short_p["mid"], "delta": short_p["delta"], "oi": short_p["openInterest"]},
            {"accion": "SELL", "tipo": "CALL", "strike": short_c["strike"], "mid": short_c["mid"], "delta": short_c["delta"], "oi": short_c["openInterest"]},
            {"accion": "BUY",  "tipo": "CALL", "strike": long_c["strike"],  "mid": long_c["mid"],  "delta": long_c["delta"],  "oi": long_c["openInterest"]},
        ]
        book_ref = "Najarian Cap. Butterflies & Condors (p. 111: mercados en rango + alta IV)"
        exit_plan = f"Take Profit al 50% (+${max_profit_usd*0.5:.0f}) | Ajuste si rompe zona 1-SD | Cierre obligatorio a 7 DTE."

    # 6. FALLBACK DEFENSIVO (cadena extremadamente ilíquida con < 2 strikes)
    else:
        strategy_name = "HOLD (Cadena Ilíquida)"
        strategy_type = "HOLD"
        entry_price = 0.0
        max_profit_usd = 0.0
        max_loss_usd = 0.0
        breakevens = [spot]
        avg_spread_pct = 99.0
        book_ref = "Najarian Cap. Trader Psychology (p. 12: Defense Wins Championships)"
        exit_plan = "No operar: cadena sin profundidad mínima de 2 strikes líquidos."

    roc_max = round((max_profit_usd / max(1.0, max_loss_usd)) * 100.0, 1)
    rr_ratio = round(max_profit_usd / max(1.0, max_loss_usd), 2)

    return {
        "agente": "GREEKS_ARCHITECT",
        "direction": direction,
        "vol_regime": vol_reg,
        "strategy_name": strategy_name,
        "strategy_type": strategy_type,
        "expiration": exp,
        "dte": dte,
        "entry_price": entry_price,
        "max_profit_usd": max_profit_usd,
        "max_loss_usd": max_loss_usd,
        "roc_max_pct": roc_max,
        "rr_ratio": rr_ratio,
        "breakevens": breakevens,
        "pop_est_pct": pop_est,
        "net_delta": net_delta,
        "net_theta_usd": net_theta,
        "net_vega_usd": net_vega,
        "net_gamma": net_gamma,
        "avg_spread_pct": avg_spread_pct,
        "min_oi": min_oi,
        "legs": legs_desc,
        "book_ref": book_ref,
        "exit_plan": exit_plan,
        "collar_cuban": collar,
    }


def _agent_adversarial_critic(ctx: Dict[str, Any], strat: Dict[str, Any],
                              vol_out: Dict[str, Any], uoa_out: Dict[str, Any],
                              dir_out: Dict[str, Any]) -> Dict[str, Any]:
    """Agente 5: Crítico Adversarial — Ataca la tesis y calcula RTR (0–100)."""
    rtr = 82.0
    attacks = []

    # 1. Desalineación Volatilidad vs Estrategia
    if strat["strategy_type"] in ("CREDIT", "CONDOR") and vol_out["regime"] == "BUY_VOL":
        rtr -= 28.0
        attacks.append(f"Riesgo VRP: Vendiendo crédito con IV barata ({ctx['vrp_ratio']:.2f}x < 1.0).")
    if strat["strategy_type"] == "DEBIT" and vol_out["regime"] == "SELL_VOL":
        rtr -= 22.0
        attacks.append(f"Riesgo IV Crush: Comprando débito con IV cara ({ctx['vrp_ratio']:.2f}x > 1.05).")

    # 2. Divergencia entre Técnico y Smart Money UOA
    if dir_out["bias"] != "NEUTRAL" and uoa_out["bias"] != "NEUTRAL" and dir_out["bias"] != uoa_out["bias"]:
        rtr -= 18.0
        attacks.append(f"Divergencia de flujo: Técnico es {dir_out['bias']} pero HeatSeeker UOA es {uoa_out['bias']}.")

    # 3. Fricción de Bid-Ask (Microestructura)
    if strat["avg_spread_pct"] > 15.0:
        rtr -= 16.0
        attacks.append(f"Slippage elevado: Bid-Ask promedio {strat['avg_spread_pct']:.1f}% erosiona el edge.")

    # 4. Asimetría Risk/Reward (Regla Najarian p. 12: "don't risk $10,000 to make $500")
    if strat["rr_ratio"] < 0.25:
        rtr -= 20.0
        attacks.append(f"Mala asimetría R:R ({strat['rr_ratio']:.2f}:1) viola regla 'Defense Wins Championships' (p. 12).")

    # 5. Theta negativo en Debit Spreads con poco DTE
    if strat["strategy_type"] == "DEBIT" and strat["dte"] < 21:
        rtr -= 15.0
        attacks.append(f"Decaimiento Theta acelerado: solo {strat['dte']} DTE en posición compradora.")

    if not attacks:
        attacks.append("Tesis consistente: régimen de volatilidad, dirección y liquidez alineados con el Expected Move 1-SD.")

    rtr_final = int(max(10, min(95, round(rtr))))
    return {
        "agente": "ADVERSARIAL_CRITIC",
        "rtr_score": rtr_final,
        "attacks": attacks,
        "verdict": "ROBUSTA" if rtr_final >= 60 else ("PRECAUCION" if rtr_final >= 40 else "FRAGIL"),
    }


def _agent_compliance(strat: Dict[str, Any], critic: Dict[str, Any],
                      account_size: float, max_risk_pct: float) -> Dict[str, Any]:
    """Agente 6: Compliance Officer — 7 Reglas Duras (VETO inapelable)."""
    max_risk_usd = account_size * (max_risk_pct / 100.0)
    gates = [
        {"gate": "1_sizing_cuenta", "ok": strat["max_loss_usd"] <= max_risk_usd,
         "detalle": f"Riesgo máx ${strat['max_loss_usd']:.0f} <= {max_risk_pct:.1f}% cuenta (${max_risk_usd:.0f})"},
        {"gate": "2_defense_rr_najarian", "ok": strat["rr_ratio"] >= 0.22,
         "detalle": f"Reward/Risk {strat['rr_ratio']:.2f}:1 >= 0.22 (Najarian p. 12)"},
        {"gate": "3_liquidez_bid_ask", "ok": strat["avg_spread_pct"] <= 20.0,
         "detalle": f"Spread promedio {strat['avg_spread_pct']:.1f}% <= 20%"},
        {"gate": "4_ventana_dte", "ok": 15 <= strat["dte"] <= 60,
         "detalle": f"DTE={strat['dte']} días (15–60d sin explosión Gamma semanal)"},
        {"gate": "5_robustez_RTR", "ok": critic["rtr_score"] >= 40,
         "detalle": f"RTR Adversarial {critic['rtr_score']}/100 >= 40"},
        {"gate": "6_riesgo_definido", "ok": strat["max_loss_usd"] > 0 and len(strat["legs"]) >= 2,
         "detalle": f"Estrategia con piso contractual ({len(strat['legs'])} patas, cero riesgo ilimitado)"},
        {"gate": "7_plan_salida_obligatorio", "ok": bool(strat["exit_plan"]),
         "detalle": "Regla de cierre temprano pre-codificada (evita asignación/pin risk)"},
    ]
    passed = sum(1 for g in gates if g["ok"])
    critical_fail = [g["gate"] for g in gates if not g["ok"] and g["gate"] in (
        "1_sizing_cuenta", "2_defense_rr_najarian", "5_robustez_RTR"
    )]
    aprobado = (len(critical_fail) == 0 and passed >= 5)
    return {
        "agente": "COMPLIANCE_VETO",
        "aprobado": aprobado,
        "gates_passed": passed,
        "gates_total": len(gates),
        "vetos": [g["detalle"] for g in gates if not g["ok"]],
        "gates": gates,
    }


def _optional_gemini_pm_narrative(ctx: Dict[str, Any], strat: Dict[str, Any],
                                  vol_out: Dict[str, Any], uoa_out: Dict[str, Any],
                                  dir_out: Dict[str, Any], critic: Dict[str, Any],
                                  comp: Dict[str, Any]) -> Optional[str]:
    """Si el usuario activa Gemini Flash en vivo, genera un dictamen ejecutivo estilo Mesa de Dinero SAB."""
    try:
        if PARENT_DIR not in sys.path:
            sys.path.insert(0, PARENT_DIR)
        from dotenv import load_dotenv
        load_dotenv(os.path.join(PARENT_DIR, ".env"))
        from agents.gemini_client import get_client
        client = get_client()
        if client is None:
            return None
        system = (
            "Eres el Head Options Trader institucional de una SAB en Lima, entrenado en la "
            "metodología de Jon & Pete Najarian (How We Trade Options). "
            "Responde en JSON: {\"resumen_ejecutivo\": \"...\", \"porque_esta_estrategia\": \"...\", \"riesgo_principal\": \"...\"}. "
            "Usa SOLO los datos numéricos provistos, máximo 3 líneas por campo, tono bancario de alta densidad."
        )
        payload = {
            "activo": ctx["symbol"], "spot": ctx["spot"], "iv_pct": ctx["atm_iv_pct"],
            "hv30_pct": round(ctx["hv30"] * 100, 1), "vrp_ratio": ctx["vrp_ratio"],
            "expected_move_1sd": ctx.get("expected_move_1sd"),
            "vol_agent": vol_out["decision"], "uoa_agent": uoa_out["bias"],
            "tech_agent": dir_out["bias"], "estrategia": strat["strategy_name"],
            "legs": strat["legs"], "max_profit_usd": strat["max_profit_usd"],
            "max_loss_usd": strat["max_loss_usd"], "rtr": critic["rtr_score"],
            "compliance_aprobado": comp["aprobado"], "vetos": comp["vetos"],
        }
        out = client.chat_json(system, json.dumps(payload, ensure_ascii=False), agente="OPTIONS_PM")
        if isinstance(out, dict) and out.get("resumen_ejecutivo"):
            return (
                f"**Dictamen Gemini Flash (Mesa SAB):** {out.get('resumen_ejecutivo')}\n\n"
                f"**Arquitectura Najarian:** {out.get('porque_esta_estrategia', '')}\n\n"
                f"**Riesgo a Vigilar:** {out.get('riesgo_principal', '')}"
            )
    except Exception:
        return None
    return None


def run_options_swarm(chain_bundle: Dict[str, Any],
                      account_size: float = 5000.0,
                      max_risk_pct: float = 5.0,
                      target_width: float = 5.0,
                      use_gemini_live: bool = False) -> Dict[str, Any]:
    """
    Ejecuta la cascada completa de los 10 Agentes Sinápticos de Opciones,
    registra las 14 sinapsis en JSONL y emite el Trade Ticket final + Collar Mark Cuban.
    """
    ctx = chain_bundle["context"]
    chains = chain_bundle["chains"]
    uoa_alerts = chain_bundle.get("uoa_alerts", [])

    events = []
    ts = datetime.now().isoformat(timespec="seconds")

    def emit(frm: str, to: str, kind: str, label: str, color: str):
        events.append({"ts": ts, "from": frm, "to": to, "kind": kind, "label": label, "color": color})

    n_contracts = sum(len(c.get("puts", [])) + len(c.get("calls", [])) for c in chains)
    emit("OPRA_MARKET", "DATA_ENGINEER", "data", f"{ctx['symbol']} ({n_contracts} contratos)", "#38bdf8")

    # 1. Especialistas en paralelo
    vol_out = _agent_volatility(ctx)
    uoa_out = _agent_uoa_heatseeker(ctx, uoa_alerts)
    dir_out = _agent_directional_tech(ctx)

    emit("DATA_ENGINEER", "VOLATILITY_AGENT", "data", f"IV {ctx['atm_iv_pct']}% / HV {ctx['hv30']*100:.0f}%", "#38bdf8")
    emit("DATA_ENGINEER", "UOA_HEATSEEKER", "data", f"{len(uoa_alerts)} alertas UOA", "#38bdf8")
    emit("DATA_ENGINEER", "DIRECTIONAL_TECH", "data", f"Spot ${ctx['spot']:.2f}", "#38bdf8")

    # 2. Arquitecto de Griegas y Estrategia Najarian
    strat = _agent_greeks_architect(ctx, chains, vol_out, uoa_out, dir_out, target_width=target_width)

    c_vol = "#f59e0b" if vol_out["regime"] == "SELL_VOL" else "#38bdf8"
    c_uoa = "#22c55e" if uoa_out["bias"] == "ALCISTA" else ("#f43f5e" if uoa_out["bias"] == "BAJISTA" else "#e3b341")
    c_dir = "#22c55e" if dir_out["bias"] == "ALCISTA" else ("#f43f5e" if dir_out["bias"] == "BAJISTA" else "#e3b341")

    emit("VOLATILITY_AGENT", "GREEKS_ARCHITECT", "signal", f"{vol_out['decision']} ({vol_out['confidence']}%)", c_vol)
    emit("UOA_HEATSEEKER", "GREEKS_ARCHITECT", "signal", f"UOA {uoa_out['bias']} ({uoa_out['confidence']}%)", c_uoa)
    emit("DIRECTIONAL_TECH", "GREEKS_ARCHITECT", "signal", f"TECH {dir_out['bias']} ({dir_out['confidence']}%)", c_dir)

    # 3. Crítico Adversarial
    critic = _agent_adversarial_critic(ctx, strat, vol_out, uoa_out, dir_out)
    emit("GREEKS_ARCHITECT", "ADVERSARIAL_CRITIC", "proposal", strat["strategy_name"], "#a855f7")

    # 4. Compliance Officer (VETO)
    comp = _agent_compliance(strat, critic, account_size, max_risk_pct)
    c_rtr = "#22c55e" if critic["rtr_score"] >= 60 else ("#f59e0b" if critic["rtr_score"] >= 40 else "#f43f5e")
    emit("ADVERSARIAL_CRITIC", "COMPLIANCE_VETO", "rtr", f"RTR {critic['rtr_score']}/100", c_rtr)

    # 5. Head Options Trader (PM)
    c_gate = "#22c55e" if comp["aprobado"] else "#f43f5e"
    emit("COMPLIANCE_VETO", "HEAD_TRADER", "gate", f"{'APROBADO' if comp['aprobado'] else 'VETO'} ({comp['gates_passed']}/7)", c_gate)

    final_action = "EJECUTAR" if comp["aprobado"] else "HOLD (VETO)"
    final_conf = int(round((vol_out["confidence"] * 0.30 + dir_out["confidence"] * 0.25 + uoa_out["confidence"] * 0.20 + critic["rtr_score"] * 0.25)))
    if not comp["aprobado"]:
        final_conf = min(final_conf, 45)

    gemini_narrative = _optional_gemini_pm_narrative(ctx, strat, vol_out, uoa_out, dir_out, critic, comp) if use_gemini_live else None

    c_dec = "#22c55e" if comp["aprobado"] else "#e3b341"
    emit("HEAD_TRADER", "AUDIT_ARCHIVIST", "decision", f"{final_action} {final_conf}/100", c_dec)

    ticket = {
        "ts": ts,
        "symbol": ctx["symbol"],
        "spot": ctx["spot"],
        "final_action": final_action,
        "confidence": final_conf,
        "strategy_name": strat["strategy_name"],
        "strategy_type": strat["strategy_type"],
        "direction": strat["direction"],
        "vol_regime": strat["vol_regime"],
        "expiration": strat["expiration"],
        "dte": strat["dte"],
        "entry_price": strat["entry_price"],
        "max_profit_usd": strat["max_profit_usd"],
        "max_loss_usd": strat["max_loss_usd"],
        "roc_max_pct": strat["roc_max_pct"],
        "rr_ratio": strat["rr_ratio"],
        "pop_est_pct": strat["pop_est_pct"],
        "breakevens": strat["breakevens"],
        "legs": strat["legs"],
        "exit_plan": strat["exit_plan"],
        "book_ref": strat["book_ref"],
        "rtr_score": critic["rtr_score"],
        "compliance_ok": comp["aprobado"],
        "gates_passed": comp["gates_passed"],
        "modo_pm": "gemini-flash-live" if gemini_narrative else "determinista-najarian",
    }

    # Guardar auditoría inmutable
    os.makedirs(AUDIT_DIR, exist_ok=True)
    with open(SWARM_EVENTS_PATH, "w", encoding="utf-8") as f:
        for ev in events:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")
    with open(SWARM_TICKETS_PATH, "a", encoding="utf-8") as f:
        f.write(json.dumps(ticket, ensure_ascii=False) + "\n")

    return {
        "ticket": ticket,
        "events": events,
        "agents": {
            "volatility": vol_out,
            "uoa": uoa_out,
            "directional": dir_out,
            "architect": strat,
            "critic": critic,
            "compliance": comp,
        },
        "gemini_narrative": gemini_narrative,
    }
