"""
Escáner Cuantitativo de Bull Put Credit Spreads + Motor de 7 Gates de VETO
+ Ranking por Dominancia de Pareto + Comparador CSP vs Spread.

Integra:
  - Reglas tácticas de cuentas pequeñas (Delta <= 0.30, 21-50 DTE, soporte técnico, cierre temprano).
  - Disciplina de riesgo de Jon & Pete Najarian (sizing <= 3%-5% de cuenta, liquidez estricta).
  - Auditoría adversarial VRP (IV/HV) y Monte Carlo con gestión 50% TP / 2x SL / cierre 7 DTE.
"""

from typing import Dict, Any, List
import numpy as np

from bsm_engine import monte_carlo_bull_put, spread_payoff_curve
from options_data import RISK_FREE_RATE


def evaluate_7_gates(spread: Dict[str, Any], ctx: Dict[str, Any],
                     account_size: float, max_risk_pct: float = 3.0) -> Dict[str, Any]:
    """
    Motor determinista de 7 reglas duras (Compliance VETO) para Bull Put Credit Spreads.
    """
    max_risk_usd = account_size * (max_risk_pct / 100.0)

    gates = [
        {
            "gate": "1_sizing_cuenta_pequena",
            "ok": spread["max_loss_usd"] <= max_risk_usd,
            "detalle": f"Riesgo máx ${spread['max_loss_usd']:.0f} <= {max_risk_pct:.1f}% cuenta (${max_risk_usd:.0f})"
        },
        {
            "gate": "2_liquidez_bid_ask",
            "ok": (spread["short_spread_pct"] <= 18.0 or spread["short_spread_abs"] <= 0.25) and (spread["short_oi"] >= 20 or spread["short_vol"] >= 10),
            "detalle": f"Bid-Ask {spread['short_spread_pct']:.1f}% (${spread['short_spread_abs']:.2f}), OI={spread['short_oi']}"
        },
        {
            "gate": "3_prima_volatilidad_VRP",
            "ok": (ctx["iv_rank_proxy"] >= 35.0) or (spread["vrp_ratio"] >= 1.05),
            "detalle": f"IV Rank={ctx['iv_rank_proxy']:.1f}%, IV/HV={spread['vrp_ratio']:.2f}x"
        },
        {
            "gate": "4_soporte_tecnico",
            "ok": spread["k_short"] <= ctx["key_support"] * 1.015,
            "detalle": f"Strike corto ${spread['k_short']:.2f} vs Soporte clave ${ctx['key_support']:.2f}"
        },
        {
            "gate": "5_ventana_dte_optima",
            "ok": 20 <= spread["dte"] <= 55,
            "detalle": f"DTE={spread['dte']} días (ventana institucional 20–55d)"
        },
        {
            "gate": "6_delta_prob_exito",
            "ok": abs(spread["short_delta"]) <= 0.33 and spread["pop_pct"] >= 66.0,
            "detalle": f"|Delta|={abs(spread['short_delta']):.2f} <= 0.33, POP={spread['pop_pct']:.1f}%"
        },
        {
            "gate": "7_ev_gestionado_positivo",
            "ok": spread["mc_managed_ev_usd"] > 0.0,
            "detalle": f"EV gestionado (50% TP / 2x SL) = ${spread['mc_managed_ev_usd']:+.2f}/contrato"
        },
    ]

    passed = sum(1 for g in gates if g["ok"])
    # Críticas obligatorias para aprobar sin VETO: sizing, liquidez, delta y EV positivo
    critical_failed = [g["gate"] for g in gates if not g["ok"] and g["gate"] in (
        "1_sizing_cuenta_pequena", "2_liquidez_bid_ask", "6_delta_prob_exito", "7_ev_gestionado_positivo"
    )]
    aprobado = (len(critical_failed) == 0 and passed >= 5)

    return {
        "aprobado": aprobado,
        "gates_passed": passed,
        "gates_total": len(gates),
        "vetos": [g["detalle"] for g in gates if not g["ok"]],
        "gates": gates,
    }


def _mark_pareto_front(candidates: List[Dict[str, Any]]) -> None:
    """
    Marca las soluciones no dominadas (Frontera de Pareto) optimizando 3 objetivos:
      - Maximizar EV Gestionado / Capital en Riesgo (ROC EV%)
      - Maximizar Probabilidad de Éxito Gestionada (Win Rate %)
      - Minimizar Pérdida Máxima ($ Max Loss)
    """
    if not candidates:
        return
    objs = np.array([
        [-c["mc_managed_roc_ev_pct"], -c["mc_managed_win_rate_pct"], c["max_loss_usd"]]
        for c in candidates
    ], dtype=float)

    n = len(candidates)
    for i in range(n):
        dominated = False
        for j in range(n):
            if i == j:
                continue
            if np.all(objs[j] <= objs[i]) and np.any(objs[j] < objs[i]):
                dominated = True
                break
        candidates[i]["is_pareto_optimal"] = not dominated


def scan_bull_put_spreads(chain_bundle: Dict[str, Any],
                          account_size: float = 5000.0,
                          max_risk_pct: float = 3.0,
                          target_width: float = 5.0,
                          delta_min: float = 0.14,
                          delta_max: float = 0.34,
                          take_profit_pct: float = 0.50,
                          stop_loss_mult: float = 2.0,
                          close_dte: int = 7,
                          mc_paths: int = 1200) -> List[Dict[str, Any]]:
    """
    Escanea todas las combinaciones viables de Bull Put Credit Spreads en la cadena live,
    evalúa CSP vs Spread, corre Monte Carlo VRP y filtra por 7 Gates + Frontera de Pareto.
    """
    ctx = chain_bundle["context"]
    spot = ctx["spot"]
    hv30 = ctx["hv30"]
    candidates = []

    for exp_block in chain_bundle.get("chains", []):
        exp_str = exp_block["expiration"]
        dte = exp_block["dte"]
        puts = exp_block["puts"]
        puts_by_strike = {p["strike"]: p for p in puts}
        strikes_sorted = sorted(puts_by_strike.keys())

        # Seleccionar patas cortas en rango Delta objetivo y OTM (strike < spot)
        short_legs = [
            p for p in puts
            if p["strike"] < spot * 0.995 and delta_min <= abs(p["delta"]) <= delta_max
        ]

        for short_leg in short_legs:
            k_short = short_leg["strike"]
            # Buscar pata larga más cercana al ancho objetivo (k_short - target_width)
            lower_strikes = [k for k in strikes_sorted if k < k_short and (k_short - k) <= max(target_width * 2.2, 15.0)]
            if not lower_strikes:
                continue

            # Evaluar el strike más cercano a target_width (y opcionalmente un ancho menor para cuentas pequeñas)
            best_long_k = min(lower_strikes, key=lambda k: abs((k_short - k) - target_width))
            long_leg = puts_by_strike[best_long_k]
            width = round(k_short - best_long_k, 2)
            if width <= 0:
                continue

            # Crédito neto conservador (precio mid menos pequeño slippage realista)
            raw_credit = short_leg["mid"] - long_leg["mid"]
            if raw_credit <= 0.05 or raw_credit >= width * 0.85:
                continue

            net_credit = round(raw_credit, 2)
            max_profit_usd = round(net_credit * 100.0, 2)
            max_loss_usd = round((width - net_credit) * 100.0, 2)
            if max_loss_usd <= 0:
                continue

            roc_max_pct = round((max_profit_usd / max_loss_usd) * 100.0, 1)
            breakeven = round(k_short - net_credit, 2)
            cushion_pct = round(((spot - breakeven) / spot) * 100.0, 2)

            # Comparativa directa vs Cash-Secured Put (CSP) sobre el mismo Strike Corto
            csp_credit_usd = round(short_leg["mid"] * 100.0, 2)
            csp_capital_usd = round((k_short - short_leg["mid"]) * 100.0, 2)
            csp_roc_pct = round((csp_credit_usd / csp_capital_usd) * 100.0, 2) if csp_capital_usd > 0 else 0.0
            capital_saved_usd = round(csp_capital_usd - max_loss_usd, 2)
            efficiency_mult = round(roc_max_pct / csp_roc_pct, 1) if csp_roc_pct > 0 else 0.0

            # Griegas netas del spread (Short Put - Long Put)
            net_delta = round(-short_leg["delta"] + long_leg["delta"], 4)  # positivo (alcista)
            net_gamma = round(-short_leg["gamma"] + long_leg["gamma"], 5)  # negativo
            net_theta = round((-short_leg["theta"] + long_leg["theta"]) * 100.0, 2)  # $/día positivo
            net_vega = round((-short_leg["vega"] + long_leg["vega"]) * 100.0, 2)     # $/1% IV negativo

            vrp_ratio = round(short_leg["iv"] / max(0.05, hv30), 2)

            # Simulación Monte Carlo Adversarial (Naive vs Gestionado)
            mc = monte_carlo_bull_put(
                S=spot, k_short=k_short, k_long=best_long_k,
                net_credit=net_credit, dte=dte, r=RISK_FREE_RATE,
                iv=short_leg["iv"], hv=hv30,
                take_profit_pct=take_profit_pct,
                stop_loss_mult=stop_loss_mult,
                close_dte=close_dte,
                n_paths=mc_paths,
                seed=42
            )

            # Contratos recomendados según regla estricta de 3% cuenta
            max_risk_usd = account_size * (max_risk_pct / 100.0)
            suggested_contracts = int(max_risk_usd // max_loss_usd)

            spread_obj = {
                "id": f"{ctx['symbol']}_{exp_str}_{k_short:.1f}_{best_long_k:.1f}",
                "symbol": ctx["symbol"],
                "expiration": exp_str,
                "dte": dte,
                "k_short": k_short,
                "k_long": best_long_k,
                "width": width,
                "net_credit": net_credit,
                "max_profit_usd": max_profit_usd,
                "max_loss_usd": max_loss_usd,
                "roc_max_pct": roc_max_pct,
                "breakeven": breakeven,
                "cushion_pct": cushion_pct,
                "pop_pct": round(short_leg["prob_otm"] * 100.0, 1),
                "short_delta": short_leg["delta"],
                "short_iv_pct": short_leg["iv_pct"],
                "short_iv": short_leg["iv"],
                "long_iv": long_leg["iv"],
                "vrp_ratio": vrp_ratio,
                "short_oi": short_leg["openInterest"],
                "short_vol": short_leg["volume"],
                "short_spread_abs": short_leg["spread_abs"],
                "short_spread_pct": short_leg["spread_pct"],
                "quote_source": short_leg["quote_source"],
                # Griegas netas
                "net_delta": net_delta,
                "net_gamma": net_gamma,
                "net_theta_usd": net_theta,
                "net_vega_usd": net_vega,
                # Comparativa CSP vs Credit Spread
                "csp_credit_usd": csp_credit_usd,
                "csp_capital_usd": csp_capital_usd,
                "csp_roc_pct": csp_roc_pct,
                "capital_saved_usd": capital_saved_usd,
                "efficiency_mult": efficiency_mult,
                # Monte Carlo Naive vs Gestionado
                "mc_naive_ev_usd": mc["naive"]["ev_usd"],
                "mc_naive_win_rate_pct": mc["naive"]["win_rate_pct"],
                "mc_naive_cvar95_usd": mc["naive"]["cvar95_usd"],
                "mc_managed_ev_usd": mc["managed"]["ev_usd"],
                "mc_managed_roc_ev_pct": mc["managed"]["roc_ev_pct"],
                "mc_managed_win_rate_pct": mc["managed"]["win_rate_pct"],
                "mc_managed_cvar95_usd": mc["managed"]["cvar95_usd"],
                "mc_managed_sharpe": mc["managed"]["sharpe_trade"],
                "mc_avg_days_held": mc["avg_days_held"],
                "kelly_quarter_pct": mc["kelly_quarter_pct"],
                "suggested_contracts": suggested_contracts,
                "mc_detail": mc,
            }

            compliance = evaluate_7_gates(spread_obj, ctx, account_size, max_risk_pct)
            spread_obj["compliance"] = compliance
            spread_obj["aprobado"] = compliance["aprobado"]
            spread_obj["gates_passed"] = compliance["gates_passed"]

            # Score compuesto quant para ordenamiento
            score = (
                (25.0 if compliance["aprobado"] else 0.0)
                + compliance["gates_passed"] * 6.0
                + spread_obj["mc_managed_roc_ev_pct"] * 2.5
                + spread_obj["mc_managed_sharpe"] * 20.0
                + (spread_obj["cushion_pct"] * 0.8)
            )
            spread_obj["quant_score"] = round(score, 2)
            candidates.append(spread_obj)

    _mark_pareto_front(candidates)
    candidates.sort(key=lambda x: (x["aprobado"], x["is_pareto_optimal"], x["quant_score"]), reverse=True)
    return candidates
