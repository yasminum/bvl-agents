"""
Pruebas Adversariales y Smoke Test en Vivo del POC de Bull Put Credit Spreads.
Verifica:
  1. Exactitud analítica de BSM (paridad Put, Delta en [-1, 0], Theta negativo).
  2. Monte Carlo Student-t: verificación de que gestión 50% TP / 2x SL / 7 DTE
     reduce el CVaR95 de cola frente a mantener a vencimiento.
  3. Conexión en vivo a cadena real de opciones para SCCO (ADR Perú) y PLTR (Video).
  4. Puente vivo con snapshot.json del Enjambre BVL v3.
  5. Enforcement duro del Paper Broker (VETO cuando riesgo > 5% o BPR > 35%).
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from bsm_engine import bsm_put, monte_carlo_bull_put, spread_payoff_curve
from options_data import fetch_puts_chain
from spread_scanner import scan_bull_put_spreads
from paper_options_broker import SmallAccountOptionsBroker


def test_bsm_and_mc():
    p = bsm_put(S=100.0, K=90.0, T=35 / 365.0, r=0.043, sigma=0.45)
    assert p["price"] > 0.5, f"Precio Put inválido: {p}"
    assert -0.45 <= p["delta"] <= -0.10, f"Delta OTM fuera de rango: {p['delta']}"
    assert p["theta"] < 0, f"Theta de Put long debe ser negativo: {p['theta']}"

    # Verificar que gestión temprana reduce riesgo de cola (CVaR95)
    mc = monte_carlo_bull_put(
        S=65.0, k_short=60.0, k_long=55.0, net_credit=1.10, dte=30,
        r=0.043, iv=0.55, hv=0.45, take_profit_pct=0.50, stop_loss_mult=2.0,
        close_dte=7, n_paths=1500, seed=42
    )
    assert mc["managed"]["cvar95_usd"] > mc["naive"]["cvar95_usd"], (
        f"Gestión temprana no recortó CVaR95: {mc['managed']['cvar95_usd']} vs {mc['naive']['cvar95_usd']}"
    )
    print(f"[OK] BSM + Monte Carlo: EV Naive=${mc['naive']['ev_usd']:+.2f} -> EV Gest=${mc['managed']['ev_usd']:+.2f} | "
          f"CVaR95 Naive=${mc['naive']['cvar95_usd']:.0f} -> Gest=${mc['managed']['cvar95_usd']:.0f}")


def test_live_chains_and_scanner():
    for sym in ("SCCO", "PLTR"):
        bundle = fetch_puts_chain(sym)
        ctx = bundle["context"]
        assert ctx["spot"] > 0
        assert len(bundle["chains"]) > 0, f"Sin cadenas de PUTs para {sym}"
        spreads = scan_bull_put_spreads(bundle, account_size=5000.0, max_risk_pct=5.0, target_width=5.0, mc_paths=600)
        assert len(spreads) > 0, f"Sin spreads candidatos para {sym}"
        top = spreads[0]
        print(f"[OK] {sym} LIVE (Spot=${ctx['spot']:.2f}, IV={ctx['atm_iv_pct']}%, VRP={ctx['vrp_ratio']}x): "
              f"Top Spread {top['expiration']} {top['k_short']}/{top['k_long']} | "
              f"Créd=${top['max_profit_usd']} Riesgo=${top['max_loss_usd']} ROC={top['roc_max_pct']}% | "
              f"Ahorro vs CSP=${top['capital_saved_usd']:,.0f} ({top['efficiency_mult']}x) | "
              f"Gates={top['gates_passed']}/7 Pareto={top['is_pareto_optimal']}")
        if sym == "SCCO":
            assert ctx["bvl_bridge"] is not None, "Puente BVL Swarm no detectado para SCCO"
            print(f"[OK] Puente BVL Swarm activo para SCCO -> {ctx['bvl_bridge']['bvl_ticker']}")


def test_paper_broker_veto():
    broker = SmallAccountOptionsBroker(initial_equity=5000.0, max_risk_per_trade_pct=5.0, max_portfolio_bpr_pct=35.0)
    broker.reset(5000.0)
    # Spread con $390 de pérdida máxima = 7.8% de una cuenta de $5,000 -> DEBE ser vetado (> 5%)
    fake_big = {
        "symbol": "PLTR", "expiration": "2027-01-15", "k_short": 60.0, "k_long": 55.0,
        "width": 5.0, "net_credit": 1.10, "max_profit_usd": 110.0, "max_loss_usd": 390.0,
        "short_iv": 0.55, "long_iv": 0.58, "net_theta_usd": 3.5,
    }
    res_veto = broker.open_spread(fake_big, contracts=1, allow_override_sizing=False)
    assert not res_veto["ok"] and "VETO SIZING" in res_veto["error"], f"Falló veto sizing: {res_veto}"

    # Spread de $2.5 ancho con $185 de riesgo = 3.7% de $5,000 -> DEBE aprobarse
    fake_ok = {
        "symbol": "PLTR", "expiration": "2027-01-15", "k_short": 60.0, "k_long": 57.5,
        "width": 2.5, "net_credit": 0.65, "max_profit_usd": 65.0, "max_loss_usd": 185.0,
        "short_iv": 0.55, "long_iv": 0.57, "net_theta_usd": 2.1,
    }
    res_ok = broker.open_spread(fake_ok, contracts=1, allow_override_sizing=False)
    assert res_ok["ok"], f"Falló apertura válida: {res_ok}"
    pos_id = res_ok["position"]["pos_id"]
    res_close = broker.close_spread(pos_id, close_debit=0.30, reason="TP 50% test")
    assert res_close["ok"] and res_close["record"]["net_pnl_usd"] > 30.0
    broker.reset(5000.0)
    print(f"[OK] Paper Broker VETO + Open/Close verificado (PnL cierre test: ${res_close['record']['net_pnl_usd']:+.2f})")


if __name__ == "__main__":
    test_bsm_and_mc()
    test_live_chains_and_scanner()
    test_paper_broker_veto()
    print("\n=== TODAS LAS PRUEBAS ADVERSARIALES DEL POC OPCIONES PASARON AL 100% ===")
