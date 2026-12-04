"""
Paper Broker de Opciones para Cuentas Pequeñas ($5,000 por defecto).
Aplica guardrails duros contra sobre-apalancamiento:
  - Riesgo máximo por operación: configurable (default 3%–5% de la cuenta).
  - Tope de Buying Power desplegado en cartera: máximo 35% (evita ruina correlacionada).
  - Alertas automáticas de cierre temprano (50% TP / 2x SL / 7 DTE).
"""

import json
import os
from datetime import datetime, date
from typing import Dict, Any, List, Optional

from bsm_engine import bsm_put
from options_data import RISK_FREE_RATE

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(BASE_DIR, "auditoria_opciones")
STATE_PATH = os.path.join(AUDIT_DIR, "options_portfolio.json")
TRADES_LOG = os.path.join(AUDIT_DIR, "options_trades.jsonl")


class SmallAccountOptionsBroker:
    """Gestor de cartera de Bull Put Credit Spreads con control institucional."""

    def __init__(self, initial_equity: float = 5000.0,
                 max_risk_per_trade_pct: float = 5.0,
                 max_portfolio_bpr_pct: float = 35.0,
                 commission_per_leg: float = 0.65):
        self.max_risk_per_trade_pct = max_risk_per_trade_pct
        self.max_portfolio_bpr_pct = max_portfolio_bpr_pct
        self.commission_per_leg = commission_per_leg
        self.state = self._load(initial_equity)

    def _load(self, initial_equity: float) -> Dict[str, Any]:
        if os.path.exists(STATE_PATH):
            try:
                with open(STATE_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "initial_equity": initial_equity,
            "cash": initial_equity,
            "realized_pnl": 0.0,
            "total_commissions": 0.0,
            "open_spreads": [],
            "closed_count": 0,
            "wins": 0,
        }

    def save(self) -> None:
        os.makedirs(AUDIT_DIR, exist_ok=True)
        with open(STATE_PATH, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def reset(self, new_equity: float = 5000.0) -> None:
        self.state = {
            "initial_equity": float(new_equity),
            "cash": float(new_equity),
            "realized_pnl": 0.0,
            "total_commissions": 0.0,
            "open_spreads": [],
            "closed_count": 0,
            "wins": 0,
        }
        self.save()

    def total_bpr_locked(self) -> float:
        return sum(float(p["bpr_locked_usd"]) for p in self.state["open_spreads"])

    def equity_estimate(self) -> float:
        return round(self.state["cash"] + self.total_bpr_locked(), 2)

    def open_spread(self, spread: Dict[str, Any], contracts: int = 1,
                    allow_override_sizing: bool = False) -> Dict[str, Any]:
        """Abre un Bull Put Credit Spread validando los límites de riesgo de cuenta."""
        contracts = max(1, int(contracts))
        eq = self.equity_estimate()
        max_loss_total = float(spread["max_loss_usd"]) * contracts
        credit_total = float(spread["max_profit_usd"]) * contracts
        comm = round(self.commission_per_leg * 2.0 * contracts, 2)  # 2 patas

        risk_pct = (max_loss_total / eq * 100.0) if eq > 0 else 100.0
        new_bpr_pct = ((self.total_bpr_locked() + max_loss_total) / eq * 100.0) if eq > 0 else 100.0

        if not allow_override_sizing:
            if risk_pct > self.max_risk_per_trade_pct + 0.05:
                return {
                    "ok": False,
                    "error": f"VETO SIZING: Riesgo ${max_loss_total:.0f} ({risk_pct:.1f}%) excede tope {self.max_risk_per_trade_pct:.1f}% de cuenta."
                }
            if new_bpr_pct > self.max_portfolio_bpr_pct + 0.05:
                return {
                    "ok": False,
                    "error": f"VETO CARTERA: Buying Power bloqueado subiría a {new_bpr_pct:.1f}% > tope anti-correlación {self.max_portfolio_bpr_pct:.1f}%."
                }

        if max_loss_total + comm > self.state["cash"]:
            return {"ok": False, "error": "Efectivo libre insuficiente para cubrir la reserva de margen (BPR)."}

        pos_id = f"POS-{len(self.state['open_spreads']) + self.state['closed_count'] + 1:03d}"
        pos = {
            "pos_id": pos_id,
            "opened_at": datetime.now().isoformat(timespec="seconds"),
            "symbol": spread["symbol"],
            "expiration": spread["expiration"],
            "k_short": spread["k_short"],
            "k_long": spread["k_long"],
            "contracts": contracts,
            "entry_credit": spread["net_credit"],
            "credit_total_usd": round(credit_total, 2),
            "bpr_locked_usd": round(max_loss_total, 2),
            "tp_50_price": round(spread["net_credit"] * 0.50, 2),
            "sl_2x_price": round(min(spread["width"], spread["net_credit"] * 3.0), 2),
            "short_iv": spread["short_iv"],
            "long_iv": spread["long_iv"],
            "net_theta_usd": round(spread["net_theta_usd"] * contracts, 2),
            "commission_open": comm,
        }

        # Bloquear margen (BPR) y descontar comisión de apertura
        self.state["cash"] = round(self.state["cash"] - max_loss_total - comm, 2)
        self.state["total_commissions"] = round(self.state["total_commissions"] + comm, 2)
        self.state["open_spreads"].append(pos)
        self.save()
        self._append_log({"event": "OPEN", **pos})
        return {"ok": True, "position": pos}

    def mark_to_market(self, spot_prices: Dict[str, float]) -> List[Dict[str, Any]]:
        """Valúa cada spread abierto con BSM y evalúa alertas 50% TP / 2x SL / 7 DTE."""
        today = date.today()
        rows = []
        for pos in self.state["open_spreads"]:
            sym = pos["symbol"]
            spot = spot_prices.get(sym)
            try:
                exp_dt = datetime.strptime(pos["expiration"], "%Y-%m-%d").date()
                dte_rem = max(0, (exp_dt - today).days)
            except Exception:
                dte_rem = 15

            if spot and spot > 0:
                T_rem = max(dte_rem / 365.0, 1e-5)
                p_s = bsm_put(spot, pos["k_short"], T_rem, RISK_FREE_RATE, pos["short_iv"])["price"]
                p_l = bsm_put(spot, pos["k_long"], T_rem, RISK_FREE_RATE, pos["long_iv"])["price"]
                curr_debit = max(0.01, round(p_s - p_l, 2))
            else:
                curr_debit = pos["entry_credit"]

            unrealized_pnl = round((pos["entry_credit"] - curr_debit) * 100.0 * pos["contracts"], 2)
            pct_max_profit = round((unrealized_pnl / pos["credit_total_usd"]) * 100.0, 1) if pos["credit_total_usd"] > 0 else 0.0

            if pct_max_profit >= 50.0:
                signal = "CERRAR (TP 50%)"
            elif unrealized_pnl <= -(pos["credit_total_usd"] * 2.0):
                signal = "CERRAR (SL 2x)"
            elif dte_rem <= 7:
                signal = "CERRAR (<=7 DTE)"
            else:
                signal = "MANTENER"

            rows.append({
                **pos,
                "dte_rem": dte_rem,
                "curr_debit": curr_debit,
                "unrealized_pnl_usd": unrealized_pnl,
                "pct_max_profit": pct_max_profit,
                "signal": signal,
            })
        return rows

    def close_spread(self, pos_id: str, close_debit: float, reason: str = "Cierre manual") -> Dict[str, Any]:
        """Cierra un spread abierto, libera el BPR bloqueado y contabiliza el PnL neto."""
        idx = next((i for i, p in enumerate(self.state["open_spreads"]) if p["pos_id"] == pos_id), None)
        if idx is None:
            return {"ok": False, "error": f"Posición {pos_id} no encontrada."}

        pos = self.state["open_spreads"].pop(idx)
        contracts = pos["contracts"]
        comm_close = round(self.commission_per_leg * 2.0 * contracts, 2)
        gross_pnl = round((pos["entry_credit"] - float(close_debit)) * 100.0 * contracts, 2)
        net_pnl = round(gross_pnl - comm_close, 2)

        # Liberar BPR + acreditar PnL neto
        self.state["cash"] = round(self.state["cash"] + pos["bpr_locked_usd"] + net_pnl, 2)
        self.state["realized_pnl"] = round(self.state["realized_pnl"] + net_pnl, 2)
        self.state["total_commissions"] = round(self.state["total_commissions"] + comm_close, 2)
        self.state["closed_count"] += 1
        if net_pnl > 0:
            self.state["wins"] += 1
        self.save()

        rec = {
            "event": "CLOSE",
            "closed_at": datetime.now().isoformat(timespec="seconds"),
            "pos_id": pos_id,
            "symbol": pos["symbol"],
            "strikes": f"{pos['k_short']}/{pos['k_long']}",
            "contracts": contracts,
            "entry_credit": pos["entry_credit"],
            "close_debit": round(float(close_debit), 2),
            "net_pnl_usd": net_pnl,
            "reason": reason,
        }
        self._append_log(rec)
        return {"ok": True, "record": rec}

    def _append_log(self, rec: Dict[str, Any]) -> None:
        os.makedirs(AUDIT_DIR, exist_ok=True)
        with open(TRADES_LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
