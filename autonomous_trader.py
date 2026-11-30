"""
Motor de Trading Autónomo Continuo para la BVL (Bolsa de Valores de Lima).
Ejecuta ciclos de deliberación sináptica multi-agente en bucle desatendido,
aplica el VETO institucional de Compliance y ejecuta órdenes en un Paper Broker
con comisiones reales y registro inmutable en JSONL.
"""

import os
import sys
import time
import json
import logging
from datetime import datetime
import pytz

import config
from data import steward
from agents import gemini_client, roles
from agents.compliance import evaluate as evaluate_compliance
from agents.roles import portfolio_manager
from main import run_swarm, cargar_eventos, audit_csv, EVENTOS_PATH

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("AutonomousTrader")

BASE = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(BASE, "auditoria")
PORTFOLIO_PATH = os.path.join(AUDIT_DIR, "portfolio_state.json")
TRADES_PATH = os.path.join(AUDIT_DIR, "trades.jsonl")


class PaperBroker:
    """Broker simulado con microestructura real de la BVL:
    Comisiones SAB (0.5%), slippage dinámico por spread de Parkinson y efectivo retenido."""

    def __init__(self, initial_cash=100_000.0, commission_pct=0.005):
        self.initial_cash = initial_cash
        self.commission_pct = commission_pct
        self.state = self._load()

    def _load(self):
        if os.path.exists(PORTFOLIO_PATH):
            try:
                with open(PORTFOLIO_PATH, "r", encoding="utf-8") as f:
                    return json.load(f)
            except Exception:
                pass
        return {
            "cash": self.initial_cash,
            "positions": {},  # ticker: {"shares": int, "avg_cost": float}
            "equity_history": [],
            "total_trades": 0,
            "total_commissions": 0.0
        }

    def save(self):
        os.makedirs(AUDIT_DIR, exist_ok=True)
        with open(PORTFOLIO_PATH, "w", encoding="utf-8") as f:
            json.dump(self.state, f, indent=2, ensure_ascii=False)

    def get_portfolio_value(self, current_prices):
        pos_val = 0.0
        for t, pos in self.state["positions"].items():
            price = current_prices.get(t, pos.get("avg_cost", 0.0))
            pos_val += pos.get("shares", 0) * price
        return self.state["cash"] + pos_val

    def execute_rebalance(self, ticker, target_pct, current_price, reason="",
                          spread_pct=0.4, all_prices=None):
        """Rebalancea posición al porcentaje meta aplicando comisión SAB (0.5%)
        y slippage dinámico por mitad de spread de Parkinson."""
        if current_price <= 0:
            return None

        price_map = dict(all_prices or {})
        price_map[ticker] = current_price
        total_eq = self.get_portfolio_value(price_map)
        target_value = total_eq * (target_pct / 100.0)

        current_pos = self.state["positions"].get(ticker, {"shares": 0, "avg_cost": current_price})
        current_shares = current_pos["shares"]
        current_val = current_shares * current_price

        diff_val = target_value - current_val
        half_spread = max(0.0, float(spread_pct or 0.4)) / 200.0  # mitad del spread en decimal
        exec_price = round(current_price * (1.0 + half_spread if diff_val > 0 else 1.0 - half_spread), 4)
        shares_diff = int(diff_val / exec_price)

        if shares_diff == 0:
            return None

        trade_type = "COMPRA" if shares_diff > 0 else "VENTA"
        nominal = abs(shares_diff) * exec_price
        slippage_soles = abs(shares_diff) * abs(exec_price - current_price)
        comm = nominal * self.commission_pct

        if trade_type == "COMPRA":
            total_cost = nominal + comm
            if total_cost > self.state["cash"]:
                # Ajustar a efectivo disponible con reserva de 1%
                shares_diff = int((self.state["cash"] * 0.99) / (exec_price * (1 + self.commission_pct)))
                if shares_diff <= 0:
                    log.warning(f"Efectivo insuficiente para compra de {ticker}")
                    return None
                nominal = shares_diff * exec_price
                slippage_soles = abs(shares_diff) * abs(exec_price - current_price)
                comm = nominal * self.commission_pct
                total_cost = nominal + comm

            self.state["cash"] -= total_cost
            new_shares = current_shares + shares_diff
            new_avg = ((current_shares * current_pos["avg_cost"]) + nominal) / new_shares
            self.state["positions"][ticker] = {"shares": new_shares, "avg_cost": round(new_avg, 4)}

        else:  # VENTA
            shares_to_sell = min(abs(shares_diff), current_shares)
            if shares_to_sell <= 0:
                return None
            nominal = shares_to_sell * exec_price
            slippage_soles = shares_to_sell * abs(current_price - exec_price)
            comm = nominal * self.commission_pct
            net_proceeds = nominal - comm
            self.state["cash"] += net_proceeds
            new_shares = current_shares - shares_to_sell
            if new_shares == 0:
                del self.state["positions"][ticker]
            else:
                self.state["positions"][ticker]["shares"] = new_shares
            shares_diff = -shares_to_sell

        self.state["total_trades"] += 1
        self.state["total_commissions"] = round(self.state.get("total_commissions", 0.0) + comm, 4)
        self.save()

        record = {
            "ts": datetime.now().isoformat(timespec="seconds"),
            "ticker": ticker,
            "side": trade_type,
            "shares": abs(shares_diff),
            "mid_price": current_price,
            "fill_price": exec_price,
            "slippage_soles": round(slippage_soles, 2),
            "nominal": round(nominal, 2),
            "commission": round(comm, 2),
            "reason": reason,
            "cash_after": round(self.state["cash"], 2),
            "equity_total": round(self.get_portfolio_value(price_map), 2)
        }

        os.makedirs(AUDIT_DIR, exist_ok=True)
        with open(TRADES_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

        log.info(f"EJECUCION AUTONOMA: {trade_type} {abs(shares_diff)} acc. {ticker} @ S/ {exec_price:.2f} (mid S/ {current_price:.2f}) | Eq: S/ {record['equity_total']:,.2f}")
        return record


class AutonomousEngine:
    """Motor de trading autónomo desatendido:
    Inicia ciclos de deliberación sináptica con intervalos periódicos y ejecuta decisiones."""

    def __init__(self, offline_mode=False, interval_seconds=120, ignore_market_hours=True):
        self.offline_mode = offline_mode
        self.interval_seconds = interval_seconds
        self.ignore_market_hours = ignore_market_hours
        self.broker = PaperBroker()
        self.client = None if offline_mode else gemini_client.get_client()

    def is_market_open(self):
        if self.ignore_market_hours:
            return True
        tz = pytz.timezone("America/Lima")
        now = datetime.now(tz)
        if now.weekday() >= 5:  # Sábado o Domingo
            return False
        # Horario oficial rueda de bolsa BVL: 09:00 a 13:30 Lima
        t_open = now.replace(hour=9, minute=0, second=0)
        t_close = now.replace(hour=13, minute=30, second=0)
        return t_open <= now <= t_close

    def step(self):
        """Ejecuta un ciclo completo de deliberación sináptica y rebalanceo."""
        log.info("=" * 60)
        log.info("INICIO DE CICLO AUTONOMO - Sincronizando datos de mercado BVL...")

        # 1. Construir snapshot matemático con indicadores (Fibonacci, Pareto, etc.)
        try:
            snapshot = steward.build_snapshot()
        except Exception as e:
            log.error(f"Fallo al construir snapshot: {e}")
            return None

        # 2. Correr la deliberación de los 12 agentes
        log.info(f"Deliberación del Enjambre con {snapshot['meta']['n_variables']} variables...")
        resultado = run_swarm(snapshot, self.client, verbose=False)
        modo_str = "offline" if self.client is None else "gemini-flash"
        audit_csv(resultado, snapshot, modo_str)

        decision = resultado.get("decision", {})
        action_global = decision.get("decision_global", "HOLD")
        confidence = decision.get("confianza", 0)
        compliance = resultado.get("compliance", {})
        critic = resultado.get("critic", {})

        log.info(f"Veredicto del PM: {action_global} (Confianza: {confidence}/100) | RTR: {critic.get('rtr_score', 0)}/100")

        # 3. Guardrail institucional irrompible: Compliance VETO
        if not compliance.get("aprobado", False):
            log.warning(f"VETO DE COMPLIANCE ACTIVADO: Operación bloqueada. Motivo: {', '.join(compliance.get('vetos', []))}")
            return resultado

        # 4. Ejecución autónoma con precios reales y spread de Parkinson
        tickers_snap = snapshot.get("tickers", {})
        all_prices = {t: float(v.get("precio") or 0.0) for t, v in tickers_snap.items()}
        por_ticker = decision.get("por_ticker", {})

        for ticker, t_dec in por_ticker.items():
            t_action = t_dec.get("action", "HOLD")
            t_target_pct = float(t_dec.get("peso_pct") or 0.0)
            t_info = tickers_snap.get(ticker, {})
            px = float(t_info.get("precio") or 0.0)
            spread_pk = float(t_info.get("spread_parkinson_pct") or 0.4)

            if px <= 0:
                continue

            if t_action == "COMPRAR" and t_target_pct > 0:
                self.broker.execute_rebalance(
                    ticker=ticker,
                    target_pct=t_target_pct,
                    current_price=px,
                    reason=f"Compra autónoma PM conf={confidence}% | RTR={critic.get('rtr_score')}%",
                    spread_pct=spread_pk,
                    all_prices=all_prices
                )
            elif t_action == "VENDER":
                self.broker.execute_rebalance(
                    ticker=ticker,
                    target_pct=0.0,
                    current_price=px,
                    reason=f"Venta autónoma PM conf={confidence}% | RTR={critic.get('rtr_score')}%",
                    spread_pct=spread_pk,
                    all_prices=all_prices
                )

        return resultado

    def run_forever(self):
        """Bucle continuo desatendido."""
        log.info(f"Enjambre Autónomo BVL iniciado (Intervalo: {self.interval_seconds}s, Offline: {self.offline_mode})")
        while True:
            try:
                if self.is_market_open():
                    self.step()
                else:
                    log.info("Mercado BVL cerrado (Horario de negociación: 09:00 - 13:30 Lima). Esperando...")
            except KeyboardInterrupt:
                log.info("Detención manual por el usuario.")
                break
            except Exception as e:
                log.error(f"Error en ciclo autónomo: {e}", exc_info=True)

            time.sleep(self.interval_seconds)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Enjambre Autónomo Desatendido BVL")
    parser.add_argument("--offline", action="store_true", help="Modo determinista sin cuota de API")
    parser.add_argument("--interval", type=int, default=120, help="Segundos entre cada ciclo de análisis")
    parser.add_argument("--once", action="store_true", help="Ejecutar exactamente un solo ciclo y salir")
    parser.add_argument("--enforce-hours", action="store_true", help="Respetar horarios reales de la BVL (09:00 a 13:30)")
    args = parser.parse_args()

    engine = AutonomousEngine(
        offline_mode=args.offline,
        interval_seconds=args.interval,
        ignore_market_hours=not args.enforce_hours
    )

    if args.once:
        engine.step()
    else:
        engine.run_forever()
