"""POC Enjambre BVL - pipeline completo en un comando. Solo Gemini Flash.

Uso:
  cp .env.example .env      # pega GEMINI_API_KEY (gratis en aistudio.google.com/apikey)
  python main.py --offline  # corrida sin API, sin gastar cuota (reglas fijas)
  python main.py            # corrida real con Gemini Flash (4 llamadas aprox)

Flujo: Data Steward -> Technical Analyst -> News Analyst -> Adversarial Critic
       -> Portfolio Manager (guardrail HOLD) -> Linear (opcional) + CSV auditoria.
"""
import argparse
import csv
import json
import os
from datetime import date

from dotenv import load_dotenv

from agents import roles
from agents.gemini_client import make_clients
from backtest.engine import run_backtest
from data.steward import load_or_synthetic
from reporting.linear_reporter import report_decision

load_dotenv()


def run_swarm(snapshot, clients):
    debate = []
    print(">> Technical Analyst (Gemini Flash)...")
    t_tec = roles.technical_analyst(snapshot, clients["analyst"])
    debate.append(("Technical Analyst", json.dumps(t_tec, ensure_ascii=False)))
    print(f"   tesis: {t_tec.get('action')} ({t_tec.get('confidence')}/100)")
    print(">> News Analyst (Gemini Flash)...")
    t_news = roles.news_analyst(snapshot, clients["news"])
    debate.append(("News Analyst", json.dumps(t_news, ensure_ascii=False)))
    print(">> Adversarial Critic / Red Team (Gemini Flash)...")
    crit = roles.adversarial_critic(snapshot, t_tec, t_news, clients["critic"])
    debate.append(("Adversarial Critic", json.dumps(crit, ensure_ascii=False)))
    print(f"   ataques: {len(crit.get('attacks', []))} | RTR={crit.get('rtr_score')}/100")
    print(">> Portfolio Manager (Gemini Flash, guardrail HOLD)...")
    decision = roles.portfolio_manager(
        snapshot, debate, clients["decision"],
        retries=int(os.getenv("DECISION_RETRIES", "3")))
    if decision.get("_fallback"):
        print("   !! Guardrail disparado: HOLD por defecto")
    return decision, debate


def audit_csv(decision, debate, path="decisiones_auditoria.csv"):
    nuevo = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "accion", "confianza", "fallback", "justificacion",
                        "debate_json"])
        w.writerow([date.today(), decision.get("action"), decision.get("confidence"),
                    decision.get("_fallback"),
                    " | ".join(decision.get("justification", [])),
                    json.dumps(debate, ensure_ascii=False)])
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--offline", action="store_true",
                    help="sin API: cerebro determinista, cero llamadas")
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--period", default="2y")
    args = ap.parse_args()

    print("=== POC ENJAMBRE BVL (solo Gemini Flash, costo cero) ===")
    snapshot, ind = load_or_synthetic(args.tickers, args.period)
    print(snapshot)
    clients = make_clients(offline=args.offline)
    decision, debate = run_swarm(snapshot, clients)
    report_decision(decision, debate, snapshot, "POC")
    path = audit_csv(decision, debate)
    print(f"\nDECISION FINAL: {decision.get('action')} "
          f"(confianza {decision.get('confidence')}/100)")
    print(f"Auditoria: {path}")


if __name__ == "__main__":
    main()
