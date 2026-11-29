"""POC Enjambre BVL v3: 12 agentes en cascada, solo Gemini Flash, costo cero.

Uso:
  python main.py              # auto: live si hay GEMINI_API_KEY, si no offline
  python main.py --offline    # cerebro determinista, 0 llamadas (grabar demo)
  python main.py --live       # fuerza Gemini Flash (7 llamadas aprox.)
  python main.py --backtest   # walk-forward mensual 3y con costos reales

Cascada (el orden es la sinapsis del grafo):
  MERCADO -> DATA_STEWARD -> [TECHNICAL, QUANT_RISK, MACRO, NEWS, SECTOR]
    -> ADVERSARIAL CRITIC -> COMPLIANCE (veto) -> MEMORY -> PORTFOLIO MANAGER
    -> AUDIT ARCHIVIST -> (memoria+)
"""
import argparse
import csv
import json
import os
from datetime import datetime

from dotenv import load_dotenv

import config
from agents import compliance as compliance_mod
from agents import roles
from agents.gemini_client import LEDGER, GeminiClient
from data import steward

load_dotenv()
BASE = os.path.dirname(os.path.abspath(__file__))
AUDIT_DIR = os.path.join(BASE, "auditoria")
CSV_PATH = os.path.join(AUDIT_DIR, "decisiones_auditoria.csv")
EVENTOS_PATH = os.path.join(AUDIT_DIR, "eventos.jsonl")


# ------------------------------ Event bus (Buzz) ------------------------------
class EventBus:
    """Bus de eventos estilo Buzz: cada mensaje del debate queda registrado
    como una sinapsis (from -> to) para el grafo en vivo del dashboard."""

    def __init__(self):
        self.eventos = []

    def emit(self, origen, destino, kind, label, decision=None,
             confianza=None, agente=None, payload=None):
        ev = {"ts": datetime.now().isoformat(timespec="seconds"),
              "from": origen, "to": destino, "kind": kind, "label": label,
              "decision": decision, "confianza": confianza, "agente": agente,
              "payload": payload}
        self.eventos.append(ev)
        os.makedirs(AUDIT_DIR, exist_ok=True)
        with open(EVENTOS_PATH, "a", encoding="utf-8") as f:
            f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
        return ev


def cargar_eventos(n=None):
    """Lee el log de sinapsis de la ultima cascada completa."""
    if not os.path.exists(EVENTOS_PATH):
        return []
    with open(EVENTOS_PATH, encoding="utf-8") as f:
        lineas = [json.loads(x) for x in f if x.strip()]
    if not lineas:
        return []
    # Encontrar inicio de la ultima cascada con origen en MERCADO
    inicios = [i for i, x in enumerate(lineas) if x.get("from") == "MERCADO"]
    if inicios:
        idx = inicios[-1]
        candidatos = lineas[idx:]
        # Tomar los 16 eventos que conforman una cascada completa estandar
        # (MERCADO -> DATA_STEWARD, 5 analistas x2, CRITIC, COMPLIANCE, MEMORY, PM, AUDIT)
        if len(candidatos) >= 16:
            return candidatos[:16]
        return candidatos
    return lineas[-n:] if n else lineas


# ------------------------------ Enjambre --------------------------------------
def run_swarm(snapshot, client=None, on_event=None, verbose=True):
    """Ejecuta la cascada completa. on_event(evento) se dispara en cada
    sinapsis (lo usa el dashboard para animar el grafo en vivo)."""
    bus = EventBus()

    def ev(origen, destino, kind, label, **kw):
        e = bus.emit(origen, destino, kind, label, **kw)
        if on_event:
            on_event(e)
        return e

    def log(msg):
        if verbose:
            print(msg)

    n_vars = snapshot["meta"]["n_variables"]
    ev("MERCADO", "DATA_STEWARD", "datos",
       f"OHLCV BVL + macro ({n_vars} vars)", agente="DATA_STEWARD",
       payload=snapshot["meta"])
    log(f">> DATA STEWARD: snapshot con {n_vars} variables listo "
        f"({snapshot['meta']['fuente_bvl']})")

    tesis = {}
    for rol, fn, etiqueta in [
            ("TECHNICAL", roles.technical, "Technical Analyst"),
            ("QUANT_RISK", roles.quant_risk, "Quant Risk"),
            ("MACRO", roles.macro, "Macro Strategist"),
            ("NEWS", roles.news, "News & Sentiment"),
            ("SECTOR", roles.sector, "Sector Strategist")]:
        ev("DATA_STEWARD", rol, "encargo", "matriz de variables", agente=rol)
        log(f">> {etiqueta} ({'Gemini Flash' if client else 'determinista'})...")
        t = fn(snapshot, client)
        tesis[rol] = t
        accion = t.get("action", "HOLD")
        conf = t.get("confidence", 0)
        ev(rol, "CRITIC", "tesis", f"{accion} {conf}/100",
           decision=accion, confianza=conf, agente=rol, payload=t)
        log(f"   tesis: {accion} ({conf}/100)"
            + ("  [fallback determinista]" if t.get("_fallback") else ""))

    log(">> ADVERSARIAL CRITIC (red team)...")
    crit = roles.adversarial_critic(snapshot, tesis, client)
    rtr = crit.get("rtr_score", 0)
    ev("CRITIC", "COMPLIANCE", "rtr", f"RTR {rtr}/100", decision="HOLD",
       confianza=rtr, agente="CRITIC", payload=crit)
    log(f"   RTR = {rtr}/100 | {len(crit.get('ataques', []))} ataques")

    comp = compliance_mod.evaluate(snapshot, tesis, crit)
    ev("COMPLIANCE", "PM", "gate",
       "APROBADO" if comp["aprobado"] else "VETO",
       decision="HOLD" if comp["aprobado"] else "VETO",
       agente="COMPLIANCE", payload=comp)
    log(f">> COMPLIANCE: {comp['resumen']}")

    memoria = snapshot["memoria"]
    ev("MEMORY", "PM", "contexto",
       f"{memoria.get('n_decisiones_previas', 0)} decisiones previas",
       agente="MEMORY", payload=memoria)
    log(">> MEMORY BANK: contexto historico inyectado")

    log(">> PORTFOLIO MANAGER (guardrail HOLD)...")
    decision = roles.portfolio_manager(snapshot, tesis, crit, comp, memoria,
                                       client)
    dg = decision.get("decision_global", "HOLD")
    dc = decision.get("confianza", 0)
    ev("PM", "AUDIT", "decision", f"{dg} {dc}/100", decision=dg,
       confianza=dc, agente="PM", payload=decision)
    if decision.get("_fallback"):
        log("   !! Guardrail disparado: HOLD por defecto")

    ev("AUDIT", "MEMORY", "memoria", "memoria+", agente="AUDIT")
    return {"decision": decision, "tesis": tesis, "critic": crit,
            "compliance": comp, "eventos": bus.eventos}


# ------------------------------ Auditoria -------------------------------------
def audit_csv(resultado, snapshot, modo):
    decision = resultado["decision"]
    os.makedirs(AUDIT_DIR, exist_ok=True)
    nuevo = not os.path.exists(CSV_PATH)
    with open(CSV_PATH, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["fecha", "decision_global", "confianza", "modo",
                        "fallback", "n_variables",
                        "por_ticker_json", "justificacion"])
        w.writerow([datetime.now().isoformat(timespec="seconds"),
                    decision.get("decision_global"),
                    decision.get("confianza"), modo,
                    decision.get("_fallback"),
                    snapshot["meta"]["n_variables"],
                    json.dumps(decision.get("por_ticker", {}),
                               ensure_ascii=False),
                    " | ".join(decision.get("justificacion", []))])
    return CSV_PATH


def reportar_linear(resultado, snapshot):
    """Issue en Linear (opcional, free tier 250 issues). No-op sin credenciales."""
    try:
        from reporting.linear_reporter import report_decision
        d = resultado["decision"]
        adaptada = {"action": d.get("decision_global"),
                    "confidence": d.get("confianza"), **d}
        report_decision(adaptada, resultado["tesis"],
                        steward.meta_linea(snapshot), "POC v3")
    except Exception as e:
        print(f"[linear] omitido ({type(e).__name__})")


def resumen_consola(resultado, snapshot, modo, csv_path):
    d = resultado["decision"]
    print("\n" + "=" * 64)
    print(f"=== ENJAMBRE BVL v3 | modo={modo} | "
          f"{snapshot['meta']['n_variables']} variables | "
          f"fuente: {snapshot['meta']['fuente_bvl']}")
    print("=" * 64)
    print(f"DECISION FINAL: {d.get('decision_global')} "
          f"(confianza {d.get('confianza')}/100)")
    for t, x in (d.get("por_ticker") or {}).items():
        print(f"  - {t:<12} {x.get('action'):<8} peso={x.get('peso_pct')}% "
              f"conf={x.get('confianza')}/100")
    print(f"Critico: RTR {resultado['critic'].get('rtr_score')}/100 | "
          f"Compliance: "
          f"{'APROBADO' if resultado['compliance']['aprobado'] else 'VETO'}")
    if modo != "offline":
        llamadas = sum(l.get("llamadas", 0) for l in LEDGER)
        tokens = sum(l.get("tokens_totales", 0) for l in LEDGER)
        print(f"Cuota gratuita: {llamadas} llamadas, {tokens:,} tokens "
              f"(costo: S/ 0.00 - capa gratuita)")
    print(f"Auditoria: {csv_path} | Sinapsis: {EVENTOS_PATH}")
    for j in (d.get("justificacion") or [])[:3]:
        print(f"  * {j}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--offline", action="store_true",
                    help="cerebro determinista, 0 llamadas API")
    ap.add_argument("--live", action="store_true",
                    help="fuerza Gemini Flash (requiere GEMINI_API_KEY)")
    ap.add_argument("--backtest", action="store_true",
                    help="walk-forward mensual con costos reales")
    ap.add_argument("--tickers", nargs="*", default=None)
    ap.add_argument("--period", default=config.PERIODO_DEFECTO)
    ap.add_argument("--no-linear", action="store_true")
    args = ap.parse_args()

    if args.backtest:
        from backtest.engine import run_backtest
        m = run_backtest(tickers=args.tickers, period=args.period)
        print(f"Backtest 3y (costo round-trip "
              f"{config.COSTO_FRICCION_RT * 100:.1f}% incluido):")
        for k, v in m["metricas"].items():
            print(f"  {k}: {v}")
        print(f"  decisiones registradas: {m['n_decisiones']}")
        return

    if args.offline:
        modo, client = "offline", None
    elif args.live:
        modo = "live"
        client = GeminiClient()
    else:
        if config.GEMINI_API_KEY:
            modo, client = "live", GeminiClient()
        else:
            print("[auto] sin GEMINI_API_KEY: modo OFFLINE determinista")
            modo, client = "offline", None

    print(f"=== POC ENJAMBRE BVL v3 (12 agentes, ~70 variables, "
          f"modo {modo.upper()}) ===")
    snapshot = steward.build_snapshot(args.tickers, args.period)
    resultado = run_swarm(snapshot, client)
    csv_path = audit_csv(resultado, snapshot, modo)
    if not args.no_linear:
        reportar_linear(resultado, snapshot)
    resumen_consola(resultado, snapshot, modo, csv_path)


if __name__ == "__main__":
    main()
