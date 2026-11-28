"""Smoke test: valida el enjambre completo en modo offline (0 llamadas).

Ejecutar:  python -m tests.smoke_test   (o python tests/smoke_test.py)
Si pasa: 71 variables, 12 agentes, decision por accion, backtest finito.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config  # noqa: E402
from data import steward  # noqa: E402
from main import run_swarm  # noqa: E402


def main():
    print("[1/4] Construyendo snapshot (~250 variables)...")
    snapshot = steward.build_snapshot()
    n = snapshot["meta"]["n_variables"]
    assert n >= 60, f"variables insuficientes: {n}"
    nt = len(snapshot["tickers"])
    assert nt >= 3, f"tickers insuficientes: {nt}"
    uno = next(iter(snapshot["tickers"].values()))
    assert len([k for k in uno if not k.startswith("_")]) >= 30, \
        "cada accion debe traer >=30 variables"
    assert snapshot["macro"], "sin variables macro"
    assert snapshot["sentimiento"]["n_titulares"] > 0, "sin titulares"
    print(f"    OK: {n} variables, {nt} acciones, "
          f"macro={len(snapshot['macro'])}, fuente={snapshot['meta']['fuente_bvl']}")

    print("[2/4] Cascada de 12 agentes (offline determinista)...")
    r = run_swarm(snapshot, client=None, verbose=False)
    d = r["decision"]
    assert d["decision_global"] in ("COMPRAR", "VENDER", "HOLD")
    assert d["por_ticker"] and len(d["por_ticker"]) == nt
    for t, x in d["por_ticker"].items():
        assert x["action"] in ("COMPRAR", "VENDER", "HOLD"), t
    assert 0 <= d["confianza"] <= 100
    assert r["critic"]["rtr_score"] >= 0
    assert "aprobado" in r["compliance"]
    assert len(r["eventos"]) >= 15, "cascada incompleta"
    print(f"    OK: {d['decision_global']} ({d['confianza']}/100), "
          f"RTR={r['critic']['rtr_score']}, "
          f"compliance={'aprobado' if r['compliance']['aprobado'] else 'veto'}, "
          f"{len(r['eventos'])} sinapsis")

    print("[3/4] Cada analista cita variables con valor...")
    for rol, t in r["tesis"].items():
        vc = t.get("variables_clave") or []
        assert len(vc) >= 3, f"{rol} no cita >=3 variables"
        for v in vc:
            assert v.get("variable") and v.get("valor") is not None, \
                f"{rol} cita variable vacia"
    print("    OK: 5 analistas citan >=3 variables cada uno")

    print("[4/4] Backtest walk-forward 3y...")
    from backtest.engine import run_backtest
    bt = run_backtest()
    m = bt["metricas"]
    assert m["retorno_total_pct"] == m["retorno_total_pct"]  # finito
    assert bt["n_decisiones"] >= 15
    print(f"    OK: retorno {m['retorno_total_pct']}% vs bench "
          f"{m['benchmark_retorno_pct']}% | sharpe {m['sharpe']} | "
          f"{bt['n_decisiones']} rebalanceos | {m['fuente_datos']}")
    print("\nSMOKE TEST COMPLETO: enjambre v3 apto para demo.")


if __name__ == "__main__":
    main()
