"""Atajo de backtest para consola: python demo_backtest.py"""
from backtest.engine import run_backtest

if __name__ == "__main__":
    r = run_backtest()
    print("Backtest 3y con friccion 1.6% round-trip incluida:")
    for k, v in r["metricas"].items():
        print(f"  {k}: {v}")
    print(f"  rebalanceos mensuales: {r['n_decisiones']}")
    print("\nDetalle (ultimas 12 decisiones):")
    for d in r["decisiones"][-12:]:
        print(f"  {d['fecha']}  pos={d['n_posiciones']:>2}  "
              f"{d['posiciones'][:60]:<60} costo={d['costo_mes_pct']}%")
