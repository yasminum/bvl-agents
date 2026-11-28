"""Demo completa de backtest para el POC: corre el enjambre (modo offline,
cero llamadas a la API) sobre N fechas historicas, arma el backtest con
comision realista y genera la curva de equity (curva_equity.png) mas un
resumen JSON (backtest_resumen.json).

Este script es el que corres para grabar la demo de 5 minutos SIN gastar
cuota. Con la API activa, usa main.py para 1 ciclo de decision real.
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from agents import roles
from agents.gemini_client import make_clients
from backtest.engine import run_backtest
from data.steward import fetch_bvl, make_synthetic
from data.steward import indicators

COMMISSION = 0.008  # escenario: 0.8% por cambio de posicion (ajustar a tu SAB)
N_FECHAS = 12      # una decision por mes, 3 anios de historia


def main():
    # 1) Datos: reales .LM si hay red; sintetico declarado si no
    try:
        close, quality = fetch_bvl(period="4y")
        fuente = "yfinance (.LM) REAL"
    except Exception as e:
        close, quality = make_synthetic(days=780, seed=7)
        fuente = f"SINTETICO DECLARADO (fallback: {type(e).__name__})"
    print(f"Fuente de datos: {fuente}")

    # 2) Enjambre offline: una decision por cada N_FECHAS fechas (cada ~63 dias)
    clients = make_clients(offline=True)
    tickers = [c for c in close.columns if c.endswith(".LM")]
    if not tickers:
        tickers = list(close.columns)
    ticker = tickers[0]
    s = close[ticker].dropna()
    fechas = s.index[::max(1, len(s) // N_FECHAS)]
    decisions = {}
    debates = {}
    for f in fechas:
        hasta = s.loc[:f]
        if len(hasta) < 210:
            continue
        snap_df = hasta.to_frame(name=ticker)
        # indicadores al corte de la fecha f
        import pandas as pd
        ind = indicators(snap_df)[ticker]
        trend = "alcista" if ind["close"] > ind["sma50"] > ind["sma200"] else (
            "bajista" if ind["close"] < ind["sma50"] < ind["sma200"] else "mixto")
        snap = (f"FUENTE DE DATOS: {fuente}\n"
                "Indicadores por ticker (ultimo valor):\n"
                f"- {ticker}: cierre={ind['close']:.2f} RSI14={ind['rsi14']:.1f} "
                f"MACD={ind['macd']:.2f} SMA50={ind['sma50']:.2f} "
                f"SMA200={ind['sma200']:.2f} ret_1m={ind['pct_1m']:+.1f}% "
                f"ret_3m={ind['pct_3m']:+.1f}% tendencia={trend}")
        t_tec = roles.technical_analyst(snap, clients["analyst"])
        t_news = roles.news_analyst(snap, clients["news"])
        crit = roles.adversarial_critic(snap, t_tec, t_news, clients["critic"])
        debate = [("Technical Analyst", str(t_tec)),
                  ("News Analyst", str(t_news)),
                  ("Adversarial Critic", str(crit))]
        dec = roles.portfolio_manager(snap, debate, clients["decision"])
        decisions[str(f.date())] = dec["action"]
        debates[str(f.date())] = {"decision": dec, "critic": crit}
        print(f"{f.date()} {ticker}: {dec['action']} (RTR {crit.get('rtr_score')})")

    # 3) Backtest con comisiones
    res = run_backtest(s, decisions, commission=COMMISSION, long_only=True)
    print(f"\nBacktest {ticker} | comision {COMMISSION:.2%} | trades={res['n_trades']} "
          f"| costo_total={res['total_cost']:.4f} | sharpe={res['sharpe']:.2f} "
          f"| maxDD={res['max_dd']:.2%}")
    print(f"Final estrategia={res['final_strategy']:.3f} vs "
          f"buy&hold={res['final_buy_hold']:.3f}")

    # 4) Curva de equity
    fig, ax = plt.subplots(figsize=(10, 5.2), constrained_layout=True)
    ax.plot(res["strategy"].index, res["strategy"].values,
            label="Enjambre (neto de comisiones)", color="#D4875A", lw=2)
    ax.plot(res["buy_hold"].index, res["buy_hold"].values,
            label="Buy & Hold", color="#6B7684", lw=1.6, ls="--")
    import pandas as pd
    for d, a in decisions.items():
        x = pd.Timestamp(d)
        if a == "COMPRAR":
            ax.axvline(x, color="#7BA68A", alpha=0.35, lw=1)
        elif a == "VENDER":
            ax.axvline(x, color="#B87472", alpha=0.35, lw=1)
    ax.set_title(f"Enjambre BVL vs Buy & Hold - {ticker} ({fuente.split(' (')[0]})",
                 fontsize=13)
    ax.set_ylabel("Equity (base 1.0)")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig("curva_equity.png", dpi=200, facecolor="white")
    plt.close(fig)

    with open("backtest_resumen.json", "w", encoding="utf-8") as f:
        json.dump({"ticker": ticker, "fuente": fuente, "comision": COMMISSION,
                   "decisiones": decisions,
                   "metricas": {k: v for k, v in res.items()
                                 if k not in ("strategy", "buy_hold")},
                   "debates": debates}, f, ensure_ascii=False, indent=2)
    print("\nSalidas: curva_equity.png + backtest_resumen.json")


if __name__ == "__main__":
    main()
