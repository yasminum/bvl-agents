"""Backtest walk-forward: rebalanceo mensual con el motor determinista del
enjambre, comisiones + slippage incluidos (0.8% por lado; 1.6% round-trip).

Metodologia honesta:
- En cada cierre de mes se recalculan las variables SOLO con datos pasados.
- Pesos: score neto (technical 55% + riesgo 30% + fuerza sectorial 15%);
  solo posiciones con score > umbral de conviccion; resto en caja (S/).
- Costo: 0.8% del volumen rotado en cada rebalanceo (ida o vuelta).
- Benchmark: portafolio igual-ponderado buy & hold de las mismas acciones.
No usa macro historico (solo variables de precio): se declara en metricas.
"""
import numpy as np
import pandas as pd

import config
from agents import offline_brain
from analytics import indicators as ind
from analytics import microstructure as micro
from data import steward

COSTO_UN_LADO = config.COSTO_FRICCION_RT / 2  # 0.8% por lado


def _variables_en_fecha(bvl_data, fecha):
    """Snapshot reducido (solo precio/riesgo) calculado con datos <= fecha."""
    contexto = {"tickers": {}}
    for t, df in bvl_data.items():
        hist = df.loc[:fecha]
        if len(hist) < 120:
            continue
        v = ind.compute_ticker(hist) or {}
        if not v:
            continue
        v.update(micro.compute_micro(hist))
        v["_ticker"] = t
        contexto["tickers"][t] = v
    return contexto


def _pesos_desde_contexto(contexto, pesos_prev=None):
    """Pesos objetivo optimizados en la Frontera de Pareto via SPEA2 (2.a Gen)."""
    from analytics.moea_spea2 import run_spea2_optimizer, build_factor_covariance

    tickers = list(contexto["tickers"].keys())
    if not tickers:
        return {}

    scores = {}
    for t, v in contexto["tickers"].items():
        neto = (0.55 * offline_brain.score_tecnico(v) +
                0.30 * offline_brain.score_riesgo(v) +
                0.15 * offline_brain.score_sector(v, contexto))
        scores[t] = neto

    positivos = {t: s for t, s in scores.items()
                 if s > config.UMBRAL_CONVICCION * 0.6}
    if not positivos:
        return {}

    exp_rets = np.array([
        max(0.015, scores[t] / 180.0) if t in positivos else -0.05
        for t in tickers
    ])
    cov_mat = build_factor_covariance(tickers, contexto["tickers"])
    cvars = np.array([abs(contexto["tickers"][t].get("cvar95_1d_pct") or 3.5) / 100.0 for t in tickers])
    amihuds = np.array([max(0.0001, (contexto["tickers"][t].get("amihud_60d") or 0.05) / 10.0) for t in tickers])
    prev_w = np.array([float((pesos_prev or {}).get(t, 0.0)) for t in tickers]) if pesos_prev else None

    spea2_res = run_spea2_optimizer(
        tickers=tickers,
        expected_returns=exp_rets,
        cov_matrix=cov_mat,
        cvar_per_asset=cvars,
        amihud_penalties=amihuds,
        prev_weights=prev_w,
        pop_size=30,
        archive_size=15,
        generations=18,
        max_weight_per_asset=config.MAX_POS_PCT / 100.0,
        seed=42
    )
    best_w = spea2_res.get("best_weights", {})
    pesos = {t: min(w / 100.0, config.MAX_POS_PCT / 100.0)
             for t, w in best_w.items() if t in positivos and w > 0}
    if not pesos:
        total = sum(positivos.values())
        pesos = {t: min(s / total, config.MAX_POS_PCT / 100.0)
                 for t, s in positivos.items()}
    suma = sum(pesos.values())
    if suma > 1.0:
        pesos = {t: w / suma for t, w in pesos.items()}
    return pesos


def run_backtest(tickers=None, period=None):
    try:
        bvl_data, _ = steward.fetch_bvl_ohlcv(tickers, period)
        if all(d.empty for d in bvl_data.values()):
            raise ValueError("sin datos")
        fuente = "yfinance real"
    except Exception:
        bvl_data, _ = steward.make_synthetic_ohlcv(tickers)
        fuente = "sintetico declarado"

    closes = pd.DataFrame({t: d["Close"] for t, d in bvl_data.items()
                           if not d.empty}).dropna(how="all")
    meses = closes.resample("ME").last().dropna(how="all").tail(27)
    meses = meses[meses.index > meses.index[0]]  # 26 meses utiles + base

    fechas = [meses.index[0]]
    equity = [1.0]
    bench = [1.0]
    pesos_prev = {}
    decisiones = []

    for i in range(len(meses) - 1):
        fecha, prox = meses.index[i], meses.index[i + 1]
        # 1) decidir pesos con la informacion disponible en `fecha`
        contexto = _variables_en_fecha(bvl_data, fecha)
        nuevos = _pesos_desde_contexto(contexto, pesos_prev)
        # 2) costo de rotar el portafolio (ida o vuelta: 0.8%)
        rotacion = sum(abs(nuevos.get(t, 0) - pesos_prev.get(t, 0))
                       for t in set(nuevos) | set(pesos_prev))
        costo = rotacion * COSTO_UN_LADO
        # 3) rendimiento del mes siguiente con los pesos nuevos
        rets = {}
        for t in closes.columns:
            tramo = closes[t].loc[fecha:prox].dropna()
            rets[t] = (tramo.iloc[-1] / tramo.iloc[0] - 1) if len(tramo) > 1 \
                else 0.0
        ret = sum(nuevos.get(t, 0) * rets.get(t, 0) for t in nuevos)
        equity.append(equity[-1] * (1 - costo) * (1 + ret))
        # 4) benchmark igual-ponderado buy & hold
        bench.append(bench[-1] * (1 + float(np.mean(list(rets.values())))))
        fechas.append(prox)
        pesos_prev = nuevos
        decisiones.append({
            "fecha": str(fecha.date()),
            "n_posiciones": len(nuevos),
            "posiciones": ", ".join(sorted(nuevos)) or "CAJA TOTAL",
            "pesos_pct": {t: round(w * 100, 1) for t, w in nuevos.items()},
            "costo_mes_pct": round(costo * 100, 3),
            "retorno_mes_pct": round(ret * 100, 2),
        })

    eq = pd.Series(equity, index=fechas, name="enjambre")
    bm = pd.Series(bench, index=fechas, name="benchmark")

    r = eq.pct_change().dropna()
    anios = max((eq.index[-1] - eq.index[0]).days / 365.25, 1e-9)
    metricas = {
        "retorno_total_pct": round((eq.iloc[-1] / eq.iloc[0] - 1) * 100, 1),
        "cagr_pct": round(((eq.iloc[-1] / eq.iloc[0]) ** (1 / anios) - 1)
                          * 100, 1),
        "sharpe": round(float(r.mean() / r.std() * np.sqrt(12)), 2)
        if len(r) > 3 and r.std() > 0 else None,
        "max_drawdown_pct": round(float((eq / eq.cummax() - 1).min() * 100), 1),
        "benchmark_retorno_pct": round((bm.iloc[-1] / bm.iloc[0] - 1) * 100, 1),
        "costo_total_pct": round(sum(d["costo_mes_pct"]
                                     for d in decisiones), 2),
        "fuente_datos": fuente,
        "motor": "determinista (technical+risk+sector; sin macro historico)",
    }
    metricas["exceso_vs_benchmark_pp"] = round(
        metricas["retorno_total_pct"] - metricas["benchmark_retorno_pct"], 1)
    return {"equity": eq, "benchmark": bm, "metricas": metricas,
            "decisiones": decisiones, "n_decisiones": len(decisiones)}
