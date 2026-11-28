"""Backtest vectorizado con costos de transaccion de la BVL.

- Comision configurable (escenario base 0.8% por cambio de posicion: rango
  real de SAB peruana ~0.4%-1.0% + contribuciones BVL 0.0075% y SMV; ajusta
  a la tarifa real de tu SAB).
- long_only=True por defecto: la BVL spot no permite ventas en corto faciles
  para el inversionista minorista; VENDER = cerrar posicion.
"""
import numpy as np
import pandas as pd

ACTION_MAP_LONG = {"COMPRAR": 1, "VENDER": 0, "HOLD": 0}


def run_backtest(closes, decisions, commission=0.008, long_only=True):
    """closes: Series de precios; decisions: dict {fecha: 'COMPRAR'|'VENDER'|'HOLD'}."""
    amap = ACTION_MAP_LONG if long_only else {"COMPRAR": 1, "VENDER": -1, "HOLD": 0}
    rets = closes.pct_change().fillna(0)
    position = pd.Series(0.0, index=closes.index)
    for date, action in decisions.items():
        idx = closes.index.searchsorted(pd.Timestamp(date))
        idx = min(idx, len(closes) - 1)
        position.iloc[idx:] = amap.get(action, 0)
    trades = position.diff().abs().fillna(abs(position.iloc[0]))
    strat = position.shift(1).fillna(0) * rets - trades * commission
    eq_s = (1 + strat).cumprod()
    eq_b = (1 + rets).cumprod()
    return {"strategy": eq_s, "buy_hold": eq_b,
            "final_strategy": float(eq_s.iloc[-1]),
            "final_buy_hold": float(eq_b.iloc[-1]),
            "sharpe": float(strat.mean() / (strat.std() + 1e-12) * np.sqrt(252)),
            "max_dd": float((eq_s / eq_s.cummax() - 1).min()),
            "n_trades": int((trades > 0).sum()),
            "total_cost": float((trades * commission).sum())}
