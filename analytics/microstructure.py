"""Microestructura BVL: 4 variables criticas que casi nadie modela.

La BVL es un mercado poco liquido: estas variables evitan que el enjambre
quiera girar capital que no puede mover sin pagar caro.
"""
import numpy as np
import pandas as pd


def spread_parkinson_pct(high, low, close, n=21):
    """Proxy de spread bid-ask via volatilidad de Parkinson (rango H-L).

    NO es el spread real (eso requiere datos L2 de la SAB); es un proxy
    declarado del costo de entrada/salida en un mercado iliquido.
    """
    hl = np.log(high / low.replace(0, np.nan)).tail(n) ** 2
    if hl.empty:
        return None
    sigma_p = np.sqrt(hl.mean() / (4 * np.log(2)))
    return sigma_p * 100


def amihud(close, volume, n=60):
    """Illiquidez de Amihud: |retorno| por cada S/ 1 millon negociado.

    Interpretacion: cuantos puntos de retorno se pierden por millon de soles
    movilizados. >1.0 = muy iliquido para el tamano del enjambre.
    """
    valor = close * volume  # soles aproximados negociados por sesion
    ret = close.pct_change().abs()
    ratio = (ret / (valor / 1_000_000).replace(0, np.nan)).tail(n).dropna()
    if ratio.empty:
        return None
    return ratio.mean()


def valor_diario_soles(close, volume, n=21):
    """Valor medio negociado por sesion (S/): limite real de posicion."""
    valor = (close * volume).tail(n)
    if valor.empty:
        return None
    return float(valor.mean())


def dias_volumen_cero(volume, n=60):
    """Sesiones sin volumen en la ventana: la BVL real tiene varias."""
    return int((volume.tail(n) <= 0).sum())


def compute_micro(df):
    """df: OHLCV de UN ticker. Devuelve las 4 variables de microestructura."""
    df = df.dropna(subset=["Close"])
    if len(df) < 21:
        return {"spread_parkinson_pct": None, "amihud_60d": None,
                "valor_diario_soles": None, "dias_vol_cero_60d": None}
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)

    def f(x, nd=2):
        if x is None:
            return None
        try:
            x = float(x)
        except (TypeError, ValueError):
            return None
        return round(x, nd) if np.isfinite(x) else None

    return {
        "spread_parkinson_pct": f(spread_parkinson_pct(h, l, c), 2),
        "amihud_60d": f(amihud(c, v), 3),
        "valor_diario_soles": f(valor_diario_soles(c, v), 0),
        "dias_vol_cero_60d": dias_volumen_cero(v),
    }
