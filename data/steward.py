"""Data Steward: descarga la BVL (tickers .LM) via yfinance, valida calidad,
y si falla genera sintetico calibrado (GBM con volatilidad tipica) DECLARANDOLO
siempre en el snapshot. Calcula RSI(14), MACD, SMA50/200.

Es el UNICO modulo que toca los datos: los agentes LLM solo leen su salida
(guardrail anti-alucinacion).
"""
import numpy as np
import pandas as pd

# Candidatos a validar en tu cuenta de Yahoo Finance (el lineup puede cambiar):
# CREDITC1.LM esta confirmado en Yahoo. Verifica los demas antes de operar.
BVL_TICKERS = ["CREDITC1.LM", "SCCO.LM", "BVN.LM", "ALICORC1.LM", "BACKUSI1.LM"]
BVL_INDEX = "^SPBL25PT"  # S&P/BVL LIMA 25 (TR) en soles


def fetch_bvl(tickers=None, period="2y"):
    import yfinance as yf
    tickers = tickers or BVL_TICKERS
    data = yf.download(tickers, period=period, auto_adjust=True, progress=False)
    if data.empty:
        raise ValueError("yfinance no devolvio datos (offline, rate-limit o tickers invalidos)")
    close = data["Close"].dropna(how="all")
    quality = (1 - close.isna().mean()).to_dict()
    return close, quality


def make_synthetic(tickers=None, days=520, seed=42):
    """GBM con volatilidad anual ~25% (orden de magnitud tipico de acciones
    BVL). Es un escenario de estres declarado, NO una estimacion de retorno."""
    rng = np.random.default_rng(seed)
    tickers = tickers or BVL_TICKERS
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=days)
    out = {}
    for t in tickers:
        mu, sigma_d = 0.08 / 252, 0.25 / np.sqrt(252)
        rets = rng.normal(mu, sigma_d, days)
        out[t] = 100 * np.exp(np.cumsum(rets))
    return pd.DataFrame(out, index=dates), {t: 1.0 for t in tickers}


def indicators(df):
    out = {}
    for t in df.columns:
        s = df[t].dropna()
        if len(s) < 210:  # necesita al menos SMA200 + margen
            continue
        delta = s.diff()
        up = delta.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
        dn = (-delta.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
        rsi = 100 - 100 / (1 + up / dn)
        ema12 = s.ewm(span=12, adjust=False).mean()
        ema26 = s.ewm(span=26, adjust=False).mean()
        macd = ema12 - ema26
        sma50 = s.rolling(50).mean()
        sma200 = s.rolling(200).mean()
        out[t] = {"close": float(s.iloc[-1]), "rsi14": float(rsi.iloc[-1]),
                  "macd": float(macd.iloc[-1]),
                  "sma50": float(sma50.iloc[-1]), "sma200": float(sma200.iloc[-1]),
                  "pct_1m": float(s.pct_change(21).iloc[-1] * 100),
                  "pct_3m": float(s.pct_change(63).iloc[-1] * 100),
                  "n_days": len(s)}
    return out


def build_snapshot(df, quality=None, source="yfinance"):
    ind = indicators(df)
    lines = [f"FUENTE DE DATOS: {source}"]
    if quality:
        faltantes = {t: round(1 - q, 3) for t, q in quality.items() if q < 0.95}
        if faltantes:
            lines.append(f"ADVERTENCIA calidad: dias faltantes >5% en {faltantes}")
    lines.append("Indicadores por ticker (ultimo valor):")
    for t, m in ind.items():
        trend = "alcista" if m["close"] > m["sma50"] > m["sma200"] else (
            "bajista" if m["close"] < m["sma50"] < m["sma200"] else "mixto")
        lines.append(
            f"- {t}: cierre={m['close']:.2f} RSI14={m['rsi14']:.1f} "
            f"MACD={m['macd']:.2f} SMA50={m['sma50']:.2f} SMA200={m['sma200']:.2f} "
            f"ret_1m={m['pct_1m']:+.1f}% ret_3m={m['pct_3m']:+.1f}% tendencia={trend}")
    if not ind:
        lines.append("(sin tickers con historia suficiente)")
    return "\n".join(lines), ind


def load_or_synthetic(tickers=None, period="2y", allow_synthetic=True):
    """Flujo robusto: real -> si falla, sintetico DECLARADO."""
    try:
        close, quality = fetch_bvl(tickers, period)
        return build_snapshot(close, quality, "yfinance (.LM) REAL")
    except Exception as e:
        if not allow_synthetic:
            raise
        close, q = make_synthetic(tickers)
        snap, ind = build_snapshot(close, q, f"SINTETICO DECLARADO (fallback: {type(e).__name__})")
        return snap, ind
