"""Motor de indicadores: 34 variables tecnicas por accion BVL.

Funciones puras (pandas/numpy). Sin LLM: el Data Steward las calcula y los
agentes solo LEEN los valores (guardrail anti-alucinacion).
"""
import numpy as np
import pandas as pd


def _f(x, nd=2):
    """Redondeo seguro; NaN -> None (para JSON valido)."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return round(x, nd)


# ------------------------------- Osciladores --------------------------------
def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + up / dn.replace(0, np.nan))


def stochastic(high, low, close, n=14):
    ll = low.rolling(n).min()
    hh = high.rolling(n).max()
    k = 100 * (close - ll) / (hh - ll).replace(0, np.nan)
    return k, k.rolling(3).mean()


def williams_r(high, low, close, n=14):
    hh = high.rolling(n).max()
    ll = low.rolling(n).min()
    return -100 * (hh - close) / (hh - ll).replace(0, np.nan)


def cci(high, low, close, n=20):
    tp = (high + low + close) / 3
    ma = tp.rolling(n).mean()
    md = (tp - ma).abs().rolling(n).mean()
    return (tp - ma) / (0.015 * md.replace(0, np.nan))


def true_range(high, low, close):
    pc = close.shift(1)
    return pd.concat([high - low, (high - pc).abs(),
                      (low - pc).abs()], axis=1).max(axis=1)


def atr(high, low, close, n=14):
    return true_range(high, low, close).ewm(alpha=1 / n, adjust=False).mean()


def adx(high, low, close, n=14):
    up = high.diff()
    dn = -low.diff()
    plus_dm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=close.index)
    minus_dm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=close.index)
    tr_ = true_range(high, low, close).ewm(alpha=1 / n, adjust=False).mean()
    pdi = 100 * plus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr_
    mdi = 100 * minus_dm.ewm(alpha=1 / n, adjust=False).mean() / tr_
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean()


# ------------------------------- Tendencia ----------------------------------
def macd(close, fast=12, slow=26, signal=9):
    linea = close.ewm(span=fast, adjust=False).mean() - close.ewm(
        span=slow, adjust=False).mean()
    senal = linea.ewm(span=signal, adjust=False).mean()
    return linea, senal, linea - senal


def bollinger(close, n=20, k=2.0):
    ma = close.rolling(n).mean()
    sd = close.rolling(n).std()
    upper, lower = ma + k * sd, ma - k * sd
    pctb = 100 * (close - lower) / (upper - lower).replace(0, np.nan)
    ancho = 100 * (upper - lower) / ma
    return pctb, ancho


def obv_tendencia(close, volume, n=20):
    obv = (np.sign(close.diff()).fillna(0) * volume).cumsum()
    delta = obv.iloc[-1] - obv.iloc[-min(n, len(obv) - 1)]
    if delta > 0:
        return "alza"
    if delta < 0:
        return "baja"
    return "plano"


def estado_tendencia(close, sma20, sma50, sma200):
    if sma50 is None or sma200 is None:
        return "insuficiente historia"
    if sma50 > sma200:
        base = "golden cross"
    else:
        base = "death cross"
    if sma20 is not None and close > sma20:
        return f"{base} + precio sobre SMA20"
    return f"{base} + precio bajo SMA20"


# ------------------------------- Estadistica --------------------------------
def roc(close, n):
    return close.pct_change(n) * 100


def vol_anualizada(close, n):
    return close.pct_change().rolling(n).std() * np.sqrt(252) * 100


def max_drawdown(close):
    roll_max = close.cummax()
    dd = (close / roll_max - 1) * 100
    return dd.min()


def beta(returns_asset, returns_bench):
    df = pd.concat([returns_asset, returns_bench], axis=1).dropna()
    if len(df) < 40:
        return None
    cov = df.cov().iloc[0, 1]
    var = df.iloc[:, 1].var()
    if var == 0:
        return None
    return cov / var


def sharpe(close, n=252):
    r = close.pct_change().tail(n)
    if len(r) < 30 or r.std() == 0:
        return None
    return (r.mean() / r.std()) * np.sqrt(252)


def skew_kurt(close, n=252):
    r = close.pct_change().tail(n).dropna()
    if len(r) < 30:
        return None, None
    return r.skew(), r.kurt()


def correlacion(close_asset, close_other, n=126):
    df = pd.concat([close_asset.pct_change(), close_other.pct_change()],
                   axis=1).dropna().tail(n)
    if len(df) < 30:
        return None
    return df.corr().iloc[0, 1]


def var_cvar_historico(returns, alpha=0.05):
    r = returns.dropna()
    if len(r) < 60:
        return None, None
    var = r.quantile(alpha)
    cvar = r[r <= var].mean()
    return var * 100, cvar * 100


# ------------------ Fibonacci, Proporcion Aurea y Pareto ---------------------
PHI = 1.618033988749895
PHI_INV = 0.618033988749895


def fibonacci_harmonic_levels(high, low, close, window=63):
    """Calcula los niveles armonicos de Fibonacci y la Proporcion Aurea (Phi)
    sobre una ventana de swing (por defecto 63 dias ~ 1 trimestre).
    
    Retracement levels:
      0.0% (Swing Low), 23.6%, 38.2%, 50.0%, 61.8% (Golden Ratio),
      65.0% (Golden Pocket Top), 78.6%, 100.0% (Swing High).
    Extension levels:
      127.2%, 161.8% (Golden Extension).
    """
    h_win = high.tail(window)
    l_win = low.tail(window)
    if len(h_win) < 15 or len(l_win) < 15:
        return {}
    
    swing_high = float(h_win.max())
    swing_low = float(l_win.min())
    rango = swing_high - swing_low
    if rango <= 0:
        return {}
    
    precio = float(close.iloc[-1])
    
    # Niveles absolutos
    fibo_000 = swing_low
    fibo_236 = swing_low + 0.236 * rango
    fibo_382 = swing_low + 0.382 * rango
    fibo_500 = swing_low + 0.500 * rango
    fibo_618 = swing_low + 0.618 * rango
    fibo_650 = swing_low + 0.650 * rango
    fibo_786 = swing_low + 0.786 * rango
    fibo_100 = swing_high
    fibo_ext_127 = swing_low + 1.272 * rango
    fibo_ext_161 = swing_low + 1.618 * rango
    
    # Retroceso actual desde el maximo (0% en swing_high, 100% en swing_low)
    retroceso_pct = ((swing_high - precio) / rango) * 100.0
    
    # Golden Pocket (zona de maxima confluencia aurea: 61.8% - 65.0%)
    en_zona_dorada = (fibo_618 <= precio <= fibo_650) or (61.8 <= retroceso_pct <= 65.0)
    
    # Distancia porcentual al nivel de Oro (61.8%)
    dist_618_pct = ((precio - fibo_618) / fibo_618) * 100.0 if fibo_618 > 0 else 0.0
    
    # Soportes y resistencias Fibonacci inmediatos
    todos_niveles = [
        fibo_000, fibo_236, fibo_382, fibo_500, fibo_618,
        fibo_786, fibo_100, fibo_ext_127, fibo_ext_161
    ]
    soportes = [lvl for lvl in todos_niveles if lvl <= precio]
    resistencias = [lvl for lvl in todos_niveles if lvl >= precio]
    
    soporte_inmediato = max(soportes) if soportes else fibo_000
    resistencia_inmediata = min(resistencias) if resistencias else fibo_ext_161
    
    return {
        "fibo_swing_high": _f(swing_high, 2),
        "fibo_swing_low": _f(swing_low, 2),
        "fibo_000": _f(fibo_000, 2),
        "fibo_236": _f(fibo_236, 2),
        "fibo_382": _f(fibo_382, 2),
        "fibo_500": _f(fibo_500, 2),
        "fibo_618": _f(fibo_618, 2),
        "fibo_650": _f(fibo_650, 2),
        "fibo_786": _f(fibo_786, 2),
        "fibo_100": _f(fibo_100, 2),
        "fibo_ext_127": _f(fibo_ext_127, 2),
        "fibo_ext_161": _f(fibo_ext_161, 2),
        "fibo_retroceso_pct": _f(retroceso_pct, 1),
        "fibo_soporte_inmediato": _f(soporte_inmediato, 2),
        "fibo_resistencia_inmediata": _f(resistencia_inmediata, 2),
        "fibo_en_zona_dorada": bool(en_zona_dorada),
        "fibo_dist_618_pct": _f(dist_618_pct, 2)
    }


def pareto_volume_profile(high, low, close, volume, window=63):
    """Aplica el Principio de Pareto (80/20) al perfil de volumen y precio:
    1. Concentracion de Pareto: El 80% del volumen se transa en el 20% de las sesiones.
    2. Value Area 80/20 & Point of Control (POC): Precio donde se agrupo el volumen.
    """
    v_win = volume.tail(window).fillna(0)
    c_win = close.tail(window)
    h_win = high.tail(window)
    l_win = low.tail(window)
    
    if len(v_win) < 15 or v_win.sum() == 0:
        return {}
    
    total_vol = float(v_win.sum())
    precio_actual = float(close.iloc[-1])
    
    # 1. Concentracion de Pareto en las sesiones top 20%
    n_top20 = max(1, int(len(v_win) * 0.20))
    vol_top20 = float(v_win.nlargest(n_top20).sum())
    pareto_vol_concentracion = (vol_top20 / total_vol) * 100.0 if total_vol > 0 else 0.0
    
    # Alerta si el 20% de los dias acumula mas del 65% del volumen (volumen espasmodico)
    pareto_alerta_bloque = bool(pareto_vol_concentracion >= 65.0)
    
    # 2. Perfil de volumen discreto para encontrar POC (Point of Control)
    p_min = float(l_win.min())
    p_max = float(h_win.max())
    rango = p_max - p_min
    
    if rango <= 0:
        return {
            "pareto_vol_concentracion_top20_pct": _f(pareto_vol_concentracion, 1),
            "pareto_alerta_bloque": pareto_alerta_bloque,
            "pareto_poc": _f(precio_actual, 2),
            "pareto_dist_poc_pct": 0.0,
            "pareto_vah": _f(p_max, 2),
            "pareto_val": _f(p_min, 2)
        }
    
    # Discretizacion en 20 bins
    n_bins = 20
    bin_edges = np.linspace(p_min, p_max, n_bins + 1)
    typical_price = (h_win + l_win + c_win) / 3.0
    
    # Asignar volumen por bin
    vol_bins = np.zeros(n_bins)
    for tp, vol in zip(typical_price, v_win):
        b_idx = np.clip(np.digitize(tp, bin_edges) - 1, 0, n_bins - 1)
        vol_bins[b_idx] += vol
    
    # POC: Punto de mayor volumen
    poc_idx = int(np.argmax(vol_bins))
    poc_price = (bin_edges[poc_idx] + bin_edges[poc_idx + 1]) / 2.0
    
    # Value Area 80% (rango que contiene el 80% del volumen alrededor del POC)
    target_vol = 0.80 * total_vol
    accum_vol = vol_bins[poc_idx]
    l_idx = poc_idx
    r_idx = poc_idx
    
    while accum_vol < target_vol and (l_idx > 0 or r_idx < n_bins - 1):
        left_vol = vol_bins[l_idx - 1] if l_idx > 0 else -1
        right_vol = vol_bins[r_idx + 1] if r_idx < n_bins - 1 else -1
        
        if left_vol >= right_vol and l_idx > 0:
            l_idx -= 1
            accum_vol += left_vol
        elif r_idx < n_bins - 1:
            r_idx += 1
            accum_vol += right_vol
        else:
            break
            
    val_price = bin_edges[l_idx]
    vah_price = bin_edges[r_idx + 1]
    
    dist_poc_pct = ((precio_actual - poc_price) / poc_price) * 100.0 if poc_price > 0 else 0.0
    
    return {
        "pareto_vol_concentracion_top20_pct": _f(pareto_vol_concentracion, 1),
        "pareto_alerta_bloque": pareto_alerta_bloque,
        "pareto_poc": _f(poc_price, 2),
        "pareto_dist_poc_pct": _f(dist_poc_pct, 2),
        "pareto_val": _f(val_price, 2),
        "pareto_vah": _f(vah_price, 2)
    }


# ------------------------- Calculo por ticker (34 vars) ---------------------
def compute_ticker(df, cobre=None, usdpen=None, spx=None):
    """df: OHLCV de UN ticker (columnas Open High Low Close Volume)."""
    df = df.dropna(subset=["Close"])
    if len(df) < 60:
        return None
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"].fillna(0)
    s = df["Close"]

    sma20 = s.rolling(20).mean().iloc[-1] if len(s) >= 20 else None
    sma50 = s.rolling(50).mean().iloc[-1] if len(s) >= 50 else None
    sma200 = s.rolling(200).mean().iloc[-1] if len(s) >= 200 else None
    m_linea, m_senal, m_hist = macd(s)
    k, d = stochastic(h, l, c)
    pctb, ancho = bollinger(s)
    at = atr(h, l, c)
    r252 = s.tail(252)
    lo52, hi52 = (r252.min(), r252.max()) if len(r252) else (None, None)
    sk, ku = skew_kurt(s)
    rets = s.pct_change()
    _, cvar = var_cvar_historico(rets)
    beta_v = beta(rets, spx.pct_change()) if spx is not None else None
    corr_cu = correlacion(s, cobre) if cobre is not None else None
    corr_pe = correlacion(s, usdpen) if usdpen is not None else None
    ppo = (m_linea / s * 100).iloc[-1] if s.iloc[-1] else None
    vr = v.tail(30).mean()
    vol_ratio = v.iloc[-1] / vr if vr else None

    out = {
        # --- precio y momentum ---
        "precio": _f(s.iloc[-1], 2),
        "var_1d_pct": _f(rets.iloc[-1] * 100, 2),
        "roc_1m": _f(roc(s, 21).iloc[-1], 1),
        "roc_3m": _f(roc(s, 63).iloc[-1], 1),
        "roc_6m": _f(roc(s, 126).iloc[-1], 1),
        # --- osciladores ---
        "rsi14": _f(rsi(s).iloc[-1], 1),
        "rsi7": _f(rsi(s, 7).iloc[-1], 1),
        "stoch_k": _f(k.iloc[-1], 1),
        "stoch_d": _f(d.iloc[-1], 1),
        "williams_r": _f(williams_r(h, l, c).iloc[-1], 1),
        "cci20": _f(cci(h, l, c).iloc[-1], 0),
        "adx14": _f(adx(h, l, c).iloc[-1], 1),
        # --- tendencia ---
        "sma20": _f(sma20), "sma50": _f(sma50), "sma200": _f(sma200),
        "estado_tendencia": estado_tendencia(s.iloc[-1], sma20, sma50, sma200),
        "macd": _f(m_linea.iloc[-1], 3),
        "macd_senal": _f(m_senal.iloc[-1], 3),
        "macd_hist": _f(m_hist.iloc[-1], 3),
        "ppo": _f(ppo, 2),
        "bb_pctb": _f(pctb.iloc[-1], 1),
        "bb_ancho": _f(ancho.iloc[-1], 1),
        # --- volatilidad / rango ---
        "atr14": _f(at.iloc[-1], 2),
        "atr_pct": _f(at.iloc[-1] / s.iloc[-1] * 100, 2),
        "vol_20d": _f(vol_anualizada(s, 20).iloc[-1], 1),
        "vol_60d": _f(vol_anualizada(s, 60).iloc[-1], 1),
        # --- volumen ---
        "vol_ratio_30d": _f(vol_ratio, 2),
        "obv_tendencia": obv_tendencia(s, v),
        # --- posicion historica ---
        "pos_52s": _f((s.iloc[-1] - lo52) / (hi52 - lo52) * 100,
                      1) if hi52 and hi52 != lo52 else None,
        "dist_max_52s_pct": _f((s.iloc[-1] / hi52 - 1) * 100, 1) if hi52 else None,
        "mdd_1a_pct": _f(max_drawdown(r252), 1) if len(r252) > 30 else None,
        # --- estadistica / riesgo ---
        "beta_spx": _f(beta_v, 2),
        "sharpe_1a": _f(sharpe(s), 2),
        "skew_1a": _f(sk, 2),
        "kurt_1a": _f(ku, 2),
        "cvar95_1d_pct": _f(cvar, 2),
        # --- correlaciones ---
        "corr_cobre_6m": _f(corr_cu, 2),
        "corr_usdpen_6m": _f(corr_pe, 2),
        # --- soporte / resistencia (3 meses) ---
        "soporte_3m": _f(s.tail(63).min(), 2),
        "resistencia_3m": _f(s.tail(63).max(), 2),
    }

    # Inyeccion de Proporcion Aurea, Fibonacci y Pareto (80/20)
    out.update(fibonacci_harmonic_levels(h, l, c))
    out.update(pareto_volume_profile(h, l, c, v))
    return out
