"""
Motor analítico Black-Scholes-Merton (BSM), Valor Esperado bajo Prima de Riesgo
de Volatilidad (VRP) y Simulador Monte Carlo con colas pesadas (Student-t) para
Bull Put Credit Spreads.

Sin dependencias pesadas (usa numpy + math.erf exacto).
"""

import math
import numpy as np
from typing import Dict, Any

SQRT_2 = math.sqrt(2.0)
SQRT_2PI = math.sqrt(2.0 * math.pi)


def norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(x / SQRT_2))


def norm_pdf(x: float) -> float:
    return math.exp(-0.5 * x * x) / SQRT_2PI


def bsm_put(S: float, K: float, T: float, r: float, sigma: float) -> Dict[str, float]:
    """
    Precio teórico y Griegas exactas de una opción Put Europea.
    S: spot, K: strike, T: tiempo en años, r: tasa libre de riesgo, sigma: IV anual.
    """
    T = max(T, 1e-6)
    sigma = max(sigma, 1e-4)
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    nd1_neg = norm_cdf(-d1)
    nd2_neg = norm_cdf(-d2)
    pdf_d1 = norm_pdf(d1)
    disc = math.exp(-r * T)

    price = K * disc * nd2_neg - S * nd1_neg
    delta = nd1_neg * (-1.0)  # N(d1) - 1, negativo para Put
    gamma = pdf_d1 / (S * sigma * sqrt_T)
    theta_annual = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * disc * nd2_neg
    theta_daily = theta_annual / 365.0
    vega = (S * pdf_d1 * sqrt_T) / 100.0  # por cada +1% de IV

    prob_itm = nd2_neg
    prob_otm = 1.0 - prob_itm
    prob_touch = min(1.0, 2.0 * prob_itm)

    return {
        "price": round(max(0.0, price), 4),
        "delta": round(delta, 4),
        "gamma": round(gamma, 5),
        "theta": round(theta_daily, 4),
        "vega": round(vega, 4),
        "prob_itm": round(prob_itm, 4),
        "prob_otm": round(prob_otm, 4),
        "prob_touch": round(prob_touch, 4),
    }


def bsm_call(S: float, K: float, T: float, r: float, sigma: float) -> Dict[str, float]:
    """
    Precio teórico y Griegas exactas de una opción Call Europea.
    """
    T = max(T, 1e-6)
    sigma = max(sigma, 1e-4)
    sqrt_T = math.sqrt(T)
    d1 = (math.log(S / K) + (r + 0.5 * sigma * sigma) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T

    nd1 = norm_cdf(d1)
    nd2 = norm_cdf(d2)
    pdf_d1 = norm_pdf(d1)
    disc = math.exp(-r * T)

    price = S * nd1 - K * disc * nd2
    delta = nd1  # positivo [0, 1]
    gamma = pdf_d1 / (S * sigma * sqrt_T)
    theta_annual = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * disc * nd2
    theta_daily = theta_annual / 365.0
    vega = (S * pdf_d1 * sqrt_T) / 100.0

    prob_itm = nd2
    prob_otm = 1.0 - prob_itm
    prob_touch = min(1.0, 2.0 * prob_itm)

    return {
        "price": round(max(0.0, price), 4),
        "delta": round(delta, 4),
        "gamma": round(gamma, 5),
        "theta": round(theta_daily, 4),
        "vega": round(vega, 4),
        "prob_itm": round(prob_itm, 4),
        "prob_otm": round(prob_otm, 4),
        "prob_touch": round(prob_touch, 4),
    }


def expected_move_1sd(S: float, iv: float, dte: int) -> Dict[str, float]:
    """
    Rango de 1 Desviación Estándar implícita por el mercado (Najarian, p. 141-142):
    68% de probabilidad estadística de cierre dentro de [S - EM, S + EM].
    """
    T = max(1, dte) / 365.0
    em = S * max(0.05, iv) * math.sqrt(T)
    return {
        "move_usd": round(em, 2),
        "move_pct": round(em / S * 100.0, 2) if S > 0 else 0.0,
        "lower_1sd": round(S - em, 2),
        "upper_1sd": round(S + em, 2),
    }


def spread_payoff_curve(S: float, k_short: float, k_long: float,
                        net_credit: float, T: float, r: float,
                        iv_short: float, iv_long: float,
                        n_points: int = 80) -> Dict[str, Any]:
    """
    Calcula la curva de PnL ($) por contrato (100 acciones) al vencimiento
    y en T+0 (valoración BSM hoy) para graficar el perfil de riesgo/beneficio.
    """
    lo = max(0.5, min(k_long, S) * 0.78)
    hi = max(k_short, S) * 1.18
    prices = np.linspace(lo, hi, n_points)

    width = k_short - k_long
    max_profit = net_credit * 100.0
    max_loss = (width - net_credit) * 100.0
    breakeven = k_short - net_credit

    pnl_exp = []
    pnl_t0 = []
    pnl_mid_t = []

    for px in prices:
        # Al vencimiento
        intr_short = max(0.0, k_short - px)
        intr_long = max(0.0, k_long - px)
        pnl_exp.append((net_credit - (intr_short - intr_long)) * 100.0)

        # Hoy (T+0)
        p_s0 = bsm_put(px, k_short, T, r, iv_short)["price"]
        p_l0 = bsm_put(px, k_long, T, r, iv_long)["price"]
        pnl_t0.append((net_credit - (p_s0 - p_l0)) * 100.0)

        # A mitad de vida (T/2)
        p_sm = bsm_put(px, k_short, T * 0.5, r, iv_short)["price"]
        p_lm = bsm_put(px, k_long, T * 0.5, r, iv_long)["price"]
        pnl_mid_t.append((net_credit - (p_sm - p_lm)) * 100.0)

    return {
        "prices": prices.tolist(),
        "pnl_exp": pnl_exp,
        "pnl_t0": pnl_t0,
        "pnl_mid_t": pnl_mid_t,
        "max_profit": round(max_profit, 2),
        "max_loss": round(max_loss, 2),
        "breakeven": round(breakeven, 2),
    }


def monte_carlo_bull_put(S: float, k_short: float, k_long: float,
                         net_credit: float, dte: int, r: float,
                         iv: float, hv: float,
                         take_profit_pct: float = 0.50,
                         stop_loss_mult: float = 2.0,
                         close_dte: int = 7,
                         n_paths: int = 2500,
                         seed: int = 42) -> Dict[str, Any]:
    """
    Simulador Monte Carlo adversarial con colas pesadas (Student-t df=5) que
    compara dos regímenes de ejecución sobre el mismo Bull Put Credit Spread:
      1. NAIVE (Video): Mantener a vencimiento sin gestión temprana.
      2. GESTIONADO (Quant): Tomar ganancia al 50% del crédito, Stop Loss 2x crédito
         y cierre obligatorio antes de los últimos `close_dte` días (evita Gamma/Pin risk).

    Usa `hv` (volatilidad realizada) como generador de precios reales y `iv` para
    valorar el spread día a día (capturando la Prima de Riesgo de Volatilidad VRP).
    """
    rng = np.random.default_rng(seed)
    steps = max(2, int(dte))
    dt = 1.0 / 252.0
    sigma_real = max(0.08, float(hv))
    sigma_iv = max(0.08, float(iv))

    # Choques Student-t (df=5) escalados a varianza unitaria para modelar colas gordas
    df_t = 5.0
    scale_t = math.sqrt((df_t - 2.0) / df_t)
    z = rng.standard_t(df=df_t, size=(n_paths, steps)) * scale_t

    # Trayectorias de precio del subyacente
    drift = (r - 0.5 * sigma_real ** 2) * dt
    log_rets = drift + sigma_real * math.sqrt(dt) * z
    log_paths = np.cumsum(log_rets, axis=1)
    paths = S * np.exp(log_paths)

    width = k_short - k_long
    max_profit = net_credit * 100.0
    max_loss = (width - net_credit) * 100.0
    tp_target = max_profit * take_profit_pct
    sl_limit = -min(max_loss, net_credit * 100.0 * stop_loss_mult)

    # 1. PnL NAIVE (al vencimiento)
    s_final = paths[:, -1]
    spread_exp = np.maximum(0.0, k_short - s_final) - np.maximum(0.0, k_long - s_final)
    pnl_naive = (net_credit - spread_exp) * 100.0

    # 2. PnL GESTIONADO (evaluación rápida diaria vectorizada aproximada con BSM)
    pnl_managed = np.empty(n_paths, dtype=float)
    exit_day = np.full(n_paths, steps, dtype=int)
    active = np.ones(n_paths, dtype=bool)
    pnl_managed[:] = pnl_naive

    # Evaluación vectorizada usando aproximación exacta de erf vía vectorize o evaluación en pasos
    # Evaluamos cada día usando aproximación rápida Abramowitz-Stegun de norm_cdf (error < 1.5e-7)
    def _vec_norm_cdf(x_arr: np.ndarray) -> np.ndarray:
        a1, a2, a3, a4, a5 = 0.254829592, -0.284496736, 1.421413741, -1.453152027, 1.061405429
        p = 0.3275911
        sign = np.sign(x_arr)
        x_abs = np.abs(x_arr) / SQRT_2
        t = 1.0 / (1.0 + p * x_abs)
        y = 1.0 - (((((a5 * t + a4) * t) + a3) * t + a2) * t + a1) * t * np.exp(-x_abs * x_abs)
        return 0.5 * (1.0 + sign * y)

    def _vec_put(s_arr: np.ndarray, K: float, T_rem: float, sig: float) -> np.ndarray:
        if T_rem <= 1e-5:
            return np.maximum(0.0, K - s_arr)
        sq = math.sqrt(T_rem)
        d1 = (np.log(s_arr / K) + (r + 0.5 * sig * sig) * T_rem) / (sig * sq)
        d2 = d1 - sig * sq
        return K * math.exp(-r * T_rem) * _vec_norm_cdf(-d2) - s_arr * _vec_norm_cdf(-d1)

    # Contracción realista de IV (IV tiende gradualmente hacia HV al acercarse al vencimiento)
    for day in range(1, steps + 1):
        if not np.any(active):
            break
        dte_rem = steps - day
        T_rem = max(0.0, dte_rem / 365.0)
        # Media reversión suave de IV
        frac = day / steps
        sig_t = sigma_iv * (1.0 - 0.25 * frac) + sigma_real * (0.25 * frac)

        s_act = paths[active, day - 1]
        p_s = _vec_put(s_act, k_short, T_rem, sig_t)
        p_l = _vec_put(s_act, k_long, T_rem, sig_t)
        curr_pnl = (net_credit - (p_s - p_l)) * 100.0

        hit_tp = curr_pnl >= tp_target
        hit_sl = curr_pnl <= sl_limit
        hit_dte = (dte_rem <= close_dte)

        close_now = hit_tp | hit_sl | hit_dte
        if np.any(close_now):
            act_idx = np.where(active)[0]
            closing_idx = act_idx[close_now]
            pnl_managed[closing_idx] = curr_pnl[close_now]
            exit_day[closing_idx] = day
            active[closing_idx] = False

    def _summarize(arr: np.ndarray) -> Dict[str, float]:
        ev = float(np.mean(arr))
        std = float(np.std(arr))
        win_rate = float(np.mean(arr > 0) * 100.0)
        cvar95 = float(np.mean(np.sort(arr)[:max(1, int(0.05 * len(arr)))]))
        roc_ev = (ev / max_loss * 100.0) if max_loss > 0 else 0.0
        sharpe_trade = (ev / std) if std > 1e-6 else 0.0
        return {
            "ev_usd": round(ev, 2),
            "roc_ev_pct": round(roc_ev, 2),
            "win_rate_pct": round(win_rate, 1),
            "std_usd": round(std, 2),
            "cvar95_usd": round(cvar95, 2),
            "sharpe_trade": round(sharpe_trade, 3),
        }

    # Fracción de Kelly conservadora (1/4 Kelly) sobre distribución gestionada
    m_sum = _summarize(pnl_managed)
    p_win = m_sum["win_rate_pct"] / 100.0
    wins = pnl_managed[pnl_managed > 0]
    losses = pnl_managed[pnl_managed <= 0]
    avg_win = float(np.mean(wins)) if len(wins) else 0.0
    avg_loss = abs(float(np.mean(losses))) if len(losses) else max_loss
    if avg_win > 0 and avg_loss > 0:
        b = avg_win / avg_loss
        kelly_full = p_win - (1.0 - p_win) / b
    else:
        kelly_full = 0.0
    kelly_quarter = max(0.0, min(0.05, kelly_full * 0.25))

    return {
        "naive": _summarize(pnl_naive),
        "managed": m_sum,
        "avg_days_held": round(float(np.mean(exit_day)), 1),
        "kelly_quarter_pct": round(kelly_quarter * 100.0, 2),
        "pnl_naive_sample": pnl_naive[:600].round(2).tolist(),
        "pnl_managed_sample": pnl_managed[:600].round(2).tolist(),
        "max_profit": round(max_profit, 2),
        "max_loss": round(max_loss, 2),
    }
