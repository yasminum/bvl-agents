"""
POC Institucional: Bull Put Credit Spreads para Cuentas Pequeñas (Conectado en Vivo)
Ruta: TRADING/app_options_poc.py | Puerto sugerido: 8502

Conecta cadenas reales de opciones USA (yfinance) para:
  - ADRs peruanos de la BVL (SCCO, BAP, BVN, EPU) con puente al Enjambre BVL v3
  - Referencias del video (PLTR, AAL, SPY, AAPL)
Integra motor BSM exacto, 7 Gates de VETO, Frontera de Pareto, Monte Carlo
con colas pesadas (Student-t), Detector UOA (Najarian) y Paper Broker.
"""

import json
import os
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

BASE_TRADING = os.path.dirname(os.path.abspath(__file__))
if BASE_TRADING not in sys.path:
    sys.path.insert(0, BASE_TRADING)

from bsm_engine import spread_payoff_curve, monte_carlo_bull_put
from options_data import UNIVERSE_OPTIONS, fetch_puts_chain, RISK_FREE_RATE
from spread_scanner import scan_bull_put_spreads
from paper_options_broker import SmallAccountOptionsBroker, TRADES_LOG

st.set_page_config(
    page_title="BVL / USA Options Quant POC — Bull Put Credit Spreads",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
  .stApp { background-color: #0b0f19; color: #e6edf3; }
  section[data-testid="stSidebar"] { background-color: #111827; border-right: 1px solid #1f2937; }
  div[data-testid="stMetric"] {
      background: #111827; border: 1px solid #1f2937; border-radius: 12px; padding: 12px 14px;
  }
  .badge-ok { background:#064e3b; color:#34d399; padding:3px 10px; border-radius:999px; font-weight:700; font-size:12px; }
  .badge-veto { background:#4c0519; color:#fb7185; padding:3px 10px; border-radius:999px; font-weight:700; font-size:12px; }
  .badge-pareto { background:#451a03; color:#fbbf24; padding:3px 10px; border-radius:999px; font-weight:700; font-size:12px; }
  .divider { border-top: 1px solid #1f2937; margin: 14px 0; }
</style>
""", unsafe_allow_html=True)

# ------------------------- SIDEBAR: CONFIGURACIÓN ----------------------------
with st.sidebar:
    st.markdown("## 🎯 Options Quant POC")
    st.caption("Bull Put Credit Spreads · Live Chain (yfinance) · BSM + Monte Carlo Student-t · Puente ADR BVL")

    symbol = st.selectbox(
        "Activo Subyacente (Live Options)",
        options=list(UNIVERSE_OPTIONS.keys()),
        index=0,
        format_func=lambda s: f"{s} — {UNIVERSE_OPTIONS[s]['nombre']}"
    )

    st.markdown("### Gestión de Cuenta Pequeña")
    account_size = st.number_input("Capital de Cuenta ($ USD)", min_value=1000, max_value=250000, value=5000, step=500)
    max_risk_pct = st.slider("Riesgo Máx. por Trade (%)", min_value=1.0, max_value=10.0, value=5.0, step=0.5,
                             help="Recomendación institucional / Najarian: 2%–3% (máx 5%).")
    max_bpr_pct = st.slider("Tope Buying Power Cartera (%)", min_value=15.0, max_value=60.0, value=35.0, step=5.0,
                            help="Evita el error fatal de bloquear 95% de cuenta en activos correlacionados.")

    st.markdown("### Parámetros del Credit Spread")
    target_width = st.select_slider("Ancho Objetivo entre Strikes ($)", options=[1.0, 2.5, 5.0, 10.0], value=5.0)
    delta_range = st.slider("Rango |Delta| Short Put", min_value=0.10, max_value=0.40, value=(0.15, 0.32), step=0.01)

    st.markdown("### Reglas de Gestión Temprana")
    tp_pct = st.slider("Take Profit (% del Crédito)", min_value=25, max_value=90, value=50, step=5) / 100.0
    sl_mult = st.slider("Stop Loss (Múltiplo del Crédito)", min_value=1.0, max_value=3.5, value=2.0, step=0.5)
    close_dte = st.slider("Cierre Obligatorio (DTE)", min_value=1, max_value=21, value=7, step=1)

    scan_btn = st.button("Escanear Cadena Live", type="primary", use_container_width=True)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch(sym: str):
    return fetch_puts_chain(sym)


# Cargar datos en vivo
if scan_btn:
    _cached_fetch.clear()

with st.spinner(f"Descargando cadena real de opciones PUT y contexto técnico para {symbol}..."):
    try:
        bundle = _cached_fetch(symbol)
    except Exception as exc:
        st.error(f"No se pudo descargar la cadena en vivo para {symbol}: {exc}")
        st.stop()

ctx = bundle["context"]
spreads = scan_bull_put_spreads(
    bundle,
    account_size=float(account_size),
    max_risk_pct=float(max_risk_pct),
    target_width=float(target_width),
    delta_min=float(delta_range[0]),
    delta_max=float(delta_range[1]),
    take_profit_pct=float(tp_pct),
    stop_loss_mult=float(sl_mult),
    close_dte=int(close_dte),
    mc_paths=1200,
)

# ------------------------- HEADER KPIs ---------------------------------------
st.markdown(f"## {symbol} · {ctx['nombre']}")
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Precio Spot", f"${ctx['spot']:.2f}", f"RSI14: {ctx['rsi14']}")
k2.metric("IV ATM / HV30", f"{ctx['atm_iv_pct']:.1f}%", f"HV30: {ctx['hv30']*100:.1f}%")
k3.metric("Prima Vol. (IV/HV)", f"{ctx['vrp_ratio']:.2f}x", "Favorable >1.05x" if ctx["vrp_ratio"] >= 1.05 else "Vol. barata")
k4.metric("IV Rank Proxy", f"{ctx['iv_rank_proxy']:.0f}%", "Óptimo >=50%" if ctx["iv_rank_proxy"] >= 50 else "Moderado")
k5.metric("Soporte Clave", f"${ctx['key_support']:.2f}", f"Fibo 61.8%: ${ctx['fibo_618']:.2f}")
k6.metric("Spreads Evaluados", f"{len(spreads)}", f"Aprobados: {sum(1 for s in spreads if s['aprobado'])}")

tab1, tab2, tab3, tab4 = st.tabs([
    "Escáner Live & CSP vs Spread",
    "Auditoría Adversarial & Monte Carlo",
    "Puente BVL Swarm + Najarian UOA",
    "Paper Broker (Cuenta Pequeña)",
])

broker = SmallAccountOptionsBroker(
    initial_equity=float(account_size),
    max_risk_per_trade_pct=float(max_risk_pct),
    max_portfolio_bpr_pct=float(max_bpr_pct),
)

# ========================= TAB 1: ESCÁNER LIVE ===============================
with tab1:
    if not spreads:
        st.warning("No se encontraron Bull Put Credit Spreads en el rango de Delta/Ancho seleccionado. Amplía el ancho o el rango de Delta en la barra lateral.")
    else:
        df_sp = pd.DataFrame([{
            "ID": s["id"],
            "Estado": "APROBADO" if s["aprobado"] else "VETO",
            "Pareto": "★" if s["is_pareto_optimal"] else "",
            "Vencimiento": s["expiration"],
            "DTE": s["dte"],
            "Sell / Buy": f"${s['k_short']:.1f} / ${s['k_long']:.1f}",
            "|Delta|": round(abs(s["short_delta"]), 2),
            "POP (%)": s["pop_pct"],
            "Crédito ($)": s["max_profit_usd"],
            "Riesgo Máx ($)": s["max_loss_usd"],
            "ROC Máx (%)": s["roc_max_pct"],
            "EV Gest. ($)": s["mc_managed_ev_usd"],
            "Win Gest. (%)": s["mc_managed_win_rate_pct"],
            "Gates": f"{s['gates_passed']}/7",
            "Fuente": s["quote_source"],
        } for s in spreads])

        st.markdown("### Candidatos Rankeados por Frontera de Pareto + 7 Gates de Compliance")
        st.dataframe(df_sp, use_container_width=True, height=280)

        sel_id = st.selectbox(
            "Inspeccionar Spread Específico:",
            options=[s["id"] for s in spreads],
            format_func=lambda sid: next(
                f"{s['expiration']} ({s['dte']}d) | Sell ${s['k_short']:.1f} / Buy ${s['k_long']:.1f} | "
                f"Créd ${s['max_profit_usd']:.0f} / Riesgo ${s['max_loss_usd']:.0f} | ROC {s['roc_max_pct']}% | "
                f"{'APROBADO' if s['aprobado'] else 'VETO'} ({s['gates_passed']}/7)"
                for s in spreads if s["id"] == sid
            )
        )
        sel = next(s for s in spreads if s["id"] == sel_id)

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Comparador Directo CSP vs Bull Put Credit Spread (La tesis central del video)
        c_left, c_right = st.columns([1.15, 1.0])

        with c_left:
            badge_html = (
                "<span class='badge-ok'>APROBADO POR COMPLIANCE</span>" if sel["aprobado"]
                else "<span class='badge-veto'>VETO INSTITUCIONAL</span>"
            )
            pareto_html = " <span class='badge-pareto'>★ FRONTERA DE PARETO</span>" if sel["is_pareto_optimal"] else ""
            st.markdown(f"#### Comparativa Directa: Cash-Secured Put vs Bull Put Credit Spread &nbsp; {badge_html}{pareto_html}", unsafe_allow_html=True)

            comp_df = pd.DataFrame([
                {
                    "Métrica": "Capital Bloqueado (BPR)",
                    "Cash-Secured Put (Naked)": f"${sel['csp_capital_usd']:,.2f}",
                    "Bull Put Credit Spread": f"${sel['max_loss_usd']:,.2f}",
                    "Ventaja Spread": f"Ahorra ${sel['capital_saved_usd']:,.0f}",
                },
                {
                    "Métrica": "Prima / Crédito Cobrado",
                    "Cash-Secured Put (Naked)": f"${sel['csp_credit_usd']:,.2f}",
                    "Bull Put Credit Spread": f"${sel['max_profit_usd']:,.2f}",
                    "Ventaja Spread": f"Neto seguro",
                },
                {
                    "Métrica": "Retorno s/ Capital en Riesgo (ROC)",
                    "Cash-Secured Put (Naked)": f"{sel['csp_roc_pct']:.2f}%",
                    "Bull Put Credit Spread": f"{sel['roc_max_pct']:.1f}%",
                    "Ventaja Spread": f"{sel['efficiency_mult']:.1f}x eficiencia",
                },
                {
                    "Métrica": "Pérdida Máxima Absoluta",
                    "Cash-Secured Put (Naked)": f"-${sel['csp_capital_usd']:,.2f} (si cae a $0)",
                    "Bull Put Credit Spread": f"-${sel['max_loss_usd']:,.2f} (ACOTADA)",
                    "Ventaja Spread": "Piso contractual",
                },
                {
                    "Métrica": "Griegas Netas (1 contrato)",
                    "Cash-Secured Put (Naked)": f"Delta {abs(sel['short_delta'])*100:.1f}",
                    "Bull Put Credit Spread": f"Δ {sel['net_delta']*100:+.1f} | Θ ${sel['net_theta_usd']:+.2f}/día | ν ${sel['net_vega_usd']:+.2f}",
                    "Ventaja Spread": "Theta positivo",
                },
            ])
            st.table(comp_df)

            # Botón de ejecución en Paper Broker
            exec_col1, exec_col2 = st.columns([1, 2])
            n_ct = exec_col1.number_input("Contratos", min_value=1, max_value=10, value=max(1, sel["suggested_contracts"]), key="n_ct_tab1")
            if exec_col2.button("Ejecutar en Paper Broker (Cuenta Pequeña)", type="primary", use_container_width=True):
                res = broker.open_spread(sel, contracts=int(n_ct), allow_override_sizing=False)
                if res["ok"]:
                    st.success(f"Orden ejecutada ({res['position']['pos_id']}): {n_ct}x {sel['symbol']} {sel['k_short']}/{sel['k_long']} @ crédito ${sel['net_credit']:.2f}.")
                else:
                    st.error(res["error"])

        with c_right:
            st.markdown("#### Auditoría de 7 Gates de VETO (Compliance)")
            for g in sel["compliance"]["gates"]:
                icon = "✅" if g["ok"] else "🛑"
                st.markdown(f"{icon} **{g['gate']}**: {g['detalle']}")

        # Gráfico de Payoff (Vencimiento vs T+0 vs T/2 + Soporte)
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        payoff = spread_payoff_curve(
            S=ctx["spot"], k_short=sel["k_short"], k_long=sel["k_long"],
            net_credit=sel["net_credit"], T=sel["dte"] / 365.0, r=RISK_FREE_RATE,
            iv_short=sel["short_iv"], iv_long=sel["long_iv"]
        )
        fig_pay = go.Figure()
        fig_pay.add_trace(go.Scatter(x=payoff["prices"], y=payoff["pnl_exp"], mode="lines",
                                     name="PnL al Vencimiento", line=dict(color="#38bdf8", width=3)))
        fig_pay.add_trace(go.Scatter(x=payoff["prices"], y=payoff["pnl_mid_t"], mode="lines",
                                     name="PnL a Mitad de Vida (T/2)", line=dict(color="#f59e0b", width=2, dash="dash")))
        fig_pay.add_trace(go.Scatter(x=payoff["prices"], y=payoff["pnl_t0"], mode="lines",
                                     name="PnL Hoy (T+0 BSM)", line=dict(color="#a855f7", width=2, dash="dot")))
        fig_pay.add_hline(y=0, line_color="#475569", line_width=1)
        fig_pay.add_hline(y=sel["max_profit_usd"] * tp_pct, line_color="#10b981", line_dash="dot",
                          annotation_text=f"TP {int(tp_pct*100)}% (+${sel['max_profit_usd']*tp_pct:.0f})")
        fig_pay.add_vline(x=ctx["spot"], line_color="#e2e8f0", line_dash="dash", annotation_text=f"Spot ${ctx['spot']:.2f}")
        fig_pay.add_vline(x=sel["breakeven"], line_color="#fb7185", line_dash="dot", annotation_text=f"BE ${sel['breakeven']:.2f}")
        fig_pay.add_vline(x=ctx["key_support"], line_color="#34d399", line_dash="dashdot", annotation_text=f"Soporte ${ctx['key_support']:.2f}")

        fig_pay.update_layout(
            title=f"Perfil de Riesgo / Beneficio — {sel['symbol']} Bull Put {sel['k_short']:.1f}/{sel['k_long']:.1f} ({sel['dte']} DTE)",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e6edf3"),
            xaxis=dict(title=f"Precio {sel['symbol']} ($)", gridcolor="#1f2937"),
            yaxis=dict(title="PnL por Contrato ($ USD)", gridcolor="#1f2937"),
            height=400, margin=dict(l=40, r=30, t=50, b=40),
        )
        st.plotly_chart(fig_pay, use_container_width=True)

# ========================= TAB 2: AUDITORÍA ADVERSARIAL & MONTE CARLO ========
with tab2:
    st.markdown("### Auditoría Adversarial: Por qué la Gestión Temprana + VRP Convierte un Trade Frágil en Asimetría Positiva")
    st.caption("Simulación Monte Carlo de 2,500 trayectorias con colas pesadas (Student-t df=5) contrastando Mantener a Vencimiento (Naive) vs Gestión Activa (TP / SL / DTE).")

    if spreads:
        mc_full = monte_carlo_bull_put(
            S=ctx["spot"], k_short=sel["k_short"], k_long=sel["k_long"],
            net_credit=sel["net_credit"], dte=sel["dte"], r=RISK_FREE_RATE,
            iv=sel["short_iv"], hv=ctx["hv30"],
            take_profit_pct=tp_pct, stop_loss_mult=sl_mult, close_dte=close_dte,
            n_paths=2500, seed=42
        )
        m_naive = mc_full["naive"]
        m_gest = mc_full["managed"]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("EV Naive (Vencimiento)", f"${m_naive['ev_usd']:+.2f}", f"Win Rate: {m_naive['win_rate_pct']}%")
        c2.metric("EV Gestionado (TP/SL/DTE)", f"${m_gest['ev_usd']:+.2f}", f"Delta: ${m_gest['ev_usd'] - m_naive['ev_usd']:+.2f}")
        c3.metric("CVaR 95% (Cola Peor 5%)", f"${m_gest['cvar95_usd']:.0f}", f"vs Naive ${m_naive['cvar95_usd']:.0f}")
        c4.metric("1/4 Kelly Óptimo", f"{mc_full['kelly_quarter_pct']:.2f}% cuenta", f"Días prom.: {mc_full['avg_days_held']}d")

        fig_mc = go.Figure()
        fig_mc.add_trace(go.Histogram(x=mc_full["pnl_naive_sample"], name="Naive (A vencimiento)",
                                      marker_color="rgba(244, 63, 94, 0.55)", nbinsx=35))
        fig_mc.add_trace(go.Histogram(x=mc_full["pnl_managed_sample"], name=f"Gestionado (TP {int(tp_pct*100)}% / SL {sl_mult}x / {close_dte} DTE)",
                                      marker_color="rgba(56, 189, 248, 0.65)", nbinsx=35))
        fig_mc.update_layout(
            barmode="overlay",
            title="Distribución de PnL por Contrato (2,500 Rutas Monte Carlo con Colas Gordas Student-t)",
            paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e6edf3"),
            xaxis=dict(title="PnL Final ($ USD)", gridcolor="#1f2937"),
            yaxis=dict(title="Frecuencia", gridcolor="#1f2937"),
            height=380,
        )
        st.plotly_chart(fig_mc, use_container_width=True)

        st.info(
            "**Hallazgos Adversariales Clave sobre la Estrategia del Video:**\n"
            "1. **Trampa de Asimetría Negativa:** Un spread de Delta 30 que gana $110 y pierde $390 tiene esperanza negativa si se vende con volatilidad barata ($IV \\le HV$) y se mantiene hasta el vencimiento ($0.70 \\times 110 - 0.30 \\times 390 = -\\$40$).\n"
            "2. **Fuente Real de Edge (VRP):** El edge estadístico proviene de vender cuando la Volatilidad Implícita supera la Realizada ($IV / HV > 1.05$) + cortar el riesgo Gamma cerrando al 50% de ganancia o a 7–21 DTE.\n"
            "3. **Trampa de Correlación:** Abrir 10 spreads de $390 en una cuenta de $4,000 (97.5% BPR) conlleva riesgo de ruina total en un solo crash de mercado; el Paper Broker fija un techo estricto del 35% de Buying Power."
        )

# ========================= TAB 3: PUENTE BVL + NAJARIAN UOA ==================
with tab3:
    col_bvl, col_uoa = st.columns([1, 1.3])

    with col_bvl:
        st.markdown("### 🇵🇪 Puente Enjambre BVL v3 → Opciones ADR EE.UU.")
        bridge = ctx.get("bvl_bridge")
        if bridge:
            st.success(f"Conectado al snapshot real del Enjambre BVL: **{bridge['bvl_ticker']}** ({bridge['fecha_snapshot']})")
            st.json(bridge)
            st.caption("La BVL local (.LM) no lista opciones sobre acciones. Este puente traduce las 367 variables del Enjambre BVL (Fibonacci 61.8%, POC Pareto, Cobre, Amihud) directamente a estrategias de opciones con riesgo definido en sus ADRs líquidos de NYSE (`SCCO`, `BAP`, `BVN`).")
        else:
            st.info(f"`{symbol}` es un benchmark USA sin par directo `.LM` en la BVL. Selecciona **SCCO**, **BAP** o **BVN** en la barra lateral para ver el puente vivo con el Enjambre BVL v3.")

    with col_uoa:
        st.markdown("### 🔥 Detector UOA (Unusual Options Activity — Najarian)")
        st.caption("Inspirado en *How We Trade Options* (Jon & Pete Najarian): identifica contratos PUT con Volumen >= 100 y ratio Volumen / Open Interest >= 1.5x (flujo institucional anómalo).")
        uoa = bundle.get("uoa_alerts", [])
        if uoa:
            st.dataframe(pd.DataFrame(uoa), use_container_width=True)
        else:
            st.caption("Sin alertas de volumen inusual (Vol/OI >= 1.5x) en los vencimientos actuales de PUTs.")

# ========================= TAB 4: PAPER BROKER ===============================
with tab4:
    st.markdown("### 💼 Cartera Paper Broker — Cuenta Pequeña con Guardrails Duros")
    eq = broker.equity_estimate()
    bpr = broker.total_bpr_locked()
    bpr_pct = (bpr / eq * 100.0) if eq > 0 else 0.0
    net_theta_port = sum(p.get("net_theta_usd", 0.0) for p in broker.state["open_spreads"])

    pm1, pm2, pm3, pm4, pm5 = st.columns(5)
    pm1.metric("Patrimonio Est.", f"${eq:,.2f}", f"PnL Realizado: ${broker.state['realized_pnl']:+.2f}")
    pm2.metric("Efectivo Libre", f"${broker.state['cash']:,.2f}")
    pm3.metric("Buying Power Bloq.", f"${bpr:,.2f}", f"{bpr_pct:.1f}% / {max_bpr_pct:.0f}% tope")
    pm4.metric("Theta Cartera / Día", f"${net_theta_port:+.2f}", "Ingreso diario por paso del tiempo")
    pm5.metric("Comisiones Pagadas", f"${broker.state['total_commissions']:.2f}", f"Cerrados: {broker.state['closed_count']}")

    mtm = broker.mark_to_market({symbol: ctx["spot"]})
    if mtm:
        st.markdown("#### Posiciones Abiertas (Mark-to-Market BSM + Alertas de Salida)")
        st.dataframe(pd.DataFrame([{
            "ID": p["pos_id"],
            "Activo": p["symbol"],
            "Venc.": p["expiration"],
            "DTE": p["dte_rem"],
            "Strikes": f"{p['k_short']}/{p['k_long']}",
            "Cts": p["contracts"],
            "Créd. Entrada": f"${p['entry_credit']:.2f}",
            "Débito Est.": f"${p['curr_debit']:.2f}",
            "PnL Flotante": f"${p['unrealized_pnl_usd']:+.2f}",
            "% Benef. Máx": f"{p['pct_max_profit']:.1f}%",
            "Señal Gestión": p["signal"],
        } for p in mtm]), use_container_width=True)

        c_cl1, c_cl2, c_cl3 = st.columns([1.2, 1, 1])
        pos_to_close = c_cl1.selectbox("Cerrar Posición:", options=[p["pos_id"] for p in mtm])
        curr_p = next(p for p in mtm if p["pos_id"] == pos_to_close)
        close_px = c_cl2.number_input("Débito de Cierre ($)", min_value=0.01, max_value=50.0,
                                      value=float(curr_p["curr_debit"]), step=0.05)
        if c_cl3.button("Cerrar Spread Ahora", use_container_width=True):
            out_cl = broker.close_spread(pos_to_close, close_debit=float(close_px), reason=curr_p["signal"])
            if out_cl["ok"]:
                st.success(f"Cerrado {pos_to_close} con PnL neto ${out_cl['record']['net_pnl_usd']:+.2f}")
                st.rerun()
    else:
        st.info("Sin spreads abiertos. Selecciona un spread aprobado en la pestaña 'Escáner Live' y pulsa 'Ejecutar en Paper Broker'.")

    c_r1, c_r2 = st.columns([3, 1])
    with c_r2:
        if st.button("Reiniciar Cartera Paper", use_container_width=True):
            broker.reset(float(account_size))
            st.toast("Cartera reiniciada.")
            st.rerun()

    if os.path.exists(TRADES_LOG):
        st.markdown("#### Auditoría Inmutable (`auditoria_opciones/options_trades.jsonl`)")
        with open(TRADES_LOG, "r", encoding="utf-8") as f:
            logs = [json.loads(line) for line in f if line.strip()]
        if logs:
            st.dataframe(pd.DataFrame(logs).tail(10), use_container_width=True)
