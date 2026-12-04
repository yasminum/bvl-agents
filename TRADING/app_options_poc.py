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
import streamlit.components.v1 as components
from pyvis.network import Network

BASE_TRADING = os.path.dirname(os.path.abspath(__file__))
if BASE_TRADING not in sys.path:
    sys.path.insert(0, BASE_TRADING)

from bsm_engine import spread_payoff_curve, monte_carlo_bull_put
from options_data import UNIVERSE_OPTIONS, fetch_puts_chain, RISK_FREE_RATE
from spread_scanner import scan_bull_put_spreads
from paper_options_broker import SmallAccountOptionsBroker, TRADES_LOG
from options_swarm import (
    OPTIONS_AGENTS, AGENT_LABELS, AGENT_COLORS, run_options_swarm
)
from strike_dte_predictor import predict_optimal_strike_dte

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

    st.markdown("### Motor de Inteligencia Artificial")
    use_gemini_live = st.toggle("Activar Gemini Flash Live (Dictamen SAB)", value=False,
                                help="Apagado = Determinista instantáneo S/ 0.00. Encendido = Dictamen ejecutivo con Gemini Flash.")

    scan_btn = st.button("Escanear Cadena Live", type="primary", use_container_width=True)


GRAPH_PHOTON_INJECT = """
<style>
  body { margin: 0 !important; background: #0b0f19 !important; overflow: hidden; }
  #mynetwork { border: 1px solid #1f2937 !important; border-radius: 12px; background: #0b0f19 !important; }
  .card { border: none !important; background: transparent !important; }
</style>
<script>
window.addEventListener('load', function() {
  function bootPhotons() {
    var net = (typeof network !== 'undefined') ? network : window.network;
    if (!net || !net.body || !net.body.data) { setTimeout(bootPhotons, 80); return; }
    setTimeout(function() { try { net.fit({ animation: { duration: 500 } }); } catch(e){} }, 180);
    var edges = net.body.data.edges.get();
    if (!edges || !edges.length) return;
    var pts = [];
    for (var i = 0; i < 42; i++) {
      var e = edges[Math.floor(Math.random() * edges.length)];
      pts.push({
        from: e.from, to: e.to, p: Math.random(),
        v: 0.009 + Math.random() * 0.012,
        c: (typeof e.color === 'object' && e.color) ? (e.color.color || '#38bdf8') : (e.color || '#38bdf8'),
        r: 2.8 + Math.random() * 1.8
      });
    }
    net.on('afterDrawing', function(ctx) {
      var pos = net.getPositions();
      if (!pos) return;
      for (var i = 0; i < pts.length; i++) {
        var q = pts[i], a = pos[q.from], b = pos[q.to];
        if (!a || !b) continue;
        q.p += q.v;
        if (q.p >= 1.0) {
          q.p = 0;
          var ne = edges[Math.floor(Math.random() * edges.length)];
          q.from = ne.from; q.to = ne.to;
          q.c = (typeof ne.color === 'object' && ne.color) ? (ne.color.color || '#38bdf8') : (ne.color || '#38bdf8');
        }
        var x = a.x + (b.x - a.x) * q.p, y = a.y + (b.y - a.y) * q.p;
        ctx.save(); ctx.beginPath(); ctx.arc(x, y, q.r, 0, Math.PI * 2);
        ctx.fillStyle = q.c; ctx.shadowColor = q.c; ctx.shadowBlur = 14; ctx.fill(); ctx.restore();
      }
    });
    (function loop() { net.redraw(); requestAnimationFrame(loop); })();
  }
  setTimeout(bootPhotons, 120);
});
</script>
"""


def render_options_swarm_graph(events, height=460):
    net = Network(height=f"{height}px", width="100%", bgcolor="#0b0f19",
                  font_color="#e6edf3", directed=True, cdn_resources="remote")
    sizes = {
        "OPRA_MARKET": 20, "DATA_ENGINEER": 26, "VOLATILITY_AGENT": 22,
        "UOA_HEATSEEKER": 22, "DIRECTIONAL_TECH": 22, "GREEKS_ARCHITECT": 28,
        "ADVERSARIAL_CRITIC": 25, "COMPLIANCE_VETO": 25, "HEAD_TRADER": 30,
        "AUDIT_ARCHIVIST": 18,
    }
    for ag in OPTIONS_AGENTS:
        net.add_node(
            ag, label=AGENT_LABELS[ag], shape="dot",
            color=AGENT_COLORS[ag], size=sizes.get(ag, 22),
            borderWidth=2.0,
            font={"size": 12, "color": "#f1f5f9", "face": "Segoe UI, sans-serif"},
        )
    for ev in events:
        net.add_edge(
            ev["from"], ev["to"], label=ev.get("label", ""),
            color=ev.get("color", "#38bdf8"),
            arrows={"to": {"enabled": True, "scaleFactor": 1.15}},
            width=3.0 if ev["kind"] in ("gate", "decision", "proposal", "rtr") else 2.2,
            font={"size": 10, "color": "#f8fafc", "strokeWidth": 2, "strokeColor": "#0b0f19"},
        )
    opts = {
        "autoResize": True,
        "physics": {
            "enabled": True, "solver": "forceAtlas2Based",
            "forceAtlas2Based": {"gravitationalConstant": -70, "centralGravity": 0.01,
                                 "springLength": 145, "springConstant": 0.08, "damping": 0.55},
            "stabilization": {"enabled": True, "iterations": 200, "fit": True},
        },
        "interaction": {"hover": True, "dragNodes": True, "zoomView": True},
        "edges": {"smooth": {"enabled": True, "type": "continuous"}},
    }
    net.set_options(json.dumps(opts))
    html = net.generate_html(notebook=False).replace("</body>", GRAPH_PHOTON_INJECT + "\n</body>")
    components.html(html, height=height + 12, scrolling=False)


@st.cache_data(ttl=300, show_spinner=False)
def _cached_fetch(sym: str):
    return fetch_puts_chain(sym)


# Cargar datos en vivo
if scan_btn:
    _cached_fetch.clear()

with st.spinner(f"Descargando cadena real completa (CALLs + PUTs) y contexto técnico para {symbol}..."):
    try:
        bundle = _cached_fetch(symbol)
    except Exception as exc:
        st.error(f"No se pudo descargar la cadena en vivo para {symbol}: {exc}")
        st.stop()

ctx = bundle["context"]
swarm_res = run_options_swarm(
    bundle,
    account_size=float(account_size),
    max_risk_pct=float(max_risk_pct),
    target_width=float(target_width),
    use_gemini_live=bool(use_gemini_live),
)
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
em = ctx.get("expected_move_1sd", {})
earn_dt = ctx.get("next_earnings_date")
earn_days = ctx.get("days_to_earnings")
earn_badge = (
    f" · 📅 Próximos Earnings: **{earn_dt}** (en {earn_days} días — Alerta IV Crush activa)"
    if earn_dt and earn_days is not None else ""
)
st.markdown(f"## {symbol} · {ctx['nombre']}")
st.caption(
    f"🤖 **Sistema de Apoyo a Decisiones con IA (EFITEC · Cumplimiento Ley 31814 Perú — Supervisión Humana Obligatoria · No constituye asesoría financiera)**{earn_badge}"
)
k1, k2, k3, k4, k5, k6 = st.columns(6)
k1.metric("Precio Spot", f"${ctx['spot']:.2f}", f"RSI14: {ctx['rsi14']}")
k2.metric("IV ATM / HV30", f"{ctx['atm_iv_pct']:.1f}%", f"HV30: {ctx['hv30']*100:.1f}%")
k3.metric("Prima Vol. (IV/HV)", f"{ctx['vrp_ratio']:.2f}x", "Vender Vol >1.05" if ctx["vrp_ratio"] >= 1.05 else "Comprar Vol <0.95")
k4.metric("Expected Move 1-SD", f"±${em.get('move_usd', 0):.2f}", f"[${em.get('lower_1sd', 0):.1f} – ${em.get('upper_1sd', 0):.1f}]")
k5.metric("Put/Call Vol Ratio", f"{ctx.get('pc_vol_ratio', 1.0):.2f}x", f"UOA: {len(bundle.get('uoa_alerts', []))} alertas")
k6.metric("Estrategia IA Najarian", swarm_res["ticket"]["strategy_name"].split(" (")[0], f"Conf: {swarm_res['ticket']['confidence']}/100")

tab_pred, tab0, tab1, tab2, tab3, tab4, tab_gov = st.tabs([
    "🎯 Predictor Strike × Vencimiento",
    "🧠 Enjambre IA (10 Agentes)",
    "Escáner Bull Put & CSP",
    "Monte Carlo & VRP",
    "Puente BVL + HeatSeeker UOA",
    "Paper Broker",
    "⚖️ Gobernanza Ley 31814",
])

broker = SmallAccountOptionsBroker(
    initial_equity=float(account_size),
    max_risk_per_trade_pct=float(max_risk_pct),
    max_portfolio_bpr_pct=float(max_bpr_pct),
)

# ========================= TAB PRED: STRIKE × VENCIMIENTO (MILIMÉTRICO) ======
with tab_pred:
    st.markdown("### 🎯 Predictor Milimétrico de Strike y Vencimiento (Superficie 2D en Vivo)")
    st.caption(
        "Responde la decisión crítica del trader SAB: ¿Qué Strike exacto y qué Fecha de Vencimiento (DTE) pedir? "
        "Combina valoración física (volatilidad forward GARCH + deriva técnica/UOA), eficiencia Theta/Gamma, liquidez NBBO y alerta real de Resultados Trimestrales."
    )

    p_col1, p_col2 = st.columns([1.4, 2.0])
    with p_col1:
        mode_map = {
            "VENDER PUT (Cobrar prima / Comprar con descuento)": "VENDER_PUT",
            "VENDER CALL (Covered Call / Ingreso extra)": "VENDER_CALL",
            "COMPRAR CALL (Alcista · Riesgo limitado a prima)": "COMPRAR_CALL",
            "COMPRAR PUT (Bajista / Seguro de acciones)": "COMPRAR_PUT",
        }
        mode_label = st.radio(
            "Perfil de Operación del Cliente SAB (¿Compra o Vende?):",
            options=list(mode_map.keys()),
            horizontal=False,
        )
        pred_mode = mode_map[mode_label]

    pred_out = predict_optimal_strike_dte(
        bundle,
        mode=pred_mode,
        account_size=float(account_size),
        max_risk_pct=float(max_risk_pct),
    )

    with p_col2:
        best_p = pred_out.get("best")
        if best_p:
            earn_warn = "⚠️ **CRUZA EARNINGS (Riesgo IV Crush / Gap)**" if best_p["crosses_earnings"] else "✅ **Libre de Earnings (Sin riesgo IV Crush)**"
            st.markdown(f"#### 🏆 Recomendación Milimétrica Top #1 — `{pred_mode.replace('_', ' ')}`")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Strike Óptimo", f"${best_p['strike']:.1f}", f"{best_p['moneyness']} · Δ {best_p['delta']:+.2f}")
            m2.metric("Vencimiento Óptimo", f"{best_p['expiration']}", f"{best_p['dte']} DTE")
            m3.metric("Prob. Ganar Real", f"{best_p['prob_profit_real_pct']:.1f}%", f"BE: ${best_p['breakeven']:.2f}")
            m4.metric("Score Milimétrico", f"{best_p['score']:.1f} / 100", f"Edge: {best_p['mispricing_pct']:+.1f}%")

            st.info(
                f"**Precio Mercado:** `${best_p['exec_price']:.2f}` vs **Valor Justo Físico:** `${best_p['fair_value_real']:.2f}` "
                f"(**EV estimado:** `${best_p['ev_usd']:+.2f}`/contrato · **OI:** `{best_p['openInterest']}` · **Bid-Ask:** `{best_p['spread_pct']:.1f}%`)\n\n"
                f"**Por qué este Vencimiento:** {best_p['dte_note']} · {earn_warn}\n\n"
                f"**Deriva Física Calibrada:** `{pred_out['mu_real_pct']:+.1f}%` anual ({pred_out['drift_note']})."
            )
        else:
            st.warning("No se encontraron contratos líquidos suficientes para este perfil en la cadena actual.")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Heatmap 2D interactivo: Strike (eje Y) × Vencimiento (eje X)
    all_rows = pred_out.get("all_rows", [])
    if all_rows:
        df_all = pd.DataFrame(all_rows)
        df_all["exp_col"] = df_all.apply(
            lambda r: f"{r['expiration']} ({r['dte']}d){' ⚠️E' if r['crosses_earnings'] else ''}", axis=1
        )
        # Mantener los 16 strikes más cercanos al Spot para un Heatmap nítido
        unique_strikes = sorted(df_all["strike"].unique(), key=lambda k: abs(k - ctx["spot"]))[:16]
        df_hm = df_all[df_all["strike"].isin(unique_strikes)].copy()
        exp_order = [x["Vencimiento"] + (" ⚠️E" if "SÍ" in x["Cruza Earnings"] else "") for x in pred_out["dte_comparison"]]
        # Alinear columnas reales presentes en df_hm
        present_exps = [c for c in exp_order if c in df_hm["exp_col"].values] or sorted(df_hm["exp_col"].unique())

        piv_score = df_hm.pivot_table(index="strike", columns="exp_col", values="score", aggfunc="max").reindex(columns=present_exps)
        piv_prob = df_hm.pivot_table(index="strike", columns="exp_col", values="prob_profit_real_pct", aggfunc="max").reindex(columns=present_exps)
        piv_px = df_hm.pivot_table(index="strike", columns="exp_col", values="exec_price", aggfunc="mean").reindex(columns=present_exps)

        # Texto enriquecido en cada celda del Heatmap
        hover_txt = []
        cell_txt = []
        for k_val in piv_score.index:
            row_h, row_t = [], []
            for col_e in piv_score.columns:
                sc = piv_score.loc[k_val, col_e]
                pr = piv_prob.loc[k_val, col_e]
                px = piv_px.loc[k_val, col_e]
                if pd.notna(sc):
                    row_t.append(f"{sc:.0f}")
                    row_h.append(f"Strike ${k_val:.1f} | {col_e}<br>Score: {sc:.1f}/100<br>Prob. Ganar Real: {pr:.1f}%<br>Prima: ${px:.2f}")
                else:
                    row_t.append("")
                    row_h.append("Sin liquidez")
            hover_txt.append(row_h)
            cell_txt.append(row_t)

        h_col1, h_col2 = st.columns([1.35, 1.0])
        with h_col1:
            fig_hm = go.Figure(data=go.Heatmap(
                z=piv_score.values,
                x=list(piv_score.columns),
                y=[f"${k:.1f}" for k in piv_score.index],
                text=cell_txt,
                texttemplate="%{text}",
                hovertext=hover_txt,
                hoverinfo="text",
                colorscale="Viridis",
                zmin=35, zmax=95,
                colorbar=dict(title="Score (0-100)"),
            ))
            fig_hm.update_layout(
                title=f"Mapa de Calor Predictivo (Strike × Vencimiento) — {symbol} · {pred_mode.replace('_', ' ')}",
                paper_bgcolor="#0b0f19", plot_bgcolor="#0b0f19", font=dict(color="#e6edf3"),
                xaxis=dict(title="Fecha de Vencimiento (DTE · ⚠️E = Cruza Earnings)"),
                yaxis=dict(title="Strike ($ USD)"),
                height=440, margin=dict(l=60, r=30, t=50, b=50),
            )
            st.plotly_chart(fig_hm, use_container_width=True)

        with h_col2:
            st.markdown("#### 🗓️ Curva Temporal: Comparativa por Vencimiento (DTE)")
            st.dataframe(pd.DataFrame(pred_out["dte_comparison"]), use_container_width=True, height=205)

            st.markdown("#### 🏅 Top 5 Pares Óptimos (Strike + Vencimiento)")
            df_top5 = pd.DataFrame([{
                "Strike": f"${r['strike']:.1f} ({r['moneyness']})",
                "Venc.": f"{r['expiration']} ({r['dte']}d)",
                "Prima": f"${r['exec_price']:.2f}",
                "Fair Real": f"${r['fair_value_real']:.2f}",
                "Prob. Win": f"{r['prob_profit_real_pct']:.1f}%",
                "EV ($)": f"${r['ev_usd']:+.0f}",
                "Delta": r["delta"],
                "OI": r["openInterest"],
                "Score": r["score"],
            } for r in pred_out["top_5"]])
            st.dataframe(df_top5, use_container_width=True, height=205)

# ========================= TAB 0: ENJAMBRE IA PREDICTOR (NAJARIAN) ===========
with tab0:
    tk_sw = swarm_res["ticket"]
    ags = swarm_res["agents"]
    arch = ags["architect"]

    badge_sw = (
        "<span class='badge-ok'>APROBADO PARA EJECUCIÓN</span>" if tk_sw["compliance_ok"]
        else "<span class='badge-veto'>VETO DE COMPLIANCE (HOLD)</span>"
    )
    st.markdown(
        f"### Comité Autónomo de Opciones (Metodología Jon & Pete Najarian) &nbsp; {badge_sw}",
        unsafe_allow_html=True,
    )
    st.caption(
        "10 agentes sinápticos deliberan en vivo sobre cadenas reales CALL+PUT de NYSE/OPRA (yfinance). "
        "Selecciona automáticamente Credit Spreads (IV cara), Debit Spreads (IV barata), Iron Condors (rango) o Collar Mark Cuban (cobertura patrimonial SAB)."
    )

    col_g, col_t = st.columns([1.35, 1.0])
    with col_g:
        render_options_swarm_graph(swarm_res["events"], height=460)

    with col_t:
        st.markdown(f"#### 🎫 Trade Ticket Institucional — `{tk_sw['strategy_name']}`")
        t1, t2, t3 = st.columns(3)
        t1.metric("Acción Final", tk_sw["final_action"], f"Confianza {tk_sw['confidence']}/100")
        t2.metric("Riesgo / Beneficio", f"${tk_sw['max_loss_usd']:.0f} / ${tk_sw['max_profit_usd']:.0f}", f"R:R {tk_sw['rr_ratio']}:1")
        t3.metric("RTR Adversarial", f"{tk_sw['rtr_score']}/100", f"Gates {tk_sw['gates_passed']}/7")

        st.markdown(f"**Vencimiento:** `{tk_sw['expiration']}` ({tk_sw['dte']} DTE) · **Precio Entrada ({tk_sw['strategy_type']}):** `${tk_sw['entry_price']:.2f}` · **Breakeven:** `{tk_sw['breakevens']}`")
        st.dataframe(pd.DataFrame(tk_sw["legs"]), use_container_width=True, height=130)
        st.success(f"**Plan de Salida Obligatorio:** {tk_sw['exit_plan']}")
        st.caption(f"📚 **Referencia del libro (*How We Trade Options*):** {tk_sw['book_ref']}")

        if swarm_res.get("gemini_narrative"):
            st.info(swarm_res["gemini_narrative"])

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    # Debate estructurado de los agentes especialistas
    st.markdown("#### 🗣️ Deliberación de los Agentes Especialistas")
    d1, d2, d3, d4 = st.columns(4)
    with d1:
        st.markdown(f"**1. Volatility Agent (`{ags['volatility']['decision']}`)**")
        st.caption(ags["volatility"]["rationale"])
    with d2:
        st.markdown(f"**2. HeatSeeker UOA (`{ags['uoa']['bias']}`)**")
        st.caption(ags["uoa"]["rationale"])
    with d3:
        st.markdown(f"**3. Directional & BVL (`{ags['directional']['bias']}`)**")
        st.caption(ags["directional"]["rationale"])
    with d4:
        st.markdown(f"**4. Adversarial Critic (`RTR {ags['critic']['rtr_score']}/100`)**")
        for atk in ags["critic"]["attacks"]:
            st.caption(f"• {atk}")

    # Bonus SAB Patrimonial: Mark Cuban Zero-Cost Collar (Najarian p. 42 & p. 124)
    collar = arch.get("collar_cuban")
    if collar:
        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown(f"#### 🛡️ Producto Patrimonial para Clientes SAB: Collar 'Mark Cuban' ({collar['etiqueta']} · Najarian p. 42 & 124)")
        cc1, cc2, cc3, cc4 = st.columns(4)
        cc1.metric("Compra Put Protector (Piso)", f"Strike ${collar['put_strike']:.1f}", f"Piso {collar['downside_floor_pct']:+.1f}% (${collar['put_mid']:.2f})")
        cc2.metric("Venta Call Financiador (Techo)", f"Strike ${collar['call_strike']:.1f}", f"Techo {collar['upside_cap_pct']:+.1f}% (${collar['call_mid']:.2f})")
        cc3.metric("Costo Neto por 100 Acciones", f"${collar['net_cost_100sh_usd']:+.2f}", "Crédito si es negativo")
        cc4.metric("Vencimiento Cobertura", f"{collar['expiration']}", f"{collar['dte']} DTE")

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

# ========================= TAB GOV: LEY 31814 PERÚ & AWS GREENLIGHT ==========
with tab_gov:
    st.markdown("### ⚖️ Gobernanza y Cumplimiento Normativo EFITEC — Ley 31814 (Perú) & Patrón AWS Greenlight")
    st.caption(
        "El sector Economía y Finanzas (SABs) es sector priorizado de alto riesgo bajo el Reglamento de la Ley 31814 en Perú "
        "(exigible desde setiembre de 2026). Este POC nace con cumplimiento regulatorio por diseño."
    )

    gov_rows = [
        {
            "Obligación Legal / Técnica": "1. Transparencia y Propósito (Ley 31814)",
            "Requisito en Finanzas / SAB": "Informar para qué sirve el sistema de IA y qué decisiones automatizadas apoya.",
            "Implementación en este POC": "Banner permanente + explicación auditable variable por variable (IV, HV, Delta, Theta, Expected Move 1-SD).",
            "Estado": "✅ CUMPLIDO",
        },
        {
            "Obligación Legal / Técnica": "2. Etiquetado Visible de IA (Ley 31814)",
            "Requisito en Finanzas / SAB": "Señalar de forma visible cuando una recomendación o dictamen fue generado con IA.",
            "Implementación en este POC": "Sello visible en encabezado y etiqueta de motor (`determinista-najarian` vs `gemini-flash-live`) en cada ticket.",
            "Estado": "✅ CUMPLIDO",
        },
        {
            "Obligación Legal / Técnica": "3. Supervisión Humana & Kill-Switch (Alto Riesgo)",
            "Requisito en Finanzas / SAB": "Capacidad humana de detener o corregir decisiones + trazabilidad de datos y algoritmo.",
            "Implementación en este POC": "Ejecución 100% Human-in-the-Loop (el operador SAB aprueba el ticket) + registro JSONL inmutable de las 10 sinapsis.",
            "Estado": "✅ CUMPLIDO",
        },
        {
            "Obligación Legal / Técnica": "4. Reglas Externas al Agente (Patrón AWS Greenlight)",
            "Requisito en Finanzas / SAB": "El agente LLM no puede ver, alterar ni saltarse los límites de riesgo del negocio.",
            "Implementación en este POC": "Compliance Officer en Python determinista fuera del LLM: bloquea compras >5% cuenta, >35% BPR o liquidez pobre.",
            "Estado": "✅ CUMPLIDO",
        },
        {
            "Obligación Legal / Técnica": "5. Ciberseguridad de Agentes (Cero Skills Maliciosas)",
            "Requisito en Finanzas / SAB": "Sin ejecución de código externo no auditado ni exposición de credenciales en Git.",
            "Implementación en este POC": "Cero dependencias de skills de terceros, motor BSM/Monte Carlo 100% local auditable y `.env` protegido.",
            "Estado": "✅ CUMPLIDO",
        },
    ]
    st.table(pd.DataFrame(gov_rows))

    st.markdown("#### 📋 Preguntas Clave de Descubrimiento para la Reunión del Jueves 10 de Diciembre")
    q1, q2 = st.columns(2)
    with q1:
        st.info(
            "**1. Perfil Operativo:** ¿La mesa de la SAB / sus clientes principalmente **compran** opciones (Calls/Puts direccionales o seguros) o **venden** prima (Short Puts, Covered Calls, Credit Spreads)?\n\n"
            "**2. Estrategias Prioritarias:** ¿Cuáles de las 10 estrategias de Najarian (Verticals, Collars tipo Mark Cuban, Iron Condors, Calendars) quieren automatizar primero?"
        )
    with q2:
        st.info(
            "**3. Feed de Datos en Producción:** Hoy el POC corre gratis con `yfinance` (retraso 15 min). Para ejecución en tiempo real (OPRA Nivel 2 / HeatSeeker intradía), ¿prefieren conectar **Interactive Brokers API**, **Polygon.io ($29–$199/mes)** o su **Bloomberg (`blpapi`)**?\n\n"
            "**4. Despliegue:** ¿Piloto *Shadow Audit* de 30 días en modo solo-recomendación (Ley 31814 compliant) antes de conectar órdenes?"
        )
