"""Dashboard Visual Interactivo - Enjambre de Agentes Cuantitativos BVL.

Muestra en tiempo real el debate entre agentes autónomos (Technical, Macro, Red Team, PM),
gráficos técnicos interactivos de la BVL y simulación de backtest con costos de SAB.
"""
import json
import os
import re
from datetime import date
from dotenv import load_dotenv

# Carga obligatoria y explícita del .env en la misma carpeta
ENV_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(ENV_PATH, override=True)
load_dotenv(override=True)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from obsidian_graph import render_obsidian_graph
from agents import roles
from agents.gemini_client import GeminiClient, make_clients
from backtest.engine import run_backtest
from data.steward import load_or_synthetic, indicators, fetch_bvl, make_synthetic
from reporting.linear_reporter import report_decision

st.set_page_config(
    page_title="Enjambre Cuantitativo BVL | Multi-Agent Quant Swarm",
    page_icon="🏛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos CSS de alta densidad y contraste
st.markdown("""
<style>
    .main { background-color: #0E1117; }
    .stMetric {
        background-color: #1A1D24;
        padding: 12px 16px;
        border-radius: 8px;
        border: 1px solid #2B2F38;
    }
    .agent-card {
        padding: 16px 20px;
        border-radius: 10px;
        margin-bottom: 16px;
        border-left: 6px solid #4CAF50;
        background-color: #161920;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
    }
    .tech-card { border-left-color: #3B82F6; }
    .news-card { border-left-color: #A855F7; }
    .critic-card { border-left-color: #EF4444; background-color: #1F1517; }
    .pm-card { border-left-color: #F59E0B; background-color: #1C1A14; }
    .badge {
        display: inline-block;
        padding: 3px 8px;
        border-radius: 4px;
        font-weight: 700;
        font-size: 0.85rem;
    }
    .badge-buy { background-color: #065F46; color: #34D399; }
    .badge-sell { background-color: #7F1D1D; color: #F87171; }
    .badge-hold { background-color: #78350F; color: #FBBF24; }
</style>
""", unsafe_allow_html=True)

st.title("🏛️ Enjambre Cuantitativo Multi-Agente — BVL")
st.caption("Sistema Autónomo de Toma de Decisiones Financieras | Bolsa de Valores de Lima")

# Sidebar
st.sidebar.header("⚙️ Parámetros del Enjambre")

TICKERS_DEFAULT = ["CREDITC1.LM", "SCCO.LM", "BVN.LM", "ALICORC1.LM", "BACKUSI1.LM"]
selected_ticker = st.sidebar.selectbox("Activo a Analizar", TICKERS_DEFAULT, index=3)
period = st.sidebar.selectbox("Historial de Mercado", ["1y", "2y", "3y", "4y"], index=1)

mode = st.sidebar.radio(
    "Motor de Inferencia",
    ["Gemini Flash (En Vivo vía API)", "Offline Determinista (0 Tokens / Sin Red)"],
    index=0
)
is_offline = "Offline" in mode

# API Key Check & Override
current_api_key = os.getenv("GEMINI_API_KEY", "")
api_status_icon = "🟢" if current_api_key else "🔴"
st.sidebar.markdown(f"**Estado API Key:** {api_status_icon} `{current_api_key[:8]}...{current_api_key[-4:]}`" if current_api_key else "**Estado API Key:** 🔴 No configurada")

with st.sidebar.expander("🔑 Configuración de Clave API"):
    input_key = st.text_input("Gemini API Key", value=current_api_key, type="password")
    if input_key != current_api_key and input_key.strip():
        os.environ["GEMINI_API_KEY"] = input_key.strip()
        current_api_key = input_key.strip()
        st.success("Clave actualizada en sesión.")

sab_commission = st.sidebar.slider("Comisión SAB + CAVALI + BVL (%)", 0.2, 2.0, 0.8, 0.05) / 100.0

st.sidebar.markdown("---")
st.sidebar.markdown("### 🤖 Estado del Enjambre")
st.sidebar.markdown("- 📡 **Data Steward:** Ticks Reales `.LM`")
st.sidebar.markdown("- 👨‍💻 **Technical Analyst:** RSI + MACD + SMA")
st.sidebar.markdown("- 📰 **Macro & News:** PEN/USD + Metales")
st.sidebar.markdown("- 🥊 **Adversarial Critic:** Red Team Activo")
st.sidebar.markdown("- 🏛️ **Portfolio Manager:** Guardrail HOLD")

# Data loading
@st.cache_data(ttl=300)
def fetch_market_snapshot(tickers, p):
    return load_or_synthetic(tickers, period=p)

with st.spinner("Conectando con la Bolsa de Valores de Lima..."):
    snapshot_text, ind_dict = fetch_market_snapshot(TICKERS_DEFAULT, period)

# KPI Bar
st.subheader("📊 Variables Observables en Tiempo Real")
kpi_cols = st.columns(5)
for i, t in enumerate(TICKERS_DEFAULT):
    with kpi_cols[i]:
        if t in ind_dict:
            m = ind_dict[t]
            trend_icon = "🟢" if m["close"] > m["sma50"] else "🔴"
            st.metric(
                label=f"{trend_icon} {t}",
                value=f"S/ {m['close']:.2f}",
                delta=f"{m['pct_1m']:+.1f}% (1M) | RSI {m['rsi14']:.0f}"
            )
        else:
            st.metric(label=t, value="N/D")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs([
    "💬 Debate Multi-Agente en Vivo",
    "📈 Gráfico Técnico & Indicadores",
    "🧪 Backtest Histórico & Alpha",
    "📋 Auditoría de Decisiones (Linear / CSV)"
])

# Helper para badges
def action_badge(act):
    if act == "COMPRAR":
        return '<span class="badge badge-buy">COMPRAR</span>'
    elif act == "VENDER":
        return '<span class="badge badge-sell">VENDER</span>'
    return '<span class="badge badge-hold">HOLD</span>'

with tab1:
    col_hdr, col_btn = st.columns([3, 1])
    with col_hdr:
        st.markdown(f"### Debate en Vivo para: **{selected_ticker}**")
        st.write("Observa cómo los agentes analizan, contraatacan y emiten la orden final.")
    with col_btn:
        st.write("")
        run_debate_btn = st.button("🚀 Ejecutar Debate Ahora", type="primary", use_container_width=True)

    # Si aún no se ha ejecutado un debate para este ticker, cargar el último de auditoría si existe
    if "debate_cache" not in st.session_state:
        st.session_state["debate_cache"] = {}

    if run_debate_btn:
        with st.spinner(f"Invocando agentes autónomos para {selected_ticker}..."):
            try:
                clients = make_clients(offline=is_offline)
                # Inyectar snapshot focalizado
                snap_focus = f"SNAPSHOT PARA {selected_ticker}:\n{snapshot_text}"
                
                t_tec = roles.technical_analyst(snap_focus, clients["analyst"])
                t_news = roles.news_analyst(snap_focus, clients["news"])
                crit = roles.adversarial_critic(snap_focus, t_tec, t_news, clients["critic"])
                
                raw_debate = [
                    ("Technical Analyst", json.dumps(t_tec, ensure_ascii=False)),
                    ("News Analyst", json.dumps(t_news, ensure_ascii=False)),
                    ("Adversarial Critic", json.dumps(crit, ensure_ascii=False))
                ]
                
                decision = roles.portfolio_manager(snap_focus, raw_debate, clients["decision"])
                
                st.session_state["debate_cache"][selected_ticker] = {
                    "technical": t_tec,
                    "news": t_news,
                    "critic": crit,
                    "decision": decision,
                    "raw_debate": raw_debate,
                    "snapshot": snap_focus,
                    "source": "Gemini 3.5 Flash" if not is_offline else "Offline Determinista"
                }
                
                # Guardar en CSV de auditoría
                from main import audit_csv
                audit_csv(decision, raw_debate)
                st.success("✅ Ciclo de debate y toma de decisiones completado exitosamente.")
            except Exception as e:
                st.error(f"Error durante el debate del enjambre: {e}")
                st.info("💡 Puedes alternar a 'Offline Determinista' en la barra lateral para probar sin consumo de API.")

    # Render del debate si está en caché
    active_data = st.session_state["debate_cache"].get(selected_ticker)
    
    # Si no hay debate en sesión, intentar leer el último de auditoría
    if not active_data and os.path.exists("decisiones_auditoria.csv"):
        try:
            df_last = pd.read_csv("decisiones_auditoria.csv")
            if not df_last.empty:
                last_row = df_last.iloc[-1]
                raw_deb = json.loads(last_row["debate_json"])
                deb_map = {r[0]: json.loads(r[1]) for r in raw_deb}
                active_data = {
                    "technical": deb_map.get("Technical Analyst", {}),
                    "news": deb_map.get("News Analyst", {}),
                    "critic": deb_map.get("Adversarial Critic", {}),
                    "decision": {
                        "action": last_row["accion"],
                        "confidence": int(last_row["confianza"]),
                        "justification": str(last_row["justificacion"]).split(" | "),
                        "_fallback": bool(last_row["fallback"])
                    },
                    "source": "Última Auditoría Guardada"
                }
        except Exception:
            pass

    # Render del grafo neuronal interactivo estilo Obsidian
    st.markdown("#### 🧠 Topología Sináptica del Enjambre (Estilo Obsidian)")
    graph_html = render_obsidian_graph(active_data or {}, ind_dict, selected_ticker)
    components.html(graph_html, height=570, scrolling=False)

    if active_data:
        st.markdown(f"**Fuente de Inferencia:** `{active_data.get('source', 'En Vivo')}`")
        c_left, c_right = st.columns([13, 11])

        with c_left:
            # 1. Technical Analyst
            tec = active_data["technical"]
            st.markdown(f"""
            <div class="agent-card tech-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h4 style="margin:0; color:#60A5FA;">👨‍💻 Technical Analyst</h4>
                    {action_badge(tec.get('action', 'HOLD'))}
                </div>
                <p style="margin:4px 0 8px 0; color:#94A3B8; font-size:0.9rem;">
                    <strong>Confianza:</strong> {tec.get('confidence', 50)}/100 | <strong>Niveles:</strong> {tec.get('key_levels', 'N/D')}
                </p>
                <div style="background-color:#0F172A; padding:10px; border-radius:6px; font-size:0.95rem; line-height:1.4;">
                    {tec.get('rationale', 'Sin justificación técnica.')}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 2. News & Macro
            nws = active_data["news"]
            st.markdown(f"""
            <div class="agent-card news-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h4 style="margin:0; color:#C084FC;">📰 Macro & News Analyst</h4>
                    {action_badge(nws.get('action', 'HOLD'))}
                </div>
                <p style="margin:4px 0 8px 0; color:#94A3B8; font-size:0.9rem;">
                    <strong>Confianza:</strong> {nws.get('confidence', 50)}/100
                </p>
                <div style="background-color:#1E1B2E; padding:10px; border-radius:6px; font-size:0.95rem; line-height:1.4;">
                    {nws.get('rationale', 'Sin contexto disponible.')}
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 3. Adversarial Critic (Red Team)
            crt = active_data["critic"]
            attacks_items = "".join([f"<li style='margin-bottom:6px;'>💥 <strong>Ataque:</strong> {a}</li>" for a in crt.get('attacks', [])])
            st.markdown(f"""
            <div class="agent-card critic-card">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h4 style="margin:0; color:#F87171;">🥊 Adversarial Critic (Red Team)</h4>
                    {action_badge(crt.get('recommended_action', 'HOLD'))}
                </div>
                <p style="margin:4px 0 8px 0; color:#94A3B8; font-size:0.9rem;">
                    <strong>RTR Robustness Score:</strong> <code>{crt.get('rtr_score', 50)}/100</code>
                </p>
                <div style="background-color:#2A1215; padding:10px; border-radius:6px; font-size:0.95rem; line-height:1.4;">
                    <p style="margin:0 0 6px 0; color:#FCA5A5;"><strong>Punto Más Débil Identificado:</strong> {crt.get('weakest_point', 'Ninguno')}</p>
                    <ul style="padding-left:18px; margin:0;">
                        {attacks_items}
                    </ul>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with c_right:
            # 4. Portfolio Manager (Decisión Final)
            dec = active_data["decision"]
            action_val = dec.get("action", "HOLD")
            action_color = "#34D399" if action_val == "COMPRAR" else ("#F87171" if action_val == "VENDER" else "#FBBF24")
            guardrail_text = "⚠️ Fallback Guardrail Activado" if dec.get("_fallback") else "🛡️ Consenso Validado (Riesgo Controlado)"
            
            just_list = "".join([f"<li style='margin-bottom:8px;'>✓ {j}</li>" for j in dec.get("justification", [])])
            
            st.markdown(f"""
            <div class="agent-card pm-card" style="border: 2px solid {action_color};">
                <div style="display:flex; justify-content:space-between; align-items:center;">
                    <h3 style="margin:0; color:#F59E0B;">🏛️ Portfolio Manager</h3>
                    <span style="font-size:1.4rem; font-weight:800; color:{action_color};">{action_val}</span>
                </div>
                <p style="margin:8px 0; color:#CBD5E1;">
                    <strong>Nivel de Confianza:</strong> {dec.get('confidence', 50)}/100
                </p>
                <div style="background-color:rgba(255,255,255,0.05); padding:6px 10px; border-radius:4px; font-size:0.85rem; margin-bottom:12px;">
                    {guardrail_text}
                </div>
                <h5 style="margin:0 0 8px 0; color:#FDE68A;">Fundamento de la Decisión de Cartera:</h5>
                <ul style="padding-left:18px; margin:0; line-height:1.45; font-size:0.95rem;">
                    {just_list}
                </ul>
                <hr style="border-color:#334155; margin:16px 0 12px 0;">
                <p style="margin:0; font-size:0.85rem; color:#94A3B8;">
                    Fricción SAB considerada: {sab_commission*100:.2f}% | Restricción: Long-Only
                </p>
            </div>
            """, unsafe_allow_html=True)

            if st.button("📤 Exportar Decisión a Linear / CRM", use_container_width=True):
                with st.spinner("Registrando ticket en Linear..."):
                    res_lin = report_decision(dec, active_data.get("raw_debate", []), active_data.get("snapshot", ""), "Dashboard_Streamlit")
                    if res_lin:
                        st.success(f"Ticket creado: {res_lin.get('url')}")
                    else:
                        st.info("Guardado en `decisiones_auditoria.csv` (Linear en modo local).")
    else:
        st.info("Haz clic en **'Ejecutar Debate Ahora'** para que los agentes analicen este activo en vivo.")

with tab2:
    st.subheader(f"Análisis Técnico de Alta Resolución: {selected_ticker}")
    try:
        raw_df, _ = fetch_bvl([selected_ticker], period=period)
        s_series = raw_df[selected_ticker].dropna()
    except Exception:
        raw_df, _ = make_synthetic([selected_ticker], days=500)
        s_series = raw_df[selected_ticker].dropna()

    sma50 = s_series.rolling(50).mean()
    sma200 = s_series.rolling(200).mean()

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.5), sharex=True, gridspec_kw={'height_ratios': [2.8, 1.2]})
    
    ax1.plot(s_series.index, s_series.values, label=f"Precio {selected_ticker} (PEN)", color="#38BDF8", lw=1.8)
    ax1.plot(sma50.index, sma50.values, label="SMA 50 (Medio Plazo)", color="#F59E0B", lw=1.2, ls="--")
    ax1.plot(sma200.index, sma200.values, label="SMA 200 (Tendencia Principal)", color="#EF4444", lw=1.2, ls=":")
    ax1.set_ylabel("Soles (PEN)")
    ax1.legend(loc="upper left", frameon=False)
    ax1.grid(alpha=0.2)

    # RSI
    delta = s_series.diff()
    up = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    dn = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rsi = 100 - 100 / (1 + up / dn)
    
    ax2.plot(rsi.index, rsi.values, color="#A855F7", lw=1.3, label="RSI(14)")
    ax2.axhline(70, color="#EF4444", ls="--", alpha=0.5, label="Sobrecompra (70)")
    ax2.axhline(30, color="#10B981", ls="--", alpha=0.5, label="Sobreventa (30)")
    ax2.set_ylim(0, 100)
    ax2.set_ylabel("RSI")
    ax2.grid(alpha=0.2)
    ax2.legend(loc="upper left", frameon=False)
    
    st.pyplot(fig)

with tab3:
    st.subheader(f"Simulación de Backtest con Fricción Real ({sab_commission*100:.2f}%)")
    
    if st.button("Correr Backtest Histórico del Enjambre", key="btn_bt_run"):
        with st.spinner("Ejecutando backtest secuencial sin look-ahead bias..."):
            clients = make_clients(offline=True)
            s_bt = s_series
            n_samples = 12
            dates_sample = s_bt.index[::max(1, len(s_bt) // n_samples)]
            
            dec_history = {}
            for dt in dates_sample:
                cut_data = s_bt.loc[:dt]
                if len(cut_data) < 210:
                    continue
                snap_slice = cut_data.to_frame(name=selected_ticker)
                ind_slice = indicators(snap_slice)[selected_ticker]
                trend_s = "alcista" if ind_slice["close"] > ind_slice["sma50"] > ind_slice["sma200"] else ("bajista" if ind_slice["close"] < ind_slice["sma50"] < ind_slice["sma200"] else "mixto")
                snap_str = (f"- {selected_ticker}: cierre={ind_slice['close']:.2f} RSI14={ind_slice['rsi14']:.1f} "
                            f"MACD={ind_slice['macd']:.2f} SMA50={ind_slice['sma50']:.2f} "
                            f"SMA200={ind_slice['sma200']:.2f} ret_1m={ind_slice['pct_1m']:+.1f}% "
                            f"ret_3m={ind_slice['pct_3m']:+.1f}% tendencia={trend_s}")
                t_t = roles.technical_analyst(snap_str, clients["analyst"])
                t_n = roles.news_analyst(snap_str, clients["news"])
                cr = roles.adversarial_critic(snap_str, t_t, t_n, clients["critic"])
                pm = roles.portfolio_manager(snap_str, [("Technical", str(t_t)), ("News", str(t_n)), ("Critic", str(cr))], clients["decision"])
                dec_history[str(dt.date())] = pm["action"]
            
            res = run_backtest(s_bt, dec_history, commission=sab_commission, long_only=True)
            
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Retorno Enjambre (Neto)", f"{(res['final_strategy'] - 1)*100:+.2f}%")
            m2.metric("Retorno Buy & Hold", f"{(res['final_buy_hold'] - 1)*100:+.2f}%")
            m3.metric("Sharpe Ratio", f"{res['sharpe']:.2f}")
            m4.metric("Max Drawdown", f"{res['max_dd']*100:.2f}%")
            
            fig_eq, ax_eq = plt.subplots(figsize=(10, 4.2))
            ax_eq.plot(res["strategy"].index, res["strategy"].values, label="Enjambre (Neto de Comisiones)", color="#10B981", lw=2)
            ax_eq.plot(res["buy_hold"].index, res["buy_hold"].values, label="Buy & Hold (BVL)", color="#94A3B8", lw=1.5, ls="--")
            for d, a in dec_history.items():
                x = pd.Timestamp(d)
                if a == "COMPRAR":
                    ax_eq.axvline(x, color="#10B981", alpha=0.35, lw=1.2)
                elif a == "VENDER":
                    ax_eq.axvline(x, color="#EF4444", alpha=0.35, lw=1.2)
            ax_eq.set_title(f"Curva de Crecimiento de Capital (Base 1.0) - {selected_ticker}")
            ax_eq.set_ylabel("Equity")
            ax_eq.legend(loc="upper left", frameon=False)
            ax_eq.grid(alpha=0.25)
            st.pyplot(fig_eq)

with tab4:
    st.subheader("📋 Registro Inmutable de Auditoría & Decisiones")
    if os.path.exists("decisiones_auditoria.csv"):
        df_audit = pd.read_csv("decisiones_auditoria.csv")
        st.dataframe(df_audit.tail(20), width="stretch")
        st.download_button(
            "⬇️ Descargar Archivo CSV Completo",
            df_audit.to_csv(index=False).encode("utf-8"),
            "auditoria_enjambre_bvl.csv",
            "text/csv"
        )
    else:
        st.info("Aún no hay decisiones registradas.")
