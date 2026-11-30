"""Dashboard 'Enjambre Sinaptico' v3 - BVL, estilo Obsidian.

12 agentes como nodos de un grafo neuronal; cada mensaje del debate es una
sinapsis que se enciende EN VIVO mientras la cascada avanza. 100% gratuito:
Streamlit + streamlit-agraph + plotly + Gemini Flash (capa gratuita).

Arranque:
  streamlit run app_dashboard.py
Modos:
  - Offline determinista: 0 llamadas API (ideal para grabar la demo).
  - Gemini Flash en vivo: 7 llamadas por cascada, costo S/ 0.00.
"""
import json
import os
import time
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from pyvis.network import Network

# Guardrail: cargar el .env SIEMPRE desde la carpeta del proyecto (bug v2).
BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

import config  # noqa: E402
from agents.gemini_client import LEDGER, GeminiClient  # noqa: E402
from data import steward  # noqa: E402
from main import CSV_PATH, cargar_eventos, run_swarm  # noqa: E402

st.set_page_config(page_title="Enjambre BVL v3", layout="wide")

CSS = """
<style>
.stApp { background: #0d1117; color: #e6edf3; }
section[data-testid="stSidebar"] { background: #161b22; border-right: 1px solid #21262d; }
h1, h2, h3 { color: #e6edf3; }
.banner {
  background: #161b22; border: 1px solid #21262d; border-left: 6px solid #8b949e;
  border-radius: 12px; padding: 16px 20px; margin: 6px 0 14px 0;
}
.banner .big { font-size: 30px; font-weight: 800; letter-spacing: 2px; }
.chipmeta { display: inline-block; margin-right: 10px; color: #8b949e; font-size: 12px; }
.card {
  background: #161b22; border: 1px solid #21262d; border-left: 4px solid #58a6ff;
  border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; min-height: 60px;
}
.card .rol { font-size: 12px; font-weight: 800; letter-spacing: 1px; margin-bottom: 4px; }
.card .rat { color: #b6bdc4; font-size: 12px; margin-top: 6px; line-height: 1.5; }
.pill {
  padding: 2px 10px; border-radius: 999px; font-weight: 700; font-size: 11px;
  letter-spacing: 1px; display: inline-block; margin-right: 8px;
}
.pill.buy { background: #0f2e18; color: #3fb950; border: 1px solid #3fb950; }
.pill.sell { background: #3d1418; color: #f85149; border: 1px solid #f85149; }
.pill.hold { background: #22272e; color: #8b949e; border: 1px solid #8b949e; }
.pill.warn { background: #3b2c0a; color: #d29922; border: 1px solid #d29922; }
.var {
  display: inline-block; background: #0d1117; border: 1px solid #30363d;
  border-radius: 6px; padding: 1px 8px; margin: 2px 4px 2px 0;
  font-family: monospace; font-size: 11px; color: #79c0ff;
}
.small { color: #8b949e; font-size: 12px; }
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] label { color: #c9d1d9; }
section[data-testid="stSidebar"] .small { color: #b6bdc4; }
.stButton > button {
  background: #21262d; color: #e6edf3 !important;
  border: 1px solid #30363d; border-radius: 8px; font-weight: 600;
}
.stButton > button:hover { background: #30363d; border-color: #8957e5; }
.stButton > button[kind="primary"] {
  background: #8957e5; color: #ffffff !important; border: none;
}
.dataframe { color: #e6edf3; }
div[data-testid="stMetric"] {
  background: #161b22; border: 1px solid #21262d; border-radius: 10px;
  padding: 8px 12px;
}
.divider { border-top: 1px solid #21262d; margin: 14px 0; }
.stTabs [data-baseweb="tab"] {
  background: #161b22; color: #b6bdc4 !important;
  border-radius: 10px 10px 0 0; margin-right: 4px; border: 1px solid #21262d;
}
.stTabs [aria-selected="true"] { background: #21262d; color: #e6edf3 !important; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

DESCRIPCIONES = {
    "MERCADO": "Feed yfinance: 5 acciones BVL (.LM) + 10 series macro",
    "DATA_STEWARD": "Motor determinista que calcula las ~250 variables (0 LLM)",
    "TECHNICAL": "40 variables tecnicas: RSI, estocastico, ADX, MACD, Bollinger...",
    "QUANT_RISK": "Volatilidad, VaR/CVaR, beta, Amihud, dias sin volumen",
    "MACRO": "Cobre, plata, oro, S&P500, VIX, EEM, WTI, DXY, 10Y, USD/PEN",
    "NEWS": "Titulares RSS peruanos o sinteticos declarados + polaridad",
    "SECTOR": "Rotacion mineria vs consumo vs financiero (fuerza relativa)",
    "CRITIC": "Red team: ataca la tesis mas debil con los numeros",
    "COMPLIANCE": "Gates de liquidez, spread, concentracion y robustez (veto)",
    "MEMORY": "Historial de decisiones previas del propio enjambre",
    "PM": "Decision final: COMPRAR / VENDER / HOLD con pesos por accion",
    "AUDIT": "CSV + JSONL de sinapsis + Issue opcional en Linear",
}
POSICIONES = {}  # el layout lo resuelve la fisica forceAtlas2 (estilo Obsidian)
TAMANOS = {"MERCADO": 18, "DATA_STEWARD": 26, "TECHNICAL": 20, "QUANT_RISK": 20,
           "MACRO": 20, "NEWS": 20, "SECTOR": 20, "CRITIC": 26,
           "COMPLIANCE": 24, "MEMORY": 16, "PM": 32, "AUDIT": 16}


def pill_html(accion):
    cls = {"COMPRAR": "buy", "VENDER": "sell"}.get(accion, "hold")
    return f'<span class="pill {cls}">{accion}</span>'


FISICA_OBSIDIAN = {
    "autoResize": True,
    "physics": {
        "enabled": True, "solver": "forceAtlas2Based",
        "forceAtlas2Based": {
            "gravitationalConstant": -75, "centralGravity": 0.008,
            "springLength": 150, "springConstant": 0.07, "damping": 0.55},
        "stabilization": {"enabled": True, "iterations": 250, "fit": True},
    },
    "interaction": {"hover": True, "dragNodes": True, "zoomView": True,
                     "tooltipDelay": 120},
    "edges": {"smooth": {"enabled": True, "type": "continuous"}},
}


CUSTOM_GRAPH_CSS_JS = """
<style>
  body { margin: 0 !important; background: #0d1117 !important; overflow: hidden; }
  #mynetwork { border: 1px solid #30363d !important; border-radius: 12px; background: #0d1117 !important; }
  .card { border: none !important; background: transparent !important; }
</style>
<script>
window.addEventListener('load', function() {
    function initSynapseEngine() {
        var net = (typeof network !== 'undefined') ? network : window.network;
        if (!net || !net.body || !net.body.data) {
            setTimeout(initSynapseEngine, 80);
            return;
        }
        
        setTimeout(function() {
            try { net.fit({ animation: { duration: 600, easingFunction: 'easeInOutQuad' } }); } catch(e){}
        }, 200);
        
        var edges = net.body.data.edges.get();
        if (!edges || edges.length === 0) return;
        
        // Crear 45 fotones de sinapsis activos viajando por las aristas
        var particles = [];
        for (var i = 0; i < 45; i++) {
            var e = edges[Math.floor(Math.random() * edges.length)];
            particles.push({
                from: e.from,
                to: e.to,
                progress: Math.random(),
                speed: 0.008 + Math.random() * 0.012,
                color: (typeof e.color === 'object' && e.color) ? (e.color.color || '#38bdf8') : (e.color || '#38bdf8'),
                size: 3.0 + Math.random() * 2.0
            });
        }
        
        net.on('afterDrawing', function(ctx) {
            var pos = net.getPositions();
            if (!pos) return;
            
            for (var i = 0; i < particles.length; i++) {
                var p = particles[i];
                var p1 = pos[p.from];
                var p2 = pos[p.to];
                if (!p1 || !p2) continue;
                
                p.progress += p.speed;
                if (p.progress >= 1.0) {
                    p.progress = 0;
                    var ne = edges[Math.floor(Math.random() * edges.length)];
                    p.from = ne.from;
                    p.to = ne.to;
                    p.color = (typeof ne.color === 'object' && ne.color) ? (ne.color.color || '#38bdf8') : (ne.color || '#38bdf8');
                }
                
                var x = p1.x + (p2.x - p1.x) * p.progress;
                var y = p1.y + (p2.y - p1.y) * p.progress;
                
                ctx.save();
                ctx.beginPath();
                ctx.arc(x, y, p.size, 0, Math.PI * 2);
                ctx.fillStyle = p.color;
                ctx.shadowColor = p.color;
                ctx.shadowBlur = 14;
                ctx.fill();
                ctx.restore();
            }
        });
        
        function pulseLoop() {
            net.redraw();
            requestAnimationFrame(pulseLoop);
        }
        requestAnimationFrame(pulseLoop);
    }
    setTimeout(initSynapseEngine, 150);
});
</script>
"""


def dibujar_grafo(placeholder, eventos, activo=None, height=600):
    """Grafo neuronal estilo Obsidian con sinapsis fotonicas animadas (vis.js)."""
    net = Network(height=f"{height}px", width="100%", bgcolor="#0d1117",
                  font_color="#e6edf3", directed=True, select_menu=False,
                  filter_menu=False, notebook=False, cdn_resources="remote")
    for a in config.AGENTES:
        es_activo = (a == activo)
        net.add_node(
            a, label=config.NODO_LABELS[a], shape="dot",
            color=config.NODE_COLORS[a],
            size=TAMANOS[a] * (1.6 if es_activo else 1.0),
            borderWidth=2.5 if es_activo else 1.2,
            title=f"{a}\n{DESCRIPCIONES[a]}",
            font={"size": 15 if es_activo else 12, "color": "#e6edf3",
                  "face": "Segoe UI, Tahoma, sans-serif"})
    for ev in eventos:
        etiqueta = ev.get("label", "") if ev["kind"] in (
            "tesis", "rtr", "gate", "decision") else ""
        net.add_edge(
            ev["from"], ev["to"], label=etiqueta,
            title=ev.get("label", ""),
            color=color_evento(ev),
            arrows={"to": {"enabled": True, "scaleFactor": 1.2}},
            width=3.2 if ev["kind"] in ("tesis", "decision", "gate") else 2.2,
            font={"size": 11, "color": "#f0f6fc", "strokeWidth": 2, "strokeColor": "#0d1117",
                  "face": "Segoe UI, Tahoma, sans-serif"})
    net.set_options(json.dumps(FISICA_OBSIDIAN))
    html = net.generate_html(notebook=False)
    html = html.replace("</body>", CUSTOM_GRAPH_CSS_JS + "\n</body>")
    with placeholder.container():
        components.html(html, height=height + 10, scrolling=False)


def color_evento(ev):
    if ev["kind"] == "tesis":
        return config.EDGE_COLORS.get(ev.get("decision"), "#e3b341")
    if ev["kind"] == "decision":
        return config.EDGE_COLORS.get(ev.get("decision"), "#e3b341")
    if ev["kind"] == "gate":
        return "#f85149" if ev.get("decision") == "VETO" else "#3fb950"
    if ev["kind"] == "rtr":
        rtr = ev.get("confianza") or 50
        return "#3fb950" if rtr >= 60 else "#d29922" if rtr >= 40 else "#f85149"
    return "#38bdf8"


def animar(placeholder, eventos, pausa=0.35, height=600):
    """Prende las sinapsis una a una: efecto cascada en vivo."""
    visibles = []
    for ev in eventos:
        visibles.append(ev)
        dibujar_grafo(placeholder, visibles, activo=ev["to"], height=height)
        time.sleep(pausa)
    dibujar_grafo(placeholder, visibles, activo=None, height=height)
    return visibles


def resultado_desde_eventos(evs):
    """Reconstruye la cascada desde el log JSONL (modo repeticion)."""
    tesis = {}
    resultado = {"tesis": tesis}
    for ev in evs:
        p, ag = ev.get("payload") or {}, ev.get("agente")
        if ev["kind"] == "tesis" and ag in config.ANALISTAS:
            tesis[ag] = p
        elif ev["kind"] == "rtr":
            resultado["critic"] = p
        elif ev["kind"] == "gate":
            resultado["compliance"] = p
        elif ev["kind"] == "decision":
            resultado["decision"] = p
    return resultado


def tarjetas_agentes(snapshot, resultado):
    """Las tarjetas de los cerebros: decision + variables clave + razon."""
    if not resultado:
        st.info("Sin cascada aun. Pulsa 'Disparar Sinapsis' o 'Reproducir "
                "Ultima Cascada'.")
        return
    tesis = resultado.get("tesis", {})
    decision = resultado.get("decision", {})
    critic_o = resultado.get("critic", {})
    comp = resultado.get("compliance", {})

    m = snapshot["meta"] if snapshot else {}
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(
            f'<div class="card" style="border-left-color:'
            f'{config.NODE_COLORS["DATA_STEWARD"]}">'
            f'<div class="rol" style="color:{config.NODE_COLORS["DATA_STEWARD"]}">'
            f'DATA STEWARD (determinista)</div>'
            f'<b>{m.get("n_variables", 250)} variables activas</b> · '
            f'fuente BVL: {m.get("fuente_bvl")} · macro: '
            f'{m.get("fuente_macro")}<br>'
            f'<span class="small">{m.get("n_acciones", 5)} acciones x 44 '
            f'variables + macro/sentimiento/riesgo/memoria. Ningun agente '
            f'inventa datos: todos leen este snapshot.</span></div>',
            unsafe_allow_html=True)
        for rol in config.ANALISTAS:
            t = tesis.get(rol, {})
            if not t:
                continue
            color = config.NODE_COLORS[rol]
            vc = "".join(
                f'<span class="var">{v.get("variable")} = '
                f'{v.get("valor")}</span>'
                for v in (t.get("variables_clave") or [])[:4])
            st.markdown(
                f'<div class="card" style="border-left-color:{color}">'
                f'<div class="rol" style="color:{color}">{rol} · '
                f'{"Gemini Flash" if not t.get("_fallback") else "fallback determinista"}'
                f'</div>{pill_html(t.get("action", "HOLD"))}'
                f'<span class="small">confianza {t.get("confidence", 0)}/100'
                f'</span><br>{vc}'
                f'<div class="rat">{(t.get("rationale") or "")[:260]}</div>'
                f'</div>', unsafe_allow_html=True)
    with col2:
        color = config.NODE_COLORS["CRITIC"]
        ataques = "".join(
            f'<div class="rat">- {a.get("ataque", "")[:170]} '
            f'<span class="var">sev {a.get("severidad")}/10</span></div>'
            for a in (critic_o.get("ataques") or [])[:3])
        st.markdown(
            f'<div class="card" style="border-left-color:{color}">'
            f'<div class="rol" style="color:{color}">ADVERSARIAL CRITIC '
            f'(red team)</div>'
            f'<span class="pill warn">RTR {critic_o.get("rtr_score", 0)}/100'
            f'</span><span class="small">'
            f'recomienda: {critic_o.get("recommended_action", "HOLD")}</span>'
            f'<div class="rat">Punto mas debil: '
            f'{critic_o.get("weakest_point", "-")}</div>{ataques}</div>',
            unsafe_allow_html=True)
        color = config.NODE_COLORS["COMPLIANCE"]
        gates_html = "".join(
            f'<span class="var" style="color:{"#3fb950" if g["ok"] else "#f85149"}">'
            f'{"PASS" if g["ok"] else "FAIL"} {g["gate"]}</span>'
            for g in (comp.get("gates") or [])[:7])
        st.markdown(
            f'<div class="card" style="border-left-color:{color}">'
            f'<div class="rol" style="color:{color}">COMPLIANCE OFFICER '
            f'(reglas, no LLM)</div>'
            f'{pill_html("VETO" if not comp.get("aprobado", True) else "HOLD")}'
            f'<span class="small">{comp.get("resumen", "")}</span><br>'
            f'{gates_html}</div>', unsafe_allow_html=True)
        color = config.NODE_COLORS["MEMORY"]
        mem = (snapshot or {}).get("memoria", {})
        st.markdown(
            f'<div class="card" style="border-left-color:{color}">'
            f'<div class="rol" style="color:{color}">MEMORY BANK</div>'
            f'<span class="small">{mem.get("n_decisiones_previas", 0)} '
            f'decisiones previas · ultima: '
            f'{mem.get("ultima_decision") or "ninguna"} '
            f'({mem.get("ultima_confianza") or "-"}/100)</span></div>',
            unsafe_allow_html=True)
        if decision:
            color = config.NODE_COLORS["PM"]
            just = "".join(f'<div class="rat">- {j[:200]}</div>'
                           for j in (decision.get("justificacion") or [])[:3])
            st.markdown(
                f'<div class="card" style="border-left-color:{color}">'
                f'<div class="rol" style="color:{color}">PORTFOLIO MANAGER '
                f'· decision final</div>'
                f'{pill_html(decision.get("decision_global", "HOLD"))}'
                f'<span class="small">confianza '
                f'{decision.get("confianza", 0)}/100 · '
                f'{"guardrail HOLD" if decision.get("_fallback") else "ok"}'
                f'</span>{just}</div>', unsafe_allow_html=True)


def banner_decision(snapshot, resultado):
    decision = (resultado or {}).get("decision") or {}
    dg = decision.get("decision_global", "HOLD")
    color = config.EDGE_COLORS.get(dg, "#8b949e")
    nvars = (snapshot or {}).get("meta", {}).get("n_variables", 71)
    st.markdown(
        f'<div class="banner" style="border-left-color:{color}">'
        f'<span class="big" style="color:{color}">{dg}</span> '
        f'<span class="chipmeta">confianza {decision.get("confianza", 0)}/100</span>'
        f'<span class="chipmeta">12 agentes</span>'
        f'<span class="chipmeta">{nvars} variables</span>'
        f'<span class="chipmeta">GEMINI FLASH · costo S/ 0.00</span></div>',
        unsafe_allow_html=True)
    por_ticker = decision.get("por_ticker") or {}
    if por_ticker:
        df = pd.DataFrame([
            {"accion": t, "decision": d.get("action"),
             "peso_%": d.get("peso_pct"), "confianza": d.get("confianza"),
             "score_neto": d.get("score_neto")}
            for t, d in por_ticker.items()])
        st.dataframe(df.set_index("accion"), use_container_width=True,
                     height=200)


# ================================ SIDEBAR =====================================
st.sidebar.markdown("## Enjambre BVL v3")
st.sidebar.caption("12 agentes · ~250 variables · Gemini Flash (gratuito) · "
                   "implementable en Antigravity")

modo = st.sidebar.radio(
    "Modo de ejecución",
    ["Offline determinista (0 llamadas)", "Gemini Flash (en vivo)"],
    help="Offline: cerebros deterministas, ideal para grabar la demo sin "
         "gastar cuota. En vivo: 7 llamadas a la capa gratuita de Gemini.")

clave_ok = bool(config.GEMINI_API_KEY and
                config.GEMINI_API_KEY != "TU_CLAVE_GRATIS")
st.sidebar.markdown(
    f'<div class="card" style="border-left-color:'
    f'{"#3fb950" if clave_ok else "#d29922"}">'
    f'<div class="rol" style="color:{"#3fb950" if clave_ok else "#d29922"}">'
    f'GEMINI API KEY</div>'
    f'<span class="small">{"configurada (capa gratuita activa)" if clave_ok else "no configurada: solo modo Offline"}</span>'
    f'<br><span class="var">{config.GEMINI_MODEL}</span></div>',
    unsafe_allow_html=True)

tickers_sel = st.sidebar.multiselect(
    "Acciones BVL", list(config.BVL_TICKERS),
    default=list(config.BVL_TICKERS))
umbral = st.sidebar.slider(
    "Umbral de convicción (HOLD por debajo)", 10, 40,
    int(config.UMBRAL_CONVICCION))
config.UMBRAL_CONVICCION = float(umbral)

st.sidebar.markdown('<div class="divider"></div>', unsafe_allow_html=True)
st.sidebar.markdown("**Stack 100% gratuito**")
st.sidebar.caption("yfinance · Gemini Flash API (free tier) · Streamlit · "
                   "plotly · RSS (feedparser) · Linear free tier (opcional). "
                   "Antigravity como IDE agéntico.")

# ================================ HEADER ======================================
st.markdown(
    "<h1 style='margin-bottom:2px'>Enjambre Sináptico BVL</h1>"
    "<span class='small'>Cerebros autónomos en cascada · cada mensaje del "
    "debate es una sinapsis visible en el grafo · COMPRAR / VENDER / HOLD "
    "explicado variable por variable</span>", unsafe_allow_html=True)

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    ["Cerebro Sináptico (grafo en vivo)",
     "Matriz de Variables (~367)",
     "Backtest 3 años",
     "Auditoría y Cuota Gratuita",
     "Trading Autónomo & Portafolio",
     "Frontera de Pareto & MOEA (SPEA2)"])

# ====================== TAB 1: GRAFO SINAPTICO =================================
with tab1:
    c1, c2, c3 = st.columns([1, 1, 1])
    disparar = c1.button("Disparar Sinapsis", type="primary",
                         use_container_width=True)
    reproducir = c2.button("Reproducir Última Cascada",
                           use_container_width=True)
    centrar = c3.button("Centrar Grafo", use_container_width=True)

    placeholder_grafo = st.empty()

    # Estado inicial: cargar la ultima cascada grabada (interfaz nunca vacia)
    if "eventos" not in st.session_state:
        st.session_state["eventos"] = cargar_eventos()
    if "resultado" not in st.session_state:
        st.session_state["resultado"] = (
            resultado_desde_eventos(st.session_state["eventos"])
            if st.session_state["eventos"] else None)
    if "snapshot" not in st.session_state:
        st.session_state["snapshot"] = steward.cargar_snapshot()

    snapshot = st.session_state["snapshot"]
    resultado = st.session_state["resultado"]

    if disparar:
        if modo.startswith("Gemini") and not clave_ok:
            st.error("Configura GEMINI_API_KEY en .env para el modo en vivo "
                     "(gratuita en aistudio.google.com/apikey).")
            st.stop()
        client = GeminiClient() if modo.startswith("Gemini") else None
        eventos_vivos = []

        def on_event(ev):
            eventos_vivos.append(ev)
            dibujar_grafo(placeholder_grafo, eventos_vivos, activo=ev["to"])

        with st.status("Cascada en ejecución: Data Steward preparando "
                       "el snapshot de ~250 variables...", expanded=True) as stt:
            snapshot = steward.build_snapshot(
                tickers_sel or list(config.BVL_TICKERS))
            st.session_state["snapshot"] = snapshot
            resultado = run_swarm(snapshot, client, on_event=on_event,
                                  verbose=False)
            dg = resultado["decision"].get("decision_global", "HOLD")
            stt.update(label=f"Cascada completada: {dg} "
                             f"({resultado['decision'].get('confianza')}/100)",
                       state="complete")
        st.session_state["eventos"] = resultado["eventos"]
        st.session_state["resultado"] = {
            "tesis": resultado["tesis"], "critic": resultado["critic"],
            "compliance": resultado["compliance"],
            "decision": resultado["decision"]}
        resultado = st.session_state["resultado"]
        dibujar_grafo(placeholder_grafo, st.session_state["eventos"])
    elif reproducir:
        evs = cargar_eventos()
        if not evs:
            st.warning("Aún no hay cascadas grabadas: pulsa 'Disparar "
                       "Sinapsis' primero.")
        else:
            animar(placeholder_grafo, evs, pausa=0.25)
            st.session_state["eventos"] = evs
            st.session_state["resultado"] = resultado_desde_eventos(evs)
            resultado = st.session_state["resultado"]
    elif centrar:
        evs = st.session_state.get("eventos", [])
        dibujar_grafo(placeholder_grafo, evs)
        st.toast("Grafo re-centrado.")
    else:
        evs = st.session_state["eventos"]
        if evs:
            dibujar_grafo(placeholder_grafo, evs)
        else:
            dibujar_grafo(placeholder_grafo, [])
            st.caption("Grafo en reposo. 'Disparar Sinapsis' enciende la "
                       "cascada completa; cada flecha lleva la decisión y su "
                       "confianza.")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("**Cerebros del enjambre** (clic en un nodo para ver su rol)")
    banner_decision(snapshot, resultado)
    tarjetas_agentes(snapshot, resultado)

# ====================== TAB 2: MATRIZ DE VARIABLES ============================
with tab2:
    if not snapshot:
        snapshot = steward.build_snapshot(
            tickers_sel or list(config.BVL_TICKERS))
        st.session_state["snapshot"] = snapshot
    m = snapshot["meta"]
    st.markdown(
        f"**{m['n_variables']} variables activas** · {m['n_acciones']} "
        f"acciones x 44 variables (40 tecnicas + 4 microestructura) + "
        f"22 macro + sentimiento + riesgo portafolio + memoria · "
        f"fuente: {m['fuente_bvl']}")
    categoria = st.radio(
        "Categoría", ["Técnicas (40 por acción)",
                      "Fibonacci & Pareto (Áurea / 80-20)",
                      "Riesgo y microestructura (16 por acción)",
                      "Macro (22)", "Sentimiento", "Impacto en la decisión"],
        horizontal=True)

    tv = snapshot["tickers"]
    if categoria.startswith("Técnicas"):
        df = pd.DataFrame(tv).T[[c for c in steward.COLS_TECNICOS
                                 if c in next(iter(tv.values()))]]
        st.dataframe(df, use_container_width=True, height=320)
        st.caption("Verde no aplica: revisa cada columna contra su rango. "
                   "RSI>70 sobrecompra, <30 sobreventa · %B>80 banda superior.")
    elif categoria.startswith("Fibonacci"):
        cols_fp = getattr(steward, "COLS_FIBO_PARETO", [])
        df_fp = pd.DataFrame(tv).T[[c for c in cols_fp if c in next(iter(tv.values()))]]
        st.dataframe(df_fp, use_container_width=True, height=320)
        st.caption("Armónicos de Fibonacci: Proporción Áurea (61.8%), Golden Pocket (61.8%-65%), "
                   "Soportes/Resistencias armónicos y Principio de Pareto (80/20 POC y volumen).")
    elif categoria.startswith("Riesgo"):
        df = pd.DataFrame(tv).T[[c for c in steward.COLS_RIESGO
                                 if c in next(iter(tv.values()))]]
        st.dataframe(df, use_container_width=True, height=320)
        st.caption("Microestructura BVL real: días sin volumen, Amihud y "
                   "spread proxy Parkinson. Estas variables vetan señales.")
    elif categoria.startswith("Macro"):
        dfm = pd.DataFrame([{"variable": k, "valor": v}
                            for k, v in snapshot["macro"].items()])
        st.dataframe(dfm.set_index("variable"), use_container_width=True,
                     height=420)
    elif categoria.startswith("Sentimiento"):
        s = snapshot["sentimiento"]
        c1, c2 = st.columns([1, 2])
        c1.metric("Polaridad", f"{s['polaridad_lexicon']:+.0f}/100")
        c1.metric("Titulares", s["n_titulares"])
        c1.caption(f"fuente: {s['fuente']} · sintético={s['es_sintetico']}")
        c2.dataframe(pd.DataFrame(s["titulares"]), use_container_width=True,
                     height=280)
    else:
        from agents import offline_brain
        filas = []
        for t, v in tv.items():
            v2 = dict(v, _ticker=t)
            filas.append({
                "acción": t,
                "score técnico": offline_brain.score_tecnico(v2),
                "penalización riesgo": offline_brain.score_riesgo(v2),
                "score macro": offline_brain.score_macro(v2, snapshot["macro"]),
                "score sector": offline_brain.score_sector(v2, snapshot),
                "score noticias": offline_brain.score_noticias(
                    v2, snapshot["sentimiento"]),
            })
        dfs = pd.DataFrame(filas).set_index("acción")
        st.dataframe(dfs, use_container_width=True, height=240)
        st.caption("Descomposición del voto: el Portfolio Manager pesa "
                   "técnico 34% · riesgo 22% · macro 16% · sector 10% · "
                   "noticias 8%, ajusta por RTR del crítico y bloquea por "
                   "umbral de fricción 3x.")
        fig = go.Figure()
        for col in dfs.columns:
            fig.add_trace(go.Bar(name=col, y=dfs.index, x=dfs[col],
                                 orientation="h"))
        fig.update_layout(barmode="relative", template="plotly_dark",
                           paper_bgcolor="#0d1117", plot_bgcolor="#0d1117",
                           height=360, title="Voto neto por acción "
                                             "(riesgo resta, sector/macro suman)")
        st.plotly_chart(fig, use_container_width=True)

# ====================== TAB 3: BACKTEST ========================================
with tab3:
    st.markdown("**Walk-forward mensual 3 años** con el motor determinista "
                "del enjambre. Costo de fricción 1.6% round-trip incluido "
                "(SAB + CAVALI + IGV + spread). Benchmark: buy & hold "
                "igual-ponderado.")
    if st.button("Ejecutar Backtest 3y", type="primary"):
        with st.spinner("Simulando 27 rebalanceos mensuales..."):
            from backtest.engine import run_backtest
            bt = run_backtest(tickers=tickers_sel or None)
            st.session_state["bt"] = {
                "metricas": bt["metricas"],
                "equity": bt["equity"].tolist(),
                "bench": bt["benchmark"].tolist(),
                "fechas": [str(x.date()) for x in bt["equity"].index],
                "decisiones": bt["decisiones"]}
    bt = st.session_state.get("bt")
    if bt:
        mets = bt["metricas"]
        k1, k2, k3, k4, k5 = st.columns(5)
        k1.metric("Retorno total", f"{mets['retorno_total_pct']}%")
        k2.metric("CAGR", f"{mets['cagr_pct']}%")
        k3.metric("Sharpe (mensual)", f"{mets['sharpe']}")
        k4.metric("Máx. drawdown", f"{mets['max_drawdown_pct']}%")
        k5.metric("vs Benchmark", f"{mets['exceso_vs_benchmark_pp']} pp",
                  delta=f"{mets['exceso_vs_benchmark_pp']} pp")
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=bt["fechas"], y=bt["equity"],
                                 name="Enjambre", line=dict(color="#d2a8ff",
                                                            width=2.5)))
        fig.add_trace(go.Scatter(x=bt["fechas"], y=bt["bench"],
                                 name="Benchmark equal-weight",
                                 line=dict(color="#8b949e", dash="dash")))
        fig.update_layout(template="plotly_dark", paper_bgcolor="#0d1117",
                           plot_bgcolor="#0d1117", height=420,
                           title="Curva de capital (base 1.0) vs benchmark")
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Motor: {mets['motor']} · datos: {mets['fuente_datos']} · "
                   f"costo de fricción acumulado: {mets['costo_total_pct']}%")
        with st.expander(f"Decisiones mensuales ({len(bt['decisiones'])})"):
            st.dataframe(pd.DataFrame(bt["decisiones"]),
                         use_container_width=True, height=320)
    elif centrar:
        evs = st.session_state.get("eventos", [])
        dibujar_grafo(placeholder_grafo, evs)
        st.toast("Grafo centrado.")
    else:
        st.info("Pulsa 'Ejecutar Backtest 3y' para simular la historia "
                "completa con comisiones reales.")

# ====================== TAB 4: AUDITORIA Y CUOTA ==============================
with tab4:
    c1, c2, c3 = st.columns(3)
    n_ev = len(st.session_state.get("eventos") or [])
    c1.metric("Sinapsis registradas", n_ev)
    c2.metric("Llamadas Gemini (sesión)",
              sum(l.get("llamadas", 0) for l in LEDGER))
    c3.metric("Costo en soles", "S/ 0.00",
              "capa gratuita Gemini Flash")
    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown("**Últimas decisiones auditadas** "
                "(`auditoria/decisiones_auditoria.csv`)")
    if os.path.exists(CSV_PATH):
        df = pd.read_csv(CSV_PATH)
        st.dataframe(df.tail(10), use_container_width=True, height=300)
    elif centrar:
        evs = st.session_state.get("eventos", [])
        dibujar_grafo(placeholder_grafo, evs)
        st.toast("Grafo centrado.")
    else:
        st.info("Sin decisiones auditadas aún.")
    if LEDGER:
        st.markdown("**Consumo de cuota gratuita por agente**")
        st.dataframe(pd.DataFrame(LEDGER), use_container_width=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
    st.markdown("**Trazabilidad completa**")
    st.caption("Cada cascada escribe: (1) una fila en decisiones_auditoria."
               "csv con la decisión por acción y su justificación; "
               "(2) una sinapsis por mensaje en auditoria/eventos.jsonl "
               "(esto alimenta el grafo); (3) opcionalmente un Issue en "
               "Linear con el debate completo (free tier: 250 issues). "
               "El modo offline graba la misma traza sin gastar cuota.")

# ====================== TAB 5: TRADING AUTONOMO & PORTAFOLIO ==================
with tab5:
    st.subheader("Motor de Ejecución Autónoma y Paper Portfolio BVL")
    st.caption("Agentes operando de forma 100% desatendida. Cada ciclo genera deliberación sináptica, "
               "evaluación de VETO de Compliance y rebalanceo de capital con comisiones reales de SAB (0.5%).")

    from autonomous_trader import PaperBroker, AutonomousEngine, PORTFOLIO_PATH, TRADES_PATH

    broker = PaperBroker()
    snap = st.session_state.get("snapshot") or steward.cargar_snapshot()
    precios = {t: float(snap.get("tickers", {}).get(t, {}).get("precio") or 0.0)
               for t in (snap.get("tickers", {}) if snap else {})}
    total_val = broker.get_portfolio_value(precios)
    ret_pct = ((total_val - broker.initial_cash) / broker.initial_cash) * 100

    col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
    col_m1.metric("Valor Portafolio", f"S/ {total_val:,.2f}", f"{ret_pct:+.2f}%")
    col_m2.metric("Efectivo Líquido", f"S/ {broker.state.get('cash', 0):,.2f}")
    col_m3.metric("Posiciones Activas", len(broker.state.get("positions", {})))
    col_m4.metric("Trades Totales", broker.state.get("total_trades", 0))
    col_m5.metric("Comisiones Pagadas", f"S/ {broker.state.get('total_commissions', 0):,.2f}")

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    c_b1, c_b2 = st.columns([1, 2])
    with c_b1:
        ejecutar_autonomo = st.button("Ejecutar 1 Ciclo Autónomo Ahora", type="primary", use_container_width=True)
    with c_b2:
        st.caption("Comando para correr en bucle desatendido continuo (24/7): `.\\.venv\\Scripts\\python autonomous_trader.py --interval 120`")

    if ejecutar_autonomo:
        with st.spinner("Enjambre deliberando y rebalanceando de forma autónoma..."):
            engine = AutonomousEngine(offline_mode=(client is None), interval_seconds=60, ignore_market_hours=True)
            res = engine.step()
            st.session_state["eventos"] = cargar_eventos()
            st.toast("Ciclo autónomo completado con éxito.")
            st.rerun()

    c_p1, c_p2 = st.columns([1, 1])
    with c_p1:
        st.markdown("**Posiciones en Cartera (BVL)**")
        pos = broker.state.get("positions", {})
        if pos:
            pos_rows = []
            for t, p in pos.items():
                cur_p = precios.get(t, p.get("avg_cost", 0))
                val = p.get("shares", 0) * cur_p
                pnl = ((cur_p - p.get("avg_cost", cur_p)) / p.get("avg_cost", 1)) * 100 if p.get("avg_cost") else 0
                pos_rows.append({
                    "Ticker": t, "Acciones": p.get("shares", 0),
                    "Costo Promedio (S/)": round(p.get("avg_cost", 0), 2),
                    "Precio Mercado (S/)": round(cur_p, 2),
                    "Valor Total (S/)": round(val, 2),
                    "PnL (%)": f"{pnl:+.2f}%"
                })
            st.dataframe(pd.DataFrame(pos_rows), use_container_width=True)
        else:
            st.info("Sin posiciones activas en este momento (100% liquidez en soles).")

    with c_p2:
        st.markdown("**Registro Inmutable de Órdenes Ejecutadas (`trades.jsonl`)**")
        if os.path.exists(TRADES_PATH):
            with open(TRADES_PATH, "r", encoding="utf-8") as f:
                lines = [json.loads(x) for x in f if x.strip()]
            if lines:
                st.dataframe(pd.DataFrame(lines).tail(10), use_container_width=True)
            else:
                st.caption("Sin órdenes ejecutadas aún.")
        else:
            st.caption("Esperando primera orden ejecutada.")

# ====================== TAB 6: FRONTERA DE PARETO & MOEA (SPEA2) ==============
with tab6:
    st.subheader("Optimización Multiobjetivo Evolutiva de 2.ª Generación (SPEA2)")
    st.caption("Superación de la agregación lineal simple (1.ª Gen): Búsqueda simultánea en la Frontera de Pareto "
               "equilibrando (1) Retorno Esperado E[R], (2) CVaR95 de cola y (3) Fricción de Iliquidez Amihud + SAB.")

    import plotly.graph_objects as go
    from analytics.moea_spea2 import run_spea2_optimizer, build_factor_covariance
    from agents import offline_brain

    snap_moea = st.session_state.get("snapshot") or steward.cargar_snapshot()
    tickers_moea = list(snap_moea.get("tickers", {}).keys())

    if tickers_moea:
        c_opt1, c_opt2, c_opt3 = st.columns([1, 1, 1])
        n_gens = c_opt1.slider("Generaciones Evolutivas", min_value=10, max_value=50, value=25, step=5)
        n_pop = c_opt2.slider("Tamaño de Población (N)", min_value=20, max_value=80, value=40, step=10)
        re_run = c_opt3.button("Re-optimizar Frontera SPEA2", type="primary", use_container_width=True)

        # Construir retorno esperado compuesto (Técnico + Riesgo + Momentum 3m) y covarianza factorial
        exp_list = []
        for t in tickers_moea:
            v_tk = dict(snap_moea["tickers"][t], _ticker=t)
            s_comp = 0.55 * offline_brain.score_tecnico(v_tk) + 0.30 * offline_brain.score_riesgo(v_tk)
            roc3 = float(v_tk.get("roc_3m") or 0.0)
            # Retorno proyectado trimestral acotado por calidad fundamental/técnica
            ret_est = max(0.012, (0.6 * (s_comp / 100.0) + 0.4 * (roc3 / 100.0)) + 0.04)
            exp_list.append(ret_est)

        rets_arr = np.array(exp_list)
        cov_arr = build_factor_covariance(tickers_moea, snap_moea["tickers"])
        cvars_arr = np.array([abs(snap_moea["tickers"][t].get("cvar95_1d_pct") or 3.5) / 100.0 for t in tickers_moea])
        amihuds_arr = np.array([max(0.0001, (snap_moea["tickers"][t].get("amihud_60d") or 0.05) / 10.0) for t in tickers_moea])

        spea2_out = run_spea2_optimizer(
            tickers=tickers_moea,
            expected_returns=rets_arr,
            cov_matrix=cov_arr,
            cvar_per_asset=cvars_arr,
            amihud_penalties=amihuds_arr,
            pop_size=n_pop,
            archive_size=n_pop // 2,
            generations=n_gens,
            max_weight_per_asset=config.MAX_POS_PCT / 100.0,
            seed=42
        )

        p_front = spea2_out["pareto_front"]
        m_spea2 = spea2_out["spea2_metrics"]
        b_mets = spea2_out["best_metrics"]

        # Métricas Cuantitativas de Desempeño Evolutivo
        m_col1, m_col2, m_col3, m_col4 = st.columns(4)
        m_col1.metric("Espaciamiento (S)", f"{m_spea2.get('spacing', 0):.4f}", "0 = Uniforme (Zitzler)")
        m_col2.metric("Generational Distance (GD)", f"{m_spea2.get('gd', 0):.4f}", "Convergencia a PF_true")
        m_col3.metric("Soluciones No Dominadas", len(p_front), "Archivo Elitista")
        m_col4.metric("Mejor LASR", f"{b_mets.get('lasr', 0):.3f}", "Sharpe Ajustado por Iliquidez")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

        # Gráfico Interactivo de la Frontera de Pareto
        col_g1, col_g2 = st.columns([3, 2])
        with col_g1:
            st.markdown("**Espacio de Objetivos: Retorno Esperado vs CVaR95 vs Fricción**")
            if p_front:
                df_pareto = pd.DataFrame(p_front)
                fig_pareto = go.Figure()

                # Puntos de la frontera no dominada
                fig_pareto.add_trace(go.Scatter(
                    x=df_pareto["cvar95_pct"],
                    y=df_pareto["retorno_pct"],
                    mode="markers+lines",
                    marker=dict(
                        size=10,
                        color=df_pareto["friccion_pct"],
                        colorscale="Viridis",
                        showscale=True,
                        colorbar=dict(title="Fricción (%)")
                    ),
                    line=dict(color="#38bdf8", width=1.5, dash="dot"),
                    name="Frente de Pareto (SPEA2)",
                    text=[f"LASR: {r['lasr']}<br>Pesos: {r['pesos']}" for r in p_front],
                    hoverinfo="text+x+y"
                ))

                # Solución Óptima Elegida por el Decisor (Máximo LASR)
                best_idx = df_pareto["lasr"].idxmax()
                best_row = df_pareto.loc[best_idx]
                fig_pareto.add_trace(go.Scatter(
                    x=[best_row["cvar95_pct"]],
                    y=[best_row["retorno_pct"]],
                    mode="markers",
                    marker=dict(size=18, color="#f59e0b", symbol="star", line=dict(color="#ffffff", width=2)),
                    name="Portafolio Óptimo (PM)"
                ))

                fig_pareto.update_layout(
                    paper_bgcolor="#0d1117",
                    plot_bgcolor="#0d1117",
                    font=dict(color="#e6edf3"),
                    xaxis=dict(title="Riesgo de Cola CVaR95 (%) [Minimizar]", gridcolor="#21262d"),
                    yaxis=dict(title="Retorno Proyectado 3m (%) [Maximizar]", gridcolor="#21262d"),
                    margin=dict(l=40, r=40, t=30, b=40),
                    height=420
                )
                st.plotly_chart(fig_pareto, use_container_width=True)

        with col_g2:
            st.markdown("**Asignación de Pesos en el Portafolio Óptimo (SPEA2)**")
            best_weights = spea2_out["best_weights"]
            if best_weights:
                df_w = pd.DataFrame([{"Ticker": t, "Peso (%)": f"{w}%"} for t, w in best_weights.items()])
                st.dataframe(df_w, use_container_width=True)
                st.info(f"**Veredicto Multiobjetivo:**\n"
                        f"- Retorno Proyectado: **+{b_mets.get('retorno_proyectado_pct')}%**\n"
                        f"- Riesgo CVaR95: **{b_mets.get('cvar95_pct')}%**\n"
                        f"- Fricción Estimada (SAB+Amihud): **{b_mets.get('friccion_pct')}%**\n"
                        f"- Liquidity-Adjusted Sharpe Ratio: **{b_mets.get('lasr')}**")

        st.markdown('<div class="divider"></div>', unsafe_allow_html=True)
        st.markdown("**Fundamento Teórico: Por qué 2.ª Generación (SPEA2) vs 1.ª Generación (Agregación Lineal)**")
        st.markdown("""
        1. **Incapacidad de la Agregación Lineal ($w_1 f_1 + w_2 f_2$):** La BVL presenta escalones discretos de liquidez y comisiones no lineales. La suma ponderada proyecta líneas rectas de iso-costo que **nunca pueden descubrir soluciones en zonas cóncavas o discontinuas** de la frontera.
        2. **Preservación Elitista de Archivo ($\bar{N}$):** SPEA2 garantiza que las mejores combinaciones históricas de riesgo/retorno no se pierdan por mutación aleatoria.
        3. **Estimación de Densidad $k$-NN y Truncado Iterativo:** Evita el apiñamiento de portafolios similares y garantiza una cobertura homogénea del espacio de decisión mediante la métrica de **Espaciamiento ($S$)**.
        """)
    else:
        st.info("Cargue datos de la BVL para visualizar la optimización multiobjetivo.")
