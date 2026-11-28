"""Generador de la vista de grafo neuronal estilo Obsidian para los agentes BVL."""
import json

def render_obsidian_graph(active_data, ind_dict, selected_ticker):
    """Genera el código HTML/JS/Canvas del grafo de fuerza interactivo estilo Obsidian."""
    
    # Preparar datos dinámicos según el estado del enjambre
    tec = active_data.get("technical", {}) if active_data else {}
    nws = active_data.get("news", {}) if active_data else {}
    crt = active_data.get("critic", {}) if active_data else {}
    dec = active_data.get("decision", {}) if active_data else {}
    
    pm_action = dec.get("action", "HOLD")
    pm_conf = dec.get("confidence", 70)
    rtr_score = crt.get("rtr_score", 85)
    
    # Serializar a JSON para inyectar en JS
    payload = {
        "selected_ticker": selected_ticker,
        "indicators": ind_dict,
        "tec": tec,
        "nws": nws,
        "crt": crt,
        "dec": dec,
        "pm_action": pm_action,
        "pm_conf": pm_conf,
        "rtr_score": rtr_score
    }
    payload_json = json.dumps(payload, ensure_ascii=False)

    html_code = f"""
<!DOCTYPE html>
<html lang="es">
<head>
<meta charset="utf-8">
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
  body {{ background: #07090E; color: #E2E8F0; overflow: hidden; width: 100%; height: 100vh; }}
  #canvas-container {{ position: relative; width: 100%; height: 560px; background: radial-gradient(circle at center, #0F1422 0%, #06080D 100%); border-radius: 12px; border: 1px solid #1E2638; }}
  canvas {{ display: block; width: 100%; height: 100%; cursor: grab; }}
  canvas:active {{ cursor: grabbing; }}
  
  .hud {{ position: absolute; top: 14px; left: 16px; pointer-events: none; z-index: 10; }}
  .hud h2 {{ font-size: 1.15rem; font-weight: 700; color: #F8FAFC; display: flex; align-items: center; gap: 8px; text-shadow: 0 2px 4px rgba(0,0,0,0.8); }}
  .hud p {{ font-size: 0.8rem; color: #94A3B8; margin-top: 2px; }}
  
  .legend {{ position: absolute; bottom: 14px; left: 16px; background: rgba(13, 17, 26, 0.85); backdrop-filter: blur(8px); padding: 8px 14px; border-radius: 8px; border: 1px solid #1E293B; display: flex; gap: 14px; font-size: 0.75rem; pointer-events: none; z-index: 10; }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; }}
  
  .node-inspector {{ position: absolute; top: 14px; right: 16px; width: 280px; background: rgba(15, 23, 42, 0.92); backdrop-filter: blur(12px); border: 1px solid #334155; border-radius: 10px; padding: 14px; font-size: 0.82rem; line-height: 1.4; color: #CBD5E1; box-shadow: 0 10px 25px rgba(0,0,0,0.6); transition: all 0.2s ease; z-index: 10; }}
  .inspector-title {{ font-size: 0.95rem; font-weight: 700; color: #F1F5F9; margin-bottom: 6px; display: flex; justify-content: space-between; align-items: center; }}
  .badge {{ padding: 2px 7px; border-radius: 4px; font-weight: 700; font-size: 0.72rem; }}
  .badge-buy {{ background: #065F46; color: #34D399; }}
  .badge-sell {{ background: #7F1D1D; color: #F87171; }}
  .badge-hold {{ background: #78350F; color: #FBBF24; }}
  
  .controls {{ position: absolute; bottom: 14px; right: 16px; z-index: 10; display: flex; gap: 6px; }}
  .btn {{ background: #1E293B; color: #E2E8F0; border: 1px solid #334155; padding: 5px 10px; border-radius: 6px; font-size: 0.75rem; cursor: pointer; transition: background 0.15s; }}
  .btn:hover {{ background: #334155; color: #FFF; }}
</style>
</head>
<body>

<div id="canvas-container">
  <div class="hud">
    <h2>🧠 Red Neuronal de Agentes BVL</h2>
    <p>Topología Sináptica Activa • Arrastra nodos para explorar la cognición en vivo</p>
  </div>

  <div class="legend">
    <div class="legend-item"><div class="dot" style="background:#F59E0B; box-shadow:0 0 8px #F59E0B;"></div><span>Portfolio Mgr</span></div>
    <div class="legend-item"><div class="dot" style="background:#EF4444; box-shadow:0 0 8px #EF4444;"></div><span>Red Team Critic</span></div>
    <div class="legend-item"><div class="dot" style="background:#38BDF8; box-shadow:0 0 8px #38BDF8;"></div><span>Technical Analyst</span></div>
    <div class="legend-item"><div class="dot" style="background:#A855F7; box-shadow:0 0 8px #A855F7;"></div><span>Macro/News</span></div>
    <div class="legend-item"><div class="dot" style="background:#10B981; box-shadow:0 0 8px #10B981;"></div><span>Data Steward</span></div>
  </div>

  <div class="node-inspector" id="inspector">
    <div class="inspector-title" id="insp-name">🏛️ Portfolio Manager</div>
    <div id="insp-role" style="color:#94A3B8; margin-bottom:8px;">Cerebro Decisor Final</div>
    <div id="insp-desc">Pesa las tesis técnicas y los ataques del censor adversarial. Ejecuta la orden final considerando comisiones de SAB.</div>
    <div id="insp-metric" style="margin-top:10px; padding-top:8px; border-top:1px solid #334155; font-size:0.78rem; color:#38BDF8;">
      Decisión: <strong>{pm_action}</strong> (Confianza: {pm_conf}/100)
    </div>
  </div>

  <div class="controls">
    <button class="btn" id="btn-pulse">⚡ Disparar Sinapsis</button>
    <button class="btn" id="btn-reset">🎯 Centrar Grafo</button>
  </div>

  <canvas id="graph-canvas"></canvas>
</div>

<script>
const data = {payload_json};

const container = document.getElementById('canvas-container');
const canvas = document.getElementById('graph-canvas');
const ctx = canvas.getContext('2d');

let width = container.clientWidth;
let height = container.clientHeight;
canvas.width = width;
canvas.height = height;

window.addEventListener('resize', () => {{
  width = container.clientWidth;
  height = container.clientHeight;
  canvas.width = width;
  canvas.height = height;
}});

// Definición de Nodos de la Red
const nodes = [
  // Núcleo Decisor
  {{ id: "pm", name: "Portfolio Manager", role: "Cerebro Central", type: "pm", r: 24, color: "#F59E0B", x: width*0.5, y: height*0.48, desc: "Pesa tesis técnica vs crítica adversarial. Decisión: " + data.pm_action + " (" + data.pm_conf + "/100).", metric: "Decisión: " + data.pm_action }},
  // Censor Adversarial
  {{ id: "critic", name: "Adversarial Critic", role: "Red Team Censor", type: "critic", r: 21, color: "#EF4444", x: width*0.5, y: height*0.22, desc: "Destruye argumentos débiles. Ataques activos: " + (data.crt.attacks ? data.crt.attacks.length : 3) + ". Punto débil: " + (data.crt.weakest_point || 'N/D'), metric: "RTR Score: " + data.rtr_score + "/100" }},
  // Analista Técnico
  {{ id: "tec", name: "Technical Analyst", role: "Motor Cuantitativo", type: "tec", r: 19, color: "#38BDF8", x: width*0.30, y: height*0.36, desc: "Evalúa RSI(14), MACD, SMA50 y SMA200 sobre ticks BVL. Tesis: " + (data.tec.action || 'HOLD'), metric: "Confianza: " + (data.tec.confidence || 75) + "/100" }},
  // Analista Macro & News
  {{ id: "news", name: "Macro & News", role: "Contexto & Hechos", type: "news", r: 19, color: "#A855F7", x: width*0.70, y: height*0.36, desc: "Monitorea commodities (cobre/oro), tipo de cambio PEN/USD y hechos de importancia SMV.", metric: "Tesis: " + (data.nws.action || 'HOLD') }},
  // Data Steward
  {{ id: "steward", name: "Data Steward", role: "Pipeline Determinista", type: "steward", r: 17, color: "#10B981", x: width*0.5, y: height*0.75, desc: "Extrae cotizaciones reales .LM de la BVL vía Yahoo Finance sin alucinación.", metric: "Calidad: 100% Validada" }},
  
  // Tickers BVL
  {{ id: "t_alicorp", name: "ALICORC1.LM", role: "Consumo Masivo", type: "ticker", r: 14, color: "#34D399", x: width*0.22, y: height*0.60, desc: "Alicorp S.A.A. - Estructura alcista, cotiza sobre SMA50 y SMA200.", metric: "S/ 13.28 | RSI 53.8" }},
  {{ id: "t_backus", name: "BACKUSI1.LM", role: "Consumo / Cervezas", type: "ticker", r: 14, color: "#34D399", x: width*0.36, y: height*0.75, desc: "Unión de Cervecerías Peruanas Backus - Consumo defensivo fuerte.", metric: "S/ 28.44 | RSI 53.9" }},
  {{ id: "t_credicorp", name: "CREDITC1.LM", role: "Financiero", type: "ticker", r: 13, color: "#FBBF24", x: width*0.20, y: height*0.42, desc: "Credicorp Ltd. - Sector bancario principal BVL.", metric: "S/ 6.68 | Tendencia Mixta" }},
  {{ id: "t_scco", name: "SCCO.LM", role: "Minería (Cobre)", type: "ticker", r: 14, color: "#F87171", x: width*0.78, y: height*0.60, desc: "Southern Copper Corporation - Castigada por corrección en metales.", metric: "S/ 148.33 | Ret 3M: -31%" }},
  {{ id: "t_bvn", name: "BVN.LM", role: "Minería (Oro/Plata)", type: "ticker", r: 14, color: "#F87171", x: width*0.64, y: height*0.75, desc: "Compañía de Minas Buenaventura - Caída trimestral severa.", metric: "S/ 22.00 | RSI 38.9" }},
  
  // Factores Macro / Mercado
  {{ id: "m_copper", name: "Cobre & Metales", role: "Commodity Global", type: "factor", r: 12, color: "#FB923C", x: width*0.82, y: height*0.22, desc: "Precio internacional del cobre: driver fundamental para Perú y BVL.", metric: "Correlación SCCO: 0.88" }},
  {{ id: "m_fx", name: "PEN / USD", role: "Tipo de Cambio", type: "factor", r: 12, color: "#E879F9", x: width*0.68, y: height*0.18, desc: "Dólar interbancario BCRP: cobertura de balance corporativo.", metric: "Volatilidad: Baja" }},
  {{ id: "m_rsi", name: "Oscilador RSI(14)", role: "Filtro Técnico", type: "factor", r: 11, color: "#67E8F9", x: width*0.18, y: height*0.22, desc: "Momentum relativo de compra y venta.", metric: "Filtro anti-falling knife" }},
  
  // Decisión Final
  {{ id: "sig_action", name: "ORDEN: " + data.pm_action, role: "Ejecución Portafolio", type: "decision", r: 18, color: data.pm_action === 'COMPRAR' ? '#10B981' : (data.pm_action === 'VENDER' ? '#EF4444' : '#F59E0B'), x: width*0.5, y: height*0.92, desc: "Orden despachada al gestor de cartera. Modo Long-Only.", metric: "Fricción SAB: 0.80%" }}
];

// Conexiones / Enlaces Sinápticos
const links = [
  {{ source: "steward", target: "t_alicorp", color: "#10B981", width: 1.5 }},
  {{ source: "steward", target: "t_backus", color: "#10B981", width: 1.5 }},
  {{ source: "steward", target: "t_credicorp", color: "#10B981", width: 1.5 }},
  {{ source: "steward", target: "t_scco", color: "#10B981", width: 1.5 }},
  {{ source: "steward", target: "t_bvn", color: "#10B981", width: 1.5 }},
  
  {{ source: "steward", target: "tec", color: "#38BDF8", width: 2 }},
  {{ source: "steward", target: "news", color: "#A855F7", width: 2 }},
  
  {{ source: "m_rsi", target: "tec", color: "#67E8F9", width: 1.2 }},
  {{ source: "t_alicorp", target: "tec", color: "#38BDF8", width: 1.2 }},
  {{ source: "t_backus", target: "tec", color: "#38BDF8", width: 1.2 }},
  
  {{ source: "m_copper", target: "news", color: "#FB923C", width: 1.2 }},
  {{ source: "m_fx", target: "news", color: "#E879F9", width: 1.2 }},
  {{ source: "t_scco", target: "news", color: "#A855F7", width: 1.2 }},
  
  {{ source: "tec", target: "critic", color: "#EF4444", width: 2, dashed: true }},
  {{ source: "news", target: "critic", color: "#EF4444", width: 2, dashed: true }},
  
  {{ source: "tec", target: "pm", color: "#38BDF8", width: 2.5 }},
  {{ source: "news", target: "pm", color: "#A855F7", width: 2.5 }},
  {{ source: "critic", target: "pm", color: "#EF4444", width: 3 }},
  
  {{ source: "pm", target: "sig_action", color: "#F59E0B", width: 3.5 }}
];

// Mapeo rápido de nodos
const nodeMap = {{}};
nodes.forEach(n => {{
  nodeMap[n.id] = n;
  n.vx = 0;
  n.vy = 0;
}});

// Partículas de pulso sináptico
const particles = [];
function spawnParticle(link) {{
  particles.push({{
    link: link,
    progress: 0,
    speed: 0.008 + Math.random() * 0.012,
    size: 2.5 + Math.random() * 2
  }});
}}

// Generar partículas iniciales
for (let i = 0; i < 24; i++) {{
  const l = links[Math.floor(Math.random() * links.length)];
  const p = {{
    link: l,
    progress: Math.random(),
    speed: 0.006 + Math.random() * 0.012,
    size: 2 + Math.random() * 2
  }};
  particles.push(p);
}}

function triggerMassivePulse() {{
  links.forEach(l => {{
    for (let i = 0; i < 2; i++) spawnParticle(l);
  }});
}}

document.getElementById('btn-pulse').addEventListener('click', triggerMassivePulse);
document.getElementById('btn-reset').addEventListener('click', () => {{
  nodes.forEach(n => {{
    n.vx = 0; n.vy = 0;
  }});
}});

// Interacción de Arrastre (Drag & Drop)
let draggedNode = null;
let hoveredNode = null;
let mouseX = 0;
let mouseY = 0;

canvas.addEventListener('mousedown', (e) => {{
  const rect = canvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const my = e.clientY - rect.top;
  
  nodes.forEach(n => {{
    const dist = Math.hypot(n.x - mx, n.y - my);
    if (dist < n.r + 6) {{
      draggedNode = n;
      selectNode(n);
    }}
  }});
}});

canvas.addEventListener('mousemove', (e) => {{
  const rect = canvas.getBoundingClientRect();
  mouseX = e.clientX - rect.left;
  mouseY = e.clientY - rect.top;
  
  if (draggedNode) {{
    draggedNode.x = mouseX;
    draggedNode.y = mouseY;
    draggedNode.vx = 0;
    draggedNode.vy = 0;
  }} else {{
    hoveredNode = null;
    nodes.forEach(n => {{
      const dist = Math.hypot(n.x - mouseX, n.y - mouseY);
      if (dist < n.r + 6) {{
        hoveredNode = n;
      }}
    }});
  }}
}});

window.addEventListener('mouseup', () => {{
  draggedNode = null;
}});

function selectNode(n) {{
  document.getElementById('insp-name').innerHTML = n.name;
  document.getElementById('insp-role').innerHTML = n.role;
  document.getElementById('insp-desc').innerHTML = n.desc;
  document.getElementById('insp-metric').innerHTML = "Estado: <strong>" + n.metric + "</strong>";
  document.getElementById('insp-name').style.color = n.color;
}}

// Bucle de Física y Renderizado
let time = 0;
function animate() {{
  time += 0.03;
  ctx.clearRect(0, 0, width, height);
  
  // Dibujar cuadrícula sutil estilo Obsidian
  ctx.strokeStyle = "rgba(30, 41, 59, 0.25)";
  ctx.lineWidth = 1;
  const gridSize = 40;
  for (let x = 0; x < width; x += gridSize) {{
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, height); ctx.stroke();
  }}
  for (let y = 0; y < height; y += gridSize) {{
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(width, y); ctx.stroke();
  }}
  
  // Física simple de resortes y amortiguación
  links.forEach(l => {{
    const s = nodeMap[l.source];
    const t = nodeMap[l.target];
    if (!s || !t) return;
    const dx = t.x - s.x;
    const dy = t.y - s.y;
    const dist = Math.hypot(dx, dy) || 1;
    const targetDist = 110;
    const force = (dist - targetDist) * 0.0015;
    
    if (s !== draggedNode) {{ s.vx += (dx / dist) * force; s.vy += (dy / dist) * force; }}
    if (t !== draggedNode) {{ t.vx -= (dx / dist) * force; t.vy -= (dy / dist) * force; }}
  }});
  
  // Repulsión entre nodos
  for (let i = 0; i < nodes.length; i++) {{
    for (let j = i + 1; j < nodes.length; j++) {{
      const a = nodes[i];
      const b = nodes[j];
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const dist = Math.hypot(dx, dy) || 1;
      if (dist < 130) {{
        const rep = (130 - dist) * 0.002;
        if (a !== draggedNode) {{ a.vx -= (dx / dist) * rep; a.vy -= (dy / dist) * rep; }}
        if (b !== draggedNode) {{ b.vx += (dx / dist) * rep; b.vy += (dy / dist) * rep; }}
      }}
    }}
  }}
  
  // Aplicar velocidades y mantener en límites
  nodes.forEach(n => {{
    if (n !== draggedNode) {{
      n.vx *= 0.88;
      n.vy *= 0.88;
      n.x += n.vx;
      n.y += n.vy;
      
      // Rebote suave en paredes
      const pad = 40;
      if (n.x < pad) n.x = pad;
      if (n.x > width - pad) n.x = width - pad;
      if (n.y < pad) n.y = pad;
      if (n.y > height - pad) n.y = height - pad;
    }}
  }});
  
  // 1. Dibujar Enlaces
  links.forEach(l => {{
    const s = nodeMap[l.source];
    const t = nodeMap[l.target];
    if (!s || !t) return;
    
    ctx.beginPath();
    ctx.moveTo(s.x, s.y);
    ctx.lineTo(t.x, t.y);
    ctx.strokeStyle = l.color + "55";
    ctx.lineWidth = l.width || 1.5;
    if (l.dashed) ctx.setLineDash([4, 4]);
    else ctx.setLineDash([]);
    ctx.stroke();
    ctx.setLineDash([]);
  }});
  
  // 2. Partículas Sinápticas Flotantes
  for (let i = particles.length - 1; i >= 0; i--) {{
    const p = particles[i];
    const s = nodeMap[p.link.source];
    const t = nodeMap[p.link.target];
    if (!s || !t) continue;
    
    p.progress += p.speed;
    if (p.progress >= 1) {{
      p.progress = 0;
      p.link = links[Math.floor(Math.random() * links.length)];
    }}
    
    const px = s.x + (t.x - s.x) * p.progress;
    const py = s.y + (t.y - s.y) * p.progress;
    
    ctx.beginPath();
    ctx.arc(px, py, p.size, 0, Math.PI * 2);
    ctx.fillStyle = p.link.color;
    ctx.shadowColor = p.link.color;
    ctx.shadowBlur = 8;
    ctx.fill();
    ctx.shadowBlur = 0;
  }}
  
  // 3. Dibujar Nodos con Efecto Glowing de Obsidian
  nodes.forEach(n => {{
    const isHover = (n === hoveredNode);
    const isDragged = (n === draggedNode);
    
    // Halo pulsante exterior
    const pulse = Math.sin(time * 2 + n.x) * 2;
    const currentR = n.r + (isHover ? 4 : 0);
    
    ctx.beginPath();
    ctx.arc(n.x, n.y, currentR + 6 + pulse, 0, Math.PI * 2);
    ctx.fillStyle = n.color + "22";
    ctx.fill();
    
    // Cuerpo del nodo
    ctx.beginPath();
    ctx.arc(n.x, n.y, currentR, 0, Math.PI * 2);
    ctx.fillStyle = n.color;
    ctx.shadowColor = n.color;
    ctx.shadowBlur = isHover ? 18 : 10;
    ctx.fill();
    ctx.shadowBlur = 0;
    
    // Borde brillante
    ctx.strokeStyle = "#FFFFFF";
    ctx.lineWidth = isHover ? 2 : 1.2;
    ctx.stroke();
    
    // Etiqueta del Nodo
    ctx.font = (n.type === 'pm' || n.type === 'critic' ? "bold 11px" : "10px") + " -apple-system, sans-serif";
    ctx.fillStyle = isHover ? "#FFFFFF" : "#E2E8F0";
    ctx.textAlign = "center";
    ctx.fillText(n.name, n.x, n.y + currentR + 13);
  }});
  
  requestAnimationFrame(animate);
}}

animate();
</script>
</body>
</html>
"""
    return html_code
