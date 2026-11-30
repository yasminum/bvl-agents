"""Cerebro determinista (offline): 0 llamadas LLM, decisiones 100% reglas.

Cada agente tiene su propio cerebro offline que REACCIONA A LAS VARIABLES del
snapshot y cita los valores que usó. Se usa en tres casos:
1. main.py --offline  -> demo sin gastar cuota de Gemini Flash.
2. Dashboard modo "Offline determinista" (ideal para grabar la demo).
3. Guardrail: si Gemini Flash falla en un rol, ese rol cae a su cerebro
   determinista y la marca _fallback=True queda en la auditoria.
El Portfolio Manager NUNCA cae a offline: su guardrail es HOLD por defecto.
"""
import numpy as np

import config

SECTOR_MAP = {"SCCO.LM": "mineria", "BVN.LM": "mineria",
              "CREDITC1.LM": "financiero", "ALICORC1.LM": "consumo",
              "BACKUSI1.LM": "consumo"}


def _vc(nombre, valor, impacto):
    return {"variable": nombre, "valor": valor, "impacto": impacto}


def _limpiar_vc(vc, snapshot):
    """Solo variables con valor observado; si quedan <3, completa con
    respaldo del bloque de riesgo (nunca cita datos vacios)."""
    vc = [x for x in vc if x.get("valor") is not None]
    r = snapshot.get("riesgo", {})
    respaldo = [
        _vc("costo_friccion_rt_pct", r.get("costo_friccion_rt_pct"),
            "friccion round-trip de la BVL"),
        _vc("umbral_3x_costo_pct", r.get("umbral_3x_costo_pct"),
            "recorrido minimo para justificar comprar"),
        _vc("var95_1d_pct", r.get("var95_1d_pct"),
            "VaR 95% diario del portafolio"),
    ]
    for rb in respaldo:
        if len(vc) >= 3:
            break
        if rb["valor"] is not None and all(x["variable"] != rb["variable"]
                                           for x in vc):
            vc.append(rb)
    return vc


def _accion(score):
    if score is None:
        return "HOLD"
    if score > config.UMBRAL_CONVICCION:
        return "COMPRAR"
    if score < -config.UMBRAL_CONVICCION:
        return "VENDER"
    return "HOLD"


def _confianza(score):
    if score is None:
        return 50
    return int(min(95, max(5, 50 + abs(score) * 0.9)))


# --------------------------- Scores por accion --------------------------------
def score_tecnico(v):
    """-65..+65. Frontera: RSI, MACD, Bollinger, tendencia, ROC, volumen, Fibonacci y Pareto."""
    s = 0.0
    tend = v.get("estado_tendencia") or ""
    if "golden" in tend:
        s += 20
    if "death" in tend:
        s -= 20
    if "sobre SMA20" in tend:
        s += 5
    mh = v.get("macd_hist")
    if mh is not None:
        s += 12 if mh > 0 else -12
    rsi = v.get("rsi14")
    if rsi is not None:
        if rsi < 35:
            s += 12          # sobreventa: reversion alcista
        elif rsi > 65:
            s -= 12
    pb = v.get("bb_pctb")
    if pb is not None:
        if pb < 15:
            s += 8
        elif pb > 85:
            s -= 8
    for campo, peso in (("roc_1m", 8), ("roc_3m", 10), ("roc_6m", 7)):
        r = v.get(campo)
        if r is not None:
            s += peso if r > 3 else -peso if r < -3 else 0
    vr = v.get("vol_ratio_30d")
    if vr is not None and vr > 1.3:
        s *= 1.1             # volumen confirma la señal
    if (v.get("obv_tendencia") or "") == "alza":
        s += 5
    elif (v.get("obv_tendencia") or "") == "baja":
        s -= 5

    # Confluencia de Fibonacci y Proporcion Aurea
    if v.get("fibo_en_zona_dorada"):
        s += 14              # Golden Pocket 61.8% - 65%
    ret_fibo = v.get("fibo_retroceso_pct")
    if ret_fibo is not None:
        if ret_fibo > 78.6:
            s -= 12          # perdida de soporte armonico
        elif ret_fibo < 38.2 and "golden" in tend:
            s += 8           # continuacion con retroceso superficial

    # Principio de Pareto (80/20) y Point of Control
    dist_poc = v.get("pareto_dist_poc_pct")
    if dist_poc is not None:
        if dist_poc > 0 and "golden" in tend:
            s += 6           # precio sobre el nodo de mayor volumen
        elif dist_poc < -5 and "death" in tend:
            s -= 8           # precio bajo el Value Area de Pareto
            
    return round(s, 1)


def score_riesgo(v):
    """Penalizacion -70..0: volatilidad, cola, iliquidez, drawdown."""
    s = 0.0
    vol = v.get("vol_60d")
    if vol is not None:
        if vol > 45:
            s -= 18
        elif vol > 30:
            s -= 9
    mdd = v.get("mdd_1a_pct")
    if mdd is not None and mdd < -30:
        s -= 10
    cvar = v.get("cvar95_1d_pct")
    if cvar is not None and cvar < -4:
        s -= 8
    amihud = v.get("amihud_60d")
    if amihud is not None and amihud > 0.8:
        s -= 12
    dz = v.get("dias_vol_cero_60d")
    if dz is not None and dz > config.MAX_DIAS_VOL_CERO:
        s -= 10
    sk = v.get("skew_1a")
    if sk is not None and sk < -0.5:
        s -= 6
    beta = v.get("beta_spx")
    if beta is not None and beta > 1.4:
        s -= 6
    return round(s, 1)


def score_macro(v, macro):
    """Exposicion sectorial a los vientos macro (-55..+55)."""
    sector = SECTOR_MAP.get(v.get("_ticker", ""), "consumo")
    m = macro
    s = 0.0
    cobre_1m, cobre_3m = m.get("cobre_var_1m"), m.get("cobre_var_3m")
    vix = m.get("vix")
    spx = m.get("spx_var_1m")
    pen = m.get("usdpen_var_1m")
    eem = m.get("eem_var_1m")
    if sector == "mineria":
        if cobre_1m is not None:
            s += 15 if cobre_1m > 2 else -15 if cobre_1m < -2 else 0
        if cobre_3m is not None:
            s += 10 if cobre_3m > 4 else -10 if cobre_3m < -4 else 0
        if pen is not None:                      # sol fuerte golpea exportadoras
            s += -8 if pen < -1.5 else 8 if pen > 1.5 else 0
    else:
        if pen is not None:                      # sol debil presiona consumo
            s += -10 if pen > 2 else 6 if pen < -1 else 0
        if eem is not None:
            s += 8 if eem > 2 else -8 if eem < -2 else 0
    if vix is not None:
        if vix > 25:
            s -= 12
        elif vix < 15:
            s += 8
    if spx is not None:
        s += 8 if spx > 3 else -8 if spx < -3 else 0
    return round(s, 1)


def score_sector(v, snapshot):
    """Fuerza relativa intra-sector: ROC de la accion vs su grupo."""
    sector = SECTOR_MAP.get(v.get("_ticker", ""), "consumo")
    grupo = [t for t, d in snapshot["tickers"].items()
             if SECTOR_MAP.get(t) == sector]
    propios = [d.get("roc_3m") for d in snapshot["tickers"].values()
               if d.get("roc_3m") is not None and
               SECTOR_MAP.get(d.get("_ticker", "")) == sector]
    if not propios or len(grupo) < 2:
        return 0.0
    propio = v.get("roc_3m")
    if propio is None:
        return 0.0
    media_grupo = float(np.mean(propios))
    return round(max(-25.0, min(25.0, (propio - media_grupo) * 0.8)), 1)


def score_noticias(v, sentimiento):
    """Global: polaridad del lexicon + conteo de categoria del sector."""
    pol = (sentimiento.get("polaridad_lexicon") or 0) / 100.0
    sector = SECTOR_MAP.get(v.get("_ticker", ""), "consumo")
    peso_sector = {"mineria": 1.2, "financiero": 1.0, "consumo": 0.8}[sector]
    return round(pol * 15 * peso_sector, 1)


# --------------------------- Agentes (esquema LLM) ----------------------------
def technical(snapshot):
    scores = {}
    for t, v in snapshot["tickers"].items():
        v = dict(v, _ticker=t)
        scores[t] = score_tecnico(v)
    mejor = max(scores, key=lambda k: abs(scores[k]))
    v = dict(snapshot["tickers"][mejor], _ticker=mejor)
    score = scores[mejor]
    vc = [
        _vc("estado_tendencia", v.get("estado_tendencia"),
            "estructura de medias: define la bias principal"),
        _vc("fibo_soporte_inmediato", v.get("fibo_soporte_inmediato"),
            "soporte Fibonacci armonico inmediato"),
        _vc("fibo_618", v.get("fibo_618"),
            "nivel aureo 61.8% de retroceso trimestral"),
        _vc("pareto_poc", v.get("pareto_poc"),
            "precio POC de Pareto (maxima densidad de volumen)"),
        _vc("macd_hist", v.get("macd_hist"), "impulso confirmado o agotado"),
        _vc("rsi14", v.get("rsi14"), "sobreventa/sobrecompra de 14 sesiones"),
        _vc("roc_3m", v.get("roc_3m"), "momentum trimestral en %"),
        _vc("vol_ratio_30d", v.get("vol_ratio_30d"),
            "confirmacion por volumen relativo"),
    ]
    return {"action": _accion(score), "confidence": _confianza(score),
            "variables_clave": _limpiar_vc(vc, snapshot),
            "rationale": (f"Senal dominante en {mejor}: score tecnico "
                          f"agregado {score:+.0f}/65. "
                          f"Estructura {v.get('estado_tendencia')}, RSI14 {v.get('rsi14')}, "
                          f"Soporte Fibonacci en S/ {v.get('fibo_soporte_inmediato')} "
                          f"y POC Pareto en S/ {v.get('pareto_poc')}.")}


def quant_risk(snapshot):
    pen, peor = {}, None
    for t, v in snapshot["tickers"].items():
        v2 = dict(v, _ticker=t)
        p = score_riesgo(v2)
        pen[t] = p
        if peor is None or p < pen[peor]:
            peor = t
    v = snapshot["tickers"][peor]
    r = snapshot["riesgo"]
    vc = [
        _vc("vol_60d", v.get("vol_60d"), "volatilidad anualizada 60d en %"),
        _vc("cvar95_1d_pct", v.get("cvar95_1d_pct"),
            "perdida esperada en el 5% peor de dias"),
        _vc("amihud_60d", v.get("amihud_60d"),
            "impacto en retorno por cada S/ 1M movilizado"),
        _vc("dias_vol_cero_60d", v.get("dias_vol_cero_60d"),
            "sesiones sin negocio: riesgo de salida"),
        _vc("var95_1d_pct (portafolio)", r.get("var95_1d_pct"),
            "VaR historico 95% del portafolio igual-ponderado"),
    ]
    total = float(np.mean(list(pen.values())))
    return {"action": _accion(total), "confidence": _confianza(total),
            "variables_clave": _limpiar_vc(vc, snapshot),
            "rationale": (f"Penalizacion de riesgo promedio {total:+.0f} "
                          f"(peor: {peor} con {pen[peor]:+.0f}). VaR95 del "
                          f"portafolio {r.get('var95_1d_pct')}% con friccion "
                          f"round-trip {r.get('costo_friccion_rt_pct')}%.")}


def macro(snapshot):
    m = snapshot["macro"]
    cobre = m.get("cobre_var_1m") or 0
    spx = m.get("spx_var_1m") or 0
    vix = m.get("vix") or 20
    pen = m.get("usdpen_var_1m") or 0
    score = 0.35 * cobre + 0.3 * spx + (8 if vix < 18 else -12 if vix > 25 else 0) \
        + (-0.3 * pen if pen > 2 else 0.2 * pen if pen < -1 else 0)
    vc = [
        _vc("cobre_var_1m", m.get("cobre_var_1m"),
            "driver principal de las mineras BVL"),
        _vc("spx_var_1m", m.get("spx_var_1m"), "apetito de riesgo global"),
        _vc("vix", m.get("vix"), f"regimen de {m.get('vix_regimen')}"),
        _vc("usdpen_var_1m", m.get("usdpen_var_1m"),
            "tipo de cambio impacta consumo y exportadoras"),
        _vc("bvl_idx_var_1m", m.get("bvl_idx_var_1m"),
            "indice S&P/BVL Lima 25 referente local"),
    ]
    return {"action": _accion(score), "confidence": _confianza(score),
            "variables_clave": _limpiar_vc(vc, snapshot),
            "rationale": (f"Cobre 1m {cobre:+.1f}%, S&P 500 {spx:+.1f}%, VIX "
                          f"{vix:.0f} ({m.get('vix_regimen')}), USD/PEN 1m "
                          f"{pen:+.1f}%. Score macro agregado {score:+.0f}.")}


def news(snapshot):
    s = snapshot["sentimiento"]
    pol = s.get("polaridad_lexicon") or 0
    score = pol * 0.8
    cats = s.get("categorias") or {}
    vc = [
        _vc("polaridad_lexicon", pol, "saldo positivo/negativo de titulares"),
        _vc("n_titulares", s.get("n_titulares"),
            "cobertura informativa disponible"),
        _vc("categorias", cats, "concentracion tematica (mineria/finanzas/...)"),
    ]
    return {"action": _accion(score), "confidence": _confianza(score),
            "variables_clave": _limpiar_vc(vc, snapshot),
            "rationale": (f"Polaridad {pol:+.0f}/100 sobre "
                          f"{s.get('n_titulares')} titulares "
                          f"(fuente: {s.get('fuente')}, sintetico="
                          f"{s.get('es_sintetico')}). Sin hechos de importancia "
                          f"verificados mas alla del precio.")}


def sector(snapshot):
    lineas = {}
    for t, v in snapshot["tickers"].items():
        v2 = dict(v, _ticker=t)
        lineas[t] = score_sector(v2, snapshot)
    mejor = max(lineas, key=lambda k: abs(lineas[k]))
    score = lineas[mejor]
    m = snapshot["macro"]
    vc = [
        _vc("roc_3m", snapshot["tickers"][mejor].get("roc_3m"),
            "momentum trimestral de la accion"),
        _vc(f"roc_3m_grupo_{SECTOR_MAP.get(mejor)}",
            round(float(np.mean([d.get('roc_3m') or 0 for d in
                                 snapshot['tickers'].values()])), 1),
            "promedio del grupo sectorial"),
        _vc("cobre_var_3m", m.get("cobre_var_3m"),
            "commodity que rota el sector mineria"),
    ]
    return {"action": _accion(score), "confidence": _confianza(score),
            "variables_clave": _limpiar_vc(vc, snapshot),
            "rationale": (f"Rotacion: {mejor} lidera con fuerza relativa "
                          f"{score:+.0f}/25 vs su grupo. Cobre 3m "
                          f"{m.get('cobre_var_3m')}% decide la direccion del "
                          f"bloque minero.")}


def critic(snapshot, tesis):
    """Ataques deterministicos a la tesis mas debil y a las variables peores."""
    peores = []
    for t, v in snapshot["tickers"].items():
        vol = v.get("vol_60d")
        dz = v.get("dias_vol_cero_60d")
        amihud = v.get("amihud_60d")
        if vol is not None and vol > 35:
            peores.append((t, "vol_60d", vol, 7))
        if dz is not None and dz > config.MAX_DIAS_VOL_CERO:
            peores.append((t, "dias_vol_cero_60d", dz, 8))
        if amihud is not None and amihud > 0.8:
            peores.append((t, "amihud_60d", amihud, 8))
    peores = sorted(peores, key=lambda x: -x[3])[:3]

    acciones = {a: tesis.get(a, {}).get("action") for a in
                ("technical", "quant_risk", "macro", "news", "sector")}
    consenso = [a for a in acciones.values() if a == "COMPRAR"]

    ataques = []
    for t, var, val, sev in peores:
        ataques.append({
            "ataque": (f"{t}: la variable {var}={val} hace costosa o "
                       f"imposible la salida del trade (microestructura BVL)"),
            "variable": var, "severidad": sev})
    if len(ataques) < 3:
        r = snapshot["riesgo"]
        ataques.append({
            "ataque": (f"La friccion round-trip "
                       f"{r.get('costo_friccion_rt_pct')}% exige "
                       f">{r.get('umbral_3x_costo_pct')}% de recorrido "
                       f"esperado: la mayoria de señales debiles no lo paga"),
            "variable": "costo_friccion_rt_pct", "severidad": 6})
    if not consenso:
        ataques.append({
            "ataque": ("Ningun analista emite COMPRAR: actuar contra el "
                       "consenso propio es sobreconfidence sin evidencia"),
            "variable": "consenso_analistas", "severidad": 5})

    rtr = max(20, 90 - sum(a["severidad"] * 4 for a in ataques))
    recomendado = "HOLD"
    if rtr >= config.MIN_RTR and "COMPRAR" in acciones.values():
        recomendado = "COMPRAR"
    elif rtr >= config.MIN_RTR and "VENDER" in acciones.values():
        recomendado = "VENDER"
    return {"ataques": ataques[:3],
            "weakest_point": (peores[0][0] + " (" + peores[0][1] + "=" +
                               str(peores[0][2]) + ")") if peores else
            "friccion de costos vs recorrido esperado",
            "recommended_action": recomendado, "rtr_score": int(rtr)}


def pm(snapshot, tesis, critic_o, compliance, memoria):
    """Voto ponderado + umbral de friccion. HOLD es el centro de gravedad."""
    pesos = {"technical": 0.34, "quant_risk": 0.22, "macro": 0.16,
             "news": 0.08, "sector": 0.10}
    signo = {"COMPRAR": 1, "VENDER": -1, "HOLD": 0}
    umbral = snapshot["riesgo"].get("umbral_3x_costo_pct")
    por_ticker, just = {}, []

    for t, v in snapshot["tickers"].items():
        v2 = dict(v, _ticker=t)
        s_tec = score_tecnico(v2)
        s_rie = score_riesgo(v2)
        s_mac = score_macro(v2, snapshot["macro"])
        s_sec = score_sector(v2, snapshot)
        s_new = score_noticias(v2, snapshot["sentimiento"])
        neto = (pesos["technical"] * s_tec + pesos["quant_risk"] * s_rie +
                pesos["macro"] * s_mac + pesos["sector"] * s_sec +
                pesos["news"] * s_new)
        rtr_factor = (critic_o.get("rtr_score", 50) - 50) / 50.0
        neto *= max(0.5, min(1.3, 1 + 0.3 * rtr_factor))
        recorrido = v.get("roc_3m")
        umbral_costo = snapshot["riesgo"].get("umbral_3x_costo_pct")
        if not compliance.get("aprobado", False):
            # El veto de compliance bloquea COMPRAR (regla dura del PM).
            if neto > 0:
                neto = min(neto, config.UMBRAL_CONVICCION - 1)
        elif (recorrido is not None and umbral_costo is not None and
              recorrido < umbral_costo and neto > 0):
            neto = min(neto, config.UMBRAL_CONVICCION - 1)
        accion = _accion(neto)
        peso_pct = 0 if accion == "HOLD" else int(
            min(config.MAX_POS_PCT, abs(neto) / 4))
        por_ticker[t] = {"action": accion, "peso_pct": peso_pct,
                         "confianza": _confianza(neto),
                         "score_neto": round(neto, 1)}

    # Optimización Multiobjetivo Evolutiva de 2.ª Generación (SPEA2)
    # Reemplaza la agregación lineal simple por búsqueda de soluciones en la Frontera de Pareto
    tickers_list = list(snapshot["tickers"].keys())
    spea2_metrics_info = None
    if compliance.get("aprobado", False) and any(d["action"] == "COMPRAR" for d in por_ticker.values()):
        try:
            from analytics.moea_spea2 import run_spea2_optimizer, build_factor_covariance
            exp_rets = np.array([
                max(0.015, por_ticker[t]["score_neto"] / 200.0) if por_ticker[t]["action"] == "COMPRAR" else -0.05
                for t in tickers_list
            ])
            cov_mat = build_factor_covariance(tickers_list, snapshot["tickers"])
            cvars = np.array([abs(snapshot["tickers"][t].get("cvar95_1d_pct") or 3.5) / 100.0 for t in tickers_list])
            amihuds = np.array([max(0.0001, (snapshot["tickers"][t].get("amihud_60d") or 0.05) / 10.0) for t in tickers_list])

            spea2_res = run_spea2_optimizer(
                tickers=tickers_list,
                expected_returns=exp_rets,
                cov_matrix=cov_mat,
                cvar_per_asset=cvars,
                amihud_penalties=amihuds,
                pop_size=36,
                archive_size=18,
                generations=25,
                max_weight_per_asset=config.MAX_POS_PCT / 100.0,
                seed=42
            )
            best_w = spea2_res.get("best_weights", {})
            for t in tickers_list:
                if por_ticker[t]["action"] == "COMPRAR":
                    por_ticker[t]["peso_pct"] = max(5, best_w.get(t, por_ticker[t]["peso_pct"]))
                else:
                    por_ticker[t]["peso_pct"] = 0
            spea2_metrics_info = spea2_res.get("spea2_metrics")
            lasr_val = spea2_res.get("best_metrics", {}).get("lasr", 0)
            just.append(
                f"Optimización MOEA SPEA2 (2.ª Gen): Asignación no dominada con "
                f"Spacing S={spea2_metrics_info.get('spacing')}, GD={spea2_metrics_info.get('gd')} y LASR={lasr_val}."
            )
        except Exception as e:
            just.append(f"Fallo auxiliar en SPEA2: {e}")

    nets = [d["score_neto"] for d in por_ticker.values()]
    neto_global = float(np.mean(nets)) if nets else 0
    global_acc = _accion(neto_global)
    just += [
        f"Score neto promedio {neto_global:+.1f} tras pesar 5 analistas, "
        f"RTR del critico {critic_o.get('rtr_score')}/100 y gates de "
        f"compliance {'aprobadas' if compliance.get('aprobado') else 'vetadas: COMPRAR bloqueado'}.",
        f"Umbral de friccion: solo se compra si el recorrido 3m supera "
        f"{umbral}% (3x el costo round-trip).",
        f"Memoria: {memoria.get('n_decisiones_previas', 0)} decisiones "
        f"previas; ultima = {memoria.get('ultima_decision')}.",
    ]
    return {"decision_global": global_acc,
            "confianza": _confianza(neto_global),
            "por_ticker": por_ticker,
            "justificacion": just[:4]}
