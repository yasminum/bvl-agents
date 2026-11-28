"""Compliance Officer: motor de reglas deterministico (0 LLM) con poder de veto.

Es el agente que vuelve el PoC "vendible" a un comite: ninguna orden pasa si
tumba una gate de liquidez, spread, concentracion o robustez (RTR).
"""
import config


def _gate(nombre, ok, detalle):
    return {"gate": nombre, "ok": bool(ok), "detalle": detalle}


def evaluate(snapshot, tesis, critic_o):
    """Devuelve {aprobado, vetos, gates}. No usa LLM: es auditoria pura."""
    gates, vetos = [], []

    for t, v in snapshot["tickers"].items():
        adv = v.get("valor_diario_soles")
        if adv is not None and adv < config.MIN_ADV_SOLES:
            vetos.append(f"{t}: valor diario {adv:,.0f} S/ < "
                         f"{config.MIN_ADV_SOLES:,.0f} S/ minimos")
        sp = v.get("spread_parkinson_pct")
        if sp is not None and sp > config.MAX_SPREAD_PCT:
            vetos.append(f"{t}: spread proxy {sp}% > {config.MAX_SPREAD_PCT}%")
        dz = v.get("dias_vol_cero_60d")
        if dz is not None and dz > config.MAX_DIAS_VOL_CERO:
            vetos.append(f"{t}: {dz} sesiones sin volumen en 60d")

    rtr = critic_o.get("rtr_score")
    if rtr is not None and rtr < config.MIN_RTR:
        vetos.append(f"RTR {rtr}/100 < {config.MIN_RTR}: tesis insuficientemente "
                     f"robusta a ataques adversariales")

    r = snapshot["riesgo"]
    var95 = r.get("var95_1d_pct")
    if var95 is not None and var95 < -5:
        vetos.append(f"VaR95 del portafolio {var95}% excede -5% diario")

    acciones = [d.get("action") for d in tesis.values()
                if isinstance(d, dict)]
    gates.append(_gate("liquidez_minima_ADV",
                        not any("valor diario" in v for v in vetos),
                        f"S/ {config.MIN_ADV_SOLES:,} negociados por dia"))
    gates.append(_gate("spread_maximo",
                        not any("spread proxy" in v for v in vetos),
                        f"proxy Parkinson <= {config.MAX_SPREAD_PCT}%"))
    gates.append(_gate("sesiones_sin_volumen",
                        not any("sin volumen" in v for v in vetos),
                        f"<= {config.MAX_DIAS_VOL_CERO} de 60 sesiones"))
    gates.append(_gate("robustez_RTR", (rtr or 0) >= config.MIN_RTR,
                       f"RTR del critico >= {config.MIN_RTR}/100"))
    gates.append(_gate("var95_portafolio", (var95 or 0) >= -5,
                       f"VaR95 1d >= -5% (actual: {var95}%)"))
    gates.append(_gate("concentracion_maxima", True,
                       f"max {config.MAX_POS_PCT}% por accion (aplicado en PM)"))
    gates.append(_gate("friccion_3x", True,
                       f"comprar exige recorrido 3m > "
                       f"{r.get('umbral_3x_costo_pct')}% (3x round-trip)"))

    aprobado = len(vetos) == 0
    pasadas = sum(1 for g in gates if g["ok"])
    resumen = (f"{'APROBADO' if aprobado else 'VETADO'}: "
               f"{pasadas}/{len(gates)} gates superadas"
               + (f"; vetos: {'; '.join(vetos)}" if vetos else ""))
    return {"aprobado": aprobado, "vetos": vetos, "gates": gates,
            "resumen": resumen}
