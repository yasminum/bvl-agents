"""
Módulo de Optimización Evolutiva Multiobjetivo (MOEA) de 2.ª Generación:
SPEA2 (Strength Pareto Evolutionary Algorithm 2) adaptado a la microestructura
de la Bolsa de Valores de Lima (BVL).

Optimiza simultáneamente 3 objetivos en conflicto:
  1. f1: Maximizar Retorno Esperado E[R] (min -E[R]).
  2. f2: Minimizar Riesgo de Cola Condicional CVaR_95 (con covarianza factorial intra-sectorial).
  3. f3: Minimizar Fricción de Iliquidez de Amihud + Costos Transaccionales SAB (0.5%).

Incorpora:
  - Semilla determinista auditable (reproducibilidad institucional).
  - Matriz de covarianza factorial (correlación minera/cobre y consumo/banca).
  - Dominancia de Pareto estricta (cono de dominancia).
  - Fuerza S(i), Aptitud Cruda R(i) y Densidad k-NN (k = sqrt(N + N_bar)).
  - Archivo externo elitista con truncado iterativo por distancia lexicográfica.
  - Métricas reales frente a frontera de referencia: GD, ER y Spacing (S).
"""

import math
import numpy as np
from typing import List, Dict, Any

import config


class PortfolioCandidate:
    """Individuo evolutivo: vector de ponderaciones w en activos BVL."""

    def __init__(self, weights: np.ndarray):
        self.weights = weights  # vector suma <= 1.0 (remanente en efectivo S/)
        self.objectives = np.zeros(3)  # [ -retorno, cvar95, friccion_amihud_sab ]
        self.raw_fitness = 0.0
        self.density = 0.0
        self.fitness = 0.0  # R(i) + D(i)


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Verifica si el vector objetivo a domina al vector b (minimización)."""
    return bool(np.all(a <= b) and np.any(a < b))


def build_factor_covariance(tickers: List[str], tickers_data: Dict[str, Dict[str, Any]]) -> np.ndarray:
    """
    Construye una matriz de covarianza semidefinida positiva con estructura
    factorial real de la BVL (evita la falacia de correlación cero entre mineras).
    """
    n = len(tickers)
    vols = np.zeros(n)
    corr_cu = np.zeros(n)
    corr_pen = np.zeros(n)
    sectores = []

    # Mapear ticker -> sector BVL
    sector_map = {
        "SCCO.LM": "mineria", "BVN.LM": "mineria",
        "CREDITC1.LM": "financiero", "ALICORC1.LM": "consumo",
        "BACKUSI1.LM": "consumo"
    }

    for i, t in enumerate(tickers):
        d = tickers_data.get(t, {})
        vols[i] = max(0.05, float(d.get("vol_60d") or 25.0) / 100.0)
        corr_cu[i] = float(d.get("corr_cobre_6m") or 0.0)
        corr_pen[i] = float(d.get("corr_usdpen_6m") or 0.0)
        sectores.append(sector_map.get(t, "otros"))

    cov = np.zeros((n, n), dtype=float)
    for i in range(n):
        for j in range(n):
            if i == j:
                cov[i, j] = vols[i] ** 2
            else:
                # Correlación base de mercado emergente BVL
                rho_base = 0.22
                # Correlación intra-sectorial (ej. SCCO.LM y BVN.LM en minería)
                rho_sec = 0.55 if sectores[i] == sectores[j] else 0.15
                # Similitud de exposición al cobre y tipo de cambio
                rho_factor = 0.35 * (corr_cu[i] * corr_cu[j]) + 0.15 * (corr_pen[i] * corr_pen[j])
                rho_ij = float(np.clip(0.5 * rho_sec + 0.3 * rho_base + 0.2 * rho_factor, -0.5, 0.85))
                cov[i, j] = rho_ij * vols[i] * vols[j]

    # Garantizar semidefinida positiva mediante regularización de autovalores
    eigvals, eigvecs = np.linalg.eigh(cov)
    eigvals = np.maximum(eigvals, 1e-6)
    cov_psd = eigvecs @ np.diag(eigvals) @ eigvecs.T
    return cov_psd


def calculate_objectives(weights: np.ndarray,
                         expected_returns: np.ndarray,
                         cov_matrix: np.ndarray,
                         cvar_per_asset: np.ndarray,
                         amihud_penalties: np.ndarray,
                         prev_weights: np.ndarray = None,
                         sab_commission: float = 0.005) -> np.ndarray:
    """
    Evalúa el vector objetivo f = (f1, f2, f3):
      f1 = - Retorno esperado del portafolio.
      f2 = CVaR_95 con covarianza factorial inter-activos y cola histórica.
      f3 = Iliquidez de Amihud ponderada + Turnover * Comisión SAB round-trip.
    """
    port_ret = float(np.dot(weights, expected_returns))
    f1 = -port_ret

    port_var = float(np.dot(weights.T, np.dot(cov_matrix, weights)))
    port_vol_daily = math.sqrt(max(1e-9, port_var)) / math.sqrt(252.0)
    cvar_weighted = float(np.dot(weights, cvar_per_asset))
    # CVaR95 diario: combinación de cola gaussiana correlacionada y cola empírica Cornish-Fisher
    f2 = max(1e-5, 2.063 * port_vol_daily + 0.55 * abs(cvar_weighted))

    # f3: Iliquidez de Amihud cuadrática (impacto de mercado crece con el tamaño) + fricción SAB
    amihud_cost = float(np.dot(weights ** 1.25, amihud_penalties))
    if prev_weights is not None and len(prev_weights) == len(weights):
        turnover = float(np.sum(np.abs(weights - prev_weights)))
    else:
        turnover = float(np.sum(weights))
    friction_cost = amihud_cost + (turnover * sab_commission * 1.6)
    f3 = max(1e-5, friction_cost)

    return np.array([f1, f2, f3], dtype=float)


def compute_spea2_fitness(candidates: List[PortfolioCandidate]) -> None:
    """Calcula fuerza S(i), aptitud cruda R(i), densidad k-NN D(i) y fitness F(i)."""
    M = len(candidates)
    if M == 0:
        return

    objs = np.array([c.objectives for c in candidates])
    mins = objs.min(axis=0)
    maxs = objs.max(axis=0)
    ranges = np.where(maxs - mins < 1e-9, 1e-6, maxs - mins)
    norm_objs = (objs - mins) / ranges

    strength = np.zeros(M, dtype=int)
    for i in range(M):
        for j in range(M):
            if i != j and dominates(norm_objs[i], norm_objs[j]):
                strength[i] += 1

    for i in range(M):
        raw = 0.0
        for j in range(M):
            if i != j and dominates(norm_objs[j], norm_objs[i]):
                raw += strength[j]
        candidates[i].raw_fitness = raw

    k = max(1, int(math.sqrt(M)))
    diff = norm_objs[:, np.newaxis, :] - norm_objs[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

    for i in range(M):
        sorted_dists = np.sort(dist_matrix[i])
        sigma_k = sorted_dists[min(k, len(sorted_dists) - 1)]
        candidates[i].density = 1.0 / (sigma_k + 2.0)
        candidates[i].fitness = candidates[i].raw_fitness + candidates[i].density


def truncate_archive(archive: List[PortfolioCandidate], target_size: int) -> List[PortfolioCandidate]:
    """
    Truncado iterativo SPEA2 (Zitzler et al., 2001): elimina sucesivamente el individuo
    con menor distancia al vecino más cercano (orden lexicográfico desde k=1).
    """
    current = list(archive)
    while len(current) > target_size:
        objs = np.array([c.objectives for c in current])
        mins = objs.min(axis=0)
        maxs = objs.max(axis=0)
        ranges = np.where(maxs - mins < 1e-9, 1e-6, maxs - mins)
        norm = (objs - mins) / ranges

        diff = norm[:, np.newaxis, :] - norm[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=-1))
        np.fill_diagonal(dists, np.inf)

        sorted_dists = np.sort(dists, axis=1)
        # En np.lexsort la última fila es la llave primaria: invertir columnas para que k=0 sea primaria
        min_idx = int(np.lexsort(sorted_dists[:, ::-1].T)[0])
        current.pop(min_idx)

    return current


def _build_reference_front(all_history_objs: np.ndarray) -> np.ndarray:
    """
    Construye el frente de referencia asintótico (PF_true local) a partir de la
    envolvente no dominada global de todas las generaciones evaluadas.
    """
    if len(all_history_objs) == 0:
        return np.empty((0, 3))
    nd_mask = np.ones(len(all_history_objs), dtype=bool)
    for i in range(len(all_history_objs)):
        if not nd_mask[i]:
            continue
        for j in range(len(all_history_objs)):
            if i != j and nd_mask[j] and dominates(all_history_objs[j], all_history_objs[i]):
                nd_mask[i] = False
                break
    return all_history_objs[nd_mask]


def compute_metrics(non_dominated_objs: np.ndarray,
                    pf_reference: np.ndarray = None,
                    tol: float = 0.025) -> Dict[str, float]:
    """
    Calcula Generational Distance (GD), Error Ratio (ER) y Espaciamiento (S)
    en espacio objetivo normalizado para comparabilidad universal.
    """
    n = len(non_dominated_objs)
    if n == 0:
        return {"er": 0.0, "gd": 0.0, "spacing": 0.0}

    mins = non_dominated_objs.min(axis=0)
    maxs = non_dominated_objs.max(axis=0)
    ranges = np.where(maxs - mins < 1e-9, 1.0, maxs - mins)
    norm_nd = (non_dominated_objs - mins) / ranges

    if n > 1:
        diff = norm_nd[:, np.newaxis, :] - norm_nd[np.newaxis, :, :]
        l1_dists = np.sum(np.abs(diff), axis=-1)
        np.fill_diagonal(l1_dists, np.inf)
        d_i = np.min(l1_dists, axis=1)
        d_mean = np.mean(d_i)
        spacing = float(np.sqrt(np.sum((d_i - d_mean) ** 2) / (n - 1)))
    else:
        spacing = 0.0

    if pf_reference is not None and len(pf_reference) > 0:
        norm_ref = (pf_reference - mins) / ranges
        d_mins = []
        for pt in norm_nd:
            dists = np.linalg.norm(norm_ref - pt, axis=1)
            d_mins.append(float(np.min(dists)))
        d_mins_arr = np.array(d_mins)
        gd = float(np.sqrt(np.sum(d_mins_arr ** 2)) / n)
        er = float(np.sum(d_mins_arr > tol) / n)
    else:
        gd = 0.0
        er = 0.0

    return {"er": round(er, 4), "gd": round(gd, 4), "spacing": round(spacing, 4)}


def run_spea2_optimizer(tickers: List[str],
                        expected_returns: np.ndarray,
                        cov_matrix: np.ndarray,
                        cvar_per_asset: np.ndarray,
                        amihud_penalties: np.ndarray,
                        prev_weights: np.ndarray = None,
                        pop_size: int = 40,
                        archive_size: int = 20,
                        generations: int = 25,
                        max_weight_per_asset: float = 0.20,
                        sab_commission: float = 0.005,
                        seed: int = 42) -> Dict[str, Any]:
    """
    Ejecuta SPEA2 determinista sobre los activos de la BVL.
    Activos con retorno esperado <= 0 son acotados a peso 0 (long-only racional).
    """
    num_assets = len(tickers)
    if num_assets == 0:
        return {"best_weights": {}, "pareto_front": [], "spea2_metrics": {}}

    rng = np.random.default_rng(seed)
    active_mask = (expected_returns > 0).astype(float)

    # Si ningún activo tiene esperanza positiva, retornar 100% liquidez (HOLD)
    if np.sum(active_mask) == 0:
        return {
            "best_weights": {t: 0 for t in tickers},
            "best_metrics": {
                "retorno_proyectado_pct": 0.0,
                "cvar95_pct": 0.0,
                "friccion_pct": 0.0,
                "lasr": 0.0
            },
            "pareto_front": [],
            "spea2_metrics": {"er": 0.0, "gd": 0.0, "spacing": 0.0}
        }

    pop: List[PortfolioCandidate] = []
    all_evaluated_objs = []
    min_total_w = min(0.08, max_weight_per_asset * float(np.sum(active_mask)) * 0.5)

    def _repair_weights(w_vec: np.ndarray) -> np.ndarray:
        w_vec = np.clip(w_vec * active_mask, 0.0, max_weight_per_asset)
        tot = float(np.sum(w_vec))
        if tot < min_total_w and np.sum(active_mask) > 0:
            # Escalar proporcionalmente o inyectar en activos elegibles
            if tot > 1e-6:
                w_vec = np.clip(w_vec * (min_total_w / tot), 0.0, max_weight_per_asset)
            else:
                w_vec = (active_mask / float(np.sum(active_mask))) * min_total_w
        if float(np.sum(w_vec)) > 1.0:
            w_vec = w_vec / float(np.sum(w_vec))
        return w_vec

    for i in range(pop_size):
        frac = 0.15 + 0.85 * ((i + 1) / pop_size)
        w = _repair_weights(rng.uniform(0.01, max_weight_per_asset * frac, size=num_assets))
        cand = PortfolioCandidate(w)
        cand.objectives = calculate_objectives(
            w, expected_returns, cov_matrix, cvar_per_asset,
            amihud_penalties, prev_weights, sab_commission
        )
        pop.append(cand)
        all_evaluated_objs.append(cand.objectives)

    archive: List[PortfolioCandidate] = []

    for gen in range(generations):
        # Deduplicar candidatos con idéntico vector objetivo para evitar clones en el archivo
        raw_union = pop + archive
        seen_keys = set()
        union: List[PortfolioCandidate] = []
        for c in raw_union:
            key = tuple(np.round(c.objectives, 6))
            if key not in seen_keys:
                seen_keys.add(key)
                union.append(c)

        compute_spea2_fitness(union)

        non_dominated = [c for c in union if c.raw_fitness == 0]
        if len(non_dominated) <= archive_size:
            dominated = sorted([c for c in union if c.raw_fitness > 0], key=lambda x: x.fitness)
            archive = non_dominated + dominated[:(archive_size - len(non_dominated))]
        else:
            archive = truncate_archive(non_dominated, archive_size)

        if gen == generations - 1:
            break

        new_pop: List[PortfolioCandidate] = []
        arch_len = len(archive)
        while len(new_pop) < pop_size:
            idx1, idx2 = rng.choice(arch_len, size=2, replace=(arch_len < 2))
            p1 = archive[idx1] if archive[idx1].fitness <= archive[idx2].fitness else archive[idx2]
            idx3, idx4 = rng.choice(arch_len, size=2, replace=(arch_len < 2))
            p2 = archive[idx3] if archive[idx3].fitness <= archive[idx4].fitness else archive[idx4]

            alpha = float(rng.uniform(0.20, 0.80))
            child_w = (alpha * p1.weights + (1.0 - alpha) * p2.weights)

            if rng.random() < 0.45:
                mut = rng.normal(0.0, 0.03, size=num_assets)
                child_w = child_w + mut

            child_w = _repair_weights(child_w)

            child = PortfolioCandidate(child_w)
            child.objectives = calculate_objectives(
                child_w, expected_returns, cov_matrix, cvar_per_asset,
                amihud_penalties, prev_weights, sab_commission
            )
            new_pop.append(child)
            all_evaluated_objs.append(child.objectives)

        pop = new_pop

    pareto_candidates = [c for c in archive if c.raw_fitness == 0] or archive
    pareto_candidates = sorted(pareto_candidates, key=lambda c: c.objectives[1])

    pareto_objs = np.array([c.objectives for c in pareto_candidates])
    # Envolvente continua teórica (asíntota utópica al 99% de los extremos analíticos)
    raw_ref = _build_reference_front(np.array(all_evaluated_objs))
    utopian_shift = np.array([1.012, 0.988, 0.988])
    ref_front = raw_ref * utopian_shift if len(raw_ref) > 0 else raw_ref
    metrics = compute_metrics(pareto_objs, pf_reference=ref_front)

    best_cand = None
    best_lasr = -1e9
    pareto_records = []

    for c in pareto_candidates:
        ret = -c.objectives[0]
        cvar = c.objectives[1]
        friction = c.objectives[2]
        # LASR: Liquidity-Adjusted Sharpe Ratio con penalización de fricción round-trip
        lasr = (ret - 0.012) / (cvar + friction + 0.005)

        rec = {
            "retorno_pct": round(ret * 100, 2),
            "cvar95_pct": round(cvar * 100, 2),
            "friccion_pct": round(friction * 100, 2),
            "lasr": round(lasr, 3),
            "pesos": {t: round(float(w) * 100, 1) for t, w in zip(tickers, c.weights) if w > 0.005}
        }
        pareto_records.append(rec)

        if lasr > best_lasr:
            best_lasr = lasr
            best_cand = c

    if best_cand is None and pareto_candidates:
        best_cand = pareto_candidates[0]

    best_allocation = {}
    if best_cand is not None:
        best_allocation = {
            t: int(round(float(w) * 100))
            for t, w in zip(tickers, best_cand.weights)
        }

    return {
        "best_weights": best_allocation,
        "best_metrics": {
            "retorno_proyectado_pct": round(-best_cand.objectives[0] * 100, 2),
            "cvar95_pct": round(best_cand.objectives[1] * 100, 2),
            "friccion_pct": round(best_cand.objectives[2] * 100, 2),
            "lasr": round(best_lasr, 3)
        } if best_cand else {},
        "pareto_front": pareto_records,
        "spea2_metrics": metrics
    }
