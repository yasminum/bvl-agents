"""
Módulo de Optimización Evolutiva Multiobjetivo (MOEA) de 2.ª Generación:
SPEA2 (Strength Pareto Evolutionary Algorithm 2) adaptado a la microestructura
de la Bolsa de Valores de Lima (BVL).

Optimiza simultáneamente 3 objetivos en conflicto:
  1. f1: Maximizar Retorno Esperado E[R] (min -E[R]).
  2. f2: Minimizar Riesgo de Cola Condicional CVaR_95.
  3. f3: Minimizar Fricción de Iliquidez de Amihud + Costos Transaccionales SAB (0.5%).

Incorpora:
  - Dominancia de Pareto estricta (cono de dominancia).
  - Fuerza S(i) y Aptitud Cruda R(i).
  - Estimación de densidad k-NN (k = sqrt(N + N_bar)).
  - Archivo externo elitista de tamaño fijo con truncado iterativo por mínima distancia.
  - Métricas cuantitativas: Generational Distance (GD), Error Ratio (ER) y Spacing (S).
"""

import math
import random
import numpy as np
from typing import List, Dict, Any, Tuple


class PortfolioCandidate:
    """Individuo evolutivo: vector de ponderaciones w en activos BVL."""

    def __init__(self, weights: np.ndarray):
        self.weights = weights  # vector suma <= 1.0 (remanente en efectivo)
        self.objectives = np.zeros(3)  # [ -retorno, cvar95, friccion_amihud_sab ]
        self.raw_fitness = 0.0
        self.density = 0.0
        self.fitness = 0.0  # R(i) + D(i)


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    """Verifica si el vector objetivo a domina al vector b (minimización)."""
    return bool(np.all(a <= b) and np.any(a < b))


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
      f2 = CVaR_95 aproximado (riesgo de cola de Cornish-Fisher).
      f3 = Iliquidez de Amihud ponderada + Turnover * Comisión SAB.
    """
    # f1: Retorno esperado
    port_ret = float(np.dot(weights, expected_returns))
    f1 = -port_ret

    # f2: CVaR_95 del portafolio
    port_vol = math.sqrt(max(1e-8, float(np.dot(weights.T, np.dot(cov_matrix, weights)))))
    cvar_weighted = float(np.dot(weights, cvar_per_asset))
    # Confluencia entre volatilidad factorial y CVaR histórico
    f2 = max(0.0, 1.645 * port_vol + 0.4 * abs(cvar_weighted))

    # f3: Iliquidez Amihud y costo SAB
    amihud_cost = float(np.dot(weights, amihud_penalties))
    if prev_weights is not None:
        turnover = float(np.sum(np.abs(weights - prev_weights)))
    else:
        turnover = float(np.sum(weights))
    friction_cost = amihud_cost + (turnover * sab_commission * 2.0)
    f3 = friction_cost

    return np.array([f1, f2, f3], dtype=float)


def compute_spea2_fitness(candidates: List[PortfolioCandidate]) -> None:
    """Calcula fuerza S, aptitud cruda R, densidad k-NN y fitness de SPEA2."""
    M = len(candidates)
    if M == 0:
        return

    objs = np.array([c.objectives for c in candidates])

    # 1. Normalización minimax de objetivos
    mins = objs.min(axis=0)
    maxs = objs.max(axis=0)
    ranges = np.where(maxs - mins == 0, 1e-6, maxs - mins)
    norm_objs = (objs - mins) / ranges

    # 2. Fuerza S(i): número de candidatos a los que i domina
    strength = np.zeros(M, dtype=int)
    for i in range(M):
        for j in range(M):
            if i != j and dominates(norm_objs[i], norm_objs[j]):
                strength[i] += 1

    # 3. Aptitud Cruda R(i): suma de fuerzas de quienes dominan a i
    for i in range(M):
        raw = 0.0
        for j in range(M):
            if i != j and dominates(norm_objs[j], norm_objs[i]):
                raw += strength[j]
        candidates[i].raw_fitness = raw

    # 4. Densidad k-NN: distancia al k-ésimo vecino (k = sqrt(M))
    k = max(1, int(math.sqrt(M)))
    # Matriz de distancias euclidianas en espacio normalizado
    diff = norm_objs[:, np.newaxis, :] - norm_objs[np.newaxis, :, :]
    dist_matrix = np.sqrt(np.sum(diff ** 2, axis=-1))

    for i in range(M):
        sorted_dists = np.sort(dist_matrix[i])
        sigma_k = sorted_dists[min(k, len(sorted_dists) - 1)]
        candidates[i].density = 1.0 / (sigma_k + 2.0)
        candidates[i].fitness = candidates[i].raw_fitness + candidates[i].density


def truncate_archive(archive: List[PortfolioCandidate], target_size: int) -> List[PortfolioCandidate]:
    """
    Truncado iterativo SPEA2: elimina sucesivamente la solución con menor
    distancia a sus vecinos para maximizar la diversidad en la frontera.
    """
    current = list(archive)
    while len(current) > target_size:
        objs = np.array([c.objectives for c in current])
        mins = objs.min(axis=0)
        maxs = objs.max(axis=0)
        ranges = np.where(maxs - mins == 0, 1e-6, maxs - mins)
        norm = (objs - mins) / ranges

        diff = norm[:, np.newaxis, :] - norm[np.newaxis, :, :]
        dists = np.sqrt(np.sum(diff ** 2, axis=-1))
        np.fill_diagonal(dists, np.inf)

        # Encontrar el par con distancia mínima
        sorted_dists = np.sort(dists, axis=1)
        min_idx = int(np.lexsort(sorted_dists.T)[0])
        current.pop(min_idx)

    return current


def compute_metrics(non_dominated_objs: np.ndarray,
                    pf_reference: np.ndarray = None,
                    tol: float = 0.05) -> Dict[str, float]:
    """
    Calcula Generational Distance (GD), Error Ratio (ER) y Espaciamiento (S).
    """
    n = len(non_dominated_objs)
    if n == 0:
        return {"er": 0.0, "gd": 0.0, "spacing": 0.0}

    # Espaciamiento S (Uniformidad de distribución)
    if n > 1:
        diff = non_dominated_objs[:, np.newaxis, :] - non_dominated_objs[np.newaxis, :, :]
        l1_dists = np.sum(np.abs(diff), axis=-1)
        np.fill_diagonal(l1_dists, np.inf)
        d_i = np.min(l1_dists, axis=1)
        d_mean = np.mean(d_i)
        spacing = float(np.sqrt(np.sum((d_i - d_mean) ** 2) / (n - 1)))
    else:
        spacing = 0.0

    # GD y ER si existe frente de referencia
    if pf_reference is not None and len(pf_reference) > 0:
        d_mins = []
        for pt in non_dominated_objs:
            dists = np.linalg.norm(pf_reference - pt, axis=1)
            d_mins.append(float(np.min(dists)))
        d_mins = np.array(d_mins)
        gd = float(np.sqrt(np.sum(d_mins ** 2)) / n)
        er = float(np.sum(d_mins > tol) / n)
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
                        sab_commission: float = 0.005) -> Dict[str, Any]:
    """
    Ejecuta el algoritmo evolutivo SPEA2 completo sobre los activos de la BVL.
    Retorna el frente de Pareto no dominado y la solución con máximo Sharpe Ajustado.
    """
    num_assets = len(tickers)
    if num_assets == 0:
        return {"best_weights": {}, "pareto_front": [], "metrics": {}}

    # Generación de población inicial
    pop: List[PortfolioCandidate] = []
    for _ in range(pop_size):
        w = np.random.uniform(0.0, max_weight_per_asset, size=num_assets)
        if np.sum(w) > 1.0:
            w = w / np.sum(w)
        cand = PortfolioCandidate(w)
        cand.objectives = calculate_objectives(
            w, expected_returns, cov_matrix, cvar_per_asset,
            amihud_penalties, prev_weights, sab_commission
        )
        pop.append(cand)

    archive: List[PortfolioCandidate] = []

    # Bucle Evolutivo
    for _ in range(generations):
        # 1. Unión de Población y Archivo
        union = pop + archive

        # 2. Asignación de Fitness SPEA2
        compute_spea2_fitness(union)

        # 3. Selección Ambiental hacia el nuevo Archivo
        non_dominated = [c for c in union if c.raw_fitness == 0]
        if len(non_dominated) <= archive_size:
            # Rellenar con los mejores dominados según su fitness total
            dominated = sorted([c for c in union if c.raw_fitness > 0], key=lambda x: x.fitness)
            archive = non_dominated + dominated[:(archive_size - len(non_dominated))]
        else:
            # Truncado iterativo para preservar diversidad
            archive = truncate_archive(non_dominated, archive_size)

        # 4. Selección por torneo binario y operadores genéticos
        new_pop: List[PortfolioCandidate] = []
        while len(new_pop) < pop_size:
            # Torneo binario
            p1 = min(random.sample(archive, 2), key=lambda x: x.fitness)
            p2 = min(random.sample(archive, 2), key=lambda x: x.fitness)

            # Cruce SBX (Simulated Binary Crossover)
            child_w = 0.5 * (p1.weights + p2.weights)

            # Mutación Polinomial / Gaussiana
            if random.random() < 0.25:
                mutation_vector = np.random.normal(0.0, 0.03, size=num_assets)
                child_w = np.clip(child_w + mutation_vector, 0.0, max_weight_per_asset)

            # Normalización de presupuesto (máximo 100% invertido)
            if np.sum(child_w) > 1.0:
                child_w = child_w / np.sum(child_w)

            child = PortfolioCandidate(child_w)
            child.objectives = calculate_objectives(
                child_w, expected_returns, cov_matrix, cvar_per_asset,
                amihud_penalties, prev_weights, sab_commission
            )
            new_pop.append(child)

        pop = new_pop

    # Extraer frente de Pareto final del archivo
    pareto_candidates = [c for c in archive if c.raw_fitness == 0]
    if not pareto_candidates:
        pareto_candidates = archive

    pareto_objs = np.array([c.objectives for c in pareto_candidates])
    metrics = compute_metrics(pareto_objs)

    # Criterio de Selección del Decisor: Liquidity-Adjusted Sharpe Ratio (LASR)
    # LASR = (Retorno - Rf) / (CVaR + Fricción de Iliquidez y SAB)
    best_cand = None
    best_lasr = -1e9
    pareto_records = []

    for c in pareto_candidates:
        ret = -c.objectives[0]
        cvar = c.objectives[1]
        friction = c.objectives[2]
        denom = cvar + friction + 1e-4
        lasr = ret / denom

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
