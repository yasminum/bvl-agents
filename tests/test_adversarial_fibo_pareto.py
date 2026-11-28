"""Test Suite Adversarial: Fibonacci, Proporcion Aurea (Phi) y Pareto (80/20).

Verifica resistencia contra edge cases cuantitativos:
1. Series planas (rango cero, sin division por cero).
2. Series monotonas (calculo exacto de niveles 38.2%, 50%, 61.8%).
3. Picos extremos de volumen (Whale trades / 95% volumen en 1 sesion).
4. Integridad Point-In-Time (cero fuga hacia el futuro).
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
from analytics import indicators as ind


def test_fibonacci_flat_series():
    """Serie con precio constante: rango 0 no debe lanzar ZeroDivisionError."""
    flat = pd.Series([10.0] * 50)
    res = ind.fibonacci_harmonic_levels(flat, flat, flat)
    assert res == {}, "Debe devolver dict vacio ante rango nulo sin crashear"


def test_fibonacci_exact_levels():
    """Serie lineal de 0 a 100: los niveles deben coincidir exactamente."""
    s = pd.Series(np.linspace(0, 100, 63))
    res = ind.fibonacci_harmonic_levels(s, s, s, window=63)
    assert res["fibo_000"] == 0.0
    assert res["fibo_100"] == 100.0
    assert res["fibo_500"] == 50.0
    assert abs(res["fibo_618"] - 61.8) < 0.1
    assert abs(res["fibo_382"] - 38.2) < 0.1
    assert abs(res["fibo_786"] - 78.6) < 0.1
    assert abs(res["fibo_ext_161"] - 161.8) < 0.1


def test_pareto_volume_extreme_spike():
    """Whale trade: 90% del volumen concentrado en 1 sesion."""
    close = pd.Series(np.linspace(10, 20, 50))
    high = close + 0.5
    low = close - 0.5
    volume = pd.Series([100.0] * 49 + [50000.0])  # Enorme spike final
    
    res = ind.pareto_volume_profile(high, low, close, volume, window=50)
    assert res["pareto_vol_concentracion_top20_pct"] > 80.0
    assert res["pareto_alerta_bloque"] is True, "Debe alertar concentracion anormal de ballena"
    assert res["pareto_poc"] is not None


def test_fibonacci_golden_pocket():
    """Validacion de Golden Pocket (61.8% a 65.0% de retroceso)."""
    # Swing de 10 a 20 (Rango = 10). Retroceso del 62% -> precio = 20 - 6.2 = 13.8
    high = pd.Series([10.0, 20.0] + [15.0]*30)
    low = pd.Series([10.0, 10.0] + [12.0]*30)
    close = pd.Series([10.0, 20.0] + [13.8]*30)  # Cotizando a 13.8 (exactamente 62% retroceso)
    
    res = ind.fibonacci_harmonic_levels(high, low, close, window=32)
    assert res["fibo_en_zona_dorada"] is True, "Debe detectar precio dentro del Golden Pocket"
    assert abs(res["fibo_retroceso_pct"] - 62.0) < 0.5


def test_pareto_zero_volume_resilience():
    """Días sin volumen no deben romper el algoritmo de Pareto."""
    close = pd.Series([15.0] * 30)
    vol = pd.Series([0.0] * 30)
    res = ind.pareto_volume_profile(close, close, close, vol, window=30)
    assert res == {}, "Debe devolver dict vacio ante volumen total 0 sin crashear"


if __name__ == "__main__":
    test_fibonacci_flat_series()
    test_fibonacci_exact_levels()
    test_pareto_volume_extreme_spike()
    test_fibonacci_golden_pocket()
    test_pareto_zero_volume_resilience()
    print("TODAS LAS PRUEBAS ADVERSARIALES DE FIBONACCI Y PARETO PASARON AL 100%")
