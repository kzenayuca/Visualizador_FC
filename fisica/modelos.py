"""Ecuaciones físicas compartidas por los prototipos y la validación."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import cosh, sinh
from typing import Callable

Funcion = Callable[[float], float]
R_GAS = 8.314462618        # J/(mol K)
SIGMA_SB = 5.670374419e-8  # W/(m² K⁴)


@dataclass(frozen=True)
class ModeloFisico:
    nombre: str
    f: Funcion
    df: Funcion | None
    unidad_x: str
    escala_x: float = 1.0
    escala_f: float = 1.0


def catenaria(a: float, L: float = 10.0, h: float = 2.0) -> float:
    if a <= 0 or L <= 0 or h <= 0:
        raise ValueError("Parametros fisicos invalidos")
    return cosh(L / (2 * a)) - 1 - h / a


def dcatenaria(a: float, L: float = 10.0, h: float = 2.0) -> float:
    return (h - (L / 2) * sinh(L / (2 * a))) / (a * a)


def van_der_waals(
    V: float, P: float, T: float, a_v: float, b: float, R: float = R_GAS
) -> float:
    if V <= b or b <= 0 or P <= 0 or T <= 0 or a_v < 0:
        raise ValueError("Estado fuera del dominio fisico")
    return (P + a_v / V**2) * (V - b) - R * T


def dvan_der_waals(
    V: float, P: float, T: float, a_v: float, b: float
) -> float:
    return P - a_v / V**2 + 2 * a_v * b / V**3


def dPdV(V: float, T: float, a_v: float, b: float) -> float:
    """Derivada isotérmica de la presión, en Pa/(m³/mol)."""
    return -R_GAS * T / (V - b) ** 2 + 2 * a_v / V**3


def equilibrio_termico(
    T: float, Q: float, T_a: float, hA: float, gamma: float
) -> float:
    if T <= 0 or T_a <= 0 or hA < 0 or gamma < 0:
        raise ValueError("Parametros termicos invalidos")
    return hA * (T - T_a) + gamma * (T**4 - T_a**4) - Q


def dequilibrio_termico(
    T: float, Q: float, T_a: float, hA: float, gamma: float
) -> float:
    return hA + 4 * gamma * T**3


def modelo_catenaria(L: float, h: float) -> ModeloFisico:
    if L <= 0 or h <= 0:
        raise ValueError("Parametros fisicos invalidos")
    return ModeloFisico(
        "Catenaria", partial(catenaria, L=L, h=h),
        partial(dcatenaria, L=L, h=h), "m", escala_x=L,
    )


def modelo_van_der_waals(
    P: float, T: float, a_v: float, b: float
) -> ModeloFisico:
    if P <= 0 or T <= 0 or a_v < 0 or b <= 0:
        raise ValueError("Parametros fisicos invalidos")
    parametros = dict(P=P, T=T, a_v=a_v, b=b)
    return ModeloFisico(
        "Van der Waals", partial(van_der_waals, **parametros),
        partial(dvan_der_waals, **parametros), "m3/mol",
        escala_x=b, escala_f=R_GAS * T,
    )


def modelo_termico(
    Q: float, T_a: float, A: float, h_c: float, eps: float
) -> ModeloFisico:
    if Q <= 0 or T_a <= 0 or A <= 0 or h_c < 0 or not 0 <= eps <= 1:
        raise ValueError("Parametros termicos invalidos")
    parametros = dict(Q=Q, T_a=T_a, hA=h_c * A, gamma=eps * SIGMA_SB * A)
    return ModeloFisico(
        "Equilibrio termico", partial(equilibrio_termico, **parametros),
        partial(dequilibrio_termico, **parametros), "K",
        escala_x=T_a, escala_f=Q,
    )
