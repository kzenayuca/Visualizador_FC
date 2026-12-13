"""Ecuaciones físicas compartidas por los prototipos y la validación."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from math import isfinite, sinh
from typing import Callable

Funcion = Callable[[float], float]
R_GAS = 8.314462618        # J/(mol K)
SIGMA_SB = 5.670374419e-8  # W/(m² K⁴)


@dataclass(frozen=True)
class ModeloFisico:
    """Contrato mínimo para el motor; las escalas tienen unidades de x y f."""

    nombre: str
    f: Funcion
    df: Funcion | None
    unidad_x: str
    escala_x: float = 1.0
    escala_f: float = 1.0
    unidad_f: str = "1"

    def __post_init__(self) -> None:
        _positivo("escala_x", self.escala_x)
        _positivo("escala_f", self.escala_f)


def _positivo(nombre: str, valor: float, *, permite_cero: bool = False) -> None:
    if not isfinite(valor) or valor < 0 or (valor == 0 and not permite_cero):
        condicion = "no negativo" if permite_cero else "positivo"
        raise ValueError(f"{nombre} debe ser finito y {condicion}")


def _finito(valor: float) -> float:
    if not isfinite(valor):
        raise ArithmeticError("Resultado físico no finito; revisar escala y dominio")
    return valor


def _validar_catenaria(a: float, L: float, h: float) -> None:
    _positivo("a", a)
    _positivo("L", L)
    _positivo("h", h)


def catenaria(a: float, L: float = 10.0, h: float = 2.0) -> float:
    """Residual adimensional; a, L y h en metros, apoyos a igual altura."""
    _validar_catenaria(a, L, h)
    # cosh(z)-1 = 2 sinh²(z/2): evita restar números casi iguales.
    return _finito(2 * sinh((L / a) / 4) ** 2 - h / a)


def dcatenaria(a: float, L: float = 10.0, h: float = 2.0) -> float:
    """Derivada del residual respecto de a, en 1/m."""
    _validar_catenaria(a, L, h)
    return _finito(((h - (L / 2) * sinh((L / a) / 2)) / a) / a)


def _validar_parametros_vdw(P: float, T: float, a_v: float, b: float) -> None:
    _positivo("P", P)
    _positivo("T", T)
    _positivo("a_v", a_v, permite_cero=True)
    _positivo("b", b)


def _validar_volumen(V: float, b: float) -> None:
    _positivo("V", V)
    if V <= b:
        raise ValueError("Volumen molar fuera del dominio: V debe ser mayor que b")


def van_der_waals(
    V: float, P: float, T: float, a_v: float, b: float, R: float = R_GAS
) -> float:
    """Residual en J/mol; P en Pa, T en K y V,b en m³/mol."""
    _validar_parametros_vdw(P, T, a_v, b)
    _validar_volumen(V, b)
    _positivo("R", R)
    return _finito((P + a_v / V**2) * (V - b) - R * T)


def dvan_der_waals(
    V: float, P: float, T: float, a_v: float, b: float
) -> float:
    """Derivada respecto al volumen molar, en Pa."""
    _validar_parametros_vdw(P, T, a_v, b)
    _validar_volumen(V, b)
    return _finito(P - a_v / V**2 + 2 * a_v * b / V**3)


def dPdV(V: float, T: float, a_v: float, b: float) -> float:
    """Derivada isotérmica de la presión, en Pa/(m³/mol)."""
    _positivo("T", T)
    _positivo("a_v", a_v, permite_cero=True)
    _positivo("b", b)
    _validar_volumen(V, b)
    return _finito(-R_GAS * T / (V - b) ** 2 + 2 * a_v / V**3)


def _validar_termico(
    T: float, Q: float, T_a: float, hA: float, gamma: float
) -> None:
    _positivo("T", T)
    _positivo("Q", Q)
    _positivo("T_a", T_a)
    _positivo("hA", hA, permite_cero=True)
    _positivo("gamma", gamma, permite_cero=True)
    if hA == 0 and gamma == 0:
        raise ValueError("Se requiere convección o radiación para disipar Q > 0")


def equilibrio_termico(
    T: float, Q: float, T_a: float, hA: float, gamma: float
) -> float:
    """Residual en W; hA en W/K, gamma en W/K⁴ y temperaturas en K."""
    _validar_termico(T, Q, T_a, hA, gamma)
    # Factorización de T⁴-Ta⁴, estable cerca de la temperatura ambiente.
    radiacion = gamma * (T + T_a) * (T * T + T_a * T_a) if gamma else 0.0
    return _finito((T - T_a) * (hA + radiacion) - Q)


def dequilibrio_termico(
    T: float, Q: float, T_a: float, hA: float, gamma: float
) -> float:
    """Derivada respecto de T, en W/K."""
    _validar_termico(T, Q, T_a, hA, gamma)
    return _finito(hA + (4 * gamma * T**3 if gamma else 0.0))


def modelo_catenaria(L: float, h: float) -> ModeloFisico:
    _positivo("L", L)
    _positivo("h", h)
    return ModeloFisico(
        "Catenaria", partial(catenaria, L=L, h=h),
        partial(dcatenaria, L=L, h=h), "m", escala_x=L,
    )


def modelo_van_der_waals(
    P: float, T: float, a_v: float, b: float
) -> ModeloFisico:
    _validar_parametros_vdw(P, T, a_v, b)
    parametros = dict(P=P, T=T, a_v=a_v, b=b)
    return ModeloFisico(
        "Van der Waals", partial(van_der_waals, **parametros),
        partial(dvan_der_waals, **parametros), "m3/mol",
        escala_x=b, escala_f=R_GAS * T, unidad_f="J/mol",
    )


def modelo_termico(
    Q: float, T_a: float, A: float, h_c: float, eps: float
) -> ModeloFisico:
    _positivo("A", A)
    _positivo("h_c", h_c, permite_cero=True)
    _positivo("eps", eps, permite_cero=True)
    if eps > 1:
        raise ValueError("eps debe estar entre 0 y 1")
    parametros = dict(Q=Q, T_a=T_a, hA=h_c * A, gamma=eps * SIGMA_SB * A)
    _validar_termico(T=T_a, **parametros)
    return ModeloFisico(
        "Equilibrio termico", partial(equilibrio_termico, **parametros),
        partial(dequilibrio_termico, **parametros), "K",
        escala_x=T_a, escala_f=Q, unidad_f="W",
    )
