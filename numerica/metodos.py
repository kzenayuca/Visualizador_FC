"""Bisección, falsa posición, Newton-Raphson y secante (patrón Strategy).

Cada método es un generador de iteraciones que entrega (x, p1, p2):
los extremos del intervalo en los métodos cerrados, o las aproximaciones
precedentes en los abiertos (p2 es None en Newton). El límite de
iteraciones, el historial y los tiempos son responsabilidad del motor.

Los errores se señalan con ValueError (entradas inválidas) o
ArithmeticError (fallo numérico). Al ser generadores, se lanzan al pedir
la primera iteración, no al llamar a iterar().
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from math import isfinite
from typing import Callable, Iterator

Funcion = Callable[[float], float]
PasoBase = tuple[float, float | None, float | None]


def evaluar(f: Funcion, x: float) -> float:
    """Evalúa f en x y rechaza iterados o residuales no finitos."""
    if not isfinite(x):
        raise ArithmeticError("Iterado no finito")
    valor = f(x)
    if not isfinite(valor):
        raise ArithmeticError("Residual no finito")
    return valor


def converge(
    x: float,
    fx: float,
    error_abs: float,
    tol_x: float = 1e-9,
    tol_f: float = 1e-10,
    escala_x: float = 1.0,
    escala_f: float = 1.0,
) -> bool:
    """Raíz exacta, o residual y desplazamiento pequeños a la vez."""
    return fx == 0 or (
        abs(fx) <= tol_f * escala_f
        and error_abs <= tol_x * max(escala_x, abs(x))
    )


def _validar_puntos(x0: float, x1: float, nombre: str) -> None:
    if not (isfinite(x0) and isfinite(x1)):
        raise ValueError(f"{nombre} deben ser finitos")
    if x0 == x1:
        raise ValueError(f"{nombre} deben ser distintos")


def _signos_opuestos(fa: float, fb: float) -> bool:
    # Comparar signos: el producto fa*fb puede desbordar a cero.
    return (fa < 0 < fb) or (fb < 0 < fa)


class MetodoRaiz(ABC):
    """Interfaz común de los cuatro algoritmos."""

    cerrado: bool = False  # True: usa intervalo; False: semillas

    @abstractmethod
    def iterar(
        self, f: Funcion, x0: float, x1: float,
        df: Funcion | None = None
    ) -> Iterator[PasoBase]:
        """Genera las aproximaciones sucesivas a una raíz de f."""


class _MetodoCerrado(MetodoRaiz):
    """Base de los métodos que conservan un intervalo con cambio de signo."""

    cerrado = True

    @abstractmethod
    def aproximar(self, a: float, b: float, fa: float, fb: float) -> float:
        """Nueva aproximación dentro de [a, b]."""

    def iterar(self, f, x0, x1, df=None):
        _validar_puntos(x0, x1, "Los extremos del intervalo")
        a, b = sorted((x0, x1))
        fa, fb = evaluar(f, a), evaluar(f, b)
        if fa == 0:
            yield a, a, b
            return
        if fb == 0:
            yield b, a, b
            return
        if not _signos_opuestos(fa, fb):
            raise ValueError("No existe cambio de signo")
        while True:
            c = self.aproximar(a, b, fa, fb)
            fc = evaluar(f, c)
            yield c, a, b
            if fc == 0:
                return
            if _signos_opuestos(fa, fc):
                b, fb = c, fc
            else:
                a, fa = c, fc


class Biseccion(_MetodoCerrado):
    """Punto medio: c = a + (b - a)/2. Orden lineal."""

    def aproximar(self, a, b, fa, fb):
        return a + (b - a) / 2


class FalsaPosicion(_MetodoCerrado):
    """Corte de la cuerda: c = a - f(a)(b - a)/(f(b) - f(a)).

    Orden generalmente lineal; un extremo puede quedar fijo (estancamiento).
    """

    def aproximar(self, a, b, fa, fb):
        denominador = fb - fa
        if denominador == 0 or not isfinite(denominador):
            raise ArithmeticError("Denominador nulo o no finito")
        return a - fa * (b - a) / denominador


class Newton(MetodoRaiz):
    """x_(k+1) = x_k - f(x_k)/f'(x_k). Orden cuadrático en raíces simples.

    Usa solo x0. umbral_derivada es absoluto (unidades de f'), así que
    debe ajustarse si el problema tiene escalas muy pequeñas.
    """

    def __init__(self, umbral_derivada: float = 1e-14) -> None:
        if not isfinite(umbral_derivada) or umbral_derivada <= 0:
            raise ValueError("El umbral de derivada debe ser positivo")
        self.umbral_derivada = umbral_derivada

    def iterar(self, f, x0, x1, df=None):
        if df is None:
            raise ValueError("Newton requiere derivada")
        if not isfinite(x0):
            raise ValueError("La semilla debe ser finita")
        x = x0
        while True:
            fx = evaluar(f, x)
            if fx == 0:
                yield x, x, None
                return
            pendiente = evaluar(df, x)
            if abs(pendiente) < self.umbral_derivada:
                raise ArithmeticError("Derivada casi nula")
            nuevo = x - fx / pendiente
            yield nuevo, x, None
            x = nuevo


class Secante(MetodoRaiz):
    """x_(k+1) = x_k - f(x_k)(x_k - x_(k-1))/(f(x_k) - f(x_(k-1))).

    Orden aproximado 1.618. No requiere derivada ni cambio de signo.
    """

    def iterar(self, f, x0, x1, df=None):
        _validar_puntos(x0, x1, "Las semillas")
        f0, f1 = evaluar(f, x0), evaluar(f, x1)
        if f0 == 0:
            yield x0, x0, x1
            return
        while True:
            if f1 == 0:
                yield x1, x0, x1
                return
            denominador = f1 - f0
            if denominador == 0 or not isfinite(denominador):
                raise ArithmeticError("Denominador nulo o no finito")
            x2 = x1 - f1 * (x1 - x0) / denominador
            yield x2, x0, x1
            x0, x1 = x1, x2
            f0, f1 = f1, evaluar(f, x1)


METODOS: tuple[MetodoRaiz, ...] = (
    Biseccion(), FalsaPosicion(), Newton(), Secante()
)
