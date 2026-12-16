"""Geometría de cada iteración, independiente de Matplotlib.

Traduce los ``Paso`` registrados por :mod:`numerica.motor` en lo que hay que
dibujar: el intervalo vigente, los puntos sobre la curva que usa el método y
la recta (cuerda, tangente o secante) que produce la nueva aproximación.
Separarlo del dibujo permite probarlo sin abrir ventanas.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from math import isfinite, nan
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from numerica.motor import Paso

Funcion = Callable[[float], float]
Punto = tuple[float, float]

TIPOS = {
    "Biseccion": "punto medio",
    "FalsaPosicion": "cuerda",
    "Newton": "tangente",
    "Secante": "secante",
}


@dataclass(frozen=True)
class Escena:
    """Lo que se ve en la iteración ``k``."""

    k: int
    metodo: str
    tipo: str
    x_nuevo: float
    fx_nuevo: float
    intervalo: tuple[float, float] | None
    anclas: tuple[Punto, ...]
    recta: tuple[Punto, Punto] | None

    @property
    def xs_relevantes(self) -> list[float]:
        xs = [self.x_nuevo, *(p[0] for p in self.anclas)]
        if self.intervalo:
            xs.extend(self.intervalo)
        return [x for x in xs if isfinite(x)]


def evaluar_seguro(f: Funcion, x: float | None) -> float:
    """f(x) o NaN si x está fuera del dominio físico o no es finito."""
    if x is None or not isfinite(x):
        return nan
    try:
        y = f(x)
    except (ValueError, ArithmeticError, OverflowError, ZeroDivisionError):
        return nan
    return y if isfinite(y) else nan


def muestrear(f: Funcion, x0: float, x1: float, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Muestra f en [x0, x1]; los puntos fuera de dominio quedan en NaN."""
    xs = np.linspace(x0, x1, n)
    ys = np.array([evaluar_seguro(f, float(x)) for x in xs])
    return xs, ys


def _segmento(puntos: Sequence[Punto]) -> tuple[Punto, Punto] | None:
    validos = [p for p in puntos if isfinite(p[0]) and isfinite(p[1])]
    if len(validos) < 2:
        return None
    izq = min(validos, key=lambda p: p[0])
    der = max(validos, key=lambda p: p[0])
    return izq, der


def construir_escena(paso: Paso, metodo: str, f: Funcion) -> Escena:
    """Escena de un paso. ``metodo`` es el nombre de clase del motor."""
    if metodo not in TIPOS:
        raise ValueError(f"Método sin representación: {metodo}")
    x, p1, p2 = paso.x, paso.p1, paso.p2
    recta = None
    intervalo = None
    if metodo in ("Biseccion", "FalsaPosicion"):
        a, b = sorted((p1, p2)) if p1 is not None and p2 is not None else (x, x)
        intervalo = (a, b)
        anclas = ((a, evaluar_seguro(f, a)), (b, evaluar_seguro(f, b)))
        if metodo == "FalsaPosicion":
            recta = _segmento(anclas)
    elif metodo == "Newton":
        xk = x if p1 is None else p1
        anclas = ((xk, evaluar_seguro(f, xk)),)
        recta = _segmento([anclas[0], (x, 0.0)])
    else:  # Secante
        anclas = tuple((p, evaluar_seguro(f, p)) for p in (p1, p2) if p is not None)
        recta = _segmento([*anclas, (x, 0.0)])
    return Escena(paso.k, metodo, TIPOS[metodo], x, paso.fx, intervalo,
                  anclas, recta)


def escenas_desde_historial(
    historial: Sequence[Paso], metodo: str, f: Funcion
) -> list[Escena]:
    return [construir_escena(p, metodo, f) for p in historial]


def ventana(xs: Sequence[float], margen: float = 0.18,
            minimo: float = 0.0) -> tuple[float, float]:
    """Ventana horizontal que contiene ``xs`` con un margen relativo."""
    validos = [x for x in xs if isfinite(x)]
    if not validos:
        return (-1.0, 1.0)
    lo, hi = min(validos), max(validos)
    ancho = max(hi - lo, minimo, abs(hi) * 1e-12, 1e-300)
    return lo - margen * ancho, hi + margen * ancho


def ventana_inicial(escenas: Sequence[Escena], extra: Sequence[float] = ()) -> tuple[float, float]:
    """Ventana de la primera iteración (más los puntos ``extra``)."""
    xs = list(extra)
    if escenas:
        xs.extend(escenas[0].xs_relevantes)
    return ventana(xs, 0.12)


def historial_desde_csv(ruta: str | Path, caso: str, metodo: str) -> list[Paso]:
    """Reconstruye un historial desde ``resultados/historial.csv``.

    Permite animar exactamente las ejecuciones exportadas por el motor.
    """
    def num(valor: str) -> float | None:
        return None if valor in ("", "None") else float(valor)

    pasos: list[Paso] = []
    with Path(ruta).open(encoding="utf-8-sig", newline="") as archivo:
        for fila in csv.DictReader(archivo):
            if fila["caso"] != caso or fila["metodo"] != metodo:
                continue
            pasos.append(Paso(
                int(fila["k"]), float(fila["x"]), float(fila["fx"]),
                float(fila["error_abs"]), float(fila["error_rel"]),
                num(fila["p1"]), num(fila["p2"]), num(fila["error_verdadero"]),
            ))
    if not pasos:
        raise ValueError(f"No hay historial para {caso!r} / {metodo!r}")
    return sorted(pasos, key=lambda p: p.k)
