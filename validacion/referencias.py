"""Referencias SciPy. Ejecutar: python -m validacion.referencias."""
from __future__ import annotations

import csv
import sys
from dataclasses import asdict, dataclass
from math import isfinite
from sys import float_info

import scipy
from scipy.optimize import root_scalar

from fisica.casos import Caso, casos_base


@dataclass(frozen=True)
class Referencia:
    caso: str
    raiz: float
    residual: float
    residual_escalado: float
    convergio: bool
    motivo: str
    iteraciones: int
    evaluaciones: int
    unidad_x: str
    unidad_f: str
    xtol_abs: float
    rtol: float
    tol_f: float
    scipy_version: str
    metodo: str = "brentq"


def calcular_referencia(
    caso: Caso,
    *,
    tol_x: float = 1e-14,
    rtol: float = 8 * float_info.epsilon,
    tol_f: float = 1e-12,
    max_iter: int = 200,
) -> Referencia:
    """Resuelve en u=x/escala_x y verifica |f(x)|/escala_f <= tol_f.

    tol_x es absoluta en u (adimensional); en x equivale a
    tol_x*escala_x. rtol no puede ser menor al mínimo de Brent/SciPy.
    La convergencia de SciPy sola no sustituye la validación del residual.
    """
    if not isfinite(tol_x) or tol_x <= 0:
        raise ValueError("tol_x debe ser finita y positiva")
    if not isfinite(rtol) or rtol < 4 * float_info.epsilon:
        raise ValueError("rtol debe ser finita y >= 4*epsilon de float")
    if not isfinite(tol_f) or tol_f <= 0:
        raise ValueError("tol_f debe ser finita y positiva")
    if isinstance(max_iter, bool) or not isinstance(max_iter, int) or max_iter < 1:
        raise ValueError("max_iter debe ser un entero positivo")

    modelo = caso.modelo
    evaluaciones = 0

    def evaluar(x: float) -> float:
        nonlocal evaluaciones
        evaluaciones += 1
        valor = modelo.f(x)
        if not isfinite(valor):
            raise ArithmeticError("Residual no finito al calcular la referencia")
        return valor

    a, b = caso.intervalo
    fa, fb = evaluar(a), evaluar(b)
    if fa == 0 or fb == 0:
        raiz = a if fa == 0 else b
        iteraciones = 0
        convergio = True
        motivo = "Raíz en extremo"
    else:
        solucion = root_scalar(
            lambda u: evaluar(u * modelo.escala_x) / modelo.escala_f,
            bracket=(a / modelo.escala_x, b / modelo.escala_x),
            method="brentq",
            xtol=tol_x,
            rtol=rtol,
            maxiter=max_iter,
        )
        raiz = solucion.root * modelo.escala_x
        iteraciones = solucion.iterations
        convergio = solucion.converged
        motivo = solucion.flag

    residual = evaluar(raiz)
    residual_escalado = abs(residual) / modelo.escala_f
    if residual_escalado > tol_f:
        convergio = False
        motivo = "Residual escalado superior a tol_f"
    if not a <= raiz <= b:
        convergio = False
        motivo = "Raíz fuera del intervalo"
    return Referencia(
        caso.nombre, raiz, residual, residual_escalado, convergio, motivo,
        iteraciones, evaluaciones, modelo.unidad_x, modelo.unidad_f,
        tol_x * modelo.escala_x, rtol, tol_f, scipy.__version__,
    )


def main() -> None:
    """Emite CSV a stdout y devuelve estado de error si falla una referencia."""
    referencias = [calcular_referencia(caso) for caso in casos_base()]
    filas = [asdict(referencia) for referencia in referencias]
    escritor = csv.DictWriter(sys.stdout, fieldnames=list(filas[0]))
    escritor.writeheader()
    escritor.writerows(filas)
    if not all(referencia.convergio for referencia in referencias):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
