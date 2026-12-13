from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from fisica.modelos import catenaria, dcatenaria, equilibrio_termico, van_der_waals
from numerica.metodos import (
    Biseccion, FalsaPosicion, Funcion, MetodoRaiz, Newton, Secante,
    converge, evaluar,
)

@dataclass
class Paso:
    k: int
    x: float
    fx: float
    error_abs: float
    error_rel: float
    p1: float | None
    p2: float | None


@dataclass
class Resultado:
    raiz: float | None
    convergio: bool
    motivo: str
    historial: list[Paso]
    tiempo_s: float


def resolver(
    metodo: MetodoRaiz,
    f: Funcion,
    x0: float,
    x1: float,
    df: Funcion | None = None,
    tol_x: float = 1e-9,
    tol_f: float = 1e-10,
    max_iter: int = 200
) -> Resultado:
    if tol_x <= 0 or tol_f <= 0 or max_iter < 1:
        raise ValueError("Tolerancias e iteraciones invalidas")

    inicio = perf_counter()
    historial: list[Paso] = []
    anterior: float | None = None
    motivo = "Limite de iteraciones"

    try:
        for k, (x, p1, p2) in enumerate(
            metodo.iterar(f, x0, x1, df), start=1
        ):
            fx = evaluar(f, x)
            ea = (
                float("inf") if anterior is None
                else abs(x - anterior)
            )
            er = ea / max(abs(x), 1e-12)
            historial.append(
                Paso(k, x, fx, ea, er, p1, p2)
            )

            if converge(x, fx, ea, tol_x, tol_f):
                return Resultado(
                    x, True, "Convergencia", historial,
                    perf_counter() - inicio
                )

            if k >= max_iter:
                break
            if anterior is not None and x == anterior:
                motivo = "Estancamiento numerico"
                break
            anterior = x

    except (
        ValueError, ArithmeticError,
        OverflowError, ZeroDivisionError
    ) as exc:
        motivo = str(exc)

    raiz = historial[-1].x if historial else None
    return Resultado(
        raiz, False, motivo, historial,
        perf_counter() - inicio
    )


if __name__ == "__main__":
    metodos = [
        Biseccion(), FalsaPosicion(),
        Newton(), Secante()
    ]
    for metodo in metodos:
        r = resolver(
            metodo, catenaria, 5.0, 10.0, dcatenaria
        )
        print(
            type(metodo).__name__,
            r.convergio, r.raiz,
            len(r.historial),
            round(r.tiempo_s, 6)
        )
