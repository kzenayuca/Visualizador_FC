"""Interfaz histórica de demostración, delegada al motor del paquete."""
from __future__ import annotations

from fisica.modelos import catenaria, dcatenaria, equilibrio_termico, van_der_waals
from numerica.metodos import (
    Biseccion, FalsaPosicion, Funcion, MetodoRaiz, Newton, Secante,
    converge, evaluar,
)
from numerica.motor import Paso, Resultado, resolver


if __name__ == "__main__":
    metodos = [Biseccion(), FalsaPosicion(), Newton(), Secante()]
    for metodo in metodos:
        resultado = resolver(metodo, catenaria, 5.0, 10.0, dcatenaria)
        print(
            type(metodo).__name__, resultado.convergio, resultado.raiz,
            resultado.iteraciones, round(resultado.tiempo_s, 6),
        )
