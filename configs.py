"""Compatibilidad temporal para el antiguo motor ubicado en ``configs``.

La implementación canónica vive en :mod:`numerica.motor`; este módulo
reexporta sus nombres para no romper los scripts y visualizadores existentes.
"""
from __future__ import annotations

from math import sqrt

from fisica.casos import Caso, casos_base
from fisica.modelos import (
    R_GAS, SIGMA_SB, ModeloFisico, dPdV,
    modelo_catenaria, modelo_termico, modelo_van_der_waals,
)
from numerica.metodos import (
    METODOS, Biseccion, FalsaPosicion, Funcion, MetodoRaiz,
    Newton, Secante, converge, evaluar,
)
from numerica.motor import (
    Experimento, Paso, Resultado, buscar_cambios_signo, comparar_metodos,
    ejecutar_experimentos, exportar_csv, exportar_experimentos,
    orden_convergencia, orden_estimado, raiz_referencia, resolver,
)


def autoprueba() -> None:
    """Verificación mínima histórica con ``x² - 2`` en ``[1, 2]``."""
    for metodo in METODOS:
        resultado = resolver(
            metodo, lambda x: x * x - 2, 1.0, 2.0, lambda x: 2 * x
        )
        assert resultado.convergio
        assert abs(resultado.raiz - sqrt(2)) < 1e-8


if __name__ == "__main__":
    autoprueba()
    for caso in casos_base():
        for nombre, resultado in comparar_metodos(caso).items():
            paso = resultado.ultimo_paso
            orden = orden_estimado(resultado.historial)
            print(
                caso.nombre, nombre, resultado.convergio,
                resultado.iteraciones,
                None if paso is None else paso.error_verd,
                orden, resultado.tiempo_s,
            )
