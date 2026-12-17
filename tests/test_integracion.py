"""Pruebas de integración: modelos + métodos + motor + aplicación."""
import pytest

import app
from fisica.casos import casos_base
from fisica.modelos import modelo_catenaria
from numerica.metodos import METODOS, Biseccion, Newton
from numerica.motor import comparar_metodos, resolver
from validacion.referencias import calcular_referencia


@pytest.mark.parametrize("caso", casos_base(), ids=lambda c: c.nombre)
def test_casos_base_coinciden_con_scipy(caso):
    referencia = calcular_referencia(caso)
    resultados = comparar_metodos(caso)
    assert len(resultados) == len(METODOS)
    for nombre, r in resultados.items():
        assert r.convergio, f"{nombre}: {r.motivo}"
        assert r.raiz == pytest.approx(referencia.raiz, rel=1e-7, abs=0)


def test_app_genera_los_archivos(tmp_path):
    app.main(["--experimentos", "--salida", str(tmp_path)])
    for archivo in ("resumen.csv", "historial.csv", "comparativa.csv",
                    "analisis_comparativo.md"):
        assert (tmp_path / archivo).stat().st_size > 0


def test_intervalo_sin_cambio_de_signo():
    r = resolver(Biseccion(), lambda x: x * x + 1, -1.0, 1.0)
    assert not r.convergio and r.motivo


def test_newton_con_derivada_nula():
    r = resolver(Newton(), lambda x: x * x - 1, 0.0, 1.0, lambda x: 2 * x)
    assert not r.convergio and r.motivo


def test_limite_de_iteraciones():
    r = resolver(Biseccion(), lambda x: x * x - 2, 1.0, 2.0, max_iter=3)
    assert not r.convergio
    assert r.iteraciones == 3


def test_parametro_fisico_invalido():
    with pytest.raises(ValueError):
        modelo_catenaria(L=-1.0, h=2.0)
