from math import cosh

import numpy as np
import pytest

import configs
from fisica.casos import Caso, casos_base
from fisica.modelos import R_GAS, ModeloFisico, dPdV
from validacion.referencias import calcular_referencia


@pytest.mark.parametrize("caso", casos_base(), ids=lambda caso: caso.nombre)
def test_referencia_y_compatibilidad_motor(caso):
    referencia = calcular_referencia(caso)
    assert referencia.convergio
    assert referencia.residual_escalado <= referencia.tol_f
    assert caso.intervalo[0] < referencia.raiz < caso.intervalo[1]
    resultados = configs.comparar_metodos(caso, raiz_ref=referencia.raiz)
    assert len(resultados) == 4
    for resultado in resultados.values():
        assert resultado.convergio, resultado.motivo
        assert resultado.raiz == pytest.approx(
            referencia.raiz, rel=1e-8, abs=1e-12 * caso.modelo.escala_x,
        )


def test_catenaria_reconstruye_flecha():
    referencia = calcular_referencia(casos_base()[0])
    assert referencia.raiz * (cosh(10 / (2 * referencia.raiz)) - 1) == pytest.approx(2)


def test_vdw_raices_cubicas_y_estabilidad():
    P, T, a_v, b = 4.5e6, 280, 0.364, 4.267e-5
    # Polinomio en u=V/b para evitar coeficientes con escalas muy dispares.
    raices = np.roots([P * b, -(P * b + R_GAS * T), a_v / b, -a_v / b])
    assert np.all(np.abs(raices.imag) < 1e-12)
    volumenes = np.sort(raices.real * b)
    assert np.all(volumenes > b)
    referencias = [calcular_referencia(caso).raiz for caso in casos_base()[1:4]]
    np.testing.assert_allclose(referencias, volumenes, rtol=1e-12, atol=1e-18)
    signos = [dPdV(V, T, a_v, b) < 0 for V in referencias]
    assert signos == [True, False, True]


def test_termico_temperatura_y_balance():
    caso = casos_base()[-1]
    referencia = calcular_referencia(caso)
    assert referencia.raiz > 293.15
    assert caso.modelo.df(referencia.raiz) > 0
    assert abs(caso.modelo.f(referencia.raiz)) < 1e-9


def test_referencia_extremo():
    modelo = ModeloFisico("lineal", lambda x: x, lambda x: 1, "1")
    referencia = calcular_referencia(Caso("extremo", modelo, (0, 1), (0, 1)))
    assert referencia.convergio
    assert referencia.raiz == 0
    assert referencia.iteraciones == 0
    assert referencia.evaluaciones == 3


@pytest.mark.parametrize(
    "opciones",
    [
        dict(tol_x=0), dict(tol_x=float("nan")),
        dict(tol_f=-1), dict(tol_f=float("inf")),
        dict(rtol=0), dict(rtol=float("nan")),
        dict(max_iter=0), dict(max_iter=1.5), dict(max_iter=True),
    ],
)
def test_tolerancias_invalidas(opciones):
    with pytest.raises(ValueError):
        calcular_referencia(casos_base()[0], **opciones)


def test_limite_iteraciones_no_es_referencia_valida():
    referencia = calcular_referencia(casos_base()[0], max_iter=1)
    assert not referencia.convergio


def test_residual_exigente_no_oculta_fallo():
    referencia = calcular_referencia(casos_base()[0], tol_x=1e-2, tol_f=1e-30)
    assert not referencia.convergio
    assert referencia.motivo == "Residual escalado superior a tol_f"
